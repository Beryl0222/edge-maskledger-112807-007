"""maskops 算子契约测试：身份解耦、版本位流、伯努利/槽位、账本与工作区。"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:  # 兼容从任意 cwd / python -I 启动
    sys.path.insert(0, str(_ROOT))

import numpy as np

import random_mask as rm
from maskops import (
    AXES_FRAME,
    AXES_FRAME_CHANNEL,
    BITSTREAM_PROTOCOL,
    BITSTREAM_RECORD,
    AttemptCancelledError,
    LogicalId,
    MaskCredential,
    MaskOperator,
    PlanRegistry,
    PlanEntry,
    SlotRequestConflict,
    SliceSpec,
    UpdateLedger,
    WorkspaceConfig,
    apply_credential,
    backward_credential,
    canonical_union,
    check_group_probabilities,
    plan_blocks,
    replay_credential_mask,
)
from maskops.rng import atom_uniforms, context_key, context_string, splitmix64_int

SEED = 18446744073709547520  # samples/capture.json 的 64 位种子


def make_specs():
    """复刻 capture 的 pair 布局：dry 帧 12-15（填充到 6 行），noisy 帧 14-17（填充到 5 行）。"""
    dry = SliceSpec("t1", "dry", 12, 4, 6, "pair", channels=8, shard="device-0")
    noisy = SliceSpec("t1", "noisy", 14, 4, 5, "pair", channels=8, shard="device-1")
    contrast = SliceSpec("t1", "contrast", 12, 3, 4, "alone", channels=8, shard="device-2")
    return dry, noisy, contrast


class IdentityLayoutTest(unittest.TestCase):
    def test_logical_identity_ordering_and_wire(self):
        a = LogicalId("u", 14, -1)
        b = LogicalId("u", 14, 0)
        self.assertTrue(a < b)  # 广播占位 -1 排在通道前
        self.assertEqual(LogicalId.from_wire(a.wire()), a)
        self.assertIn("u\x1f14\x1f-", a.domain_key())

    def test_union_dedup_and_overlap(self):
        dry, noisy, _ = make_specs()
        union = canonical_union([dry, noisy], AXES_FRAME)
        self.assertEqual([i.frame for i in union], [12, 13, 14, 15, 16, 17])
        overlap = sorted(
            {i.frame for i in set(dry.logical_ids(AXES_FRAME))
             & set(noisy.logical_ids(AXES_FRAME))}
        )
        self.assertEqual(overlap, [14, 15])

    def test_frame_channel_expansion(self):
        dry, _, _ = make_specs()
        ids = dry.logical_ids(AXES_FRAME_CHANNEL)
        self.assertEqual(len(ids), 4 * 8)
        self.assertEqual(ids[0], LogicalId("t1", 12, 0))
        self.assertEqual(ids[7], LogicalId("t1", 12, 7))
        self.assertEqual(ids[8], LogicalId("t1", 13, 0))

    def test_padding_positions_have_no_identity(self):
        dry, noisy, contrast = make_specs()
        self.assertEqual([p.row for p in dry.padding_positions()], [4, 5])
        self.assertEqual([p.row for p in noisy.padding_positions()], [4])
        self.assertEqual([p.row for p in contrast.padding_positions()], [3])
        # 有效身份集合不包含填充行对应的任何东西
        valid_frames = {i.frame for i in dry.logical_ids(AXES_FRAME)}
        self.assertEqual(valid_frames, {12, 13, 14, 15})

    def test_invalid_layout_rejected(self):
        with self.assertRaises(ValueError):
            SliceSpec("u", "v", 0, 5, 4, "g", 4)  # rows < valid_len
        with self.assertRaises(ValueError):
            SliceSpec("u", "v", 0, -1, 2, "g", 4)
        with self.assertRaises(ValueError):
            SliceSpec("u", "v", 0, 2, 2, "g", 0)


class BitstreamTest(unittest.TestCase):
    def test_protocol_recorded(self):
        self.assertEqual(BITSTREAM_PROTOCOL, "word-frame-mask/1")
        self.assertIn("slot_rule", BITSTREAM_RECORD)
        self.assertFalse(BITSTREAM_RECORD["attempt_in_bitstream"])

    def test_splitmix_vector_matches_scalar(self):
        x = np.array([0, 1, 2**64 - 1, 0x9E3779B97F4A7C15], dtype=np.uint64)
        from maskops.rng import splitmix64_array

        got = splitmix64_array(x)
        for i, v in enumerate(x.tolist()):
            self.assertEqual(int(got[i]), splitmix64_int(v))

    def test_same_identity_same_stream_regardless_of_batching(self):
        ids = [LogicalId("t1", 14, -1), LogicalId("t1", 15, -1)]
        mat = context_string(
            seed=SEED, step_id=1, plan_version=1, mode="bernoulli",
            axes="frame", group="pair", domain="group:pair:bernoulli",
        )
        key = context_key(mat)
        u_ab = atom_uniforms(key, ids)
        u_reversed = atom_uniforms(key, list(reversed(ids)))
        self.assertTrue(np.allclose(u_ab[0], u_reversed[1]))
        self.assertTrue(np.allclose(u_ab[1], u_reversed[0]))
        # 同上下文重复派生逐位一致
        self.assertTrue(np.array_equal(u_ab, atom_uniforms(key, ids)))

    def test_context_changes_stream(self):
        ids = [LogicalId("t1", 14, -1)]
        base = dict(seed=SEED, step_id=1, plan_version=1, mode="bernoulli",
                    axes="frame", group="pair", domain="group:pair:bernoulli")
        u0 = atom_uniforms(context_key(context_string(**base)), ids)
        for changed in (
            dict(step_id=2), dict(plan_version=2), dict(group="alone"),
            dict(domain="other"), dict(nonce=3), dict(seed=SEED + 1),
        ):
            kw = dict(base)
            kw.update(changed)
            u1 = atom_uniforms(context_key(context_string(**kw)), ids)
            self.assertFalse(np.array_equal(u0, u1), f"上下文变化 {changed} 未改变位流")


class BernoulliOperatorTest(unittest.TestCase):
    def setUp(self):
        self.dry, self.noisy, self.contrast = make_specs()
        self.rng = np.random.default_rng(42)
        self.x_dry = self.rng.standard_normal((6, 8)).astype(np.float32)
        self.op = MaskOperator(SEED)

    def test_p0_p1_and_scaling(self):
        out0 = self.op.independent(self.x_dry, self.dry, probability=0.0,
                                   step_id=1, axes=AXES_FRAME, attach=False)
        self.assertTrue(np.allclose(out0.output[:4], self.x_dry[:4]))
        self.assertTrue(out0.mask[:4].all())
        self.assertTrue(np.all(out0.output[4:] == 0))  # 填充清零

        out1 = self.op.independent(self.x_dry, self.dry, probability=1.0,
                                   step_id=1, axes=AXES_FRAME, attach=False)
        self.assertFalse(out1.mask.any())
        self.assertTrue(np.all(out1.output == 0))

        p = 0.35
        out = self.op.independent(self.x_dry, self.dry, probability=p,
                                  step_id=1, axes=AXES_FRAME, attach=False)
        q = 1 - p
        expect = self.x_dry[:4].astype(np.float64) * out.mask[:4] / q
        self.assertTrue(np.allclose(out.output[:4].astype(np.float64), expect, atol=1e-6))
        self.assertEqual(out.output.dtype, np.float32)
        # frame 轴：广播掩码维度为 1，且与完整掩码一致
        self.assertEqual(out.broadcast_mask.shape, (6, 1))
        self.assertTrue(np.array_equal(out.broadcast_mask[:, 0], out.mask[:, 0]))

    def test_frame_channel_independent_per_channel(self):
        x = self.rng.standard_normal((4, 8)).astype(np.float32)
        spec = SliceSpec("t1", "c", 0, 3, 4, "alone", channels=8)
        out = self.op.independent(x, spec, probability=0.5, step_id=1,
                                  axes=AXES_FRAME_CHANNEL, attach=False)
        self.assertEqual(out.mask.shape, (4, 8))
        self.assertEqual(out.broadcast_mask.shape, (4, 8))
        # 逐通道独立：有效区域内不应整行同掩码（几乎必然；确定性实现下也可直接验证位流）
        row_bits = out.mask[:3]
        self.assertFalse(np.all(row_bits == row_bits[:, [0]]))

    def test_single_channel_broadcast(self):
        x = self.rng.standard_normal((3, 1)).astype(np.float32)
        spec = SliceSpec("u", "v", 0, 3, 3, "g", channels=1)
        out = self.op.independent(x, spec, probability=0.3, step_id=1,
                                  axes=AXES_FRAME, attach=False)
        self.assertEqual(out.output.shape, (3, 1))
        self.assertEqual(out.broadcast_mask.shape, (3, 1))

    def test_reproducible_across_restart_reshard_and_chunking(self):
        out = self.op.independent(self.x_dry, self.dry, probability=0.35,
                                 step_id=1, axes=AXES_FRAME, attempt_no=1, attach=False)
        cred = out.credential
        # JSON 凭据往返（模拟 checkpoint/重启）
        cred2 = MaskCredential.from_json(cred.to_json())
        again = replay_credential_mask(cred2, self.dry, self.x_dry)
        self.assertTrue(np.array_equal(again.output, out.output))
        self.assertTrue(np.array_equal(again.mask, out.mask))
        # 不同工作区分块配置
        tiny = WorkspaceConfig(rows_per_block=1, workspace_bytes=32)
        chunked = replay_credential_mask(cred, self.dry, self.x_dry, tiny)
        self.assertTrue(np.array_equal(chunked.output, out.output))
        # 物理重分片到两个设备块
        a = SliceSpec("t1", "dryA", 12, 2, 2, "pair", 8, shard="dA")
        b = SliceSpec("t1", "dryB", 14, 2, 4, "pair", 8, shard="dB")
        oa = apply_credential(cred, a, self.x_dry[:2])
        ob = apply_credential(cred, b, self.x_dry[2:6])
        self.assertTrue(np.allclose(oa.output, out.output[:2]))
        self.assertTrue(np.allclose(ob.output[:2], out.output[2:4]))
        self.assertTrue(np.all(ob.output[2:] == 0))

    def test_backward_matches_gain_and_numerical_gradient(self):
        x = self.rng.standard_normal((4, 3)).astype(np.float64)
        spec = SliceSpec("u", "v", 0, 3, 4, "g", channels=3)
        out = self.op.independent(x, spec, probability=0.4, step_id=1,
                                  axes=AXES_FRAME_CHANNEL, attach=False)
        grad = np.ones_like(x)
        gin = backward_credential(out.credential, spec, grad)
        self.assertTrue(np.allclose(gin[:3], out.gain[:3]))
        self.assertTrue(np.all(gin[3:] == 0))
        # 数值梯度核对 L = sum(y^2)
        eps = 1e-6
        g_num = np.zeros_like(x)
        for i in range(x.shape[0]):
            for j in range(x.shape[1]):
                xp, xm = x.copy(), x.copy()
                xp[i, j] += eps
                xm[i, j] -= eps
                lp = (apply_credential(out.credential, spec, xp).output ** 2).sum()
                lm = (apply_credential(out.credential, spec, xm).output ** 2).sum()
                g_num[i, j] = (lp - lm) / (2 * eps)
        g_back = backward_credential(out.credential, spec, 2 * out.output)
        self.assertTrue(np.allclose(g_back, g_num, atol=1e-5),
                        f"backward {g_back} vs numeric {g_num}")

    def test_shape_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            apply_credential(
                self.op.independent(self.x_dry, self.dry, probability=0.3,
                                    step_id=1, attach=False).credential,
                self.dry, np.zeros((5, 8), np.float32),
            )


class GroupSharingConflictTest(unittest.TestCase):
    def setUp(self):
        self.dry, self.noisy, self.contrast = make_specs()
        self.registry = PlanRegistry()
        self.registry.add_rows([
            [1, "pair", "frame", 0.35],
            [1, "alone", "frame_channel", 1.0],
            [2, "pair", "frame", 0.0],
            [2, "pair:noisy", "frame", 0.62],
            [2, "alone", "frame_channel", 0.38],
        ])

    def test_v1_consistent_shared_mask(self):
        op = MaskOperator(SEED)
        op.registry = self.registry
        d = op.bernoulli_group(step_id=1, plan_version=1,
                               specs=[self.dry, self.noisy], axes=AXES_FRAME)
        xd = np.ones((6, 8), np.float32)
        xn = np.ones((5, 8), np.float32)
        od = d.outcome_for(self.dry, xd)
        on = d.outcome_for(self.noisy, xn)
        # 重叠帧 14/15 -> dry 行 2/3，noisy 行 0/1
        self.assertTrue(np.array_equal(od.mask[2:4, 0], on.mask[0:2, 0]))
        self.assertTrue(np.allclose(od.gain[2:4, 0], on.gain[0:2, 0]))
        # 非重叠帧各自独立判定（但来自同一组位流宇宙）
        self.assertEqual(d.credential.n_atoms, 6)

    def test_v2_conflict_quarantines_group_only(self):
        report = check_group_probabilities(
            self.registry, 2, [self.dry, self.noisy], AXES_FRAME
        )
        self.assertFalse(report.consistent)
        self.assertEqual({c.ident.frame for c in report.conflicts}, {14, 15})
        c14 = next(c for c in report.conflicts if c.ident.frame == 14)
        self.assertEqual(c14.contributions, {"dry": 0.0, "noisy": 0.62})

        op = MaskOperator(SEED)
        op.registry = self.registry
        with self.assertRaises(Exception) as ctx:
            op.bernoulli_group(step_id=2, plan_version=2,
                               specs=[self.dry, self.noisy], axes=AXES_FRAME)
        self.assertIn("pair", str(ctx.exception))
        # 冲突组没有留下凭据
        self.assertEqual(op.ledger.credential_count(), 0)
        # 独立组 alone@v2 正常进入训练
        d_alone = op.bernoulli_group(
            step_id=2, plan_version=2, specs=[self.contrast], axes=AXES_FRAME_CHANNEL
        )
        out = d_alone.outcome_for(self.contrast, np.ones((4, 8), np.float32))
        self.assertEqual(out.output.shape, (4, 8))
        self.assertGreater(op.ledger.credential_count(), 0)

    def test_explicit_view_probability_conflict(self):
        op = MaskOperator(SEED)
        with self.assertRaises(Exception):
            op.bernoulli_group(
                step_id=1, plan_version=1, specs=[self.dry, self.noisy],
                axes=AXES_FRAME, probabilities={"dry": 0.1, "noisy": 0.9},
                attach=False,
            )

    def test_axis_mismatch_rejected(self):
        reg = PlanRegistry().add(PlanEntry(1, "pair", AXES_FRAME_CHANNEL, 0.3))
        op = MaskOperator(SEED)
        op.registry = reg
        with self.assertRaises(Exception):
            op.bernoulli_group(step_id=1, plan_version=1,
                               specs=[self.dry], axes=AXES_FRAME)


class SlotModeTest(unittest.TestCase):
    def setUp(self):
        self.dry, self.noisy, self.contrast = make_specs()
        self.op = MaskOperator(SEED)
        self.xd = np.arange(6 * 8, dtype=np.float32).reshape(6, 8) + 1.0
        self.xn = np.arange(5 * 8, dtype=np.float32).reshape(5, 8) + 100.0

    def test_exact_k_and_uniform_marginals_deterministic_sequence(self):
        counts = np.zeros(6)  # pair union frames 12..17 -> index frame-12
        trials = 500
        for seed in range(trials):
            op = MaskOperator(seed)
            sess = op.slot_session(group="pair", k=3, axes=AXES_FRAME, step_id=1)
            if seed % 2 == 0:
                sess.offer(self.dry)
                sess.offer(self.noisy)
            else:
                sess.offer(self.noisy)
                sess.offer(self.dry)
            lease = sess.seal(attach=False)
            self.assertEqual(lease.k, 3)
            self.assertEqual(lease.n_union, 6)
            self.assertEqual(len(set(lease.selected_ids)), 3)
            for ident in lease.selected_ids:
                counts[ident.frame - 12] += 1
        freq = counts / trials
        self.assertTrue(np.all(np.abs(freq - 0.5) < 0.09), freq)  # k/N=0.5
        self.assertAlmostEqual(freq.mean(), 0.5, delta=0.02)

    def test_no_double_slot_for_overlap_and_order_independence(self):
        s1 = self.op.slot_session(group="pair", k=3, step_id=1)
        s1.offer(self.dry)
        s1.offer(self.noisy)
        l1 = s1.seal(attach=False)
        s2 = self.op.slot_session(group="pair", k=3, step_id=1)
        s2.offer(self.noisy)
        s2.offer(self.dry)
        l2 = s2.seal(attach=False)
        self.assertEqual(l1.selected_ids, l2.selected_ids)
        # 重叠帧若被选中，在组槽位里只出现一次
        frames = [i.frame for i in l1.selected_ids]
        self.assertEqual(len(frames), len(set(frames)))

    def test_preview_and_backfill_invalidation_share_revision(self):
        sess = self.op.slot_session(group="pair", k=3, step_id=1)
        rev1 = sess.offer(self.dry)
        trial1 = sess.preview()
        bf1 = sess.prepare_backfill()
        self.assertEqual(trial1.revision, rev1)
        self.assertEqual(bf1.revision, rev1)
        rev2 = sess.offer(self.noisy)
        self.assertNotEqual(rev1, rev2)
        self.assertFalse(trial1.is_current(sess))
        self.assertFalse(bf1.is_current(sess))
        # 新修订下重新试算/回填并封存
        trial2 = sess.preview()
        bf2 = sess.prepare_backfill()
        self.assertTrue(trial2.is_current(sess))
        self.assertTrue(bf2.is_current(sess))
        lease = sess.seal()
        self.assertEqual(lease.revision, rev2)
        self.assertTrue(lease.backfill_plan().entries[0].ident in lease.selected_ids)

    def test_pack_scale_backfill_and_backward(self):
        sess = self.op.slot_session(group="pair", k=3, step_id=1)
        sess.offer(self.dry)
        sess.offer(self.noisy)
        lease = sess.seal(attach=False)
        pack_d = lease.pack_view(self.dry, self.xd)
        pack_n = lease.pack_view(self.noisy, self.xn)
        # 紧凑张量行数 = 该视图拥有的选中帧数（共享帧在各自视图各有一份贡献）
        self.assertEqual(pack_d.values.shape[1], 8)
        self.assertEqual(len(pack_d.slot_ids), pack_d.values.shape[0])
        gain = lease.n_union / lease.k  # 2.0
        for row, value in zip([r.row for r in pack_d.refs], pack_d.values):
            self.assertTrue(np.allclose(value, self.xd[row] * gain, atol=1e-5))
        # 回填：未选中/填充为零
        scattered = lease.scatter_view(self.dry, pack_d.values, packed_is_scaled=True)
        direct = apply_credential(lease.credential, self.dry, self.xd)
        self.assertTrue(np.allclose(scattered, direct.output))
        expect = np.zeros_like(self.xd)
        for entry in lease.backfill_plan().entries:
            for target in entry.targets:
                if target.view == "dry":
                    expect[target.row] = self.xd[target.row] * gain
        self.assertTrue(np.allclose(direct.output, expect))
        # 反传
        grad = np.ones_like(self.xd) * 0.5
        gin = backward_credential(lease.credential, self.dry, grad)
        expect_g = np.zeros_like(grad)
        for entry in lease.backfill_plan().entries:
            for target in entry.targets:
                if target.view == "dry":
                    expect_g[target.row] = grad[target.row] * gain
        self.assertTrue(np.allclose(gin, expect_g))
        self.assertTrue(np.all(gin[4:] == 0))  # 填充行无梯度

    def test_k_zero_and_k_equals_union(self):
        sess0 = self.op.slot_session(group="alone", k=0, axes=AXES_FRAME, step_id=1)
        sess0.offer(self.contrast)
        l0 = sess0.seal(attach=False)
        self.assertEqual(l0.selected_ids, ())
        out = apply_credential(l0.credential, self.contrast, np.ones((4, 8), np.float32))
        self.assertTrue(np.all(out.output == 0))
        self.assertEqual(l0.pack_view(self.contrast, np.ones((4, 8), np.float32)).values.shape, (0, 8))

        sess_all = self.op.slot_session(group="pair", k=6, step_id=1)
        sess_all.offer(self.dry)
        sess_all.offer(self.noisy)
        lall = sess_all.seal(attach=False)
        self.assertEqual(len(lall.selected_ids), 6)
        out_all = apply_credential(lall.credential, self.dry, self.xd)
        # k=N -> 边际 1，有效帧原样
        self.assertTrue(np.allclose(out_all.output[:4], self.xd[:4]))

    def test_k_exceeds_union_is_request_conflict(self):
        sess = self.op.slot_session(group="pair", k=8, step_id=1)
        sess.offer(self.dry)
        sess.offer(self.noisy)
        with self.assertRaises(SlotRequestConflict) as ctx:
            sess.seal()
        self.assertEqual(ctx.exception.k, 8)
        self.assertEqual(ctx.exception.n_union, 6)
        with self.assertRaises(ValueError):
            self.op.slot_session(group="pair", k=-1, step_id=1)

    def test_retry_permutation_preserves_old_lease(self):
        sess = self.op.slot_session(group="pair", k=3, step_id=1)
        sess.offer(self.dry)
        sess.offer(self.noisy)
        old = sess.seal(attach=False)
        old_out = apply_credential(old.credential, self.dry, self.xd)
        new = sess.retry_with_permutation(nonce=7)
        self.assertEqual(new.credential.nonce, 7)
        self.assertNotEqual(old.credential.fingerprint(), new.credential.fingerprint())
        # 旧租约凭据仍可重演
        again = apply_credential(old.credential, self.dry, self.xd)
        self.assertTrue(np.array_equal(again.output, old_out.output))

    def test_one_shot_reserve_slots_entry(self):
        lease = self.op.reserve_slots(
            [self.dry, self.noisy], group="pair", k=3, step_id=20, attach=False
        )
        self.assertEqual(lease.k, 3)
        self.assertEqual(lease.n_union, 6)
        packed = lease.pack_view(self.dry, self.xd)
        self.assertEqual(len(packed.slot_ids), packed.values.shape[0])
        self.assertGreaterEqual(packed.values.shape[0], 1)
        # 一次性入口与同顺序会话结果一致
        sess = self.op.slot_session(group="pair", k=3, step_id=20)
        sess.offer(self.dry)
        sess.offer(self.noisy)
        other = sess.seal(attach=False)
        self.assertEqual(lease.selected_ids, other.selected_ids)


class LedgerTest(unittest.TestCase):
    def setUp(self):
        self.dry, self.noisy, _ = make_specs()
        self.ledger = UpdateLedger()
        self.op = MaskOperator(SEED, ledger=self.ledger)
        self.x = np.ones((6, 8), np.float32)

    def _group_decision(self, step=5, attempt=1, p=0.3):
        return self.op.bernoulli_group(
            step_id=step, plan_version=1,
            specs=[self.dry, self.noisy], axes=AXES_FRAME,
            probabilities={"dry": p, "noisy": p}, attempt_no=attempt,
        )

    def test_cancel_submit_resend_commit_semantics(self):
        xn = np.ones((5, 8), np.float32)
        d1 = self._group_decision(step=5, attempt=1)
        d1.outcome_for(self.dry, self.x)
        d1.outcome_for(self.noisy, xn)
        fp1 = d1.credential.fingerprint()
        self.ledger.commit_gradient(5, 1, fp1, shard="device-0", tensor_ref="gradient1")
        self.ledger.cancel(5, 1)
        with self.assertRaises(AttemptCancelledError):
            self.ledger.submit(5, 1)
        with self.assertRaises(AttemptCancelledError):
            self.ledger.commit_gradient(5, 1, fp1)

        a2 = self.ledger.resend(5, plan_version=1, from_attempt=1)
        self.assertEqual(a2.attempt_no, 2)
        self.assertEqual(self.ledger.get_attempt(5, 1).status, "cancelled")
        d2 = self._group_decision(step=5, attempt=2)
        # 同 step+plan 位流一致（attempt 不进入位流）
        self.assertTrue(np.array_equal(d2.keep, d1.keep))
        self.assertTrue(np.array_equal(d2.gain, d1.gain))
        d2.outcome_for(self.dry, self.x)
        self.ledger.commit_gradient(5, 2, d2.credential.fingerprint(),
                                    shard="device-0", tensor_ref="gradient1")
        self.ledger.submit(5, 2)
        self.assertEqual(self.ledger.committed_attempt(5), 2)
        self.assertEqual(len(self.ledger.partial_commits(5, 1)), 1)
        self.assertEqual(len(self.ledger.partial_commits(5, 2)), 1)

        summary = self.ledger.consumption(5, 1)
        self.assertEqual(set(summary.consumed_valid_ids),
                         set(canonical_union([self.dry, self.noisy], AXES_FRAME)))
        # dry 2 填充 + noisy 1 填充，两份 outcome 报告
        self.assertEqual(len(summary.padding_unconsumed), 3)
        self.assertIn(LogicalId("t1", 14, -1),
                      set(summary.retained_valid_ids) | set(summary.dropped_valid_ids))

    def test_old_credential_survives_new_plan_same_shard(self):
        d1 = self._group_decision(step=1, attempt=1)
        grad = np.random.default_rng(0).standard_normal((6, 8)).astype(np.float32)
        g_old = backward_credential(d1.credential, self.dry, grad)
        # 新计划/新更新排在同一物理分片 device-0
        d_new = self.op.bernoulli_group(
            step_id=2, plan_version=2, specs=[self.dry], axes=AXES_FRAME,
            probabilities={"dry": 0.1}, attempt_no=1, shard="device-0",
        )
        self.assertEqual(self.dry.shard, "device-0")
        g_old2 = backward_credential(d1.credential, self.dry, grad)
        self.assertTrue(np.array_equal(g_old, g_old2))
        self.assertIs(self.ledger.get_credential(d1.credential.fingerprint()), d1.credential)
        self.assertNotEqual(d1.credential.decision_binding(), d_new.credential.decision_binding())

    def test_identity_conflict_by_binding_not_attempt(self):
        d1 = self._group_decision(step=1, attempt=1)
        d1b = self._group_decision(step=1, attempt=2)  # 重发重演，绑定相同
        self.assertEqual(d1.credential.decision_binding(), d1b.credential.decision_binding())
        self.assertEqual(self.ledger.identity_conflicts("round:step=1"), ())

        ids = canonical_union([self.dry], AXES_FRAME)
        ca = self.op.make_credential(
            step_id=77, mode="bernoulli", axes=AXES_FRAME, group="pair",
            domain="group:pair:bernoulli", atoms=ids,
            retention=(0.65,) * len(ids), plan_version=1, attach=False,
        )
        cb = self.op.make_credential(
            step_id=77, mode="bernoulli", axes=AXES_FRAME, group="pair",
            domain="group:pair:bernoulli", atoms=ids,
            retention=(0.38,) * len(ids), plan_version=2, attach=False,
        )
        self.ledger.attach_credential(ca, round_id="round-x")
        self.ledger.attach_credential(cb, round_id="round-x")
        conflicts = self.ledger.identity_conflicts("round-x")
        self.assertEqual(len(conflicts), len(ids))
        self.assertTrue(all(c.ident in ids for c in conflicts))

    def test_credential_json_roundtrip_in_ledger(self):
        d = self._group_decision()
        text = d.credential.to_json()
        restored = MaskCredential.from_json(text)
        self.assertEqual(restored.fingerprint(), d.credential.fingerprint())
        self.assertEqual(json.loads(text)["protocol"], BITSTREAM_PROTOCOL)
        # 账本只存凭据字节，不存数组
        self.assertGreater(self.ledger.stored_bytes(), 0)


class WorkspaceTest(unittest.TestCase):
    def test_block_planning_respects_config(self):
        cfg = WorkspaceConfig(rows_per_block=2, workspace_bytes=240)
        blocks = plan_blocks((6, 8), np.float32, cfg, AXES_FRAME)
        self.assertEqual([(b.row_start, b.row_end) for b in blocks],
                         [(0, 2), (2, 4), (4, 6)])
        self.assertTrue(all(b.estimated_bytes(4, AXES_FRAME) <= 240 for b in blocks))

        tiny = WorkspaceConfig(rows_per_block=1, workspace_bytes=48)
        fc = plan_blocks((4, 8), np.float32, tiny, AXES_FRAME_CHANNEL)
        self.assertEqual(len(fc), 32)
        self.assertTrue(all(b.estimated_bytes(4, AXES_FRAME_CHANNEL) <= 48 for b in fc))
        fr = plan_blocks((6, 8), np.float32, tiny, AXES_FRAME)
        self.assertEqual(len(fr), 12)
        self.assertTrue(all(b.estimated_bytes(4, AXES_FRAME) <= 48 for b in fr))

    def test_chunked_and_whole_equivalent_for_both_axes(self):
        dry, _, _ = make_specs()
        x = np.random.default_rng(1).standard_normal((6, 8)).astype(np.float32)
        op = MaskOperator(SEED)
        out_whole = op.independent(x, dry, probability=0.4, step_id=1,
                                   axes=AXES_FRAME_CHANNEL, attach=False,
                                   workspace=WorkspaceConfig(rows_per_block=6, workspace_bytes=10**9))
        out_chunk = op.independent(x, dry, probability=0.4, step_id=1,
                                   axes=AXES_FRAME_CHANNEL, attach=False,
                                   workspace=WorkspaceConfig(rows_per_block=1, workspace_bytes=64))
        # 同凭据位流：两次独立调用凭据上下文相同（step/p/身份一致）
        self.assertTrue(np.array_equal(out_whole.mask, out_chunk.mask))
        self.assertTrue(np.allclose(out_whole.output, out_chunk.output, atol=1e-6))


class AliasEntryTest(unittest.TestCase):
    def test_random_mask_alias_exports_api(self):
        import mask as mask_alias

        for name in ("MaskOperator", "MaskCredential", "SlotSession", "UpdateLedger",
                      "LogicalId", "SliceSpec", "WorkspaceConfig", "apply_dropout",
                      "BITSTREAM_PROTOCOL"):
            self.assertTrue(hasattr(rm, name), name)
            self.assertTrue(hasattr(mask_alias, name), name)
        self.assertIs(rm.MaskOperator, MaskOperator)
        self.assertIs(mask_alias.MaskOperator, MaskOperator)


if __name__ == "__main__":
    unittest.main(verbosity=2)
