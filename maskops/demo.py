"""用 samples/capture.json 走查完整训练链路语义（可运行的场景脚本）。

运行：

    python3 -m maskops.demo            # 打印逐项检查
    python3 -m maskops.demo --json     # 额外输出机器可读报告

所有检查通过时进程退出码为 0；``tests/test_capture_flow.py`` 直接调用
:func:`run_scenario` 把同一场景纳入 unittest。
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field

import numpy as np

from .capture import load_capture, workspace_config
from .credentials import MaskCredential
from .identity import (
    AXES_FRAME,
    AXES_FRAME_CHANNEL,
    BROADCAST_CHANNEL,
    LogicalId,
    SliceSpec,
    canonical_union,
    overlap_ids,
)
from .ledger import AttemptCancelledError
from .operator import (
    SlotRequestConflict,
    apply_credential,
    backward_credential,
    replay_credential_mask,
)
from .plans import GroupProbabilityConflict, check_group_probabilities
from .rng import WorkspaceConfig, atom_uniforms, context_key, context_string, plan_blocks


@dataclass
class Check:
    name: str
    ok: bool
    detail: str = ""

    def as_dict(self) -> dict:
        return {"name": self.name, "ok": bool(self.ok), "detail": self.detail}


@dataclass
class ScenarioReport:
    checks: list[Check] = field(default_factory=list)
    facts: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return all(c.ok for c in self.checks)

    def add(self, name: str, ok: bool, detail: str = "") -> Check:
        check = Check(name, bool(ok), detail)
        self.checks.append(check)
        return check

    def to_dict(self) -> dict:
        return {"ok": self.ok, "checks": [c.as_dict() for c in self.checks], "facts": self.facts}


def _close(a: np.ndarray, b: np.ndarray, atol: float = 1e-6) -> bool:
    return bool(a.shape == b.shape and np.allclose(a, b, atol=atol, rtol=1e-5))


def run_scenario(verbose: bool = False) -> ScenarioReport:
    report = ScenarioReport()
    cap = load_capture()
    cfg = workspace_config(cap)

    from .operator import MaskOperator

    op = MaskOperator(cap.seed, workspace=cfg)
    op.add_plan_rows(cap.plan_rows)

    dry = cap.spec_for_view("dry", shard="device-0")
    noisy = cap.spec_for_view("noisy", shard="device-1")
    contrast = cap.spec_for_view("contrast", shard="device-2")
    utt1, utt2, other = cap.tensors["utt1"], cap.tensors["utt2"], cap.tensors["other"]
    grad1, grad2 = cap.tensors["gradient1"], cap.tensors["gradient2"]

    # ---- 1. 逻辑身份、共享范围与并集 ----
    union_pair = canonical_union([dry, noisy], AXES_FRAME)
    overlap = overlap_ids(dry, noisy, AXES_FRAME)
    overlap_frames = sorted(i.frame for i in overlap)
    report.add(
        "layout-union-overlap",
        len(union_pair) == 6 and overlap_frames == [14, 15],
        f"pair 并集 {len(union_pair)} 帧 {sorted(i.frame for i in union_pair)}，"
        f"重叠帧 {overlap_frames}（4+4-2=6）",
    )
    report.facts["pair_union_frames"] = sorted(i.frame for i in union_pair)
    report.facts["overlap_frames"] = overlap_frames

    # ---- 2. 概率计划版本：v1 一致，v2 冲突 ----
    rep_v1 = check_group_probabilities(op.registry, 1, [dry, noisy], AXES_FRAME)
    report.add(
        "plan-v1-consistent",
        rep_v1.consistent and rep_v1.per_slice_probability["dry"][overlap[0]] == 0.35,
        "gen1 pair 顶层 p=0.35，dry/noisy 对重叠帧解析一致",
    )
    rep_v2 = check_group_probabilities(op.registry, 2, [dry, noisy], AXES_FRAME)
    conflict_frames = sorted(c.ident.frame for c in rep_v2.conflicts)
    c14 = next(c for c in rep_v2.conflicts if c.ident.frame == 14)
    report.add(
        "plan-v2-probability-conflict",
        (not rep_v2.consistent and conflict_frames == [14, 15]
         and c14.contributions == {"dry": 0.0, "noisy": 0.62}),
        f"gen2 pair 顶层 p=0.0 与 pair:noisy 专属 p=0.62 在重叠帧冲突: "
        f"{[(c.ident.frame, c.contributions) for c in rep_v2.conflicts]}",
    )
    # 冲突组不能对外确认：算子必须拒绝签发决定
    try:
        op.bernoulli_group(step_id=2, plan_version=2, specs=[dry, noisy], axes=AXES_FRAME)
        report.add("conflict-group-not-confirmed", False, "冲突组竟然签发了掩码决定")
    except GroupProbabilityConflict as exc:
        report.add("conflict-group-not-confirmed", True, f"已拒绝确认 pair@v2: {type(exc).__name__}")

    # 独立组 alone@v2 不受 pair 冲突影响，可以进入训练
    alone_v2 = op.bernoulli_group(
        step_id=2, plan_version=2, specs=[contrast], axes=AXES_FRAME_CHANNEL, attempt_no=1
    )
    out_alone_v2 = alone_v2.outcome_for(contrast, other)
    report.add(
        "independent-group-still-trains",
        out_alone_v2.output.shape == other.shape and out_alone_v2.block_count >= 1,
        f"alone@v2 p=0.38 frame_channel 正常签发，保留 {out_alone_v2.kept_count}/"
        f"{int(out_alone_v2.mask.size)} 个通道位",
    )

    # ---- 3. gen1 共享组伯努利：重叠掩码一致 + 缩放公式 ----
    decision = op.bernoulli_group(
        step_id=1, plan_version=1, specs=[dry, noisy], axes=AXES_FRAME, attempt_no=1
    )
    out_dry = decision.outcome_for(dry, utt1)
    out_noisy = decision.outcome_for(noisy, utt2)
    # dry 帧 14/15 在物理行 2/3；noisy 帧 14/15 在物理行 0/1
    shared_mask_equal = np.array_equal(out_dry.mask[2:4, 0], out_noisy.mask[0:2, 0])
    shared_gain_equal = np.allclose(out_dry.gain[2:4, 0], out_noisy.gain[0:2, 0])
    report.add(
        "shared-overlap-mask-identical",
        shared_mask_equal and shared_gain_equal,
        f"重叠帧 14/15 共享掩码 dry行2-3={out_dry.mask[2:4,0].tolist()} "
        f"noisy行0-1={out_noisy.mask[0:2,0].tolist()}",
    )
    q1 = 1.0 - 0.35
    expect_dry = utt1[: dry.valid_len].astype(np.float64) * out_dry.mask[: dry.valid_len] / q1
    formula_ok = _close(out_dry.output[: dry.valid_len].astype(np.float64), expect_dry)
    pad_zero_dry = bool(np.all(out_dry.output[dry.valid_len:] == 0)
                        and not out_dry.mask[dry.valid_len:].any())
    report.add(
        "bernoulli-scaling-and-padding",
        formula_ok and pad_zero_dry,
        f"保留值 x/(1-p)=x/{q1:.2f}；dry 填充行 {dry.valid_len}:{dry.rows} 输出零且无掩码位",
    )

    # p=1 显式语义：alone@v1 全部有效位置丢弃、有效值为零
    alone_v1 = op.bernoulli_group(
        step_id=1, plan_version=1, specs=[contrast], axes=AXES_FRAME_CHANNEL, attempt_no=1
    )
    out_alone_v1 = alone_v1.outcome_for(contrast, other)
    report.add(
        "probability-one-forces-drop",
        bool((out_alone_v1.output == 0).all()) and not out_alone_v1.mask.any(),
        "alone@v1 p=1.0 -> 全部有效值为零，掩码全 False（含 3x8 有效身份）",
    )
    # p=0 显式语义：独立调用，有效位置原样保留、增益 1；填充仍按约定清零
    out_p0 = op.independent(
        utt1, dry, probability=0.0, step_id=7, axes=AXES_FRAME, plan_version=1, attach=False
    )
    report.add(
        "probability-zero-keeps-all",
        _close(out_p0.output[: dry.valid_len], utt1[: dry.valid_len])
        and bool(out_p0.mask[: dry.valid_len].all())
        and bool(np.all(out_p0.output[dry.valid_len:] == 0)),
        "p=0 -> 有效帧全部保留、缩放系数 1；填充行仍为零且不消耗身份",
    )

    # ---- 4. 凭据序列化 / 重启重演 / 物理重分片 / 分块工作区 ----
    cred_json = decision.credential.to_json()
    cred_restored = MaskCredential.from_json(cred_json)
    replay_dry = replay_credential_mask(cred_restored, dry, utt1, cfg)
    replay_noisy = replay_credential_mask(cred_restored, noisy, utt2, cfg)
    restart_ok = (
        np.array_equal(replay_dry.output, out_dry.output)
        and np.array_equal(replay_dry.mask, out_dry.mask)
        and np.array_equal(replay_noisy.output, out_noisy.output)
    )
    report.add(
        "credential-restart-replay",
        restart_ok,
        "凭据 JSON 序列化后重建（模拟重启/checkpoint 重演），dry/noisy 输出与掩码逐位一致",
    )

    op2 = MaskOperator(cap.seed, workspace=cfg)
    op2.add_plan_rows(cap.plan_rows)
    decision2 = op2.bernoulli_group(
        step_id=1, plan_version=1, specs=[dry, noisy], axes=AXES_FRAME, attach=False
    )
    fresh_ok = _close(decision2.outcome_for(dry, utt1).output, out_dry.output) and _close(
        decision2.outcome_for(noisy, utt2).output, out_noisy.output
    )
    report.add("fresh-operator-replay", fresh_ok, "新算子实例（无任何全局 RNG 状态）重演结果一致")

    # 物理重分片：把 dry 张量切成两个设备块，用同一凭据分别重建
    dry_a = SliceSpec("t1", "dry-blockA", 12, 2, 2, "pair", 8, shard="device-A")
    dry_b = SliceSpec("t1", "dry-blockB", 14, 2, 4, "pair", 8, shard="device-B")
    block_a = apply_credential(decision.credential, dry_a, utt1[:2], cfg)
    block_b = apply_credential(decision.credential, dry_b, utt1[2:6], cfg)
    reshard_ok = (
        _close(block_a.output, out_dry.output[:2])
        and _close(block_b.output[:2], out_dry.output[2:4])
        and _close(block_b.output[2:], np.zeros((2, 8), dtype=utt1.dtype))
    )
    report.add(
        "physical-reshard-invariant",
        reshard_ok,
        "dry 被拆到 device-A/device-B 两个块（含块 B 的 2 填充行）后，有效帧结果与整分片一致",
    )

    tiny_cfg = WorkspaceConfig(rows_per_block=1, workspace_bytes=48)
    chunked = replay_credential_mask(decision.credential, dry, utt1, tiny_cfg)
    report.add(
        "workspace-chunked-equivalence",
        _close(chunked.output, out_dry.output) and chunked.block_count == 12,
        f"workspace_bytes=48/rows=1 时 dry frame 轴按列宽 4 再切为 {chunked.block_count} 个块，结果不变",
    )
    blocks_full = plan_blocks((6, 8), np.float32, cfg, AXES_FRAME)
    blocks_fc = plan_blocks((4, 8), np.float32, tiny_cfg, AXES_FRAME_CHANNEL)
    blocks_frame_tiny = plan_blocks((6, 8), np.float32, tiny_cfg, AXES_FRAME)
    ws_ok = (
        len(blocks_full) == 3
        and all(b.estimated_bytes(4, AXES_FRAME) <= cfg.workspace_bytes for b in blocks_full)
        and all(b.estimated_bytes(4, AXES_FRAME_CHANNEL) <= 48 for b in blocks_fc)
        and all(b.estimated_bytes(4, AXES_FRAME) <= 48 for b in blocks_frame_tiny)
    )
    report.add(
        "workspace-config-honored",
        ws_ok,
        f"采集配置下 (6,8) frame 切 {len(blocks_full)} 块；48B 预算下 frame_channel "
        f"{len(blocks_fc)} 块、frame {len(blocks_frame_tiny)} 块，估算峰值均不超预算",
    )

    # ---- 5. 独立性：不同训练步/策略域 -> 位流不同 ----
    ids_dry = dry.logical_ids(AXES_FRAME)
    mat_s1 = context_string(seed=cap.seed, step_id=1, plan_version=1, mode="bernoulli",
                            axes="frame", group="pair", domain="group:pair:bernoulli")
    mat_s2 = context_string(seed=cap.seed, step_id=2, plan_version=1, mode="bernoulli",
                            axes="frame", group="pair", domain="group:pair:bernoulli")
    u_s1 = atom_uniforms(context_key(mat_s1), ids_dry)
    u_s2 = atom_uniforms(context_key(mat_s2), ids_dry)
    report.add(
        "update-stream-independence",
        not np.array_equal(u_s1, u_s2),
        "同一逻辑身份在不同训练步的派生均匀量不同（另一次更新独立）",
    )
    report.add(
        "branch-group-independence",
        decision.credential.context_key != alone_v1.credential.context_key,
        "pair 与 alone（新增增强分支 contrast）策略域不同，位流相互独立",
    )

    # ---- 6. 显式反传 + 尝试/提交账本 + 旧凭据不受新计划影响 ----
    g_dry = decision.backward_for(dry, grad1)
    expect_g = (grad1[: dry.valid_len].astype(np.float64) * out_dry.gain[: dry.valid_len]).astype(grad1.dtype)
    backward_ok = (
        _close(g_dry[: dry.valid_len], expect_g)
        and bool(np.all(g_dry[dry.valid_len:] == 0))
    )
    report.add(
        "explicit-backward-formula",
        backward_ok,
        "dry 显式反传 g_grad = grad1 * keep /(1-p)，填充行梯度为零（gradient1 为采集的 6x8）",
    )

    c1_fp = decision.credential.fingerprint()
    op.ledger.commit_gradient(1, 1, c1_fp, shard="device-0", tensor_ref="gradient1",
                              note="dry 分片部分梯度已提交")
    op.ledger.cancel(1, 1)
    submit_rejected = False
    try:
        op.ledger.submit(1, 1)
    except AttemptCancelledError:
        submit_rejected = True
    report.add(
        "cancelled-attempt-cannot-submit",
        submit_rejected and op.ledger.get_attempt(1, 1).status == "cancelled",
        "step1 attempt1 取消后 submit 被拒绝；其部分梯度提交记录仍保留",
    )

    # 新批计划 v2 排在同一物理分片 device-0（dry 布局自带 shard=device-0；
    # 这里用一个已确认的 p=0 独立掩码代表新计划在同一块上的工作）
    new_on_same_shard = op.independent(
        utt1, dry, probability=0.0, step_id=2, axes=AXES_FRAME, plan_version=2,
        attempt_no=1,
    )
    # 旧反传凭旧凭据重建，结果与之前逐位一致，不受新计划影响
    g_dry_again = backward_credential(decision.credential, dry, grad1, cfg)
    old_backward_stable = np.array_equal(g_dry_again, g_dry)
    cred_still = op.ledger.get_credential(c1_fp) is decision.credential
    report.add(
        "old-credential-unaffected-by-new-plan",
        old_backward_stable and cred_still and new_on_same_shard.output.shape == utt1.shape,
        "同一 device-0 上出现 step2/plan2 新决定后，step1@v1 旧凭据反传逐位不变",
    )

    # 取消后重发 -> 新尝试序号；同 step+同计划版本位流一致（可比较重演损失）
    a2 = op.ledger.resend(1, plan_version=1, from_attempt=1)
    decision_a2 = op.bernoulli_group(
        step_id=1, plan_version=1, specs=[dry, noisy], axes=AXES_FRAME, attempt_no=a2.attempt_no
    )
    replay_bitstream_same = np.array_equal(decision_a2.keep, decision.keep) and np.array_equal(
        decision_a2.gain, decision.gain
    )
    out_dry_a2 = decision_a2.outcome_for(dry, utt1)
    g_noisy = decision_a2.backward_for(noisy, grad2)
    op.ledger.commit_gradient(
        1, a2.attempt_no, decision_a2.credential.fingerprint(),
        shard="device-1", tensor_ref="gradient2", note="noisy 分片重发后梯度",
    )
    op.ledger.submit(1, a2.attempt_no)
    committed = op.ledger.committed_attempt(1)
    summary_a1 = op.ledger.consumption(1, 1)
    summary_a2 = op.ledger.consumption(1, a2.attempt_no)
    ledger_ok = (
        a2.attempt_no == 2
        and replay_bitstream_same
        and _close(out_dry_a2.output, out_dry.output)
        and committed == 2
        and op.ledger.get_attempt(1, 1).status == "cancelled"
        and len(summary_a1.partial_commits) == 1
        and len(summary_a2.partial_commits) == 1
        and len(summary_a1.padding_unconsumed) == 4
    )
    report.add(
        "resend-attempt-ledger-and-replay",
        ledger_ok,
        f"重发得到 attempt {a2.attempt_no}：位流与 attempt1 相同；committed_attempt(1)={committed}；"
        f"a1 保留 1 条部分提交，消耗 {len(summary_a1.consumed_valid_ids)} 个有效身份、"
        f"{len(summary_a1.padding_unconsumed)} 个填充位置未消费",
    )
    report.facts["consumption_a1"] = {
        "consumed": len(summary_a1.consumed_valid_ids),
        "retained": len(summary_a1.retained_valid_ids),
        "dropped": len(summary_a1.dropped_valid_ids),
        "padding_unconsumed": summary_a1.padding_unconsumed,
    }

    # 同一轮内同一随机身份被两个不同决定绑定 -> 冲突识别
    union6 = union_pair
    ca = op.make_credential(
        step_id=99, mode="bernoulli", axes=AXES_FRAME, group="pair",
        domain="group:pair:bernoulli", atoms=union6,
        retention=(0.65,) * len(union6), plan_version=1, attach=False,
        decision_id="demo-a",
    )
    cb = op.make_credential(
        step_id=99, mode="bernoulli", axes=AXES_FRAME, group="pair",
        domain="group:pair:bernoulli", atoms=union6,
        retention=(0.38,) * len(union6), plan_version=2, attach=False,
        decision_id="demo-b",
    )
    op.ledger.attach_credential(ca, round_id="round-conflict-demo")
    op.ledger.attach_credential(cb, round_id="round-conflict-demo")
    round_conflicts = op.ledger.identity_conflicts("round-conflict-demo")
    legitimate_round_clean = op.ledger.identity_conflicts("round:step=1") == ()
    report.add(
        "round-identity-conflict-detection",
        len(round_conflicts) == 6 and legitimate_round_clean,
        f"人为制造同轮双决定：检出 {len(round_conflicts)} 个身份冲突；"
        "合法的 attempt1/attempt2 同 bitstream 重演不误报",
    )

    # 账本不持有历史掩码副本：只有凭据/记录字节
    report.facts["ledger"] = {
        "credentials": op.ledger.credential_count(),
        "stored_bytes": op.ledger.stored_bytes(),
    }
    report.add(
        "ledger-credentials-only",
        op.ledger.credential_count() >= 6 and op.ledger.stored_bytes() > 0,
        f"账本登记 {op.ledger.credential_count()} 份凭据，估算占用 "
        f"{op.ledger.stored_bytes()} 字节（无 ndarray/掩码历史）",
    )

    # ---- 7. 槽位预留生命周期 ----
    sess = op.slot_session(group="pair", k=3, axes=AXES_FRAME, step_id=10, plan_version=1)
    rev_dry = sess.offer(dry)
    trial1 = sess.preview()
    bf1 = sess.prepare_backfill()
    rev_noisy = sess.offer(noisy)
    invalidation_ok = (
        trial1.revision == bf1.revision == rev_dry
        and not trial1.is_current(sess)
        and not bf1.is_current(sess)
        and sess.revision == rev_noisy and rev_noisy != rev_dry
    )
    report.add(
        "slot-trial-backfill-invalidated-together",
        invalidation_ok,
        f"dry 先到试算修订 {rev_dry[:10]}；noisy 到达后修订变为 {rev_noisy[:10]}，"
        "旧试算槽位与旧回填计划依据同一修订判定失效",
    )
    trial2 = sess.preview()
    bf2 = sess.prepare_backfill()
    lease = sess.seal()
    selected_frames = sorted(i.frame for i in lease.selected_ids)
    slot_basic_ok = (
        lease.k == 3 and lease.n_union == 6
        and len(set(lease.selected_ids)) == 3
        and all(i in union_pair for i in lease.selected_ids)
        and abs(lease.marginal - 0.5) < 1e-12
        and bf2.is_current(sess) and trial2.is_current(sess)
    )
    report.add(
        "slot-exact-k-uniform-union",
        slot_basic_ok,
        f"pair 有效并集 6 帧中无放回保留恰好 3 槽: {selected_frames}；边际保留率 k/N=0.5",
    )

    pack_dry = lease.pack_view(dry, utt1)
    pack_noisy = lease.pack_view(noisy, utt2)
    pack_ok = True
    for sel, ref in zip(pack_dry.values, pack_dry.refs):
        if not np.allclose(sel, utt1[ref.row] * 2.0, atol=1e-6):
            pack_ok = False
    for sel, ref in zip(pack_noisy.values, pack_noisy.refs):
        if not np.allclose(sel, utt2[ref.row] * 2.0, atol=1e-6):
            pack_ok = False
    report.add(
        "slot-compact-pack-and-marginal-scale",
        pack_ok and pack_dry.values.shape[1] == 8,
        f"紧凑选中张量 dry {pack_dry.values.shape} / noisy {pack_noisy.values.shape}，"
        "按 N/k=2 缩放；回填身份与紧凑行一一对应",
    )

    slot_out_dry = apply_credential(lease.credential, dry, utt1, cfg)
    expected_slot_dry = np.zeros_like(utt1)
    for ref in lease.backfill_plan().entries:
        for target in ref.targets:
            if target.view == "dry":
                expected_slot_dry[target.row] = utt1[target.row] * 2.0
    scatter = lease.scatter_view(dry, pack_dry.values, packed_is_scaled=True)
    raw_pack = lease.pack_view(dry, utt1, scaled=False)
    scatter_raw = lease.scatter_view(dry, raw_pack.values, packed_is_scaled=False)
    slot_backfill_ok = (
        _close(slot_out_dry.output, expected_slot_dry)
        and _close(scatter, expected_slot_dry)
        and _close(scatter_raw, expected_slot_dry)
        and bool(np.all(slot_out_dry.output[dry.valid_len:] == 0))
    )
    report.add(
        "slot-backfill-zeros-unselected",
        slot_backfill_ok,
        "回填到完整 (6,8)：选中行=原值×2，未选中有效行与填充行均为零；"
        "共享帧在组并集中只占一个槽，两个视图各自回填自己的值贡献",
    )

    g_slot_dry = backward_credential(lease.credential, dry, grad1, cfg)
    expect_g_slot = np.zeros_like(grad1)
    for ref in lease.backfill_plan().entries:
        for target in ref.targets:
            if target.view == "dry":
                expect_g_slot[target.row] = grad1[target.row] * 2.0
    report.add(
        "slot-explicit-backward",
        _close(g_slot_dry, expect_g_slot) and bool(np.all(g_slot_dry[dry.valid_len:] == 0)),
        "槽位模式显式反传：选中行梯度 ×N/k=2，其余（含填充）为零",
    )

    # k=0 允许
    sess0 = op.slot_session(group="alone", k=0, axes=AXES_FRAME, step_id=11, plan_version=2)
    sess0.offer(contrast)
    lease0 = sess0.seal()
    out0 = apply_credential(lease0.credential, contrast, other, cfg)
    report.add(
        "slot-k-zero",
        lease0.k == 0 and lease0.n_union == 3 and out0.output.shape == other.shape
        and bool((out0.output == 0).all()) and lease0.pack_view(contrast, other).values.shape == (0, 8),
        "slots_plans 中 alone k=0：租约零槽，紧凑张量为 (0,8)，回填全零",
    )

    # k > 并集 -> 请求冲突（slots_plans[2]: pair k=8 vs N=6）
    sess8 = op.slot_session(group="pair", k=8, axes=AXES_FRAME, step_id=12)
    sess8.offer(dry)
    sess8.offer(noisy)
    conflict_detail = ""
    try:
        sess8.seal()
        slot_conflict_ok = False
    except SlotRequestConflict as exc:
        slot_conflict_ok = exc.k == 8 and exc.n_union == 6
        conflict_detail = str(exc)
    report.add(
        "slot-k-exceeds-union-conflict",
        slot_conflict_ok,
        f"slots_plans[2] pair k=8 > 并集 N=6 返回请求冲突：{conflict_detail}",
    )

    # 到达顺序置换不改变同一 nonce 的选择
    s_order1 = op.slot_session(group="pair", k=3, axes=AXES_FRAME, step_id=13, nonce=0)
    s_order1.offer(dry)
    s_order1.offer(noisy)
    l_order1 = s_order1.seal(attach=False)
    s_order2 = op.slot_session(group="pair", k=3, axes=AXES_FRAME, step_id=13, nonce=0)
    s_order2.offer(noisy)
    s_order2.offer(dry)
    l_order2 = s_order2.seal(attach=False)
    order_ok = l_order1.selected_ids == l_order2.selected_ids
    report.add(
        "slot-arrival-order-independent",
        order_ok,
        f"offer 顺序 dry→noisy 与 noisy→dry 的封存选择相同: "
        f"{sorted(i.frame for i in l_order1.selected_ids)}",
    )

    # retry-with-permutation：新 nonce 新租约，旧租约凭据仍可重演
    lease_retry = sess.retry_with_permutation(nonce=7)
    old_lease_replay = apply_credential(lease.credential, dry, utt1, cfg)
    retry_ok = (
        lease_retry.credential.nonce == 7 and lease_retry.k == 3
        and _close(old_lease_replay.output, slot_out_dry.output)
        and lease.credential.fingerprint() != lease_retry.credential.fingerprint()
    )
    report.add(
        "slot-retry-permutation-keeps-old-credential",
        retry_ok,
        "retry-with-permutation 签发 nonce=7 新租约；原 nonce=0 租约凭据仍逐位重演",
    )

    # ---- 8. 采集事件流与配置留档 ----
    report.facts["capture_events"] = [list(e) for e in cap.events]
    report.facts["slot_events"] = [list(e) for e in cap.slot_events]
    report.facts["workspace"] = {"rows_per_block": cfg.rows_per_block,
                                 "workspace_bytes": cfg.workspace_bytes}
    report.facts["bitstream_protocol"] = "word-frame-mask/1"

    if verbose:
        print(render_text(report))
    return report


def render_text(report: ScenarioReport) -> str:
    lines = ["== 可重放随机掩码场景走查 (samples/capture.json) =="]
    for check in report.checks:
        mark = "PASS" if check.ok else "FAIL"
        lines.append(f"[{mark}] {check.name}: {check.detail}")
    lines.append("-" * 60)
    lines.append(f"合计 {len(report.checks)} 项，全部通过: {report.ok}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="运行采集样本上的随机掩码全链路场景")
    parser.add_argument("--json", action="store_true", help="输出 JSON 报告")
    args = parser.parse_args(argv)
    report = run_scenario(verbose=False)
    if args.json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(render_text(report))
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
