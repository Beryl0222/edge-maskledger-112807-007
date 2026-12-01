"""可进训练链路的随机掩码算子。

提供两条下一层策略：

1. 普通独立伯努利掩码：:meth:`MaskOperator.independent` 与
   :meth:`MaskOperator.bernoulli_group`（共享组内重叠帧共用同一逻辑位流）；
2. 固定帧槽预留：:meth:`MaskOperator.slot_session` 的
   offer -> preview（试算）-> prepare_backfill -> seal -> pack/backfill 生命周期，
   从共享组有效身份并集上等概率无放回取恰好 ``k`` 个。

所有前向都返回 ``(有效值张量, 掩码, 凭据, 消耗报告)``；显式反传
:func:`backward_credential` 与 checkpoint 重演都只凭凭据按设备块按需重建，
不保留历史掩码副本。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np

from .credentials import (
    MODE_BERNOULLI,
    MODE_SLOTS,
    ConsumptionReport,
    MaskCredential,
)
from .identity import (
    AXES_FRAME,
    AXES_FRAME_CHANNEL,
    BROADCAST_CHANNEL,
    CellRef,
    LogicalId,
    SliceSpec,
    canonical_union,
)
from .ledger import UpdateLedger
from .plans import (
    GroupProbabilityConflict,
    PlanRegistry,
    check_group_probabilities,
)
from .rng import (
    BITSTREAM_PROTOCOL,
    MASK64,
    WorkspaceConfig,
    atom_uniforms,
    context_key,
    context_string,
    decide_bernoulli,
    plan_blocks,
    ranked_indices,
    slot_scores,
)


class MaskOperatorError(RuntimeError):
    pass


class SlotRequestConflict(MaskOperatorError):
    """槽位请求数量超过共享组有效身份并集（或 k 非法）。"""

    def __init__(self, group: str, k: int, n_union: int, *, phase: str = "request"):
        self.group = group
        self.k = k
        self.n_union = n_union
        self.phase = phase
        super().__init__(
            f"槽位请求冲突 group={group} k={k} 超过有效帧并集 n={n_union}（{phase}）"
        )


class SlotSessionEmpty(MaskOperatorError):
    pass


@dataclass
class MaskOutcome:
    """一次分片前向的结果。"""

    output: np.ndarray
    mask: np.ndarray
    gain: np.ndarray
    broadcast_mask: np.ndarray
    credential: MaskCredential
    spec: SliceSpec
    report: ConsumptionReport
    block_count: int
    peak_block_bytes: int

    @property
    def kept_count(self) -> int:
        return int(self.mask.sum())


@dataclass
class GroupDecision:
    """一个共享组在某计划版本下的已确认掩码决定（伯努利或槽位）。"""

    operator: "MaskOperator"
    credential: MaskCredential
    specs: tuple[SliceSpec, ...]
    axes: str
    keep: np.ndarray
    gain: np.ndarray

    @property
    def group(self) -> str | None:
        return self.credential.group

    def spec(self, view: str) -> SliceSpec:
        for spec in self.specs:
            if spec.view == view:
                return spec
        raise KeyError(f"组 {self.group} 中没有视图 {view!r}")

    def outcome_for(self, spec: SliceSpec, x: np.ndarray, *, zero_padding: bool = True) -> MaskOutcome:
        outcome = apply_credential(
            self.credential, spec, x, self.operator.workspace, zero_padding=zero_padding
        )
        self.operator.ledger.note_outcome(outcome.report)
        return outcome

    def apply(self, view: str | SliceSpec, x: np.ndarray, *, zero_padding: bool = True) -> MaskOutcome:
        spec = self.spec(view) if isinstance(view, str) else view
        return self.outcome_for(spec, x, zero_padding=zero_padding)

    def backward_for(self, spec: SliceSpec, grad: np.ndarray) -> np.ndarray:
        return backward_credential(self.credential, spec, grad, self.operator.workspace)

    def replay(self, spec: SliceSpec, x: np.ndarray, *, zero_padding: bool = True) -> MaskOutcome:
        """checkpoint 重演：凭同一凭据重建，结果必须与首次前向逐位一致。"""
        return self.outcome_for(spec, x, zero_padding=zero_padding)


@dataclass
class SlotTrial:
    """槽位试算结果，绑定一个完整性修订号；修订变化即失效。"""

    session_id: str
    revision: str
    k: int
    n: int
    selected_indices: tuple[int, ...]
    selected_ids: tuple[LogicalId, ...]
    marginal: float

    def is_current(self, session: "SlotSession") -> bool:
        return self.revision == session.revision


@dataclass(frozen=True)
class BackfillEntry:
    slot_index: int
    ident: LogicalId
    targets: tuple[CellRef, ...]


@dataclass
class BackfillPlan:
    """按逻辑帧/通道回填的紧凑身份映射；与试算共享同一修订决定。"""

    revision: str
    entries: tuple[BackfillEntry, ...]

    def is_current(self, session: "SlotSession") -> bool:
        return self.revision == session.revision

    def identity_order(self) -> tuple[LogicalId, ...]:
        return tuple(e.ident for e in self.entries)


@dataclass
class CompactSelection:
    """交给下一层的紧凑选中张量与回填身份。"""

    view: str
    axes: str
    slot_ids: tuple[LogicalId, ...]
    refs: tuple[CellRef, ...]
    values: np.ndarray
    scaled: bool
    marginal_gain: float

    @property
    def size(self) -> int:
        return len(self.slot_ids)


@dataclass
class SlotLease:
    """封存后的槽位租约：不可变凭据 + 紧凑选中身份 + 逐视图回填能力。"""

    credential: MaskCredential
    revision: str
    session_id: str
    k: int
    n_union: int
    marginal: float
    selected_indices: tuple[int, ...]
    selected_ids: tuple[LogicalId, ...]
    specs: tuple[SliceSpec, ...]
    workspace: WorkspaceConfig | None = None

    @property
    def group(self) -> str | None:
        return self.credential.group

    def spec(self, view: str) -> SliceSpec:
        for spec in self.specs:
            if spec.view == view:
                return spec
        raise KeyError(f"租约 {self.session_id} 中没有视图 {view!r}")

    def _owner_refs(self, spec: SliceSpec, ident: LogicalId) -> tuple[CellRef, ...]:
        if self.axes == AXES_FRAME:
            if (
                ident.utterance == spec.utterance
                and ident.channel == BROADCAST_CHANNEL
                and spec.first_frame <= ident.frame < spec.first_frame + spec.valid_len
            ):
                row = ident.frame - spec.first_frame
                return (CellRef(spec.view, row, None, ident),)
            return ()
        if ident.utterance == spec.utterance and (
            spec.first_frame <= ident.frame < spec.first_frame + spec.valid_len
        ) and 0 <= ident.channel < spec.channels:
            row = ident.frame - spec.first_frame
            return (CellRef(spec.view, row, ident.channel, ident),)
        return ()

    @property
    def axes(self) -> str:
        return self.credential.axes

    def pack_view(self, spec: SliceSpec, x: np.ndarray, *, scaled: bool = True) -> CompactSelection:
        """收集该分片拥有的选中槽位，返回紧凑张量与回填身份。

        frame 轴：``values`` 形状 ``[m, C]``，每个选中帧一行（整通道）；
        frame_channel 轴：``values`` 形状 ``[m]``，每个选中 (帧,通道) 一个值。
        ``scaled=True`` 时按边际保留率 ``m=k/N`` 乘 ``N/k``（dropout 有效值）。
        """
        x = np.asarray(x)
        ids: list[LogicalId] = []
        refs: list[CellRef] = []
        rows: list[int] = []
        cols: list[int | None] = []
        for ident in self.selected_ids:  # 按封存槽位顺序
            for ref in self._owner_refs(spec, ident):
                ids.append(ident)
                refs.append(ref)
                rows.append(ref.row)
                cols.append(ref.col)
        if self.axes == AXES_FRAME:
            values = x[np.asarray(rows, dtype=np.int64), :] if rows else np.empty((0, spec.channels), dtype=x.dtype)
        else:
            values = np.asarray(
                [x[r, c] for r, c in zip(rows, cols)], dtype=x.dtype
            ) if rows else np.empty((0,), dtype=x.dtype)
        gain = (self.n_union / self.k) if self.k > 0 else 0.0
        if scaled and values.size:
            values = (values.astype(np.float64) * gain).astype(x.dtype)
        return CompactSelection(
            view=spec.view, axes=self.axes, slot_ids=tuple(ids), refs=tuple(refs),
            values=values, scaled=scaled, marginal_gain=gain,
        )

    def scatter_view(
        self,
        spec: SliceSpec,
        packed: np.ndarray,
        *,
        packed_is_scaled: bool = True,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        """把紧凑选中张量按逻辑帧/通道回填到完整分片形状；未选中与填充为零。"""
        if out is None:
            out = np.zeros((spec.rows, spec.channels), dtype=getattr(packed, "dtype", np.float32))
        else:
            out = np.asarray(out)
        selection = self.pack_view(spec, np.zeros((spec.rows, spec.channels), dtype=out.dtype), scaled=False)
        if len(selection.refs) != packed.shape[0]:
            raise ValueError("紧凑张量行数与回填身份数不一致")
        gain = selection.marginal_gain if not packed_is_scaled else 1.0
        for ref, value in zip(selection.refs, packed):
            factor = gain if not packed_is_scaled else 1.0
            if ref.col is None:
                out[ref.row, :] = np.asarray(value * factor, dtype=out.dtype)
            else:
                out[ref.row, ref.col] = np.asarray(value * factor, dtype=out.dtype)
        return out

    def apply_view(self, spec: SliceSpec, x: np.ndarray, *, zero_padding: bool = True) -> MaskOutcome:
        return apply_credential(
            self.credential, spec, x, self.workspace, zero_padding=zero_padding
        )

    def backward_view(self, spec: SliceSpec, grad: np.ndarray) -> np.ndarray:
        return backward_credential(self.credential, spec, grad, self.workspace)

    def backfill_plan(self) -> BackfillPlan:
        entries: list[BackfillEntry] = []
        for slot, ident in enumerate(self.selected_ids):
            targets: list[CellRef] = []
            for spec in self.specs:
                targets.extend(self._owner_refs(spec, ident))
            entries.append(BackfillEntry(slot_index=slot, ident=ident, targets=tuple(targets)))
        return BackfillPlan(revision=self.revision, entries=tuple(entries))


class SlotSession:
    """槽位预留会话：分片依次 offer，试算/回填随完整性修订失效，最后 seal 租约。"""

    def __init__(
        self,
        operator: "MaskOperator",
        *,
        group: str,
        k: int,
        axes: str = AXES_FRAME,
        step_id: object,
        plan_version: object = None,
        attempt_no: int = 1,
        nonce: int = 0,
        round_id: str | None = None,
        shard: str | None = None,
    ) -> None:
        if not isinstance(k, int) or isinstance(k, bool) or k < 0:
            raise ValueError("槽位 k 必须是非负整数")
        if axes not in (AXES_FRAME, AXES_FRAME_CHANNEL):
            raise ValueError(f"不支持的策略轴 {axes!r}")
        self.operator = operator
        self.group = group
        self.k = k
        self.axes = axes
        self.step_id = step_id
        self.plan_version = plan_version
        self.attempt_no = attempt_no
        self.nonce = nonce
        self.round_id = round_id
        self.shard = shard
        self.session_id = "slot-" + hashlib.sha256(
            f"{group}|{step_id}|{plan_version}|{nonce}|{id(self)}".encode()
        ).hexdigest()[:12]
        self._offers: dict[str, SliceSpec] = {}
        self._revision: str | None = None
        self._trial: SlotTrial | None = None
        self._backfill: BackfillPlan | None = None
        self.leases: list[SlotLease] = []

    @property
    def revision(self) -> str | None:
        return self._revision

    @property
    def offered_views(self) -> tuple[str, ...]:
        return tuple(self._offers.keys())

    def offer(self, spec: SliceSpec) -> str:
        """到达一个分片（提供布局即可，不需要张量值）；完整性变化即作废旧试算/回填。"""
        if spec.group != self.group:
            raise MaskOperatorError(
                f"分片 {spec.view} 属于组 {spec.group!r}，不能加入槽位会话 {self.group!r}"
            )
        self._offers[spec.view] = spec
        self._revision = self._compute_revision()
        # 同一修订决定同时作废试算槽位与已准备回填。
        self._trial = None
        self._backfill = None
        return self._revision

    def _union(self) -> tuple[LogicalId, ...]:
        return canonical_union(self._offers.values(), self.axes)

    def _compute_revision(self) -> str:
        union = self._union()
        payload = json.dumps(
            {
                "union": [i.wire() for i in union],
                "k": self.k,
                "axes": self.axes,
                "nonce": self.nonce,
                "group": self.group,
                "step": self.step_id,
                "plan": self.plan_version,
                "views": sorted(self._offers),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return "rev-" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def _select(self, union: tuple[LogicalId, ...]) -> tuple[tuple[int, ...], tuple[LogicalId, ...]]:
        if self.k > len(union):
            raise SlotRequestConflict(self.group, self.k, len(union), phase="selection")
        material = context_string(
            seed=self.operator.seed,
            step_id=self.step_id,
            plan_version=self.plan_version if self.plan_version is not None else "-",
            mode=MODE_SLOTS,
            axes=self.axes,
            group=self.group,
            domain=f"group:{self.group}:slots",
            nonce=self.nonce,
        )
        key = context_key(material)
        scores = slot_scores(key, union)
        order = ranked_indices(scores)
        idx = tuple(int(i) for i in order[: self.k])
        return idx, tuple(union[i] for i in idx)

    def preview(self) -> SlotTrial:
        """试算当前完整性下的预留选择；不产生不可变凭据。"""
        if not self._offers:
            raise SlotSessionEmpty("尚未 offer 任何分片")
        union = self._union()
        idx, ids = self._select(union)
        trial = SlotTrial(
            session_id=self.session_id,
            revision=self._revision or "",
            k=self.k,
            n=len(union),
            selected_indices=idx,
            selected_ids=ids,
            marginal=(self.k / len(union)) if union else 0.0,
        )
        self._trial = trial
        return trial

    def prepare_backfill(self) -> BackfillPlan:
        """依据当前试算准备按逻辑帧/通道的回填映射；修订变化后应判定失效。"""
        trial = self._trial or self.preview()
        entries: list[BackfillEntry] = []
        for slot, ident in enumerate(trial.selected_ids):
            targets: list[CellRef] = []
            for spec in self._offers.values():
                if self.axes == AXES_FRAME:
                    if (
                        ident.utterance == spec.utterance
                        and ident.channel == BROADCAST_CHANNEL
                        and spec.first_frame <= ident.frame < spec.first_frame + spec.valid_len
                    ):
                        targets.append(CellRef(spec.view, ident.frame - spec.first_frame, None, ident))
                elif ident.utterance == spec.utterance and (
                    spec.first_frame <= ident.frame < spec.first_frame + spec.valid_len
                    and 0 <= ident.channel < spec.channels
                ):
                    targets.append(CellRef(
                        spec.view, ident.frame - spec.first_frame, ident.channel, ident
                    ))
            entries.append(BackfillEntry(slot_index=slot, ident=ident, targets=tuple(targets)))
        plan = BackfillPlan(revision=trial.revision, entries=tuple(entries))
        self._backfill = plan
        return plan

    def seal(self, *, attach: bool = True) -> SlotLease:
        """封存当前完整性决定，签发可复放租约（含凭据与紧凑选中身份）。"""
        trial = self.preview()
        union = self._union()
        material = context_string(
            seed=self.operator.seed,
            step_id=self.step_id,
            plan_version=self.plan_version if self.plan_version is not None else "-",
            mode=MODE_SLOTS,
            axes=self.axes,
            group=self.group,
            domain=f"group:{self.group}:slots",
            nonce=self.nonce,
        )
        key = context_key(material)
        credential = MaskCredential(
            seed=self.operator.seed,
            step_id=self.step_id,
            attempt_no=self.attempt_no,
            plan_version=self.plan_version,
            mode=MODE_SLOTS,
            axes=self.axes,
            group=self.group,
            domain=f"group:{self.group}:slots",
            context_material=material,
            context_key=key,
            atoms=union,
            retention=None,
            k=self.k,
            selection=trial.selected_indices,
            nonce=self.nonce,
            decision_id=self._revision,
            protocol=BITSTREAM_PROTOCOL,
        )
        if attach:
            self.operator.ledger.attach_credential(
                credential, shard=self.shard, round_id=self.round_id
            )
        lease = SlotLease(
            credential=credential,
            revision=self._revision or "",
            session_id=self.session_id,
            k=self.k,
            n_union=len(union),
            marginal=trial.marginal,
            selected_indices=trial.selected_indices,
            selected_ids=trial.selected_ids,
            specs=tuple(self._offers.values()),
            workspace=self.operator.workspace,
        )
        self.leases.append(lease)
        return lease

    def retry_with_permutation(self, nonce: int | None = None) -> SlotLease:
        """重试并更换排列 nonce：同一完整性下签发新租约，旧租约凭据仍可独立重演。"""
        new_nonce = self.nonce + 1 if nonce is None else int(nonce)
        retry = SlotSession(
            self.operator,
            group=self.group,
            k=self.k,
            axes=self.axes,
            step_id=self.step_id,
            plan_version=self.plan_version,
            attempt_no=self.attempt_no,
            nonce=new_nonce,
            round_id=self.round_id,
            shard=self.shard,
        )
        for spec in self._offers.values():  # 按当前登记顺序重新 offer
            retry.offer(spec)
        return retry.seal()


# ---------------------------------------------------------------------------
# 分块重建（前向/反传共用）
# ---------------------------------------------------------------------------

def _block_gain(
    credential: MaskCredential,
    spec: SliceSpec,
    block,
    idx_map: dict[LogicalId, int],
    selected_set: frozenset[int] | set[int] | None = None,
    slot_gain: float = 0.0,
) -> tuple[int, int, int, int, np.ndarray] | None:
    """计算一个设备块有效区域的前向增益网格 ``keep*scale``。

    返回 ``(r_lo, r_hi, c_lo, c_hi, gain)``；填充行不包含在内。
    ``idx_map``/``selected_set`` 由调用方按凭据一次性构建，避免逐块重建。
    """
    axes = credential.axes
    r_lo = block.row_start
    r_hi = min(block.row_end, spec.valid_len)
    c_lo, c_hi = block.col_start, block.col_end
    if r_hi <= r_lo or c_hi <= c_lo:
        return None

    if axes == AXES_FRAME:
        rows = list(range(r_lo, r_hi))
        ids = [
            LogicalId(spec.utterance, spec.first_frame + r, BROADCAST_CHANNEL)
            for r in rows
        ]
        if credential.mode == MODE_BERNOULLI:
            assert credential.retention is not None
            qs = np.array([credential.retention[idx_map[i]] for i in ids], dtype=np.float64)
            uniform = atom_uniforms(credential.context_key, ids)
            _, gain_rows = decide_bernoulli(uniform, qs)
        else:
            keep_rows = np.array([idx_map[i] in (selected_set or ()) for i in ids], dtype=bool)
            gain_rows = np.where(keep_rows, slot_gain, 0.0)
        gain = np.broadcast_to(
            np.asarray(gain_rows, dtype=np.float64)[:, None],
            (r_hi - r_lo, c_hi - c_lo),
        ).copy()
        return r_lo, r_hi, c_lo, c_hi, gain

    # frame_channel：块内每个 (行, 通道) 都是独立身份
    rr, cc = np.meshgrid(
        np.arange(r_lo, r_hi), np.arange(c_lo, c_hi), indexing="ij"
    )
    ids = [
        LogicalId(spec.utterance, spec.first_frame + int(r), int(c))
        for r, c in zip(rr.ravel(), cc.ravel())
    ]
    if credential.mode == MODE_BERNOULLI:
        assert credential.retention is not None
        qs = np.array([credential.retention[idx_map[i]] for i in ids], dtype=np.float64)
        uniform = atom_uniforms(credential.context_key, ids)
        _, gain_flat = decide_bernoulli(uniform, qs)
        gain = gain_flat.reshape(rr.shape)
    else:
        flags = np.array(
            [idx_map[i] in (selected_set or ()) for i in ids], dtype=bool
        ).reshape(rr.shape)
        gain = np.where(flags, slot_gain, 0.0)
    return r_lo, r_hi, c_lo, c_hi, np.asarray(gain, dtype=np.float64)


def _block_context(credential: MaskCredential):
    """一次重建所需的共享查找表（身份下标、槽位集合与边际增益）。"""
    idx_map = credential.index_map()
    if credential.mode == MODE_SLOTS:
        selected_set = frozenset(credential.selection or ())
        k = credential.k or 0
        slot_gain = (credential.n_atoms / k) if k > 0 else 0.0
    else:
        selected_set = None
        slot_gain = 0.0
    return idx_map, selected_set, slot_gain


def _build_report(
    credential: MaskCredential,
    spec: SliceSpec,
    mask: np.ndarray,
    block_count: int,
    peak_bytes: int,
) -> ConsumptionReport:
    consumed = tuple(spec.logical_ids(credential.axes))
    kept: list[LogicalId] = []
    for ref in spec.cells(credential.axes):
        col = 0 if ref.col is None else ref.col
        if bool(mask[ref.row, col]):
            kept.append(ref.ident)
    kept_ids = tuple(kept)
    kept_set = set(kept_ids)
    dropped = tuple(i for i in consumed if i not in kept_set)
    return ConsumptionReport(
        step_id=credential.step_id,
        attempt_no=credential.attempt_no,
        plan_version=credential.plan_version,
        group=credential.group,
        view=spec.view,
        shard=spec.shard,
        mode=credential.mode,
        axes=credential.axes,
        credential_fingerprint=credential.fingerprint(),
        consumed_ids=consumed,
        kept_ids=kept_ids,
        dropped_valid_ids=dropped,
        padding_positions=spec.padding_positions(),
        workspace_blocks=block_count,
        peak_block_bytes=peak_bytes,
    )


def apply_credential(
    credential: MaskCredential,
    spec: SliceSpec,
    x: np.ndarray,
    workspace: WorkspaceConfig | None = None,
    *,
    zero_padding: bool = True,
) -> MaskOutcome:
    """凭凭据在异形分片上重建掩码并给出 dropout 有效值。

    分块执行，块内临时工作区由 ``workspace`` 控制；填充行不消耗身份，
    默认输出零且掩码为 False。
    """
    cfg = workspace or WorkspaceConfig()
    arr = np.asarray(x)
    if arr.ndim != 2 or arr.shape != (spec.rows, spec.channels):
        raise ValueError(
            f"张量形状 {arr.shape} 与布局 {spec.view} 的 (rows={spec.rows}, "
            f"channels={spec.channels}) 不一致"
        )
    blocks = plan_blocks(arr.shape, arr.dtype, cfg, credential.axes)
    out = np.zeros_like(arr) if zero_padding else arr.copy()
    mask = np.zeros(arr.shape, dtype=bool)
    gain_grid = np.zeros(arr.shape, dtype=np.float64)
    idx_map, selected_set, slot_gain = _block_context(credential)
    peak = 0
    for block in blocks:
        peak = max(peak, block.estimated_bytes(arr.dtype.itemsize, credential.axes))
        piece = _block_gain(
            credential, spec, block, idx_map, selected_set, slot_gain
        )
        if piece is None:
            continue
        r_lo, r_hi, c_lo, c_hi, gain = piece
        gain_grid[r_lo:r_hi, c_lo:c_hi] = gain
        mask[r_lo:r_hi, c_lo:c_hi] = gain > 0.0
        block_values = arr[r_lo:r_hi, c_lo:c_hi].astype(np.float64)
        out[r_lo:r_hi, c_lo:c_hi] = (block_values * gain).astype(arr.dtype)
    broadcast_mask = mask[:, :1] if credential.axes == AXES_FRAME else mask
    report = _build_report(credential, spec, mask, len(blocks), peak)
    return MaskOutcome(
        output=out,
        mask=mask,
        gain=gain_grid,
        broadcast_mask=broadcast_mask,
        credential=credential,
        spec=spec,
        report=report,
        block_count=len(blocks),
        peak_block_bytes=peak,
    )


def backward_credential(
    credential: MaskCredential,
    spec: SliceSpec,
    grad: np.ndarray,
    workspace: WorkspaceConfig | None = None,
) -> np.ndarray:
    """显式反传：``grad_input = grad_output * keep * scale``，按需分块重建。

    填充行没有前向身份贡献，返回梯度在填充行恒为零。
    """
    cfg = workspace or WorkspaceConfig()
    grad_arr = np.asarray(grad)
    if grad_arr.shape != (spec.rows, spec.channels):
        raise ValueError(
            f"梯度形状 {grad_arr.shape} 与布局 {spec.view} 的 "
            f"(rows={spec.rows}, channels={spec.channels}) 不一致"
        )
    grad_input = np.zeros_like(grad_arr)
    blocks = plan_blocks(grad_arr.shape, grad_arr.dtype, cfg, credential.axes)
    idx_map, selected_set, slot_gain = _block_context(credential)
    for block in blocks:
        piece = _block_gain(
            credential, spec, block, idx_map, selected_set, slot_gain
        )
        if piece is None:
            continue
        r_lo, r_hi, c_lo, c_hi, gain = piece
        g = grad_arr[r_lo:r_hi, c_lo:c_hi].astype(np.float64)
        grad_input[r_lo:r_hi, c_lo:c_hi] = (g * gain).astype(grad_arr.dtype)
    return grad_input


class MaskOperator:
    """随机掩码算子入口：持有种子、计划注册表、工作区配置与账本。"""

    def __init__(
        self,
        seed: int,
        *,
        workspace: WorkspaceConfig | None = None,
        ledger: UpdateLedger | None = None,
        registry: PlanRegistry | None = None,
    ) -> None:
        self.seed = int(seed) & MASK64
        self.workspace = workspace or WorkspaceConfig()
        self.registry = registry or PlanRegistry()
        self.ledger = ledger or UpdateLedger()

    def add_plan_rows(self, rows) -> "MaskOperator":
        self.registry.add_rows(rows)
        return self

    def _material(
        self, *, step_id, plan_version, mode, axes, group, domain, nonce
    ) -> str:
        return context_string(
            seed=self.seed,
            step_id=step_id,
            plan_version=plan_version,
            mode=mode,
            axes=axes,
            group=group,
            domain=domain,
            nonce=nonce,
        )

    def make_credential(
        self,
        *,
        step_id: object,
        mode: str,
        axes: str,
        group: str | None,
        domain: str,
        atoms: tuple[LogicalId, ...],
        attempt_no: int = 1,
        plan_version: object = None,
        retention: tuple[float, ...] | None = None,
        k: int | None = None,
        selection: tuple[int, ...] | None = None,
        nonce: int = 0,
        decision_id: str | None = None,
        attach: bool = True,
        shard: str | None = None,
        round_id: str | None = None,
    ) -> MaskCredential:
        material = self._material(
            step_id=step_id, plan_version=plan_version, mode=mode, axes=axes,
            group=group, domain=domain, nonce=nonce,
        )
        credential = MaskCredential(
            seed=self.seed,
            step_id=step_id,
            attempt_no=int(attempt_no),
            plan_version=plan_version,
            mode=mode,
            axes=axes,
            group=group,
            domain=domain,
            context_material=material,
            context_key=context_key(material),
            atoms=tuple(atoms),
            retention=retention,
            k=k,
            selection=selection,
            nonce=nonce,
            decision_id=decision_id,
        )
        if attach:
            self.ledger.attach_credential(credential, shard=shard, round_id=round_id)
        return credential

    # ----- 伯努利 -----

    def bernoulli_group(
        self,
        *,
        step_id: object,
        plan_version: int,
        specs: list[SliceSpec] | tuple[SliceSpec, ...],
        axes: str | None = None,
        group: str | None = None,
        attempt_no: int = 1,
        probabilities: dict | None = None,
        round_id: str | None = None,
        shard: str | None = None,
        attach: bool = True,
    ) -> GroupDecision:
        """对共享组签发统一的伯努利掩码决定（重叠帧共享同一位流）。

        ``probabilities`` 可显式提供 ``{view: p}``（跳过计划注册表）；
        默认从 :attr:`registry` 的 ``plan_version`` 解析并执行冲突检查。
        """
        specs = tuple(specs)
        group_id = group or specs[0].group
        members = tuple(s for s in specs if s.group == group_id)
        if not members:
            raise MaskOperatorError(f"没有属于组 {group_id!r} 的分片")

        if probabilities is None:
            if axes is None:
                entry = self.registry.resolve_entry(plan_version, group_id, members[0].view)
                axes = entry.axes
            report = check_group_probabilities(
                self.registry, int(plan_version), members, axes, group=group_id
            )
            report.raise_if_conflict()
            per_slice = report.per_slice_probability
        else:
            if axes is None:
                axes = AXES_FRAME
            per_slice = self._resolve_explicit_probabilities(members, axes, probabilities)
            self._raise_if_explicit_conflict(group_id, plan_version, axes, members, per_slice)

        union = canonical_union(members, axes)
        retention: list[float] = []
        for ident in union:
            ps = {probs[ident] for probs in per_slice.values() if ident in probs}
            if len(ps) != 1:
                # 理论上已被冲突检查拦截；保留兜底。
                raise GroupProbabilityConflict(
                    _synthetic_report(group_id, plan_version, axes, per_slice, union)
                )
            retention.append(1.0 - next(iter(ps)))

        credential = self.make_credential(
            step_id=step_id,
            attempt_no=attempt_no,
            plan_version=plan_version,
            mode=MODE_BERNOULLI,
            axes=axes,
            group=group_id,
            domain=f"group:{group_id}:bernoulli",
            atoms=union,
            retention=tuple(retention),
            decision_id=f"bern-{group_id}@v{plan_version}-step{step_id}",
            attach=attach,
            shard=shard,
            round_id=round_id,
        )
        keep, gain = credential.decision_arrays()
        return GroupDecision(
            operator=self, credential=credential, specs=members, axes=axes,
            keep=keep, gain=gain,
        )

    @staticmethod
    def _resolve_explicit_probabilities(members, axes, probabilities: dict):
        per_slice: dict[str, dict[LogicalId, float]] = {}
        key_kind = None
        for key, value in probabilities.items():
            if isinstance(key, str):
                key_kind = "view"
        if key_kind == "view":
            for spec in members:
                if spec.view not in probabilities:
                    raise MaskOperatorError(f"显式概率缺少视图 {spec.view!r}")
                p = float(probabilities[spec.view])
                if not 0.0 <= p <= 1.0:
                    raise ValueError(f"概率必须在 [0,1]，收到 {p}")
                per_slice[spec.view] = {i: p for i in spec.logical_ids(axes)}
        else:
            # {LogicalId: p} 全局身份概率
            id_probs = {k: float(v) for k, v in probabilities.items()}
            for spec in members:
                per_slice[spec.view] = {i: id_probs[i] for i in spec.logical_ids(axes)}
        return per_slice

    @staticmethod
    def _raise_if_explicit_conflict(group_id, plan_version, axes, members, per_slice):
        union = canonical_union(members, axes)
        conflicts = []
        for ident in union:
            contrib = {v: p[ident] for v, p in per_slice.items() if ident in p}
            if len(set(contrib.values())) > 1:
                from .plans import ProbabilityConflict
                conflicts.append(ProbabilityConflict(ident, group_id, contrib))
        if conflicts:
            from .plans import GroupProbabilityReport
            report = GroupProbabilityReport(
                group=group_id, plan_version=int(plan_version), axes=axes,
                consistent=False, conflicts=tuple(conflicts),
                per_slice_probability=per_slice,
            )
            raise GroupProbabilityConflict(report)

    def independent(
        self,
        x: np.ndarray,
        spec: SliceSpec,
        *,
        probability: float,
        step_id: object,
        axes: str = AXES_FRAME,
        attempt_no: int = 1,
        plan_version: object = None,
        domain: str | None = None,
        nonce: int = 0,
        zero_padding: bool = True,
        attach: bool = True,
        round_id: str | None = None,
        workspace: WorkspaceConfig | None = None,
    ) -> MaskOutcome:
        """普通独立伯努利掩码：单个分片、单概率、身份键控位流。

        同一 ``(seed, step_id, plan_version, 逻辑身份)`` 重演一致；不同视图/分支
        若需要独立，应使用不同 group（走 :meth:`bernoulli_group`）或不同
        ``domain``/``step_id``。``workspace`` 可覆盖本次调用的块工作区配置。
        """
        p = float(probability)
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"概率必须在 [0,1]，收到 {p}")
        atoms = spec.logical_ids(axes)
        credential = self.make_credential(
            step_id=step_id,
            attempt_no=attempt_no,
            plan_version=plan_version if plan_version is not None else f"manual:p={p}",
            mode=MODE_BERNOULLI,
            axes=axes,
            group=None,
            domain=domain or f"independent:{spec.view}:{axes}",
            atoms=atoms,
            retention=tuple(1.0 - p for _ in atoms),
            nonce=nonce,
            decision_id=f"indep-{spec.view}-step{step_id}",
            attach=attach,
            shard=spec.shard,
            round_id=round_id,
        )
        outcome = apply_credential(
            credential, spec, x, workspace or self.workspace, zero_padding=zero_padding
        )
        self.ledger.note_outcome(outcome.report)
        return outcome

    # ----- 槽位预留 -----

    def slot_session(
        self,
        *,
        group: str,
        k: int,
        axes: str = AXES_FRAME,
        step_id: object,
        plan_version: object = None,
        attempt_no: int = 1,
        nonce: int = 0,
        round_id: str | None = None,
        shard: str | None = None,
    ) -> SlotSession:
        return SlotSession(
            self, group=group, k=k, axes=axes, step_id=step_id,
            plan_version=plan_version, attempt_no=attempt_no, nonce=nonce,
            round_id=round_id, shard=shard,
        )

    def reserve_slots(
        self,
        specs: list[SliceSpec] | tuple[SliceSpec, ...],
        *,
        group: str,
        k: int,
        axes: str = AXES_FRAME,
        step_id: object,
        plan_version: object = None,
        attempt_no: int = 1,
        nonce: int = 0,
        round_id: str | None = None,
        attach: bool = True,
    ) -> SlotLease:
        """一次性槽位预留入口：按给定顺序 offer 全部分片并封存租约。

        需要增量 offer / 试算失效流程时改用 :meth:`slot_session`。
        返回的 :class:`SlotLease` 可直接 ``pack_view`` 取紧凑选中张量与回填身份。
        """
        session = self.slot_session(
            group=group, k=k, axes=axes, step_id=step_id,
            plan_version=plan_version, attempt_no=attempt_no, nonce=nonce,
            round_id=round_id,
        )
        for spec in specs:
            session.offer(spec)
        return session.seal(attach=attach)


def _synthetic_report(group_id, plan_version, axes, per_slice, union):
    from .plans import GroupProbabilityReport, ProbabilityConflict
    conflicts = []
    for ident in union:
        contrib = {v: p[ident] for v, p in per_slice.items() if ident in p}
        if len(set(contrib.values())) > 1:
            conflicts.append(ProbabilityConflict(ident, group_id, contrib))
    return GroupProbabilityReport(
        group=group_id, plan_version=int(plan_version), axes=axes,
        consistent=not conflicts, conflicts=tuple(conflicts),
        per_slice_probability=per_slice,
    )


# ---------------------------------------------------------------------------
# 便捷函数（无状态一次性调用；训练链路也可直接使用 MaskOperator）
# ---------------------------------------------------------------------------

def apply_dropout(
    x: np.ndarray,
    spec: SliceSpec,
    seed: int,
    *,
    probability: float,
    step_id: object = 0,
    axes: str = AXES_FRAME,
    workspace: WorkspaceConfig | None = None,
) -> MaskOutcome:
    """一次性独立伯努利 dropout 的函数式入口。"""
    op = MaskOperator(seed, workspace=workspace)
    return op.independent(
        x, spec, probability=probability, step_id=step_id, axes=axes, attach=False
    )


def replay_credential_mask(
    credential: MaskCredential,
    spec: SliceSpec,
    x: np.ndarray,
    workspace: WorkspaceConfig | None = None,
    *,
    zero_padding: bool = True,
) -> MaskOutcome:
    """仅凭凭据重演前向（checkpoint 恢复/跨设备重放）。"""
    return apply_credential(credential, spec, x, workspace, zero_padding=zero_padding)


def replay_backward(
    credential: MaskCredential,
    spec: SliceSpec,
    grad: np.ndarray,
    workspace: WorkspaceConfig | None = None,
) -> np.ndarray:
    """仅凭凭据重建反传梯度。"""
    return backward_credential(credential, spec, grad, workspace)
