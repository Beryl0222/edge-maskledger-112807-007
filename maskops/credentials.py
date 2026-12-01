"""可复放凭据与消耗归属记录。

反传与 checkpoint 重演只保留 :class:`MaskCredential`（紧凑、可 JSON 序列化）：
它记录种子、训练步、计划版本、策略模式/轴/组、位流上下文键、逻辑身份宇宙与
每个身份的保留率（伯努利）或选中的槽位下标（槽位）。掩码本身与随机数绝不
作为历史实体保存；需要时由 :meth:`MaskCredential.decision_arrays` 或
``maskops.operator`` 的分块重建按需生成。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np

from .identity import LogicalId, PaddingPos
from .rng import (
    BITSTREAM_PROTOCOL,
    atom_uniforms,
    decide_bernoulli,
    ranked_indices,
    slot_scores,
)

MODE_BERNOULLI = "bernoulli"
MODE_SLOTS = "slots"


@dataclass(frozen=True)
class MaskCredential:
    """一次掩码决定的可复放凭据。"""

    seed: int
    step_id: object
    attempt_no: int
    plan_version: object
    mode: str
    axes: str
    group: str | None
    domain: str
    context_material: str
    context_key: int
    atoms: tuple[LogicalId, ...]
    #: 伯努利：每个原子的保留率 q=1-p，与 ``atoms`` 对齐；槽位模式为 None。
    retention: tuple[float, ...] | None = None
    #: 槽位模式：请求保留的槽位数；伯努利为 None。
    k: int | None = None
    #: 槽位模式：规范原子下标中被选中的 ``k`` 个（紧凑选中身份）；伯努利为 None。
    selection: tuple[int, ...] | None = None
    nonce: int = 0
    decision_id: str | None = None
    protocol: str = BITSTREAM_PROTOCOL

    def __post_init__(self) -> None:
        if self.protocol != BITSTREAM_PROTOCOL:
            raise ValueError(f"未知位流协议 {self.protocol!r}")
        if self.mode not in (MODE_BERNOULLI, MODE_SLOTS):
            raise ValueError(f"未知掩码模式 {self.mode!r}")
        if self.retention is not None and len(self.retention) != len(self.atoms):
            raise ValueError("retention 与 atoms 长度不一致")
        if self.selection is not None:
            if self.k is not None and len(self.selection) != self.k:
                raise ValueError("selection 长度必须等于 k")
            if any(i < 0 or i >= len(self.atoms) for i in self.selection):
                raise ValueError("selection 下标越界")
            if len(set(self.selection)) != len(self.selection):
                raise ValueError("selection 存在重复槽位")

    @property
    def n_atoms(self) -> int:
        return len(self.atoms)

    def index_of(self, ident: LogicalId) -> int:
        """身份 -> 规范宇宙下标（线性查找仅用于低频映射；高频走 dict 缓存）。"""
        for i, atom in enumerate(self.atoms):
            if atom == ident:
                return i
        raise KeyError(f"逻辑身份 {ident.domain_key()} 不在凭据 {self.fingerprint()[:12]} 中")

    def index_map(self) -> dict[LogicalId, int]:
        return {ident: i for i, ident in enumerate(self.atoms)}

    def fingerprint(self) -> str:
        """凭据内容指纹（含尝试序号，用于提交归属；同一逻辑决定的重复登记指纹相同）。"""
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"),
                             ensure_ascii=False)
        return "wfmc-" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]

    def decision_binding(self) -> str:
        """掩码决定绑定指纹：只包含决定位流的要素，不含作业尝试序号。

        同训练步 + 同计划版本的重发/重演即使 attempt_no 不同，绑定也相同，
        因而不会被误判为身份冲突；概率/nonce/选择不同则绑定不同。
        """
        payload = json.dumps(
            {
                "protocol": self.protocol,
                "context_key": self.context_key,
                "mode": self.mode,
                "axes": self.axes,
                "group": self.group,
                "domain": self.domain,
                "atoms": [i.wire() for i in self.atoms],
                "retention": None if self.retention is None else list(self.retention),
                "k": self.k,
                "selection": None if self.selection is None else list(self.selection),
                "nonce": self.nonce,
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return "bind-" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> dict:
        return {
            "protocol": self.protocol,
            "seed": int(self.seed),
            "step_id": self.step_id,
            "attempt_no": int(self.attempt_no),
            "plan_version": self.plan_version,
            "mode": self.mode,
            "axes": self.axes,
            "group": self.group,
            "domain": self.domain,
            "context_material": self.context_material,
            "context_key": int(self.context_key),
            "atoms": [ident.wire() for ident in self.atoms],
            "retention": None if self.retention is None else [float(q) for q in self.retention],
            "k": self.k,
            "selection": None if self.selection is None else [int(i) for i in self.selection],
            "nonce": int(self.nonce),
            "decision_id": self.decision_id,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: dict) -> "MaskCredential":
        return cls(
            protocol=data["protocol"],
            seed=int(data["seed"]),
            step_id=data["step_id"],
            attempt_no=int(data["attempt_no"]),
            plan_version=data["plan_version"],
            mode=data["mode"],
            axes=data["axes"],
            group=data.get("group"),
            domain=data["domain"],
            context_material=data["context_material"],
            context_key=int(data["context_key"]),
            atoms=tuple(LogicalId.from_wire(v) for v in data["atoms"]),
            retention=None if data.get("retention") is None else tuple(float(v) for v in data["retention"]),
            k=data.get("k"),
            selection=None if data.get("selection") is None else tuple(int(v) for v in data["selection"]),
            nonce=int(data.get("nonce", 0)),
            decision_id=data.get("decision_id"),
        )

    @classmethod
    def from_json(cls, text: str) -> "MaskCredential":
        return cls.from_dict(json.loads(text))

    def reconstruct_ranking(self) -> np.ndarray:
        """重算槽位排序下标顺序（用于核对封存选择与位流一致）。"""
        scores = slot_scores(self.context_key, self.atoms)
        return ranked_indices(scores)

    def decision_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """按需重建整个身份宇宙的 ``(keep, gain)``，均与 ``atoms`` 对齐。

        ``gain`` 是前向 ``y = x * keep * gain`` 中实际乘到保留位置的系数
        （伯努利为 1/q，槽位为 N/k）；未保留位置 gain=0。
        """
        n = len(self.atoms)
        if self.mode == MODE_BERNOULLI:
            if self.retention is None:
                raise ValueError("伯努利凭据缺少 retention")
            uniform = atom_uniforms(self.context_key, self.atoms)
            return decide_bernoulli(uniform, np.asarray(self.retention, dtype=np.float64))

        # 槽位模式：优先使用封存的紧凑选中下标；缺失时按位流重排。
        keep = np.zeros(n, dtype=bool)
        gain = np.zeros(n, dtype=np.float64)
        if self.selection is not None:
            selected = np.asarray(self.selection, dtype=np.int64)
        else:
            order = self.reconstruct_ranking()
            k = 0 if self.k is None else int(self.k)
            selected = order[:k].astype(np.int64)
        if selected.size:
            keep[selected] = True
            k = int(self.k) if self.k is not None else int(selected.size)
            if k > 0 and n > 0:
                gain[selected] = float(n) / float(k)
        return keep, gain

    def selected_ids(self) -> tuple[LogicalId, ...]:
        """槽位模式下紧凑选中的逻辑身份（按封存槽位顺序）。"""
        if self.mode != MODE_SLOTS or self.selection is None:
            return ()
        return tuple(self.atoms[i] for i in self.selection)


@dataclass
class ConsumptionReport:
    """一次分片前向的消耗归属（训练端可查询）。"""

    step_id: object
    attempt_no: int
    plan_version: object
    group: str | None
    view: str
    shard: str | None
    mode: str
    axes: str
    credential_fingerprint: str
    consumed_ids: tuple[LogicalId, ...]
    kept_ids: tuple[LogicalId, ...]
    dropped_valid_ids: tuple[LogicalId, ...]
    padding_positions: tuple[PaddingPos, ...]
    workspace_blocks: int = 0
    peak_block_bytes: int = 0

    def to_dict(self) -> dict:
        return {
            "step_id": self.step_id,
            "attempt_no": self.attempt_no,
            "plan_version": self.plan_version,
            "group": self.group,
            "view": self.view,
            "shard": self.shard,
            "mode": self.mode,
            "axes": self.axes,
            "credential": self.credential_fingerprint,
            "consumed": [i.wire() for i in self.consumed_ids],
            "kept": [i.wire() for i in self.kept_ids],
            "dropped_valid": [i.wire() for i in self.dropped_valid_ids],
            "padding_unconsumed": [
                {"view": p.view, "row": p.row, "nominal_frame": p.nominal_frame}
                for p in self.padding_positions
            ],
            "workspace_blocks": self.workspace_blocks,
            "peak_block_bytes": self.peak_block_bytes,
        }


@dataclass(frozen=True)
class IdentityUsage:
    round_id: str
    ident: LogicalId
    credential_fingerprint: str
    binding: str
    step_id: object
    attempt_no: int
    plan_version: object
    mode: str
    decision_id: str | None
    shard: str | None


@dataclass(frozen=True)
class IdentityConflict:
    """同一随机身份在同一轮内被绑定到多个不同掩码决定。"""

    ident: LogicalId
    round_id: str
    usages: tuple[IdentityUsage, ...]

    def to_dict(self) -> dict:
        return {
            "identity": self.ident.wire(),
            "round": self.round_id,
            "usages": [
                {
                    "credential": u.credential_fingerprint,
                    "binding": u.binding,
                    "step_id": u.step_id,
                    "attempt_no": u.attempt_no,
                    "plan_version": u.plan_version,
                    "mode": u.mode,
                    "decision_id": u.decision_id,
                    "shard": u.shard,
                }
                for u in self.usages
            ],
        }
