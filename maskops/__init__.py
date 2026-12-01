"""可重放随机掩码与消耗归属算子包（NumPy 实现，无外部 RNG 依赖）。

公开入口：

* :class:`MaskOperator` —— 算子主入口（伯努利组掩码 / 独立掩码 / 槽位会话）；
* :func:`apply_dropout` / :func:`replay_credential_mask` / :func:`replay_backward`
  —— 函数式前向、凭据重演与显式反传；
* :class:`LogicalId` / :class:`SliceSpec` / :class:`CellRef` —— 词帧逻辑身份与布局；
* :class:`PlanRegistry` / :class:`PlanVersion` / :class:`PlanEntry` —— 概率计划版本；
* :class:`MaskCredential` —— 可复放凭据（JSON 可序列化）；
* :class:`UpdateLedger` —— 训练步/尝试/提交/消耗/身份冲突账本；
* :class:`WorkspaceConfig` —— 设备块工作区配置；
* :data:`BITSTREAM_PROTOCOL` / :data:`BITSTREAM_RECORD` —— 位流版本约定。

位流具体构造见 :mod:`maskops.rng` 与 ``BITSTREAM_RECORD``，版本号为
``word-frame-mask/1``。
"""
from __future__ import annotations

from .credentials import (
    ConsumptionReport,
    IdentityConflict,
    IdentityUsage,
    MaskCredential,
)
from .identity import (
    AXES_FRAME,
    AXES_FRAME_CHANNEL,
    BROADCAST_CHANNEL,
    SUPPORTED_AXES,
    CellRef,
    LogicalId,
    PaddingPos,
    SliceSpec,
    canonical_union,
    overlap_ids,
    union_size,
)
from .ledger import (
    AttemptCancelledError,
    AttemptRecord,
    ConsumptionSummary,
    PartialCommit,
    UpdateLedger,
)
from .operator import (
    CompactSelection,
    GroupDecision,
    MaskOperator,
    MaskOutcome,
    SlotLease,
    SlotSession,
    SlotRequestConflict,
    SlotTrial,
    BackfillEntry,
    BackfillPlan,
    apply_credential,
    apply_dropout,
    backward_credential,
    replay_backward,
    replay_credential_mask,
)
from .plans import (
    GroupProbabilityConflict,
    GroupProbabilityReport,
    MissingPlanError,
    PlanAxisMismatchError,
    PlanEntry,
    PlanRegistry,
    PlanVersion,
    ProbabilityConflict,
    check_group_probabilities,
)
from .rng import (
    BITSTREAM_PROTOCOL,
    BITSTREAM_RECORD,
    Block,
    WorkspaceConfig,
    context_key,
    context_string,
    plan_blocks,
    splitmix64_int,
)

__version__ = "1.0.0"
__all__ = [
    # 版本与位流
    "BITSTREAM_PROTOCOL",
    "BITSTREAM_RECORD",
    "__version__",
    # 身份与布局
    "AXES_FRAME",
    "AXES_FRAME_CHANNEL",
    "BROADCAST_CHANNEL",
    "SUPPORTED_AXES",
    "LogicalId",
    "SliceSpec",
    "CellRef",
    "PaddingPos",
    "canonical_union",
    "overlap_ids",
    "union_size",
    # 计划
    "PlanEntry",
    "PlanVersion",
    "PlanRegistry",
    "ProbabilityConflict",
    "GroupProbabilityReport",
    "GroupProbabilityConflict",
    "MissingPlanError",
    "PlanAxisMismatchError",
    "check_group_probabilities",
    # 凭据与报告
    "MaskCredential",
    "ConsumptionReport",
    "IdentityConflict",
    "IdentityUsage",
    # 账本
    "UpdateLedger",
    "AttemptRecord",
    "PartialCommit",
    "ConsumptionSummary",
    "AttemptCancelledError",
    # 算子
    "MaskOperator",
    "MaskOutcome",
    "GroupDecision",
    "SlotSession",
    "SlotTrial",
    "SlotLease",
    "BackfillPlan",
    "BackfillEntry",
    "CompactSelection",
    "SlotRequestConflict",
    "apply_dropout",
    "apply_credential",
    "backward_credential",
    "replay_credential_mask",
    "replay_backward",
    # 工作区/RNG
    "WorkspaceConfig",
    "Block",
    "plan_blocks",
    "context_string",
    "context_key",
    "splitmix64_int",
]
