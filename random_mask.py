"""``random_mask`` 入口别名。

主实现位于 :mod:`maskops` 包；本模块把公开 API 原样 re-export，方便训练链路
以 ``from random_mask import MaskOperator, ...`` 方式直接接入。
"""
from __future__ import annotations

from maskops import *  # noqa: F401,F403
from maskops import __all__ as _API_ALL  # noqa: F401
from maskops import (  # noqa: F401
    AXES_FRAME,
    AXES_FRAME_CHANNEL,
    BITSTREAM_PROTOCOL,
    BITSTREAM_RECORD,
    BackfillEntry,
    BackfillPlan,
    CellRef,
    CompactSelection,
    ConsumptionReport,
    GroupDecision,
    GroupProbabilityConflict,
    IdentityConflict,
    LogicalId,
    MaskCredential,
    MaskOperator,
    MaskOutcome,
    PlanEntry,
    PlanRegistry,
    PlanVersion,
    SlotLease,
    SlotRequestConflict,
    SlotSession,
    SlotTrial,
    SliceSpec,
    UpdateLedger,
    WorkspaceConfig,
    apply_dropout,
    backward_credential,
    check_group_probabilities,
    replay_backward,
    replay_credential_mask,
)

__all__ = list(_API_ALL)
