"""``mask`` 入口别名（与 :mod:`random_mask`、:mod:`maskops` 同一套公开 API）。

训练链路可任选其一接入：

* ``from maskops import MaskOperator, SliceSpec, ...``（包主入口）；
* ``from random_mask import MaskOperator, ...``；
* ``from mask import MaskOperator, ...``。

位流版本约定见 :data:`maskops.BITSTREAM_PROTOCOL`（``word-frame-mask/1``）。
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
