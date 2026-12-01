"""词帧逻辑身份与异形分片布局。

逻辑身份是掩码可复放、可共享、可归属的最小单位，与物理行号、设备、到达顺序
完全解耦：

* ``frame`` 策略轴：身份为 ``(话段, 全局帧号, -1)``，整帧的所有通道共享一个
  掩码位（形状上就是维度为 1 的广播掩码）；
* ``frame_channel`` 策略轴：身份为 ``(话段, 全局帧号, 通道号)``，逐通道独立。

物理张量第 ``r`` 个有效行对应全局帧 ``first_frame + r``（``0 <= r < valid_len``）；
``valid_len <= r < rows`` 的行是扩充填充，没有逻辑身份，不消耗随机身份，
算子在这些位置给出明确的零值/``False`` 语义。
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Iterable, Sequence

#: frame 轴广播身份的通道占位（真实通道号均 >= 0）。
BROADCAST_CHANNEL = -1

AXES_FRAME = "frame"
AXES_FRAME_CHANNEL = "frame_channel"
SUPPORTED_AXES = (AXES_FRAME, AXES_FRAME_CHANNEL)


def utterance_hash(name: str) -> int:
    """话段名 -> 稳定的 64 位坐标散列（跨进程/跨机器一致）。"""
    digest = hashlib.sha256(("word-frame-mask/utterance/" + name).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


@dataclass(frozen=True, order=True)
class LogicalId:
    """一个随机掩码逻辑身份。

    ``channel == BROADCAST_CHANNEL`` 表示 frame 轴的整帧广播身份。
    """

    utterance: str
    frame: int
    channel: int = BROADCAST_CHANNEL

    @property
    def is_broadcast(self) -> bool:
        return self.channel == BROADCAST_CHANNEL

    def canonical(self) -> tuple[str, int, int]:
        return (self.utterance, int(self.frame), int(self.channel))

    def wire(self) -> list:
        """JSON 可序列化形式。"""
        return [self.utterance, int(self.frame), int(self.channel)]

    @classmethod
    def from_wire(cls, value: Sequence) -> "LogicalId":
        utterance, frame, channel = value
        return cls(str(utterance), int(frame), int(channel))

    def domain_key(self) -> str:
        ch = "-" if self.channel == BROADCAST_CHANNEL else str(self.channel)
        return f"{self.utterance}\x1f{self.frame}\x1f{ch}"


@dataclass(frozen=True)
class CellRef:
    """物理张量中一个被掩码作用的有效位置。

    ``col is None`` 表示 frame 轴下该帧整行广播（掩码逻辑位只有一个）。
    """

    view: str
    row: int
    col: int | None
    ident: LogicalId


@dataclass(frozen=True)
class PaddingPos:
    """扩充填充物理位置；``nominal_frame`` 只是连续编号下的名义坐标，不是身份。"""

    view: str
    row: int
    nominal_frame: int


@dataclass(frozen=True)
class SliceSpec:
    """一个同源视图分片在某设备块上的布局。

    ``shard`` 仅作训练侧归属记录（设备名/块号），**绝不**参与随机发号：
    同一逻辑请求无论怎样分设备、怎样重排，位流都必须一致。
    """

    utterance: str
    view: str
    first_frame: int
    valid_len: int
    rows: int
    group: str
    channels: int = 8
    shard: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.utterance, str) or not self.utterance:
            raise ValueError("utterance 必须是非空字符串")
        if not isinstance(self.view, str) or not self.view:
            raise ValueError("view（分支关联）必须是非空字符串")
        if not isinstance(self.group, str) or not self.group:
            raise ValueError("group（共享范围）必须是非空字符串")
        if self.first_frame < 0:
            raise ValueError("首帧逻辑号不能为负")
        if self.valid_len < 0:
            raise ValueError("有效帧数不能为负")
        if self.rows < self.valid_len:
            raise ValueError(f"填充行数 {self.rows} 不能小于有效帧数 {self.valid_len}")
        if self.channels <= 0:
            raise ValueError("通道数必须为正")

    @property
    def padding_count(self) -> int:
        return self.rows - self.valid_len

    def frame_of_row(self, row: int) -> int:
        if not 0 <= row < self.valid_len:
            raise IndexError(f"物理行 {row} 不是 {self.view} 的有效行（valid_len={self.valid_len}）")
        return self.first_frame + row

    def logical_ids(self, axes: str) -> tuple[LogicalId, ...]:
        """该分片有效区域的全部逻辑身份（按物理行/通道顺序）。"""
        if axes == AXES_FRAME:
            return tuple(
                LogicalId(self.utterance, self.first_frame + r, BROADCAST_CHANNEL)
                for r in range(self.valid_len)
            )
        if axes == AXES_FRAME_CHANNEL:
            return tuple(
                LogicalId(self.utterance, self.first_frame + r, c)
                for r in range(self.valid_len)
                for c in range(self.channels)
            )
        raise ValueError(f"不支持的策略轴 {axes!r}，可选 {SUPPORTED_AXES}")

    def cells(self, axes: str) -> tuple[CellRef, ...]:
        """有效物理位置到逻辑身份的映射（填充位置不在其中）。"""
        if axes == AXES_FRAME:
            return tuple(
                CellRef(self.view, r, None,
                        LogicalId(self.utterance, self.first_frame + r, BROADCAST_CHANNEL))
                for r in range(self.valid_len)
            )
        if axes == AXES_FRAME_CHANNEL:
            return tuple(
                CellRef(self.view, r, c,
                        LogicalId(self.utterance, self.first_frame + r, c))
                for r in range(self.valid_len)
                for c in range(self.channels)
            )
        raise ValueError(f"不支持的策略轴 {axes!r}，可选 {SUPPORTED_AXES}")

    def padding_positions(self) -> tuple[PaddingPos, ...]:
        return tuple(
            PaddingPos(self.view, r, self.first_frame + r)
            for r in range(self.valid_len, self.rows)
        )


def canonical_union(specs: Iterable[SliceSpec], axes: str) -> tuple[LogicalId, ...]:
    """多个分片有效身份的去重并集，按逻辑坐标规范排序。

    排序只依赖逻辑身份本身，因此与分片到达顺序、物理切分、设备分配无关；
    重叠帧（同话段同全局帧）在并集中只占一个身份、一个槽。
    """
    seen: set[LogicalId] = set()
    for spec in specs:
        seen.update(spec.logical_ids(axes))
    return tuple(sorted(seen))


def union_size(specs: Iterable[SliceSpec], axes: str) -> int:
    return len(canonical_union(specs, axes))


def overlap_ids(left: SliceSpec, right: SliceSpec, axes: str) -> tuple[LogicalId, ...]:
    """两个同源切片在共享范围内的重叠逻辑身份。"""
    a = set(left.logical_ids(axes))
    b = set(right.logical_ids(axes))
    return tuple(sorted(a & b))
