"""版本化、身份键控的确定性位流与设备块工作区规划。

设计约定（实现方自行记录的位流版本，任何重演都以这里的常量为准）：

* 协议名 ``word-frame-mask/1``（:data:`BITSTREAM_PROTOCOL`）。
* 位流上下文串为
  ``protocol|seed=<u64>|step=<训练步身份>|plan=<概率计划版本>|mode=<bernoulli|slots>|
  axes=<frame|frame_channel>|group=<共享组或->|domain=<域>|nonce=<槽位重试nonce>``。
  上下文键 ``K = splitmix64(sha256(上下文串)[:8] 小端)``。
* 每个逻辑身份的 64 位伪随机数由坐标 ``(话段散列, 全局帧, 通道)`` 与 ``K``
  经三轮向量化 SplitMix64 混合得到；不使用任何设备全局 RNG、不依赖数组在
  minibatch 中的物理位置或到达顺序。
* 伯努利均匀量 ``u = (z >> 11) * 2^-53``（53 位尾数），``keep = u < q``，
  其中 ``q = 1 - p``；``q == 0/1`` 由算子显式短路。
* 槽位模式对并集每个身份产生排序分 ``score = z``（独立域标签），按
  ``(score, 规范序号)`` 升序取前 ``k`` 个，等价于等概率无放回的 ``k`` 子集。

该位流只在需要时按身份/分块重算，账本中只保存凭据，不保存历史随机数或掩码副本。
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from .identity import LogicalId, utterance_hash

BITSTREAM_PROTOCOL = "word-frame-mask/1"
#: 位流构造的人读记录，供训练链路与审计核对。
BITSTREAM_RECORD = {
    "protocol": BITSTREAM_PROTOCOL,
    "seed_width": 64,
    "context_hash": "sha256(context_string)[:8] little-endian -> splitmix64",
    "identity_mixing": "vectorized splitmix64 over (context_key xor utterance_hash, "
                       "frame, channel_broadcast_sentinel)",
    "uniform": "(z >> 11) / 2**53",
    "bernoulli_rule": "keep iff uniform < 1-p; p=0 forced keep; p=1 forced drop",
    "slot_rule": "rank by (score_u64, canonical_index) ascending, take first k",
    "replay_key": "seed + training_step + plan_version + mode + axes + group + nonce",
    "attempt_in_bitstream": False,
    "note": "作业尝试序号只用于提交/归属；同训练步同计划版本的重演位流一致；"
            "槽位重试需显式 nonce 才更换排列。",
}

MASK64 = (1 << 64) - 1
GOLDEN64 = 0x9E3779B97F4A7C15
MIX1 = 0xBF58476D1CE4E5B9
MIX2 = 0x94D049BB133111EB
#: frame 轴广播身份在坐标混合中的通道哨兵。
CHANNEL_BROADCAST_SENTINEL = MASK64

TAG_BERNOULLI = 0x4245524E4F554C4C  # "BERNOULL"
TAG_SLOT_RANK = 0x534C4F5452414E4B  # "SLOTRANK"


def splitmix64_int(x: int) -> int:
    """标量 SplitMix64（Python 整数，自动按 64 位回绕）。"""
    x = (int(x) + GOLDEN64) & MASK64
    x = ((x ^ (x >> 30)) * MIX1) & MASK64
    x = ((x ^ (x >> 27)) * MIX2) & MASK64
    return x ^ (x >> 31)


def splitmix64_array(z: np.ndarray) -> np.ndarray:
    """向量化 SplitMix64；uint64 运算按模 2^64 回绕。"""
    z = np.asarray(z, dtype=np.uint64)
    z = z + np.uint64(GOLDEN64)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(MIX1)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(MIX2)
    return z ^ (z >> np.uint64(31))


def context_string(
    *,
    seed: int,
    step_id: object,
    plan_version: object,
    mode: str,
    axes: str,
    group: str | None,
    domain: str,
    nonce: int = 0,
) -> str:
    return "|".join(
        [
            BITSTREAM_PROTOCOL,
            f"seed={int(seed) & MASK64}",
            f"step={step_id}",
            f"plan={plan_version}",
            f"mode={mode}",
            f"axes={axes}",
            f"group={group if group is not None else '-'}",
            f"domain={domain}",
            f"nonce={int(nonce) & MASK64}",
        ]
    )


def context_key(material: str) -> int:
    digest = hashlib.sha256(material.encode("utf-8")).digest()
    return splitmix64_int(int.from_bytes(digest[:8], "little"))


def atom_u64(key: int, ids: Sequence[LogicalId], *, tag: int) -> np.ndarray:
    """按逻辑身份坐标派生每个身份的 64 位伪随机数（向量化、无物理位置依赖）。"""
    n = len(ids)
    utter = np.empty(n, dtype=np.uint64)
    frame = np.empty(n, dtype=np.uint64)
    channel = np.empty(n, dtype=np.uint64)
    for i, ident in enumerate(ids):
        utter[i] = np.uint64(utterance_hash(ident.utterance) & MASK64)
        frame[i] = np.uint64(int(ident.frame) & MASK64)
        channel[i] = np.uint64(
            CHANNEL_BROADCAST_SENTINEL if ident.channel < 0 else int(ident.channel) & MASK64
        )
    k = np.uint64(int(key) & MASK64)
    z = splitmix64_array(k ^ utter)
    z = splitmix64_array(z + frame * np.uint64(GOLDEN64) + np.uint64(tag & MASK64))
    z = splitmix64_array(
        z ^ (channel * np.uint64(MIX1) + frame * np.uint64(MIX2) + np.uint64(tag & MASK64))
    )
    z = splitmix64_array(z + (frame ^ channel) * np.uint64(MIX2))
    return z


def atom_uniforms(key: int, ids: Sequence[LogicalId]) -> np.ndarray:
    """伯努利比较用的 [0,1) 均匀量。"""
    z = atom_u64(key, ids, tag=TAG_BERNOULLI)
    return (z >> np.uint64(11)).astype(np.float64) * (1.0 / float(1 << 53))


def slot_scores(key: int, ids: Sequence[LogicalId]) -> np.ndarray:
    """槽位无放回抽样的排序分（越小越先被选中）。"""
    return atom_u64(key, ids, tag=TAG_SLOT_RANK)


def ranked_indices(scores: np.ndarray) -> np.ndarray:
    """按 ``(score, 规范序号)`` 升序的身份下标；同分由规范序号打破。"""
    n = scores.shape[0]
    canonical = np.arange(n, dtype=np.int64)
    return np.lexsort((canonical, scores))


@dataclass(frozen=True)
class WorkspaceConfig:
    """设备块张量工作区配置（来自采集协议 ``rows_per_block``/``workspace_bytes``）。

    ``rows_per_block`` 限制每次处理的行数；``workspace_bytes`` 是块内临时张量
    与 PRF  scratch 的估算字节上限。规划器在单元素都超限时仍会给出最小块
    （无法再切），并在 :meth:`Block.estimated_bytes` 中如实反映。
    """

    rows_per_block: int = 2
    workspace_bytes: int = 240

    def __post_init__(self) -> None:
        if self.rows_per_block <= 0:
            raise ValueError("rows_per_block 必须为正整数")
        if self.workspace_bytes <= 0:
            raise ValueError("workspace_bytes 必须为正整数")


@dataclass(frozen=True)
class Block:
    row_start: int
    row_end: int
    col_start: int
    col_end: int

    @property
    def nrows(self) -> int:
        return self.row_end - self.row_start

    @property
    def ncols(self) -> int:
        return self.col_end - self.col_start

    def estimated_bytes(self, itemsize: int, axes: str) -> int:
        """估算该块的瞬时工作区字节：张量/掩码块 + 每身份 PRF scratch。"""
        cells = self.nrows * self.ncols
        tensor_and_mask = cells * (int(itemsize) + 1)  # 输入/输出块视图外的掩码字节
        atoms = self.nrows if axes == "frame" else cells
        prf_scratch = atoms * 24  # uint64 混合数组 + float64 均匀量 + 决策数组
        return tensor_and_mask + prf_scratch


def plan_blocks(
    shape: tuple[int, int],
    dtype: np.dtype | type,
    config: WorkspaceConfig,
    axes: str = "frame",
) -> list[Block]:
    """把 ``(rows, cols)`` 张量切成受配置约束的设备块。

    行块先按 ``rows_per_block`` 切；列宽在满足估算工作区不超过
    ``workspace_bytes`` 的前提下尽量取满。
    """
    rows, cols = shape
    itemsize = np.dtype(dtype).itemsize
    if rows <= 0 or cols <= 0:
        return []
    blocks: list[Block] = []
    for r0 in range(0, rows, config.rows_per_block):
        r1 = min(r0 + config.rows_per_block, rows)
        nr = r1 - r0
        # 至少能放下一个列；贪心求最大列宽。
        width = 1
        for candidate in range(1, cols + 1):
            trial = Block(r0, r1, 0, candidate)
            if trial.estimated_bytes(itemsize, axes) <= config.workspace_bytes:
                width = candidate
            else:
                break
        cw = max(1, width)
        for c0 in range(0, cols, cw):
            c1 = min(c0 + cw, cols)
            blocks.append(Block(r0, r1, c0, c1))
    return blocks


def decide_bernoulli(uniform: np.ndarray, retention: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """按显式边界语义给出 ``(keep, gain)``，与位流版本绑定。

    * ``q == 1``（p=0）：强制保留，gain=1；
    * ``q == 0``（p=1）：强制丢弃，gain=0（输出恒零，不做除零）；
    * ``0 < q < 1``：``u < q`` 保留，保留位 gain=1/q。
    """
    q = np.asarray(retention, dtype=np.float64)
    u = np.asarray(uniform, dtype=np.float64)
    n = q.shape[0]
    keep = np.zeros(n, dtype=bool)
    gain = np.zeros(n, dtype=np.float64)
    keep[q >= 1.0] = True
    gain[q >= 1.0] = 1.0
    interior = (q > 0.0) & (q < 1.0)
    if np.any(interior):
        ki = u[interior] < q[interior]
        keep[interior] = ki
        gain[interior] = np.where(ki, 1.0 / q[interior], 0.0)
    return keep, gain
