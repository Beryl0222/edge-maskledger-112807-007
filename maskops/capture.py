"""读取 ``samples/capture.json`` 离线采集协议并构造算子输入。

把采集端记录的布局列、概率计划、槽位计划、事件流与张量文件适配为
:mod:`maskops` 的数据结构；不解释算子结果（结果由 demo/测试运行算子产生）。
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DIR = ROOT / "samples"

# 复用仓库自带的 materials 读取器（含 sha256/形状核对）；保证从任意 cwd 可导入。
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:  # pragma: no cover - 取决于运行方式
    import materials  # type: ignore
except Exception:  # noqa: BLE001
    materials = None


@dataclass(frozen=True)
class FrameRow:
    utterance: str
    view: str
    first_frame: int
    valid_len: int
    rows: int
    group: str


@dataclass(frozen=True)
class SlotPlanRow:
    group: str
    k: int
    axes: str


@dataclass
class CaptureBundle:
    path: Path
    raw: dict
    seed: int
    frames: tuple[FrameRow, ...]
    plan_rows: tuple[list, ...]
    slot_plans: tuple[SlotPlanRow, ...]
    events: tuple[list, ...]
    slot_events: tuple[list, ...]
    rows_per_block: int
    workspace_bytes: int
    tensor_names: tuple[str, ...]
    tensors: dict[str, np.ndarray] = field(default_factory=dict)
    view_tensor: dict[str, str] = field(default_factory=dict)
    gradient_names: tuple[str, ...] = ()

    def frame_for_view(self, view: str) -> FrameRow:
        for row in self.frames:
            if row.view == view:
                return row
        raise KeyError(f"采集布局中没有视图 {view}")

    def tensor_for_view(self, view: str) -> np.ndarray:
        return self.tensors[self.view_tensor[view]]

    def spec_for_view(self, view: str, *, shard: str | None = None):
        from .identity import SliceSpec

        row = self.frame_for_view(view)
        tensor = self.tensor_for_view(view)
        return SliceSpec(
            utterance=row.utterance,
            view=row.view,
            first_frame=row.first_frame,
            valid_len=row.valid_len,
            rows=row.rows,
            group=row.group,
            channels=int(tensor.shape[1]),
            shard=shard,
        )


def _read_tensor(name: str) -> np.ndarray:
    if materials is not None:
        return materials.read(name)
    path = SAMPLE_DIR / f"{name}.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    return np.asarray(doc["values"], dtype=doc["dtype"])


def load_capture(path: str | Path | None = None, *, load_tensors: bool = True) -> CaptureBundle:
    cap_path = Path(path) if path is not None else SAMPLE_DIR / "capture.json"
    raw = json.loads(cap_path.read_text(encoding="utf-8"))

    frames = tuple(
        FrameRow(
            utterance=str(r[0]),
            view=str(r[1]),
            first_frame=int(r[2]),
            valid_len=int(r[3]),
            rows=int(r[4]),
            group=str(r[5]),
        )
        for r in raw["frames"]
    )
    slot_plans = tuple(
        SlotPlanRow(group=str(r[0]), k=int(r[1]), axes=str(r[2]))
        for r in raw["slots_plans"]
    )
    tensor_names = tuple(raw["tensors"])
    gradient_names = tuple(n for n in tensor_names if n.startswith("gradient"))

    bundle = CaptureBundle(
        path=cap_path,
        raw=raw,
        seed=int(raw["seed"]),
        frames=frames,
        plan_rows=tuple(list(r) for r in raw["plans"]),
        slot_plans=slot_plans,
        events=tuple(list(e) for e in raw["events"]),
        slot_events=tuple(list(e) for e in raw["slot_events"]),
        rows_per_block=int(raw["rows_per_block"]),
        workspace_bytes=int(raw["workspace_bytes"]),
        tensor_names=tensor_names,
        gradient_names=gradient_names,
    )

    if load_tensors:
        for name in tensor_names:
            bundle.tensors[name] = _read_tensor(name)
        # 视图 -> 输入张量：用填充行数 == 张量行数 匹配（gradient* 不参与）。
        input_names = [n for n in tensor_names if not n.startswith("gradient")]
        for row in frames:
            matches = [
                n for n in input_names
                if bundle.tensors[n].shape[0] == row.rows
                and bundle.tensors[n].shape[1] >= 1
            ]
            if len(matches) != 1:
                raise ValueError(
                    f"视图 {row.view} (rows={row.rows}) 无法唯一匹配输入张量: {matches}"
                )
            bundle.view_tensor[row.view] = matches[0]
    return bundle


def workspace_config(bundle: CaptureBundle):
    from .rng import WorkspaceConfig

    return WorkspaceConfig(
        rows_per_block=bundle.rows_per_block,
        workspace_bytes=bundle.workspace_bytes,
    )
