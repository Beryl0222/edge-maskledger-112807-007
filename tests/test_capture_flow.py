"""以 samples/capture.json 为固定标定样本的端到端场景测试。

运行 maskops.demo 的同一套走查并要求全部检查通过；另外核对采集适配层的
布局映射与 README 中记录的协议事实。
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:  # 兼容从任意 cwd / python -I 启动
    sys.path.insert(0, str(_ROOT))

import numpy as np

from maskops.capture import load_capture
from maskops.demo import run_scenario
from maskops.identity import canonical_union


class CaptureScenarioTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = load_capture()
        cls.report = run_scenario(verbose=False)

    def test_demo_scenario_all_checks_pass(self):
        failed = [c for c in self.report.checks if not c.ok]
        self.assertEqual(
            failed, [],
            msg="场景检查失败:\n" + "\n".join(f"  [FAIL] {c.name}: {c.detail}" for c in failed),
        )
        self.assertGreaterEqual(len(self.report.checks), 30)

    def test_capture_facts_match_readme_protocol(self):
        cap = self.bundle
        self.assertGreater(cap.seed, 2**63)  # 64 位大种子
        self.assertEqual(cap.rows_per_block, 2)
        self.assertEqual(cap.workspace_bytes, 240)
        # frames 列顺序：话段, 视图, 首帧逻辑号, 有效帧数, 填充行数, 组
        frames = cap.raw["frames"]
        self.assertLess(frames[1][2], frames[0][2] + frames[0][3])  # 重叠存在
        # 填充行数 == 张量行数（materials 测试也核对）
        self.assertEqual(frames[0][4], cap.tensors["utt1"].shape[0])
        self.assertEqual(frames[1][4], cap.tensors["utt2"].shape[0])
        self.assertEqual(frames[2][4], cap.tensors["other"].shape[0])
        # 视图 -> 张量映射
        self.assertEqual(cap.view_tensor["dry"], "utt1")
        self.assertEqual(cap.view_tensor["noisy"], "utt2")
        self.assertEqual(cap.view_tensor["contrast"], "other")
        # slots_plans 的关键不等式：3 < 并集 6 < 8
        pair_union = len(canonical_union(
            [cap.spec_for_view("dry"), cap.spec_for_view("noisy")], "frame"
        ))
        self.assertEqual(pair_union, frames[0][3] + frames[1][3] - 2)
        self.assertLess(cap.slot_plans[0].k, pair_union)
        self.assertLess(pair_union, cap.slot_plans[2].k)
        self.assertEqual(cap.slot_plans[1].k, 0)

    def test_conflict_plan_values_are_distinct(self):
        plans = self.bundle.plan_rows
        # plans[2] = gen2 pair 顶层 p=0.0；plans[3] = gen2 pair:noisy p=0.62
        self.assertNotEqual(plans[2][3], plans[3][3])
        self.assertEqual(plans[2][1], "pair")
        self.assertEqual(plans[3][1], "pair:noisy")

    def test_gradient_tensors_available_for_explicit_backward(self):
        self.assertIn("gradient1", self.bundle.gradient_names)
        self.assertIn("gradient2", self.bundle.gradient_names)
        self.assertEqual(self.bundle.tensors["gradient1"].shape, (6, 8))
        self.assertEqual(self.bundle.tensors["gradient2"].shape, (5, 8))
        self.assertEqual(self.bundle.tensors["gradient1"].dtype, np.float32)


if __name__ == "__main__":
    unittest.main(verbosity=2)
