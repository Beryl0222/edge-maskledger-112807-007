"""核对采集端提供的样本协议。"""
import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:  # 兼容从任意 cwd / python -I 启动
    sys.path.insert(0, str(_ROOT))

import numpy

from materials import manifest, read


class CaptureTest(unittest.TestCase):
    def test_capture_examples(self):
        events = manifest()
        tensors = {name: read(name) for name in events['tensors']}
        self.assertTrue(events["frames"][1][2] < events["frames"][0][2]+events["frames"][0][3])
        self.assertTrue(events["frames"][0][4] == tensors["utt1"].shape[0])
        self.assertTrue(events["plans"][2][-1] != events["plans"][3][-1])
        self.assertTrue(events["seed"] > 2**63)
        self.assertTrue(events["slots_plans"][0][1] < events["frames"][0][3] + events["frames"][1][3] - 2 < events["slots_plans"][2][1])
