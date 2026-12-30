"""Unit tests for automatic multimodal detection (no GPU / no optional media libs required)."""

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from mymodel.multimodal import detect_modality, scan_multimodal_dir


class MultimodalDetectionTests(unittest.TestCase):
    def test_detect_modality_by_extension(self):
        self.assertEqual(detect_modality("data/train.jsonl"), "text")
        self.assertEqual(detect_modality("img/cat.PNG"), "image")
        self.assertEqual(detect_modality("vid/clip.mp4"), "video")
        self.assertEqual(detect_modality("aud/voice.wav"), "audio")
        self.assertEqual(detect_modality("mesh/chair.glb"), "3d")
        self.assertEqual(detect_modality("file.unknown_ext"), "unknown")

    def test_scan_multimodal_dir_groups_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("a.jsonl", "b.jpg", "c.mp4", "d.wav", "e.obj", "ignore.xyz"):
                (root / name).write_text("", encoding="utf-8")
            grouped = scan_multimodal_dir(root)
            self.assertEqual(set(grouped.keys()), {"text", "image", "video", "audio", "3d"})
            self.assertEqual(len(grouped["3d"]), 1)


if __name__ == "__main__":
    unittest.main()
