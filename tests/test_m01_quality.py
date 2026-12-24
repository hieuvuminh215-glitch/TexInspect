import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from modules.m01_quality import (
    analyze_image,
    calculate_quality_metrics,
    diagnose_quality,
    save_outputs,
)


class QualityMetricsTests(unittest.TestCase):
    def test_metrics_match_hand_calculated_two_by_two_example(self) -> None:
        # [0, 0; 0, 255]: μ=63.75, σ²=12192.1875,
        # E≈0.811278 bit/pixel, G=(255+255)/4=127.5.
        gray = np.array([[0, 0], [0, 255]], dtype=np.uint8)

        metrics = calculate_quality_metrics(gray)

        self.assertAlmostEqual(metrics["mean"], 63.75)
        self.assertAlmostEqual(metrics["variance"], 12192.1875)
        self.assertAlmostEqual(metrics["entropy_bits"], 0.8112781244591328)
        self.assertAlmostEqual(metrics["sharpness_gradient_mean"], 127.5)

    def test_uniform_image_is_flagged_as_low_information_and_soft(self) -> None:
        gray = np.full((3, 3), 100, dtype=np.uint8)

        metrics = calculate_quality_metrics(gray)

        self.assertEqual(metrics["entropy_bits"], 0.0)
        self.assertEqual(metrics["sharpness_gradient_mean"], 0.0)
        self.assertIn("low_contrast", diagnose_quality(metrics))
        self.assertIn("low_information", diagnose_quality(metrics))
        self.assertIn("possibly_blurred", diagnose_quality(metrics))

    def test_dark_and_bright_images_receive_exposure_labels(self) -> None:
        dark = np.zeros((3, 3), dtype=np.uint8)
        bright = np.full((3, 3), 255, dtype=np.uint8)

        dark_labels = diagnose_quality(calculate_quality_metrics(dark))
        bright_labels = diagnose_quality(calculate_quality_metrics(bright))

        self.assertIn("too_dark", dark_labels)
        self.assertIn("too_bright", bright_labels)

    def test_saved_artifacts_match_the_module_one_contract(self) -> None:
        gray = np.array([[10, 20], [30, 40]], dtype=np.uint8)
        report = analyze_image(gray, "raw_img.jpg")

        with TemporaryDirectory() as output_dir:
            save_outputs(gray, report, output_dir)
            output_path = Path(output_dir)
            restored = np.load(output_path / "01_gray.npy", allow_pickle=False)
            saved_report = json.loads(
                (output_path / "qa_baseline.json").read_text(encoding="utf-8")
            )

        self.assertEqual(restored.dtype, np.uint8)
        self.assertEqual(restored.shape, (2, 2))
        self.assertEqual(saved_report["source_file"], "raw_img.jpg")
        self.assertEqual(
            saved_report["metrics"]["mean"], report["metrics"]["mean"]
        )


if __name__ == "__main__":
    unittest.main()
