import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from modules.m02_point_piecewise import (
    apply_point_transform,
    contrast_stretch,
    intensity_slice,
    load_module1_outputs,
    process_image,
    roi_area_percent,
    save_outputs,
)


class PointTransformsTests(unittest.TestCase):
    def test_lut_transforms_match_hand_calculated_values(self) -> None:
        gray = np.array([[0, 64, 128, 255]], dtype=np.uint8)

        negative = apply_point_transform(gray, "negative")
        gamma = apply_point_transform(gray, "gamma", gamma=2.0)
        log = apply_point_transform(
            np.array([[0, 1, 255]], dtype=np.uint8), "log"
        )

        np.testing.assert_array_equal(
            negative, np.array([[255, 191, 127, 0]], dtype=np.uint8)
        )
        np.testing.assert_array_equal(
            gamma, np.array([[0, 16, 64, 255]], dtype=np.uint8)
        )
        np.testing.assert_array_equal(
            log, np.array([[0, 32, 255]], dtype=np.uint8)
        )

    def test_contrast_stretch_maps_percentile_endpoints_to_full_range(self) -> None:
        gray = np.array([[0, 100, 200]], dtype=np.uint8)

        stretched = contrast_stretch(gray, 0, 100)

        np.testing.assert_array_equal(
            stretched, np.array([[0, 128, 255]], dtype=np.uint8)
        )

    def test_constant_image_is_preserved_by_contrast_stretch(self) -> None:
        gray = np.full((2, 2), 80, dtype=np.uint8)

        stretched = contrast_stretch(gray)

        np.testing.assert_array_equal(stretched, gray)

    def test_intensity_slicing_types_and_roi_area(self) -> None:
        gray = np.array([[10, 100, 200]], dtype=np.uint8)

        type1, mask = intensity_slice(gray, 50, 150, "type1")
        type2, type2_mask = intensity_slice(gray, 50, 150, "type2")

        expected_mask = np.array([[0, 255, 0]], dtype=np.uint8)
        np.testing.assert_array_equal(type1, expected_mask)
        np.testing.assert_array_equal(mask, expected_mask)
        np.testing.assert_array_equal(
            type2, np.array([[10, 255, 200]], dtype=np.uint8)
        )
        np.testing.assert_array_equal(type2_mask, expected_mask)
        self.assertAlmostEqual(roi_area_percent(mask), 100.0 / 3.0)

    def test_module1_inputs_and_module2_saved_artifacts(self) -> None:
        gray = np.array([[0, 100], [200, 255]], dtype=np.uint8)
        baseline = {
            "schema_version": 1,
            "source_file": "sample.png",
            "image_shape": [2, 2],
            "image_dtype": "uint8",
            "metrics": {
                "mean": 138.75,
                "variance": 9567.1875,
                "entropy_bits": 2.0,
                "sharpness_gradient_mean": 118.33,
            },
        }

        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            input_path = root / "01_gray.npy"
            baseline_path = root / "qa_baseline.json"
            np.save(input_path, gray)
            baseline_path.write_text(json.dumps(baseline), encoding="utf-8")

            loaded, loaded_baseline = load_module1_outputs(
                input_path, baseline_path
            )
            photo, mask, _ = process_image(
                loaded, operation="slice1", roi_low=100, roi_high=200
            )
            save_outputs(photo, mask, root / "outputs")

            output_dir = root / "outputs"
            saved_photo = np.load(
                output_dir / "02_photo.npy", allow_pickle=False
            )
            saved_mask = cv2.imread(
                str(output_dir / "02_roi_mask.png"), cv2.IMREAD_GRAYSCALE
            )

        self.assertEqual(loaded_baseline["source_file"], "sample.png")
        self.assertEqual(saved_photo.dtype, np.uint8)
        self.assertEqual(saved_photo.shape, gray.shape)
        self.assertEqual(saved_mask.dtype, np.uint8)
        self.assertEqual(saved_mask.shape, gray.shape)
        self.assertTrue(set(np.unique(saved_mask)).issubset({0, 255}))


if __name__ == "__main__":
    unittest.main()
