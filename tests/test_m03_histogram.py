from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from modules.m03_histogram import (
    clahe_equalization,
    equalize_histogram,
    load_inputs,
    local_histogram_equalization,
    match_histogram,
    normalize_histogram,
    save_output,
)


class HistogramTests(unittest.TestCase):
    def test_equalization_matches_hand_calculated_cdf(self) -> None:
        gray = np.array([[0, 0, 1, 1]], dtype=np.uint8)

        equalized = equalize_histogram(gray)

        np.testing.assert_array_equal(
            equalized, np.array([[0, 0, 255, 255]], dtype=np.uint8)
        )

    def test_histogram_matching_maps_source_cdf_to_reference_cdf(self) -> None:
        source = np.array([[0, 0, 255, 255]], dtype=np.uint8)
        reference = np.array([[50, 100, 150, 200]], dtype=np.uint8)

        matched = match_histogram(source, reference)

        np.testing.assert_array_equal(
            matched, np.array([[100, 100, 200, 200]], dtype=np.uint8)
        )

    def test_local_histogram_equalization_works_per_tile(self) -> None:
        gray = np.array(
            [[0, 0, 10, 10], [1, 1, 20, 20]], dtype=np.uint8
        )

        result = local_histogram_equalization(gray, tile_rows=1, tile_cols=2)

        np.testing.assert_array_equal(
            result,
            np.array([[0, 0, 0, 0], [255, 255, 255, 255]], dtype=np.uint8),
        )

    def test_clahe_preserves_shape_and_uint8_dtype(self) -> None:
        gray = np.arange(64, dtype=np.uint8).reshape(8, 8)

        result = clahe_equalization(gray, tile_rows=2, tile_cols=2)

        self.assertEqual(result.shape, gray.shape)
        self.assertEqual(result.dtype, np.uint8)

    def test_module3_input_and_output_file_contract(self) -> None:
        source = np.array([[0, 0, 255, 255]], dtype=np.uint8)
        reference = np.array([[50, 100, 150, 200]], dtype=np.uint8)

        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            input_path = root / "02_photo.npy"
            reference_path = root / "golden_ref.png"
            np.save(input_path, source)
            self.assertTrue(cv2.imwrite(str(reference_path), reference))

            loaded_source, loaded_reference = load_inputs(
                input_path, reference_path
            )
            result = normalize_histogram(
                loaded_source,
                loaded_reference,
                global_method="match",
                local_method="tiles",
                tile_rows=1,
                tile_cols=2,
            )
            save_output(result, root / "outputs")

            output_path = root / "outputs" / "03_norm_local.npy"
            saved = np.load(output_path, allow_pickle=False)

        self.assertEqual(saved.shape, source.shape)
        self.assertEqual(saved.dtype, np.uint8)


if __name__ == "__main__":
    unittest.main()
