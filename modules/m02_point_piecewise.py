"""Module 2: biến đổi điểm, cắt cường độ và tạo mặt nạ ROI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray


_POINT_OPERATIONS = ("negative", "log", "gamma", "stretch")
_OPERATIONS = (*_POINT_OPERATIONS, "slice1", "slice2")
_BASELINE_METRICS = (
    "mean",
    "variance",
    "entropy_bits",
    "sharpness_gradient_mean",
)


def _validate_gray(gray: NDArray[np.uint8]) -> None:
    if gray.ndim != 2 or gray.size == 0:
        raise ValueError("Ảnh đầu vào phải là ma trận xám 2D không rỗng.")
    if gray.dtype != np.uint8:
        raise TypeError(f"Ảnh đầu vào phải có dtype uint8, nhận {gray.dtype}.")


def _validate_intensity_range(low: int, high: int) -> None:
    if not 0 <= low <= high <= 255:
        raise ValueError("Ngưỡng cường độ phải thỏa 0 <= A <= B <= 255.")


def build_lut(operation: str, gamma: float = 1.0) -> NDArray[np.uint8]:
    """Tạo LUT 256 mức bằng NumPy cho âm bản, Log hoặc Gamma."""
    levels = np.arange(256, dtype=np.float64)

    if operation == "negative":
        transformed = 255.0 - levels
    elif operation == "log":
        # Chuẩn hóa để mức 255 đầu vào vẫn cho mức 255 đầu ra.
        transformed = 255.0 * np.log1p(levels) / np.log1p(255.0)
    elif operation == "gamma":
        if not np.isfinite(gamma) or gamma <= 0:
            raise ValueError("Gamma phải là số hữu hạn lớn hơn 0.")
        transformed = 255.0 * np.power(levels / 255.0, gamma)
    else:
        raise ValueError(
            f"Phép biến đổi LUT không hỗ trợ {operation!r}; "
            f"chọn một trong {('negative', 'log', 'gamma')}."
        )

    return np.rint(np.clip(transformed, 0, 255)).astype(np.uint8)


def contrast_stretch(
    gray: NDArray[np.uint8],
    low_percentile: float = 2.0,
    high_percentile: float = 98.0,
) -> NDArray[np.uint8]:
    """Kéo dãn phân vị [2%, 98%] về [0, 255] bằng LUT NumPy."""
    _validate_gray(gray)
    if not (
        np.isfinite(low_percentile)
        and np.isfinite(high_percentile)
        and 0 <= low_percentile < high_percentile <= 100
    ):
        raise ValueError("Phân vị phải thỏa 0 <= thấp < cao <= 100.")

    low, high = np.percentile(
        gray.astype(np.float64), [low_percentile, high_percentile]
    )
    if high <= low:
        # Ảnh hằng không có khoảng tương phản để kéo dãn; giữ nguyên ảnh.
        return gray.copy()

    levels = np.arange(256, dtype=np.float64)
    lut = np.rint(
        np.clip((levels - low) * 255.0 / (high - low), 0, 255)
    ).astype(np.uint8)
    return lut[gray]


def apply_point_transform(
    gray: NDArray[np.uint8],
    operation: str,
    gamma: float = 1.0,
    low_percentile: float = 2.0,
    high_percentile: float = 98.0,
) -> NDArray[np.uint8]:
    """Áp dụng một phép biến đổi điểm; Gamma/Log/âm bản tra LUT NumPy."""
    _validate_gray(gray)
    if operation == "stretch":
        return contrast_stretch(gray, low_percentile, high_percentile)
    if operation not in _POINT_OPERATIONS:
        raise ValueError(
            f"Phép biến đổi không hợp lệ: {operation!r}. "
            f"Chọn một trong {_POINT_OPERATIONS}."
        )
    return build_lut(operation, gamma)[gray]


def intensity_slice(
    gray: NDArray[np.uint8],
    low: int,
    high: int,
    mode: str = "type1",
) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    """Cắt mức xám [A, B]; trả ảnh sau cắt và mask ROI giá trị 0/255.

    Type 1: ngoài [A, B] thành 0.
    Type 2: giữ nền ngoài [A, B], chỉ nâng vùng chọn lên 255.
    """
    _validate_gray(gray)
    _validate_intensity_range(low, high)
    if mode not in ("type1", "type2"):
        raise ValueError("mode phải là 'type1' hoặc 'type2'.")

    selected = (gray >= low) & (gray <= high)
    mask = np.where(selected, 255, 0).astype(np.uint8)
    if mode == "type1":
        return mask.copy(), mask

    sliced = gray.copy()
    sliced[selected] = 255
    return sliced, mask


def make_roi_mask(
    gray: NDArray[np.uint8], low: int, high: int
) -> NDArray[np.uint8]:
    """Tạo mask ROI nhị phân, chọn pixel có cường độ thuộc [A, B]."""
    _validate_gray(gray)
    _validate_intensity_range(low, high)
    selected = (gray >= low) & (gray <= high)
    return np.where(selected, 255, 0).astype(np.uint8)


def roi_area_percent(mask: NDArray[np.uint8]) -> float:
    """Tính phần trăm ROI từ mask nhị phân."""
    if mask.ndim != 2 or mask.size == 0:
        raise ValueError("Mask ROI phải là ma trận 2D không rỗng.")
    if mask.dtype != np.uint8 or not np.isin(mask, (0, 255)).all():
        raise ValueError("Mask ROI phải có dtype uint8 và chỉ chứa 0 hoặc 255.")
    return float(np.count_nonzero(mask) * 100.0 / mask.size)


def process_image(
    gray: NDArray[np.uint8],
    operation: str = "stretch",
    gamma: float = 1.0,
    roi_low: int = 100,
    roi_high: int = 200,
    low_percentile: float = 2.0,
    high_percentile: float = 98.0,
) -> tuple[NDArray[np.uint8], NDArray[np.uint8], float]:
    """Tạo ảnh đã biến đổi, mask ROI và tỷ lệ diện tích ROI.

    Với phép cắt Type 1/2, A/B áp dụng trên ảnh xám gốc. Với các phép còn
    lại, A/B áp dụng trên ảnh sau biến đổi để tiện Live Tuning.
    """
    _validate_gray(gray)
    _validate_intensity_range(roi_low, roi_high)

    if operation == "slice1":
        photo, mask = intensity_slice(gray, roi_low, roi_high, "type1")
    elif operation == "slice2":
        photo, mask = intensity_slice(gray, roi_low, roi_high, "type2")
    elif operation in _POINT_OPERATIONS:
        photo = apply_point_transform(
            gray,
            operation,
            gamma=gamma,
            low_percentile=low_percentile,
            high_percentile=high_percentile,
        )
        mask = make_roi_mask(photo, roi_low, roi_high)
    else:
        raise ValueError(f"Phép biến đổi không hợp lệ: {operation!r}.")

    return photo, mask, roi_area_percent(mask)


def load_module1_outputs(
    image_path: str | Path, baseline_path: str | Path
) -> tuple[NDArray[np.uint8], dict[str, Any]]:
    """Đọc và kiểm tra 01_gray.npy cùng qa_baseline.json của Module 1."""
    gray = np.load(image_path, allow_pickle=False)
    _validate_gray(gray)

    with Path(baseline_path).open("r", encoding="utf-8") as file:
        baseline = json.load(file)
    if not isinstance(baseline, dict):
        raise ValueError("qa_baseline.json phải chứa một JSON object.")
    if baseline.get("image_shape") != [int(gray.shape[0]), int(gray.shape[1])]:
        raise ValueError("Kích thước ảnh không khớp qa_baseline.json.")
    if baseline.get("image_dtype") != "uint8":
        raise ValueError("qa_baseline.json không khai báo ảnh uint8.")
    metrics = baseline.get("metrics")
    if not isinstance(metrics, dict) or any(
        name not in metrics for name in _BASELINE_METRICS
    ):
        raise ValueError("qa_baseline.json thiếu một hoặc nhiều chỉ số Module 1.")
    return gray, baseline


def save_outputs(
    photo: NDArray[np.uint8],
    mask: NDArray[np.uint8],
    output_dir: str | Path,
) -> None:
    """Ghi hai artifact Module 2 theo đúng tên trong đề cương."""
    _validate_gray(photo)
    _validate_gray(mask)
    if photo.shape != mask.shape:
        raise ValueError("Ảnh kết quả và mask ROI phải cùng kích thước.")
    roi_area_percent(mask)

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / "02_photo.npy", photo)
    if not cv2.imwrite(str(directory / "02_roi_mask.png"), mask):
        raise OSError(f"Không ghi được mask ROI vào {directory}.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Hiệu chỉnh ảnh xám và tạo mặt nạ ROI theo khoảng cường độ."
    )
    parser.add_argument("--input", default="outputs/01_gray.npy")
    parser.add_argument("--baseline", default="outputs/qa_baseline.json")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--operation", choices=_OPERATIONS, default="stretch")
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--roi-low", type=int, default=100, metavar="A")
    parser.add_argument("--roi-high", type=int, default=200, metavar="B")
    parser.add_argument("--low-percentile", type=float, default=2.0)
    parser.add_argument("--high-percentile", type=float, default=98.0)
    args = parser.parse_args()

    gray, baseline = load_module1_outputs(args.input, args.baseline)
    photo, mask, area = process_image(
        gray,
        operation=args.operation,
        gamma=args.gamma,
        roi_low=args.roi_low,
        roi_high=args.roi_high,
        low_percentile=args.low_percentile,
        high_percentile=args.high_percentile,
    )
    save_outputs(photo, mask, args.output_dir)
    print(
        json.dumps(
            {
                "source_file": baseline.get("source_file"),
                "operation": args.operation,
                "gamma": args.gamma,
                "roi_intensity_range": [args.roi_low, args.roi_high],
                "roi_area_percent": area,
                "output_files": ["02_photo.npy", "02_roi_mask.png"],
            },
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
