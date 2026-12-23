"""Module 1: đọc ảnh xám 8-bit và lập đường chuẩn chất lượng ảnh."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class QualityThresholds:
    """Ngưỡng chẩn đoán ban đầu; cần hiệu chỉnh theo bộ ảnh vải của nhóm."""

    dark_mean_below: float = 50.0
    bright_mean_above: float = 205.0
    low_contrast_std_below: float = 25.0
    low_entropy_bits_below: float = 2.0
    blurry_gradient_below: float = 8.0

    def __post_init__(self) -> None:
        if not 0 <= self.dark_mean_below < self.bright_mean_above <= 255:
            raise ValueError("Ngưỡng độ sáng phải thỏa 0 <= tối < sáng <= 255.")
        if self.low_contrast_std_below < 0:
            raise ValueError("Ngưỡng độ lệch chuẩn không được âm.")
        if not 0 <= self.low_entropy_bits_below <= 8:
            raise ValueError("Ngưỡng entropy phải nằm trong [0, 8] bit.")
        if self.blurry_gradient_below < 0:
            raise ValueError("Ngưỡng G không được âm.")


def read_grayscale_image(image_path: str | Path) -> NDArray[np.uint8]:
    """Đọc ảnh thành ma trận xám 8-bit, shape (H, W), giá trị [0, 255]."""
    path = Path(image_path)
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Không đọc được ảnh đầu vào: {path}")
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError(
            f"Ảnh xám cần có shape (H, W), dtype uint8; nhận "
            f"shape={gray.shape}, dtype={gray.dtype}."
        )
    return gray


def calculate_quality_metrics(gray: NDArray[np.uint8]) -> dict[str, float]:
    """Tự tính μ, σ², entropy E (bit/pixel) và G bằng NumPy."""
    if gray.ndim != 2 or gray.size == 0:
        raise ValueError("Ảnh xám phải là ma trận 2D không rỗng.")
    if gray.dtype != np.uint8:
        raise TypeError(f"Ảnh xám phải có dtype uint8, nhận {gray.dtype}.")

    # Dùng float64 để phép trừ/bình phương không tràn như khi tính trên uint8.
    pixels = gray.astype(np.float64)
    mean = float(np.mean(pixels))
    variance = float(np.mean((pixels - mean) ** 2))  # Phương sai tổng thể σ².

    # Histogram 256 mức xám; bỏ các mức có xác suất 0 trước khi tính -Σ p log₂(p).
    counts = np.bincount(gray.ravel(), minlength=256)
    probabilities = counts[counts > 0] / gray.size
    entropy = float(-np.sum(probabilities * np.log2(probabilities)))

    # Đề cương không quy định công thức G: dùng trung bình |Δ| giữa các
    # pixel kề ngang/dọc, tính trực tiếp để dễ đối chiếu bằng tay.
    horizontal = np.abs(np.diff(pixels, axis=1))
    vertical = np.abs(np.diff(pixels, axis=0))
    difference_count = horizontal.size + vertical.size
    gradient = (
        float((np.sum(horizontal) + np.sum(vertical)) / difference_count)
        if difference_count
        else 0.0
    )

    return {
        "mean": mean,
        "variance": variance,
        "entropy_bits": entropy,
        "sharpness_gradient_mean": gradient,
    }


def diagnose_quality(
    metrics: dict[str, float],
    thresholds: QualityThresholds = QualityThresholds(),
) -> list[str]:
    """Gán nhãn theo ngưỡng; các nhãn là cảnh báo heuristic, không phải kết luận."""
    labels: list[str] = []
    if metrics["mean"] < thresholds.dark_mean_below:
        labels.append("too_dark")
    if metrics["mean"] > thresholds.bright_mean_above:
        labels.append("too_bright")
    if metrics["variance"] < thresholds.low_contrast_std_below**2:
        labels.append("low_contrast")
    if metrics["entropy_bits"] < thresholds.low_entropy_bits_below:
        labels.append("low_information")
    if metrics["sharpness_gradient_mean"] < thresholds.blurry_gradient_below:
        labels.append("possibly_blurred")
    return labels or ["no_issue_by_thresholds"]


def analyze_image(
    gray: NDArray[np.uint8],
    source_file: str,
    thresholds: QualityThresholds = QualityThresholds(),
) -> dict[str, Any]:
    """Tạo báo cáo đường chuẩn JSON cho các module phía sau."""
    metrics = calculate_quality_metrics(gray)
    return {
        "schema_version": 1,
        "source_file": source_file,
        "image_shape": [int(gray.shape[0]), int(gray.shape[1])],
        "image_dtype": str(gray.dtype),
        "metrics": metrics,
        "labels": diagnose_quality(metrics, thresholds),
        "thresholds": asdict(thresholds),
    }


def save_outputs(
    gray: NDArray[np.uint8], report: dict[str, Any], output_dir: str | Path
) -> None:
    """Ghi đúng hai artifact Module 1 đã quy định trong đề cương."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / "01_gray.npy", gray)
    with (directory / "qa_baseline.json").open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chẩn đoán chất lượng ảnh đầu vào.")
    parser.add_argument("--input", default="data/raw/raw_img.jpg")
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()

    gray = read_grayscale_image(args.input)
    report = analyze_image(gray, Path(args.input).name)
    save_outputs(gray, report, args.output_dir)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
