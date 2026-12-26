"""Module 3: cân bằng, matching và chuẩn hóa histogram cục bộ."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray


_GLOBAL_METHODS = ("equalize", "match")
_LOCAL_METHODS = ("tiles", "clahe")


def _validate_gray(gray: NDArray[np.uint8], name: str = "Ảnh") -> None:
    if gray.ndim != 2 or gray.size == 0:
        raise ValueError(f"{name} phải là ma trận xám 2D không rỗng.")
    if gray.dtype != np.uint8:
        raise TypeError(f"{name} phải có dtype uint8, nhận {gray.dtype}.")


def equalize_histogram(gray: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Cân bằng histogram toàn ảnh bằng CDF và LUT NumPy."""
    _validate_gray(gray)

    counts = np.bincount(gray.ravel(), minlength=256)
    cdf = np.cumsum(counts)
    first_cdf = cdf[counts > 0][0]
    denominator = gray.size - first_cdf
    if denominator <= 0:
        return gray.copy()

    lut = np.rint(
        np.clip((cdf - first_cdf) * 255.0 / denominator, 0, 255)
    ).astype(np.uint8)
    return lut[gray]


def match_histogram(
    source: NDArray[np.uint8], reference: NDArray[np.uint8]
) -> NDArray[np.uint8]:
    """Ánh xạ CDF ảnh nguồn sang CDF ảnh tham chiếu bằng NumPy."""
    _validate_gray(source, "Ảnh nguồn")
    _validate_gray(reference, "Ảnh tham chiếu")

    source_counts = np.bincount(source.ravel(), minlength=256)
    reference_counts = np.bincount(reference.ravel(), minlength=256)
    source_cdf = np.cumsum(source_counts) / source.size
    reference_cdf = np.cumsum(reference_counts) / reference.size

    # Mỗi mức nguồn nhận mức tham chiếu đầu tiên có CDF không nhỏ hơn nó.
    lut = np.searchsorted(reference_cdf, source_cdf, side="left")
    lut = np.clip(lut, 0, 255).astype(np.uint8)
    return lut[source]


def local_histogram_equalization(
    gray: NDArray[np.uint8],
    tile_rows: int = 8,
    tile_cols: int = 8,
) -> NDArray[np.uint8]:
    """Cân bằng histogram NumPy riêng từng ô; thích hợp so sánh trên ảnh lớn."""
    _validate_gray(gray)
    height, width = gray.shape
    if not 1 <= tile_rows <= height or not 1 <= tile_cols <= width:
        raise ValueError("Số ô theo hàng/cột phải nằm trong kích thước ảnh.")

    row_edges = np.linspace(0, height, tile_rows + 1, dtype=int)
    col_edges = np.linspace(0, width, tile_cols + 1, dtype=int)
    result = np.empty_like(gray)

    for row in range(tile_rows):
        for col in range(tile_cols):
            y0, y1 = row_edges[row], row_edges[row + 1]
            x0, x1 = col_edges[col], col_edges[col + 1]
            tile = gray[y0:y1, x0:x1]
            result[y0:y1, x0:x1] = equalize_histogram(tile)

    return result


def clahe_equalization(
    gray: NDArray[np.uint8],
    clip_limit: float = 2.0,
    tile_rows: int = 8,
    tile_cols: int = 8,
) -> NDArray[np.uint8]:
    """Chạy CLAHE của OpenCV để đối chiếu với cân bằng NumPy theo từng ô."""
    _validate_gray(gray)
    if not np.isfinite(clip_limit) or clip_limit <= 0:
        raise ValueError("clip_limit phải là số hữu hạn lớn hơn 0.")
    if tile_rows < 1 or tile_cols < 1:
        raise ValueError("Số ô CLAHE theo hàng/cột phải lớn hơn 0.")

    clahe = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=(tile_cols, tile_rows),
    )
    return clahe.apply(gray)


def normalize_histogram(
    source: NDArray[np.uint8],
    reference: NDArray[np.uint8],
    global_method: str = "match",
    local_method: str = "clahe",
    tile_rows: int = 8,
    tile_cols: int = 8,
    clip_limit: float = 2.0,
) -> NDArray[np.uint8]:
    """Chuẩn hóa histogram toàn cục, sau đó tăng cường cục bộ."""
    _validate_gray(source, "Ảnh nguồn")
    _validate_gray(reference, "Ảnh tham chiếu")
    if global_method == "match":
        normalized = match_histogram(source, reference)
    elif global_method == "equalize":
        normalized = equalize_histogram(source)
    else:
        raise ValueError(
            f"global_method phải là một trong {_GLOBAL_METHODS}."
        )

    if local_method == "tiles":
        return local_histogram_equalization(
            normalized, tile_rows=tile_rows, tile_cols=tile_cols
        )
    if local_method == "clahe":
        return clahe_equalization(
            normalized,
            clip_limit=clip_limit,
            tile_rows=tile_rows,
            tile_cols=tile_cols,
        )
    raise ValueError(f"local_method phải là một trong {_LOCAL_METHODS}.")


def load_inputs(
    image_path: str | Path, reference_path: str | Path
) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    """Đọc 02_photo.npy và ảnh xám golden_ref.png."""
    source = np.load(image_path, allow_pickle=False)
    _validate_gray(source, "02_photo.npy")

    reference = cv2.imread(str(reference_path), cv2.IMREAD_GRAYSCALE)
    if reference is None:
        raise FileNotFoundError(f"Không đọc được ảnh tham chiếu: {reference_path}")
    _validate_gray(reference, "Ảnh tham chiếu")
    return source, reference


def save_output(image: NDArray[np.uint8], output_dir: str | Path) -> None:
    """Ghi artifact Module 3 theo đúng tên trong đề cương."""
    _validate_gray(image)
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / "03_norm_local.npy", image)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chuẩn hóa histogram theo ảnh tham chiếu và cục bộ."
    )
    parser.add_argument("--input", default="outputs/02_photo.npy")
    parser.add_argument("--reference", default="data/golden_ref.png")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument(
        "--global-method", choices=_GLOBAL_METHODS, default="match"
    )
    parser.add_argument(
        "--local-method", choices=_LOCAL_METHODS, default="clahe"
    )
    parser.add_argument("--tile-rows", type=int, default=8)
    parser.add_argument("--tile-cols", type=int, default=8)
    parser.add_argument("--clip-limit", type=float, default=2.0)
    args = parser.parse_args()

    source, reference = load_inputs(args.input, args.reference)
    normalized = normalize_histogram(
        source,
        reference,
        global_method=args.global_method,
        local_method=args.local_method,
        tile_rows=args.tile_rows,
        tile_cols=args.tile_cols,
        clip_limit=args.clip_limit,
    )
    save_output(normalized, args.output_dir)
    print(
        json.dumps(
            {
                "input_shape": [int(source.shape[0]), int(source.shape[1])],
                "reference_shape": [
                    int(reference.shape[0]),
                    int(reference.shape[1]),
                ],
                "global_method": args.global_method,
                "local_method": args.local_method,
                "output_file": "03_norm_local.npy",
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
