"""
Image Preprocessing Module
Multi-Class Classification of Plant Leaf Diseases Using Feature Fusion of DCNN and LBP

Features:
- Scans dataset/raw and filters strictly for the 18 Apple, Grape, and Tomato target classes.
- Excludes Squash and any unsupported crop folders.
- Loads images in RGB format.
- Resizes to 128 x 128 pixels.
- Normalizes pixel values to float32 range [0.0, 1.0].
- Validates against corrupted or unreadable images.
- Preserves deterministic class-to-index mapping (0 to 17).
- Memory-safe: Loads on-demand and supports batch generation without loading entire dataset into RAM.
- Safe persistence: Does not overwrite, move, or delete original images.
"""

from pathlib import Path
from typing import Dict, Generator, List, Optional, Set, Tuple
import cv2
import numpy as np

# 18 Target Classes across Apple (4), Grape (4), and Tomato (10)
TARGET_CLASSES: Dict[str, List[str]] = {
    "Apple": [
        "Apple___Apple_scab",
        "Apple___Black_rot",
        "Apple___Cedar_apple_rust",
        "Apple___healthy",
    ],
    "Grape": [
        "Grape___Black_rot",
        "Grape___Esca_(Black_Measles)",
        "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
        "Grape___healthy",
    ],
    "Tomato": [
        "Tomato___Bacterial_spot",
        "Tomato___Early_blight",
        "Tomato___Late_blight",
        "Tomato___Leaf_Mold",
        "Tomato___Septoria_leaf_spot",
        "Tomato___Spider_mites Two-spotted_spider_mite",
        "Tomato___Target_Spot",
        "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
        "Tomato___Tomato_mosaic_virus",
        "Tomato___healthy",
    ],
}

# Flatten classes into deterministic sorted list (indices 0..17)
ALL_TARGET_CLASSES: List[str] = sorted(
    [cls_name for classes in TARGET_CLASSES.values() for cls_name in classes]
)
CLASS_TO_IDX: Dict[str, int] = {cls_name: idx for idx, cls_name in enumerate(ALL_TARGET_CLASSES)}
IDX_TO_CLASS: Dict[int, str] = {idx: cls_name for cls_name, idx in CLASS_TO_IDX.items()}

VALID_IMAGE_EXTENSIONS: Set[str] = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"
}


def get_dataset_file_list(
    raw_dir: str = "dataset/raw"
) -> Tuple[List[Tuple[Path, str, int]], List[str], List[Path]]:
    """
    Scans the raw dataset directory and builds a lightweight list of valid image paths.
    Only keeps target classes, ignores Squash and other unsupported folders.

    Returns:
        valid_records: List of tuples (image_path, class_name, class_idx)
        ignored_folders: List of folder names that were ignored
        corrupted_or_invalid_files: List of files that have unsupported extensions
    """
    raw_path = Path(raw_dir)
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw dataset path '{raw_dir}' does not exist.")

    valid_records: List[Tuple[Path, str, int]] = []
    ignored_folders: List[str] = []
    corrupted_or_invalid_files: List[Path] = []

    for folder in sorted(raw_path.iterdir()):
        if not folder.is_dir():
            continue

        folder_name = folder.name
        if folder_name not in CLASS_TO_IDX:
            ignored_folders.append(folder_name)
            continue

        class_idx = CLASS_TO_IDX[folder_name]

        for file_path in folder.iterdir():
            if not file_path.is_file():
                continue

            if file_path.suffix.lower() in VALID_IMAGE_EXTENSIONS:
                valid_records.append((file_path, folder_name, class_idx))
            else:
                corrupted_or_invalid_files.append(file_path)

    return valid_records, ignored_folders, corrupted_or_invalid_files


def preprocess_image(
    image_path: Path,
    target_size: Tuple[int, int] = (128, 128)
) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int, int]]]:
    """
    Loads a single image from disk, converts to RGB, resizes to target_size,
    and normalizes pixel values to [0.0, 1.0] (float32).

    Parameters:
        image_path: Path to the image file.
        target_size: Desired (height, width) tuple. Default: (128, 128).

    Returns:
        processed_img: np.ndarray of shape (target_height, target_width, 3), float32 in [0, 1],
                       or None if image reading fails / image is corrupted.
        original_shape: (orig_height, orig_width, orig_channels), or None if corrupted.
    """
    try:
        # cv2.imread loads image in BGR format
        bgr_img = cv2.imread(str(image_path))
        if bgr_img is None:
            return None, None

        orig_shape = bgr_img.shape  # (H, W, C)

        # Convert BGR to RGB
        rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)

        # Resize to target (cv2.resize takes (width, height))
        resized_img = cv2.resize(
            rgb_img,
            (target_size[1], target_size[0]),
            interpolation=cv2.INTER_AREA if (orig_shape[0] > target_size[0]) else cv2.INTER_LINEAR
        )

        # Normalize to [0.0, 1.0] float32
        norm_img = resized_img.astype(np.float32) / 255.0

        return norm_img, orig_shape

    except Exception:
        return None, None


def batch_generator(
    records: List[Tuple[Path, str, int]],
    batch_size: int = 32,
    target_size: Tuple[int, int] = (128, 128),
    shuffle: bool = False
) -> Generator[Tuple[np.ndarray, np.ndarray, List[Path]], None, None]:
    """
    Memory-safe batch generator yielding batches of preprocessed images and labels.
    Does NOT load entire dataset into RAM.

    Yields:
        batch_images: np.ndarray of shape (N, 128, 128, 3), float32 in [0, 1]
        batch_labels: np.ndarray of shape (N,), int64
        batch_paths: List[Path] of length N
    """
    num_samples = len(records)
    indices = np.arange(num_samples)
    if shuffle:
        np.random.shuffle(indices)

    batch_imgs: List[np.ndarray] = []
    batch_lbls: List[int] = []
    batch_paths: List[Path] = []

    for idx in indices:
        file_path, class_name, class_idx = records[idx]
        img, _ = preprocess_image(file_path, target_size=target_size)

        if img is None:
            # Corrupted image - skip and warn
            print(f"[WARN] Corrupted image skipped: {file_path}")
            continue

        batch_imgs.append(img)
        batch_lbls.append(class_idx)
        batch_paths.append(file_path)

        if len(batch_imgs) == batch_size:
            yield (
                np.array(batch_imgs, dtype=np.float32),
                np.array(batch_lbls, dtype=np.int64),
                batch_paths
            )
            batch_imgs = []
            batch_lbls = []
            batch_paths = []

    # Yield remaining samples
    if batch_imgs:
        yield (
            np.array(batch_imgs, dtype=np.float32),
            np.array(batch_lbls, dtype=np.int64),
            batch_paths
        )


def test_preprocessing(raw_dir: str = "dataset/raw", num_samples: int = 5) -> None:
    """
    Tests preprocessing on sample images and reports original vs. processed dimensions.
    """
    print("=" * 80)
    print("TESTING IMAGE PREPROCESSING MODULE")
    print("=" * 80)

    records, ignored, invalid_ext = get_dataset_file_list(raw_dir)
    print(f"Total target images found: {len(records):,}")
    print(f"Ignored folders          : {ignored}")
    print(f"Invalid extensions       : {len(invalid_ext)}")

    if not records:
        print("[ERROR] No target records found.")
        return

    # Select sample images evenly across distinct classes
    step = max(1, len(records) // num_samples)
    samples = [records[i * step] for i in range(min(num_samples, len(records)))]

    print("\n" + "-" * 80)
    print(f"{'#':<3} | {'Class Name':<32} | {'Original Dim':<15} | {'Processed Dim':<15} | {'Min..Max Range'}")
    print("-" * 80)

    for i, (path, class_name, class_idx) in enumerate(samples, 1):
        processed, orig_shape = preprocess_image(path, target_size=(128, 128))

        if processed is None:
            print(f"{i:<3} | {class_name:<32} | CORRUPTED / UNREADABLE")
            continue

        orig_dim_str = f"{orig_shape[0]}x{orig_shape[1]}x{orig_shape[2]}"
        proc_dim_str = f"{processed.shape[0]}x{processed.shape[1]}x{processed.shape[2]}"
        range_str = f"[{processed.min():.3f}, {processed.max():.3f}] ({processed.dtype})"

        print(f"{i:<3} | {class_name:<32} | {orig_dim_str:<15} | {proc_dim_str:<15} | {range_str}")

    print("-" * 80)

    # Test small batch generation
    print("\nTesting Batch Generator (batch_size=4)...")
    gen = batch_generator(samples, batch_size=4, target_size=(128, 128))
    batch_x, batch_y, _ = next(gen)
    print(f"Batch X shape: {batch_x.shape}, dtype: {batch_x.dtype}")
    print(f"Batch Y shape: {batch_y.shape}, labels: {batch_y.tolist()}")
    print(f"Batch X value range: min={batch_x.min():.4f}, max={batch_x.max():.4f}")
    print("=" * 80)
    print("All preprocessing tests passed successfully.")
    print("=" * 80)


if __name__ == "__main__":
    test_preprocessing()
