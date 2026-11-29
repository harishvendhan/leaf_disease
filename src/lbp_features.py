"""
Local Binary Pattern (LBP) Feature Extraction Module
Multi-Class Classification of Plant Leaf Diseases Using Feature Fusion of DCNN and LBP

Features:
- Leverages src.preprocessing for image loading, RGB conversion, resizing, and normalization.
- Converts RGB images to grayscale for texture analysis.
- Computes uniform Local Binary Patterns using scikit-image (P=8, R=1.0).
- Calculates L1-normalized histograms (probability distribution over uniform patterns).
- Consistent feature vector size of 10 (P + 2 bins for uniform LBP with P=8).
- Single-image and batch extraction routines.
- Graceful handling of corrupted/unreadable images.
- Memory-safe operation without loading the full dataset into RAM.
- Non-destructive: Does not alter or move any dataset files.
"""

import sys
from pathlib import Path
from typing import List, Optional, Tuple, Union
import cv2
import numpy as np
from skimage.feature import local_binary_pattern

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Import preprocessing logic from existing module
from src.preprocessing import get_dataset_file_list, preprocess_image

# Default LBP Parameters
DEFAULT_P: int = 8       # Number of circularly symmetric neighbor set points
DEFAULT_R: float = 1.0   # Radius of circle
NUM_LBP_BINS: int = DEFAULT_P + 2  # 10 bins for uniform LBP with P=8


def rgb_to_grayscale(image: np.ndarray) -> np.ndarray:
    """
    Converts an RGB image (uint8 [0, 255] or float32 [0.0, 1.0]) to uint8 grayscale.
    Using uint8 avoids numerical precision warnings in skimage.feature.local_binary_pattern.

    Parameters:
        image: np.ndarray of shape (H, W, 3) or (H, W).

    Returns:
        gray: np.ndarray of shape (H, W), dtype uint8 in [0, 255].
    """
    if image.ndim == 2:
        # Already single channel
        if image.dtype != np.uint8:
            return np.clip(image * 255.0 if image.max() <= 1.0 else image, 0, 255).astype(np.uint8)
        return image

    # If image is float in [0.0, 1.0], scale to [0, 255] uint8 first
    if np.issubdtype(image.dtype, np.floating):
        uint8_img = np.clip(image * 255.0 if image.max() <= 1.0 else image, 0, 255).astype(np.uint8)
    else:
        uint8_img = image.astype(np.uint8)

    # Convert RGB to Grayscale
    gray = cv2.cvtColor(uint8_img, cv2.COLOR_RGB2GRAY)
    return gray


def compute_lbp_histogram(
    gray_image: np.ndarray,
    P: int = DEFAULT_P,
    R: float = DEFAULT_R
) -> np.ndarray:
    """
    Calculates uniform Local Binary Pattern and its normalized histogram.

    Parameters:
        gray_image: np.ndarray of shape (H, W), dtype uint8.
        P: Number of circularly symmetric neighbor set points. Default: 8.
        R: Radius of circle. Default: 1.0.

    Returns:
        hist: 1D np.ndarray of shape (P + 2,), dtype float32, normalized to sum to 1.0.
    """
    n_bins = P + 2  # For P=8, uniform LBP produces 10 output bins (0..9)

    # Compute uniform LBP
    lbp = local_binary_pattern(gray_image, P=P, R=R, method="uniform")

    # Compute histogram over the fixed range of uniform pattern bins [0, n_bins)
    hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins))

    # Normalize histogram to sum to 1.0 (L1 normalization)
    hist = hist.astype(np.float32)
    hist_sum = hist.sum()
    if hist_sum > 0:
        hist /= hist_sum

    return hist


def extract_lbp_from_image(
    image: np.ndarray,
    P: int = DEFAULT_P,
    R: float = DEFAULT_R
) -> np.ndarray:
    """
    Extracts the normalized LBP feature vector from a single preprocessed RGB image.

    Parameters:
        image: np.ndarray of shape (H, W, 3), RGB image.
        P: Number of neighbor points. Default: 8.
        R: Radius. Default: 1.0.

    Returns:
        features: 1D np.ndarray of shape (P + 2,), dtype float32, sum=1.0.
    """
    gray = rgb_to_grayscale(image)
    return compute_lbp_histogram(gray, P=P, R=R)


def extract_lbp_from_path(
    image_path: Union[str, Path],
    target_size: Tuple[int, int] = (128, 128),
    P: int = DEFAULT_P,
    R: float = DEFAULT_R
) -> Optional[np.ndarray]:
    """
    Safely reads, preprocesses, and extracts the LBP feature vector for an image file.

    Parameters:
        image_path: Path to the raw image file.
        target_size: (H, W) for preprocessing. Default: (128, 128).
        P: Number of neighbor points. Default: 8.
        R: Radius. Default: 1.0.

    Returns:
        features: 1D np.ndarray of shape (P + 2,), dtype float32,
                  or None if the image cannot be read or is corrupted.
    """
    path_obj = Path(image_path)
    processed_img, _ = preprocess_image(path_obj, target_size=target_size)
    if processed_img is None:
        return None

    return extract_lbp_from_image(processed_img, P=P, R=R)


def extract_lbp_batch(
    images: Union[np.ndarray, List[np.ndarray]],
    P: int = DEFAULT_P,
    R: float = DEFAULT_R
) -> np.ndarray:
    """
    Extracts LBP feature vectors from a batch of preprocessed RGB images.

    Parameters:
        images: np.ndarray of shape (N, H, W, 3) or List of (H, W, 3) arrays.
        P: Number of neighbor points. Default: 8.
        R: Radius. Default: 1.0.

    Returns:
        features_batch: np.ndarray of shape (N, P + 2), dtype float32.
    """
    n_samples = len(images)
    n_bins = P + 2
    features_batch = np.zeros((n_samples, n_bins), dtype=np.float32)

    for i, img in enumerate(images):
        features_batch[i] = extract_lbp_from_image(img, P=P, R=R)

    return features_batch


def test_lbp_extraction(raw_dir: str = "dataset/raw", num_samples: int = 5) -> None:
    """
    Tests LBP feature extraction on 5 sample images across different classes,
    verifying feature vector shape, dtype, and histogram normalization sum.
    """
    print("=" * 80)
    print("TESTING LOCAL BINARY PATTERN (LBP) FEATURE EXTRACTION")
    print(f"Parameters: P={DEFAULT_P}, R={DEFAULT_R}, Method='uniform', Expected Bins={NUM_LBP_BINS}")
    print("=" * 80)

    records, ignored, _ = get_dataset_file_list(raw_dir)
    print(f"Total target images available : {len(records):,}")
    print(f"Ignored crop folders          : {ignored}")

    if not records:
        print("[ERROR] No target image records found.")
        return

    # Select 5 sample images evenly across classes
    step = max(1, len(records) // num_samples)
    samples = [records[i * step] for i in range(min(num_samples, len(records)))]

    print("\n" + "-" * 80)
    print(f"{'#':<3} | {'Class Name':<32} | {'Input Dim':<11} | {'Feature Shape':<14} | {'Dtype':<8} | {'Hist Sum':<9}")
    print("-" * 80)

    preprocessed_images: List[np.ndarray] = []

    for i, (path, class_name, _) in enumerate(samples, 1):
        # Preprocess using src.preprocessing
        proc_img, _ = preprocess_image(path, target_size=(128, 128))
        if proc_img is None:
            print(f"{i:<3} | {class_name:<32} | FAILED TO READ")
            continue

        preprocessed_images.append(proc_img)

        # Extract LBP
        feat = extract_lbp_from_image(proc_img, P=DEFAULT_P, R=DEFAULT_R)

        in_dim_str = f"{proc_img.shape[0]}x{proc_img.shape[1]}"
        feat_shape_str = str(feat.shape)
        hist_sum = float(feat.sum())

        print(
            f"{i:<3} | {class_name:<32} | {in_dim_str:<11} | "
            f"{feat_shape_str:<14} | {str(feat.dtype):<8} | {hist_sum:<9.6f}"
        )

    print("-" * 80)

    # Detailed inspection of first sample feature vector
    sample_feat = extract_lbp_from_image(preprocessed_images[0], P=DEFAULT_P, R=DEFAULT_R)
    print("\nSample 1 LBP Feature Vector Values (10 bins):")
    for bin_idx, val in enumerate(sample_feat):
        print(f"  Bin {bin_idx} (Pattern value {bin_idx}): {val:.6f} ({val * 100:.2f}%)")
    print(f"  Total Sum: {sample_feat.sum():.6f}")

    # Test batch extraction
    print("\nTesting Batch Feature Extraction (extract_lbp_batch)...")
    batch_features = extract_lbp_batch(preprocessed_images, P=DEFAULT_P, R=DEFAULT_R)
    print(f"Batch Features Shape : {batch_features.shape} (Expected: ({len(preprocessed_images)}, {NUM_LBP_BINS}))")
    print(f"Batch Features Dtype : {batch_features.dtype}")
    print(f"Batch Row Sums       : {np.round(batch_features.sum(axis=1), 6).tolist()}")

    # Verify assertions
    assert batch_features.shape == (len(preprocessed_images), NUM_LBP_BINS), "Batch shape mismatch!"
    assert batch_features.dtype == np.float32, "Data type must be float32!"
    assert np.allclose(batch_features.sum(axis=1), 1.0, atol=1e-5), "All histograms must sum to 1.0!"

    print("=" * 80)
    print("[PASSED] All LBP feature extraction tests and assertions succeeded.")
    print("=" * 80)


if __name__ == "__main__":
    test_lbp_extraction()
