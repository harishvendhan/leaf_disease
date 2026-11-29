"""
Dataset Inspection Script
Multi-Class Classification of Plant Leaf Diseases Using Feature Fusion of DCNN and LBP

This script inspects the raw dataset folder (dataset/raw), verifies the target crops
(Apple, Grape, Tomato) across their 18 classes, counts valid images, detects empty folders
and unsupported file types, and ignores excluded crops (e.g., Squash).
Strictly read-only: does not modify, move, or delete any dataset files.
"""

from pathlib import Path
from typing import Dict, List, Set, Tuple

# Supported crops and their exact expected classes (18 classes total)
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

# Standard supported image extensions
VALID_IMAGE_EXTENSIONS: Set[str] = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"
}


def inspect_dataset(raw_dir_path: str = "dataset/raw") -> None:
    raw_dir = Path(raw_dir_path)

    print("=" * 80)
    print("PLANT LEAF DISEASE DATASET INSPECTION REPORT")
    print("Project: Multi-Class Classification Using DCNN + LBP Feature Fusion")
    print("=" * 80)
    print(f"Target Directory : {raw_dir.resolve()}")

    if not raw_dir.exists() or not raw_dir.is_dir():
        print(f"[ERROR] Directory '{raw_dir}' does not exist or is not a directory.")
        return

    # Flatten target classes for quick lookup
    allowed_class_map = {}
    for crop, classes in TARGET_CLASSES.items():
        for cls_name in classes:
            allowed_class_map[cls_name] = crop

    # Track statistics
    crop_counts: Dict[str, Dict[str, int]] = {crop: {cls_name: 0 for cls_name in classes} for crop, classes in TARGET_CLASSES.items()}
    ignored_folders: Dict[str, int] = {}
    empty_folders: List[str] = []
    unsupported_files: List[Tuple[str, str]] = []  # (folder, filename)

    subdirs = sorted([d for d in raw_dir.iterdir() if d.is_dir()], key=lambda x: x.name)

    for folder in subdirs:
        folder_name = folder.name
        files = [f for f in folder.iterdir() if f.is_file()]

        # Check for empty folder
        if not files:
            empty_folders.append(folder_name)

        if folder_name in allowed_class_map:
            crop = allowed_class_map[folder_name]
            valid_img_count = 0

            for f in files:
                ext = f.suffix.lower()
                if ext in VALID_IMAGE_EXTENSIONS:
                    valid_img_count += 1
                else:
                    unsupported_files.append((folder_name, f.name))

            crop_counts[crop][folder_name] = valid_img_count
        else:
            # Ignored crop/class (e.g. Squash or others)
            ignored_folders[folder_name] = len(files)

    # Display Breakdown
    grand_total_valid_images = 0

    print("\n" + "-" * 80)
    print(f"{'Crop':<10} | {'Class Name':<48} | {'Image Count':>12}")
    print("-" * 80)

    for crop, classes in crop_counts.items():
        crop_total = 0
        for cls_name in sorted(classes.keys()):
            count = classes[cls_name]
            crop_total += count
            print(f"{crop:<10} | {cls_name:<48} | {count:>12,}")
        print(f"{'':<10}   {'-' * 48}   {'-' * 12}")
        print(f"{'SUBTOTAL':<10} | {f'Total for {crop} ({len(classes)} classes)':<48} | {crop_total:>12,}")
        print("-" * 80)
        grand_total_valid_images += crop_total

    # Display Ignored Folders
    print("\n" + "=" * 80)
    print("EXCLUDED / IGNORED FOLDERS (E.g., Squash)")
    print("=" * 80)
    if ignored_folders:
        for folder_name, count in ignored_folders.items():
            print(f"  - [IGNORED] {folder_name:<50} : {count:,} images (excluded from study)")
    else:
        print("  None. All folders matched target classes.")

    # Quality Checks
    print("\n" + "=" * 80)
    print("DATASET INTEGRITY & QUALITY CHECKS")
    print("=" * 80)

    # 1. Missing target classes
    missing_classes = []
    found_folder_names = {d.name for d in subdirs}
    for cls_name in allowed_class_map.keys():
        if cls_name not in found_folder_names:
            missing_classes.append(cls_name)

    if missing_classes:
        print(f"  [WARNING] Missing expected target classes ({len(missing_classes)}):")
        for mc in missing_classes:
            print(f"    * {mc}")
    else:
        print("  [PASSED] All 18 expected target class folders exist.")

    # 2. Empty folders
    if empty_folders:
        print(f"  [WARNING] Empty folders found ({len(empty_folders)}):")
        for ef in empty_folders:
            print(f"    * {ef}")
    else:
        print("  [PASSED] No empty folders detected.")

    # 3. Unsupported files
    if unsupported_files:
        print(f"  [WARNING] Unsupported/non-image files found ({len(unsupported_files)}):")
        for fld, fn in unsupported_files[:10]:
            print(f"    * {fld}/{fn}")
        if len(unsupported_files) > 10:
            print(f"    * ... and {len(unsupported_files) - 10} more.")
    else:
        print("  [PASSED] All detected files have valid image extensions.")

    # Final Summary
    print("\n" + "=" * 80)
    print("DATASET SUMMARY")
    print("=" * 80)
    print(f"Target Crops           : 3 (Apple, Grape, Tomato)")
    print(f"Target Classes Found   : {len(allowed_class_map) - len(missing_classes)} / 18")
    print(f"Total Target Images    : {grand_total_valid_images:,}")
    print(f"Ignored Folders Count  : {len(ignored_folders)}")
    print(f"Total Ignored Images   : {sum(ignored_folders.values()):,}")
    print("=" * 80)


if __name__ == "__main__":
    inspect_dataset("dataset/raw")
