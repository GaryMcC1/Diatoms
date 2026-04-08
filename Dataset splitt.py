from pathlib import Path
import random
import shutil

# Reproducibility
random.seed(42)

# Paths
source_dir = Path("Diatoms-Dataset-52/train")
images_dir = source_dir / "images"
labels_dir = source_dir / "labels"

# Output folders (MATCH YAML)
output_base = Path(".")

# Ratios
train_ratio = 0.5
val_ratio = 0.25
test_ratio = 0.25

# Image formats
image_extensions = [".jpg", ".jpeg", ".png"]

# Get all images
image_files = [
    f for f in images_dir.iterdir()
    if f.suffix.lower() in image_extensions
]

# Shuffle
random.shuffle(image_files)

# Split sizes
total = len(image_files)
train_size = int(total * train_ratio)
val_size = int(total * val_ratio)

# Split
train_files = image_files[:train_size]
val_files = image_files[train_size:train_size + val_size]
test_files = image_files[train_size + val_size:]

splits = {
    "train": train_files,
    "valid": val_files,  # IMPORTANT: matches YAML
    "test": test_files
}

# Copy files
for split_name, files in splits.items():
    img_out = output_base / split_name / "images"
    lbl_out = output_base / split_name / "labels"

    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    for img_path in files:
        label_path = labels_dir / f"{img_path.stem}.txt"

        shutil.copy2(img_path, img_out / img_path.name)

        if label_path.exists():
            shutil.copy2(label_path, lbl_out / label_path.name)

print(f"Total: {total}")
print(f"Train: {len(train_files)}")
print(f"Valid: {len(val_files)}")
print(f"Test: {len(test_files)}")
print("Done!")