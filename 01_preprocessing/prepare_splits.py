import re
from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

# 7 retained foliar classes (excludes Bacterial Wilt)
RETAINED_CLASSES = [
    "Healthy",
    "Cercospora_Leaf_Spot",
    "Bacterial_Leaf_Spot",
    "Bacterial_Blight",
    "Powdery_Mildew",
    "Mosaic_Virus",
    "Little_Leaf",
]



VALID_EXTS = {".jpg", ".jpeg", ".png"}


def extract_root_id(filename: str) -> str:
    """
    Extracts the base/root identifier before augmentation or variant suffixes
    (e.g., 'IMG_0012_aug1.jpg' -> 'IMG_0012').
    """
    stem = Path(filename).stem
    root = re.split(r"(_aug|_rot|_flip|_crop|-copy|\s\(\d+\))", stem, maxsplit=1)[0]
    return root


def build_dataset_index(data_dir: str) -> pd.DataFrame:
    records = []
    data_path = Path(data_dir)

    for class_name in RETAINED_CLASSES:
        class_dir = data_path / class_name
        if not class_dir.exists():
            print(f"[WARNING] Missing folder: {class_dir}")
            continue

        for file_path in sorted(class_dir.iterdir()):
            if file_path.name.startswith(".") or file_path.suffix.lower() not in VALID_EXTS:
                continue

            records.append({
                "filepath": str(file_path.as_posix()),
                "label": class_name,
                "root_id": f"{class_name}__{extract_root_id(file_path.name)}",
            })

    df = pd.DataFrame(records)
    print(f"Total retained images: {len(df)}")
    print(df["label"].value_counts())
    return df


def create_stratified_group_splits(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """
    Creates a ~70% train / 15% val / 15% test split with zero root_id overlap.
    Uses 20 folds: 14 train (70%), 3 val (15%), 3 test (15%).
    """
    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=seed)
    df = df.copy()
    df["fold"] = -1

    for fold_idx, (_, val_idx) in enumerate(sgkf.split(df, df["label"], df["root_id"])):
        df.loc[val_idx, "fold"] = fold_idx

    def assign_split(fold: int) -> str:
        if fold < 14:
            return "train"
        elif fold < 17:
            return "val"
        return "test"

    df["split"] = df["fold"].apply(assign_split)

    # Leakage sanity check
    train_roots = set(df[df["split"] == "train"]["root_id"])
    val_roots = set(df[df["split"] == "val"]["root_id"])
    test_roots = set(df[df["split"] == "test"]["root_id"])
    assert train_roots.isdisjoint(val_roots), "Leakage detected between train and val!"
    assert train_roots.isdisjoint(test_roots), "Leakage detected between train and test!"
    assert val_roots.isdisjoint(test_roots), "Leakage detected between val and test!"

    return df.drop(columns=["fold"])


if __name__ == "__main__":
    DATA_DIR = "data/Raw_Dataset"
    OUT_CSV = "01_preprocessing/splits.csv"

    df = build_dataset_index(DATA_DIR)
    df_splits = create_stratified_group_splits(df, seed=42)
    df_splits.to_csv(OUT_CSV, index=False)

    print("\nSplit distribution:")
    print(pd.crosstab(df_splits["label"], df_splits["split"], margins=True))
    print(f"\nSaved leakage-free splits to {OUT_CSV}")
