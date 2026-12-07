"""
Stage 2: Evidence-Based Deduplication & Leakage-Free Stratified Group Splitting
Outputs fixed CSV splits in data_splits/ used by ALL downstream experiments.
"""

import json
from collections import defaultdict
from pathlib import Path

import networkx as nx
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

EXP_DIR = Path("experiments")
SPLIT_DIR = Path("data_splits")
SPLIT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["cloudy", "foggy", "rainy", "shine", "sunrise"]
RANDOM_SEED = 42


def main():
    meta = pd.read_csv(EXP_DIR / "01_image_metadata.csv")
    dups = pd.read_csv(EXP_DIR / "01_duplicates_report.csv")

    main_df = meta[(meta["split"] == "main") & (~meta["is_corrupt"])].copy().reset_index(drop=True)
    alien_df = meta[(meta["split"] == "alien_test") & (~meta["is_corrupt"])].copy().reset_index(drop=True)

    dropped_records = []

    # 1. Drop main images that leak into alien_test
    cross_split = dups[~dups["same_split"]]
    cross_drop_paths = set()
    for _, row in cross_split.iterrows():
        main_path = row["path_a"] if row["split_a"] == "main" else row["path_b"]
        alien_path = row["path_b"] if row["split_a"] == "main" else row["path_a"]
        cross_drop_paths.add(main_path)
        dropped_records.append(
            {
                "dropped_path": main_path,
                "reason": f"cross_split_leak_with_{Path(alien_path).name}",
                "kept_representative": alien_path,
                "dup_type": row["dup_type"],
            }
        )

    main_after_cross = main_df[~main_df["path"].isin(cross_drop_paths)].copy().reset_index(drop=True)

    # 2. Deduplicate exact_file / exact_pixel / phash_zero within main via Connected Components
    exact_types = {"exact_file", "exact_pixel", "phash_zero"}
    exact_dups = dups[
        (dups["split_a"] == "main")
        & (dups["split_b"] == "main")
        & (dups["dup_type"].isin(exact_types))
    ]

    valid_paths = set(main_after_cross["path"])
    G_exact = nx.Graph()
    G_exact.add_nodes_from(valid_paths)
    for _, row in exact_dups.iterrows():
        if row["path_a"] in valid_paths and row["path_b"] in valid_paths:
            G_exact.add_edge(row["path_a"], row["path_b"], dup_type=row["dup_type"])

    pixels_map = dict(zip(main_after_cross["path"], main_after_cross["pixels"]))
    exact_drop_paths = set()

    for comp in nx.connected_components(G_exact):
        if len(comp) > 1:
            # Keep highest resolution image; tie-break alphabetically for determinism
            ordered = sorted(comp, key=lambda p: (-pixels_map[p], p))
            keeper = ordered[0]
            for dp in ordered[1:]:
                exact_drop_paths.add(dp)
                dropped_records.append(
                    {
                        "dropped_path": dp,
                        "reason": "exact_or_phash0_duplicate_in_main",
                        "kept_representative": keeper,
                        "dup_type": "exact_or_phash0",
                    }
                )

    clean_main = main_after_cross[~main_after_cross["path"].isin(exact_drop_paths)].copy().reset_index(drop=True)
    pd.DataFrame(dropped_records).to_csv(SPLIT_DIR / "dropped_duplicates.csv", index=False)

    # 3. Assign near-duplicate group_id so near-duplicates NEVER split across Train/Val/Test
    near_dups = dups[
        (dups["split_a"] == "main")
        & (dups["split_b"] == "main")
        & (dups["dup_type"] == "near_duplicate")
    ]
    clean_paths = set(clean_main["path"])
    G_near = nx.Graph()
    G_near.add_nodes_from(clean_paths)
    for _, row in near_dups.iterrows():
        if row["path_a"] in clean_paths and row["path_b"] in clean_paths:
            G_near.add_edge(row["path_a"], row["path_b"])

    path_to_group = {}
    near_group_count = 0
    for gid, comp in enumerate(sorted((sorted(c) for c in nx.connected_components(G_near)), key=lambda c: c[0])):
        if len(comp) > 1:
            near_group_count += 1
        for p in comp:
            path_to_group[p] = gid

    clean_main["group_id"] = clean_main["path"].map(path_to_group)

    # 4. Outer split: 80% Dev / 20% Internal Test via StratifiedGroupKFold(n_splits=5)
    sgkf_outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    dev_idx, test_idx = next(sgkf_outer.split(clean_main, clean_main["label_id"], clean_main["group_id"]))

    dev_df = clean_main.iloc[dev_idx].copy().reset_index(drop=True)
    internal_test_df = clean_main.iloc[test_idx].copy().reset_index(drop=True)

    # 5. Inner split: 5-Fold StratifiedGroupKFold on Dev
    sgkf_inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    dev_df["fold"] = -1
    for fold_id, (_, val_idx) in enumerate(sgkf_inner.split(dev_df, dev_df["label_id"], dev_df["group_id"])):
        dev_df.loc[val_idx, "fold"] = fold_id

    # Integrity checks
    assert set(dev_df["group_id"]).isdisjoint(set(internal_test_df["group_id"])), "Group leak Dev vs Test!"
    assert (dev_df["fold"] >= 0).all(), "Unassigned fold!"
    for f1 in range(5):
        g1 = set(dev_df[dev_df["fold"] == f1]["group_id"])
        for f2 in range(f1 + 1, 5):
            g2 = set(dev_df[dev_df["fold"] == f2]["group_id"])
            assert g1.isdisjoint(g2), f"Group leak between fold {f1} and {f2}!"

    # Save fixed splits
    cols_keep = ["path", "filename", "label_name", "label_id", "group_id", "width", "height", "orig_mode"]
    dev_df[cols_keep + ["fold"]].to_csv(SPLIT_DIR / "dev_folds.csv", index=False)
    internal_test_df[cols_keep].to_csv(SPLIT_DIR / "internal_test.csv", index=False)
    alien_df[["path", "filename", "label_name", "label_id", "width", "height", "orig_mode"]].to_csv(
        SPLIT_DIR / "alien_test.csv", index=False
    )

    summary = {
        "original_main": int(len(main_df)),
        "dropped_cross_split_leak": int(len(cross_drop_paths)),
        "dropped_exact_or_phash0": int(len(exact_drop_paths)),
        "clean_main_total": int(len(clean_main)),
        "near_duplicate_groups_protected": int(near_group_count),
        "dev_total": int(len(dev_df)),
        "internal_test_total": int(len(internal_test_df)),
        "alien_test_total": int(len(alien_df)),
        "class_dist_clean_main": clean_main["label_name"].value_counts().reindex(CLASS_NAMES).to_dict(),
        "class_dist_dev": dev_df["label_name"].value_counts().reindex(CLASS_NAMES).to_dict(),
        "class_dist_internal_test": internal_test_df["label_name"].value_counts().reindex(CLASS_NAMES).to_dict(),
        "class_dist_alien_test": alien_df["label_name"].value_counts().reindex(CLASS_NAMES).to_dict(),
        "fold_sizes": dev_df["fold"].value_counts().sort_index().to_dict(),
    }

    with open(EXP_DIR / "02_split_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("=== STAGE 2 SPLIT SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\n=== DEV FOLDS BY CLASS ===")
    print(pd.crosstab(dev_df["fold"], dev_df["label_name"])[CLASS_NAMES])


if __name__ == "__main__":
    main()
