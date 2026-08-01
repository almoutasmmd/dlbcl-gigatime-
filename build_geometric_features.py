"""
Aggregate DLBCL-Morph's per-nucleus geometric features (cell_shapes.csv) into
one feature row per patient, so the SAME survival pipeline that will consume
GigaTIME features can first reproduce the paper's morphology baseline (~0.635).

cell_shapes.csv has one row PER SEGMENTED NUCLEUS with geometric descriptors
(area, elongation, etc.) plus a patient identifier. We summarize each patient's
nuclei by mean + standard deviation of every geometric feature, and add the
nucleus count. Output: data/case_features.csv with a case_id column, ready for:

    python3 run_pipeline.py --features data/case_features.csv

Usage:
    python3 build_geometric_features.py [path/to/cell_shapes.csv]
"""
import sys
import pandas as pd
from pathlib import Path

from config import DATA_DIR

IN = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA_DIR / "cell_shapes.csv"
OUT = DATA_DIR / "case_features.csv"

# Candidate names for the patient-linkage column (first match wins)
ID_CANDIDATES = ["patient_id", "patient", "case_id", "case", "pid", "PatientID", "id"]

# Columns that are identifiers, orientations, or absolute positions — averaging
# these across nuclei is meaningless, so we drop them and keep only shape/size.
EXCLUDE_COLS = {
    "patch_id", "cell_number", "rotate_angle", "minAngle", "maxAngle",
    "rectCenter_x", "rectCenter_y", "ellip_centroid_x", "ellip_centroid_y",
}


def main():
    if not IN.exists():
        sys.exit(f"[error] {IN} not found. Put cell_shapes.csv in the data/ folder.")

    df = pd.read_csv(IN)
    print(f"[read] {IN.name}: {df.shape[0]:,} nuclei rows x {df.shape[1]} columns")
    print(f"[read] columns: {list(df.columns)}")

    id_col = next((c for c in ID_CANDIDATES if c in df.columns), None)
    if id_col is None:
        sys.exit(f"[error] no patient-id column found among {ID_CANDIDATES}. "
                 f"Columns present: {list(df.columns)} — tell Claude which one links to patient.")
    print(f"[id] using '{id_col}' as the patient linkage column")

    feat_cols = [c for c in df.select_dtypes("number").columns
                 if c != id_col and c not in EXCLUDE_COLS]
    if not feat_cols:
        sys.exit("[error] no numeric geometric-feature columns detected.")
    print(f"[features] aggregating {len(feat_cols)} geometric feature(s): {feat_cols}")

    g = df.groupby(id_col)[feat_cols]
    agg = g.mean().add_suffix("_mean").join(g.std().add_suffix("_std"))
    agg["n_nuclei"] = g.size()
    agg = agg.fillna(0.0)  # std is NaN for single-nucleus cases -> 0

    agg = agg.reset_index().rename(columns={id_col: "case_id"})
    agg.to_csv(OUT, index=False)
    print(f"\n[done] wrote {OUT}: {agg.shape[0]} cases x {agg.shape[1]-1} features")
    print(f"[next] python3 run_pipeline.py --features data/case_features.csv")


if __name__ == "__main__":
    main()
