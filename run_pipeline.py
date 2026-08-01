"""
End-to-end orchestrator.

Two entry modes:
  --features data/case_features.csv   use a precomputed per-case feature CSV
                                      (synthetic, or exported from your own step)
  --manifest data/roi_manifest.csv    build features from GigaTIME ROI outputs
                                      (columns: roi_path, case_id)

Everything else (paths, channels, clinical schema) comes from config.py.
"""
from __future__ import annotations
import argparse
import pandas as pd

from config import (CLINICAL_CSV, OUT_DIR, DURATION_COL, EVENT_COL)
from pipeline.clinical import load_clinical, clinical_covariates
from pipeline.features import build_case_features, feature_matrix
from pipeline import survival as S
from pipeline import report as R


def get_case_features(args) -> pd.DataFrame:
    if args.features:
        return pd.read_csv(args.features)
    manifest = pd.read_csv(args.manifest)
    return build_case_features(manifest)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--features", help="precomputed per-case feature CSV")
    g.add_argument("--manifest", help="ROI manifest CSV (roi_path, case_id)")
    ap.add_argument("--penalizer", type=float, default=0.1)
    ap.add_argument("--clinical", default=None,
                    help="override the clinical CSV path (default: config.CLINICAL_CSV)")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. data ---------------------------------------------------------------
    clin = load_clinical(args.clinical or CLINICAL_CSV)
    cases = get_case_features(args)
    cases, feat_cols = feature_matrix(cases)

    clin["case_id"] = clin["case_id"].astype(str)
    cases["case_id"] = cases["case_id"].astype(str)
    df = clin.merge(cases, on="case_id", how="inner")
    print(f"[merge] {len(df)} cases with both clinical + features; "
          f"{len(feat_cols)} features; {int(df[EVENT_COL].sum())} events")

    # 2. univariable channel screen (BH-FDR) --------------------------------
    uni = S.univariable_screen(df, feat_cols)
    R.save_univariable(uni, OUT_DIR)
    n_sig = int(uni["sig_FDR"].sum()) if "sig_FDR" in uni else 0
    print(f"[univariable] {n_sig} feature(s) survive FDR<{S.FDR_ALPHA}")

    # 3. multivariable GigaTIME signature (out-of-fold) ---------------------
    df["gigatime_score"] = S.oof_elasticnet_score(df, feat_cols, args.penalizer)
    cv_c = S.cv_cindex(df, feat_cols, args.penalizer)
    print("[signature] " + S.vs_baseline(cv_c))

    # 4. added value over clinical ------------------------------------------
    clin_cols = clinical_covariates(df)
    av = S.added_value(df, clin_cols) if clin_cols else {}
    if av:
        print(f"[added-value] clinical C={av['cindex_clinical']:.3f} -> "
              f"+GigaTIME C={av['cindex_clinical_plus_gigatime']:.3f} "
              f"(LRT p={av['LRT_p']:.3g})")

    # 5. KM figure + summary ------------------------------------------------
    klo, khi, lrp = S.km_split(df)
    R.save_km(klo, khi, lrp, cv_c, OUT_DIR)

    summary = {
        "n_cases": len(df), "n_events": int(df[EVENT_COL].sum()),
        "n_features": len(feat_cols),
        "cv_cindex_gigatime": cv_c,
        "baseline_cindex": S.BASELINE_CINDEX,
        "km_logrank_p": lrp,
        "n_sig_channels_FDR": n_sig,
        "added_value": av,
        "top_univariable": uni.head(8).to_dict("records"),
    }
    R.save_summary(summary, OUT_DIR)
    print(f"[done] artifacts in {OUT_DIR}/  (summary.json, "
          f"univariable_channels.csv, km_gigatime_risk.png)")


if __name__ == "__main__":
    main()
