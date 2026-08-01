"""
Real-data clinical baseline on DLBCL-Morph (no GigaTIME, no cell_shapes needed).

Fits Cox models on the actual 209 patients and reports out-of-fold C-index, so
you have an honest CLINICAL reference that GigaTIME features must later beat/add to.
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test
from lifelines.utils import concordance_index

sys.path.insert(0, ".")
from config import DURATION_COL, EVENT_COL, CV_FOLDS, RANDOM_SEED, OUT_DIR
from pipeline.clinical import load_clinical, clinical_covariates

CLINICAL_FILE = sys.argv[1] if len(sys.argv) > 1 else "data/clinical_data.csv"


def oof_cindex(df, cols, penalizer=0.0):
    kf = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    oof = pd.Series(index=df.index, dtype=float)
    base = [DURATION_COL, EVENT_COL]
    for tr, te in kf.split(df):
        d = df.iloc[tr]
        mu, sd = d[cols].mean(), d[cols].std().replace(0, 1)
        dtr = df.iloc[tr].copy(); dte = df.iloc[te].copy()
        dtr[cols] = (dtr[cols] - mu) / sd
        dte[cols] = (dte[cols] - mu) / sd
        m = CoxPHFitter(penalizer=penalizer).fit(dtr[base + cols], DURATION_COL, EVENT_COL)
        oof.iloc[te] = m.predict_log_partial_hazard(dte[cols]).values
    return concordance_index(df[DURATION_COL], -oof, df[EVENT_COL])


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_clinical(CLINICAL_FILE)
    print(f"loaded {len(df)} patients, {int(df[EVENT_COL].sum())} deaths\n")

    # --- Model 1: IPI Score alone (the standard clinical index) ------------
    if "ipi" in df.columns:
        d1 = df.dropna(subset=["ipi"]).copy()
        c1 = oof_cindex(d1, ["ipi"])
        print(f"[IPI alone]           n={len(d1):3d}  OOF C-index = {c1:.3f}")

    # --- Model 2: full clinical (complete-case) ----------------------------
    cov = clinical_covariates(df)
    d2 = df.dropna(subset=cov).copy()
    c2 = oof_cindex(d2, cov)
    print(f"[full clinical]       n={len(d2):3d}  OOF C-index = {c2:.3f}")
    print(f"                      covariates: {cov}")

    # in-sample HRs for interpretability
    m = CoxPHFitter().fit(d2[[DURATION_COL, EVENT_COL] + cov], DURATION_COL, EVENT_COL)
    hr = np.exp(m.params_).round(2)
    print("\nHazard ratios (full clinical):")
    for k, v in hr.items():
        print(f"  {k:12s} HR={v}")

    # --- KM by IPI risk group ---------------------------------------------
    if "ipi" in df.columns:
        d = df.dropna(subset=["ipi"]).copy()
        grp = pd.cut(d["ipi"], [-1, 1, 3, 5], labels=["IPI 0-1 (low)",
                     "IPI 2-3 (intermediate)", "IPI 4-5 (high)"])
        fig, ax = plt.subplots(figsize=(6, 4.2))
        for g in grp.cat.categories:
            sub = d[grp == g]
            KaplanMeierFitter(label=f"{g}  (n={len(sub)})").fit(
                sub[DURATION_COL], sub[EVENT_COL]).plot_survival_function(ax=ax, ci_show=False)
        lr = multivariate_logrank_test(d[DURATION_COL], grp, d[EVENT_COL])
        ax.set_xlabel("Time (years)"); ax.set_ylabel("Overall survival")
        ax.set_ylim(0, 1.02)
        ax.set_title(f"DLBCL-Morph: OS by IPI risk group\nlog-rank p={lr.p_value:.2e}")
        fig.tight_layout()
        p = OUT_DIR / "km_ipi_baseline.png"
        fig.savefig(p, dpi=200); plt.close(fig)
        print(f"\nsaved {p}")


if __name__ == "__main__":
    main()
