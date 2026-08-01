"""
Reproduce the published DLBCL-Morph geometric-feature baseline (Vrabac et al.,
Sci Data 2021) to validate the pipeline against a known answer.

Their exact recipe: keep all 22 geometric columns (incl. angles/positions),
per-patient mean+std, QuantileTransform, unpenalized Cox, score IN-SAMPLE, then
bootstrap optimism correction. This is NOT how we evaluate the GigaTIME signature
(we use out-of-fold CV, a stricter estimate) -- this script exists only to confirm
the chain reproduces the literature.

Run:  python3 reproduce_paper_baseline.py
Expected: optimism-corrected C-index ~= 0.635.
"""
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from sklearn.preprocessing import QuantileTransformer

from config import CLINICAL_CSV, DATA_DIR

N_BOOT = 300


def main():
    clin = pd.read_csv(CLINICAL_CSV)
    cells = pd.read_csv(DATA_DIR / "cell_shapes.csv")
    clin = clin.fillna(clin.mean(numeric_only=True))

    df = cells.merge(clin[["patient_id", "OS", "Follow-up Status"]],
                     on="patient_id", how="inner")
    df = df.drop(["patch_id", "cell_number"], axis=1).astype(float)

    agg = df.groupby("patient_id").agg(["mean", "std"])
    agg.columns = agg.columns.map("_".join)
    agg = agg.rename(columns={"OS_mean": "OS", "Follow-up Status_mean": "FUS"})
    agg = agg.drop(["OS_std", "Follow-up Status_std"], axis=1)

    geo = [c for c in agg.columns if c not in ("OS", "FUS")]
    d = agg[geo + ["OS", "FUS"]].copy()
    print(f"patients={len(d)}, geo features={len(geo)}, events={int(d['FUS'].sum())}")

    qt = QuantileTransformer(n_quantiles=10, random_state=42)
    d = pd.DataFrame(qt.fit_transform(d), columns=d.columns)

    cph = CoxPHFitter(penalizer=0).fit(d, "OS", "FUS")
    c_main = cph.score(d, scoring_method="concordance_index")

    rng = np.random.default_rng(42)
    boot, orig = [], []
    for _ in range(N_BOOT):
        idx = rng.choice(len(d), len(d), replace=True)
        nd = d.iloc[idx]
        try:
            m = CoxPHFitter(penalizer=0).fit(nd, "OS", "FUS")
            boot.append(m.score(nd, scoring_method="concordance_index"))
            orig.append(m.score(d, scoring_method="concordance_index"))
        except Exception:
            pass
    optimism = float(np.mean(np.array(boot) - np.array(orig)))

    print(f"in-sample (uncorrected) C-index   = {c_main:.3f}")
    print(f"optimism                          = {optimism:.3f}")
    print(f"optimism-corrected C-index        = {c_main - optimism:.3f}  (paper: 0.635)")


if __name__ == "__main__":
    main()
