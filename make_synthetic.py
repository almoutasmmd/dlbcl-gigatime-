"""
Generate synthetic DLBCL-Morph-shaped data so the whole survival pipeline can be
validated end-to-end BEFORE real GigaTIME outputs exist.

Produces:
  data/clinical_data.csv        -- clinical + IHC columns matching config.COLMAP
  data/case_features.csv        -- per-case 21-channel GigaTIME features (+ ratios)

A weak true signal is injected via CD8/CD68/CD3 so the analysis has something to
find (proving the machinery works). This is NOT real biology — delete once you
have GigaTIME inference on the real cores.
"""
import numpy as np
import pandas as pd
from pathlib import Path

from config import DATA_DIR, CHANNELS, CLINICAL_COLMAP
from pipeline.features import add_derived_features

RNG = np.random.default_rng(0)
N = 209  # matches DLBCL-Morph case count


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    case_ids = [f"DLBCL_{i:03d}" for i in range(N)]

    # ---- synthetic GigaTIME per-case features -----------------------------
    feats = {"case_id": case_ids}
    for ch in CHANNELS:
        feats[f"{ch}_mean"] = np.clip(RNG.beta(2, 5, N), 0, 1)
        feats[f"{ch}_posfrac"] = np.clip(RNG.beta(1.5, 6, N), 0, 1)
        feats[f"{ch}_entropy"] = RNG.uniform(1.5, 3.2, N)
    fdf = add_derived_features(pd.DataFrame(feats))

    # ---- latent risk from a few immune channels (injected signal) ---------
    z = (1.2 * (0.3 - fdf["CD8_mean"]) +   # low CD8 -> worse
         0.9 * (fdf["CD68_mean"] - 0.2) +  # high macrophage -> worse
         0.6 * (0.25 - fdf["CD3_mean"]))
    lp = (z - z.mean()) / z.std()

    # ---- survival via exponential model w/ censoring ----------------------
    baseline = 40.0  # months
    scale = baseline * np.exp(-0.7 * lp)
    t_event = RNG.exponential(scale)
    t_cens = RNG.uniform(6, 90, N)
    os_time = np.minimum(t_event, t_cens)
    os_event = (t_event <= t_cens).astype(int)

    # ---- clinical --------------------------------------------------------
    age = RNG.normal(62, 13, N).clip(20, 90).round().astype(int)
    stage = RNG.integers(1, 5, N)
    ldh = RNG.integers(0, 2, N)
    ecog = RNG.integers(0, 5, N)
    ipi = RNG.integers(0, 6, N)
    coo = RNG.integers(0, 2, N)

    clin = pd.DataFrame({
        CLINICAL_COLMAP["case_id"]: case_ids,
        CLINICAL_COLMAP["os_time"]: os_time.round(1),
        CLINICAL_COLMAP["os_event"]: os_event,
        CLINICAL_COLMAP["age"]: age,
        CLINICAL_COLMAP["stage"]: stage,
        CLINICAL_COLMAP["ldh"]: ldh,
        CLINICAL_COLMAP["ecog"]: ecog,
        CLINICAL_COLMAP["ipi"]: ipi,
        CLINICAL_COLMAP["coo_nongcb"]: coo,
    })

    clin.to_csv(DATA_DIR / "clinical_data.csv", index=False)
    fdf.to_csv(DATA_DIR / "case_features.csv", index=False)
    print(f"[synthetic] wrote {DATA_DIR/'clinical_data.csv'} and case_features.csv "
          f"(n={N}, events={os_event.sum()})")


if __name__ == "__main__":
    main()
