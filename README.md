# dlbcl-gigatime

Analysis code for a feasibility study applying **GigaTIME** (a solid-tumor-trained
H&E-to-virtual-multiplex-immunofluorescence foundation model) to **diffuse large
B-cell lymphoma (DLBCL)** using the public DLBCL-Morph cohort.

This repository contains the survival-analysis pipeline, feature aggregation, and
statistical code. It does **not** redistribute the clinical or imaging data (see below).

## What this code does
1. Runs GigaTIME inference on DLBCL-Morph H&E patches at native magnification
   (`colab_gigatime_inference.ipynb`), producing 21 virtual protein channels per patch.
2. Aggregates per-patch output into per-patient features.
3. Runs the survival analysis: BH-FDR univariable Cox screen, out-of-fold (5-fold)
   elastic-net Cox signature, nested likelihood-ratio test for added value over a
   clinical model, Kaplan-Meier stratification, and the co-expression / cell-of-origin /
   double-expressor secondary analyses.

All statistical analyses use Python (lifelines, scikit-learn, statsmodels, scipy/numpy)
and are independent of GigaTIME, which produces only the virtual-mIF channel output.

## Data (not included)
The clinical and imaging data are **not** redistributed here.
- DLBCL-Morph: https://github.com/stanfordmlgroup/DLBCL-Morph (Vrabac et al., Scientific Data 2021)
- GigaTIME model: https://github.com/prov-gigatime/GigaTIME

Place `clinical_data_cleaned.csv` in `data/` to reproduce the analyses.

## Usage
```
pip install -r requirements.txt
python run_pipeline.py --features gigatime_case_features.csv
```

## Citation
If you use this code, please cite the associated manuscript (in preparation) and the
DLBCL-Morph and GigaTIME sources above.

## License
MIT (see LICENSE).
