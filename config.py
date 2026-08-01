"""
Central configuration for the DLBCL-Morph x GigaTIME survival pipeline.

This is the ONLY file you should routinely edit when wiring in real data.
Everything else reads from here.
"""
from pathlib import Path

# ----------------------------------------------------------------------------
# Paths  (EDIT THESE for your machine)
# ----------------------------------------------------------------------------
ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"                      # put DLBCL-Morph files here
GIGATIME_OUT_DIR = DATA_DIR / "gigatime_out"  # per-ROI GigaTIME inference outputs
OUT_DIR = ROOT / "outputs"                     # analysis artifacts land here

# DLBCL-Morph clinical table (the CSV that ships with the dataset).
# NOTE: confirm the actual filename + column names once you download it and
#       update CLINICAL_COLMAP below to match. The dataset is on TCIA / figshare
#       / github.com/stanfordmlgroup/DLBCL-Morph.
CLINICAL_CSV = DATA_DIR / "clinical_data_cleaned.csv"

# ----------------------------------------------------------------------------
# GigaTIME output space: the 21 virtual-mIF protein channels (fixed by the model)
# ----------------------------------------------------------------------------
# Exact GigaTIME output order AFTER dropping the two background channels
# (TRITC, Cy5). Must match the order the inference notebook writes, or features
# will be mislabeled.
CHANNELS = [
    "DAPI", "PD1", "CD14", "CD4", "Tbet", "CD34", "CD68", "CD16", "CD11c",
    "CD138", "CD20", "CD3", "CD8", "PDL1", "CK", "Ki67", "Tryptase",
    "ActinD", "Caspase3D", "PHH3B", "Transgelin",
]

# Structural / non-immune channels — kept as features but flagged so you don't
# over-interpret them biologically. DAPI is a nuclear counterstain; CK/ActinD/
# Transgelin are epithelial/stromal structure (near-meaningless in nodal DLBCL).
STRUCTURAL_CHANNELS = ["DAPI", "CK", "ActinD", "Transgelin"]

# Immune-microenvironment channels — the ones with a real DLBCL prognosis story
# (T-cell infiltration, tumor-associated macrophages, checkpoint).
IMMUNE_CHANNELS = [c for c in CHANNELS if c not in STRUCTURAL_CHANNELS]

# Pre-specified derived features (declare them BEFORE looking at outcomes to keep
# the analysis honest — no fishing for the ratio that happens to be significant).
DERIVED_RATIOS = {
    "CD8_to_CD4": ("CD8", "CD4"),      # cytotoxic vs helper balance
    "CD8_to_CD68": ("CD8", "CD68"),    # effector T vs macrophage
    "CD3_to_CD20": ("CD3", "CD20"),    # T-cell vs B-tumor content
}

# ----------------------------------------------------------------------------
# Clinical schema mapping  (EDIT to match the real DLBCL-Morph column names)
# ----------------------------------------------------------------------------
# Left = canonical name used throughout the pipeline.
# Right = the column name in the actual DLBCL-Morph CSV.
CLINICAL_COLMAP = {
    "case_id":    "patient_id",
    "os_time":    "OS",                # overall-survival time (YEARS in this set)
    "os_event":   "Follow-up Status",  # 1 = death/event, 0 = censored
    "age":        "Age",
    "stage":      "Stage",             # Ann Arbor 1-4
    "ldh":        "LDH",               # elevated (1) / normal (0)
    "ecog":       "ECOG PS",           # performance status 0-4
    "ipi":        "IPI Score",         # NCCN-IPI 0-5 (established clinical index)
    "coo_nongcb": "HANS",              # provided: 1 = non-GCB, 0 = GCB
}

# Primary endpoint
DURATION_COL = "os_time"
EVENT_COL = "os_event"

# Published morphology-only baseline to benchmark against
# (Vrabac et al. 2020, DLBCL-Morph): Cox C-index 0.635 (95% CI 0.574-0.691).
BASELINE_CINDEX = 0.635

# Analysis knobs
RANDOM_SEED = 17
CV_FOLDS = 5
FDR_ALPHA = 0.05
ELASTICNET_L1_RATIO = 0.5
