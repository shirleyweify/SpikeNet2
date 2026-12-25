# tuev_config.py — TUEV -> SpikeNet2 configuration (mirrors sleeplib/config.py)
#
# Central constants shared by tuev_transfer_data.py, tuev_train_initial_model.py,
# and tuev_prediction.py. EDIT THE PATHS before running.
#
# Machine-specific paths are resolved per platform: each entry below lists
# candidates for 'mac' and 'windows' (auto-detected via sys.platform, or forced
# by setting PLATFORM). The first candidate that exists wins, so the same file
# works on every machine. Windows 'Documents' may be redirected into OneDrive
# ('OneDrive', 'OneDrive - <Org>', localized names, ...); that is handled
# automatically for paths under the GitHub folder.
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))

# ---- platform (EDIT OR AUTO-DETECT) ----------------------------------------
# Force 'mac' or 'windows' if auto-detection picks the wrong machine
# (e.g. when the data sits on a shared/network mount). None = auto-detect.
PLATFORM = None

IS_WINDOWS = (PLATFORM if PLATFORM in ('mac', 'windows')
              else ('windows' if sys.platform.startswith('win') else 'mac')) == 'windows'


def _first_existing(paths):
    """First path in `paths` that exists; falls back to the first path."""
    for p in paths:
        if os.path.exists(p):
            return p
    return paths[0]


def _home():
    return os.path.expanduser('~')


def _onedrive_docs_dirs():
    """<home>/<OneDrive*>/Documents folders. The OneDrive folder name varies:
    'OneDrive', 'OneDrive - The University of Hong Kong - Connect', etc."""
    dirs = []
    try:
        names = os.listdir(_home())
    except OSError:
        return dirs
    for name in names:
        if name.lower().startswith('onedrive'):
            d = os.path.join(_home(), name, 'Documents')
            if os.path.isdir(d):
                dirs.append(d)
    return dirs


def _github_root():
    """Folder holding the user's GitHub clones. On Windows, Documents may be
    redirected into OneDrive, so local Documents is tried first, then
    OneDrive-backed Documents; on macOS, ~/GitHub is the native layout."""
    home = _home()
    candidates = ([os.path.join(home, 'Documents', 'GitHub'),
                   os.path.join(home, 'GitHub')] if IS_WINDOWS else
                  [os.path.join(home, 'GitHub'),
                   os.path.join(home, 'Documents', 'GitHub')])
    candidates += [os.path.join(d, 'GitHub') for d in _onedrive_docs_dirs()]
    return _first_existing(candidates)


# ---- paths (EDIT THESE) ---------------------------------------------------
# Raw TUEV v2.0.0 corpus. Must contain train/ and eval/ subdirs, each with
# <subject>/<id>.edf + <id>.rec  (same layout used by SpikeNet1 run_spikenet_tuev_split.py).
# Add your machine's locations to the list for its platform.
TUEV_EDF_DIR  = _first_existing({
    'mac':     ['/Volumes/WD1T/Data/EEG/real_data/tuev_v2.0.0/edf'],
    'windows': ['D:/Data/EEG/real_data/tuev_v2.0.0/edf'],
}['windows' if IS_WINDOWS else 'mac'])
TUEV_NPY_DIR  = _first_existing({                      # optional, if you pre-converted to .npy
    'mac':     ['/Volumes/WD1T/Data/EEG/real_data/tuev37eeg128spikenet'],
    'windows': ['D:/Data/EEG/real_data/tuev37eeg128spikenet'],
}['windows' if IS_WINDOWS else 'mac'])

# SpikeNet1 NestedDeepLearning output (split CSVs). The TUEV split lives under
# the OneDrive NDLResults dir (the 256 Hz and 250 Hz corpora share the same
# subject split). Resolved per platform: exact known path first, then any
# OneDrive* profile dir, then the GitHub NestedDeepLearning repo.
def _ndl_results_root():
    candidates = [os.path.join(
        _home(), 'OneDrive - The University of Hong Kong - Connect',
        'NDLResults', 'real_data_results', 'tuev22eeg256nx128nz64')]
    for d in _onedrive_docs_dirs():               # fallback: any OneDrive* dir
        candidates.append(os.path.join(os.path.dirname(d), 'NDLResults',
                                       'real_data_results', 'tuev22eeg256nx128nz64'))
    candidates.append(os.path.join(_home(), 'Documents', 'GitHub',
                                   'NestedDeepLearning', 'output'))
    return _first_existing(candidates)

NLDL_OUTPUT_DIR = _ndl_results_root()
# Default split folder under NLDL_OUTPUT_DIR ('default' = official TUEV
# train/eval division: eval/ -> Test, train/ -> Train+Val). Pass another
# <folder_name> to tuev_transfer_data.py / tuev_relabel_lut.py to override.
FOLDER_NAME_DEFAULT = 'bs64_lr0.001_gm1.0_sp10_seed8_default_inter2024_sc0.0_mse_single'
# 5-fold CV split (same subject assignment as the NDL models; sc/mse suffix
# does not affect the split). Each fold: train 232 / val 58 (rotating), fixed
# test = official eval 80 subjects.
FOLDER_NAME_CV5 = 'bs64_lr0.001_gm1.0_sp10_seed8_default_inter2024_sc0.001_mse_cv5'

# Outputs (created automatically). Default under the repo so a smoke test works out of the box.
TUEV_OUT_DIR  = os.path.join(_HERE, 'tuev_spikenet2')
# TUEV_NPY_DIR  = os.path.join(TUEV_OUT_DIR, 'npy')          # one bare .npy per event (19 monopolar)
TUEV_LUT      = os.path.join(TUEV_OUT_DIR, 'lut_tuev.csv') # ; -delimited lookup table
MODEL_DIR     = os.path.join(TUEV_OUT_DIR, 'Models')       # checkpoints
PRED_DIR      = os.path.join(TUEV_OUT_DIR, 'predictions')  # predictions_*.csv + ROC_*.png

# Released 37-channel SpikeNet2 weights, used by --mode finetune (download new_weights.ckpt).
FINETUNE_CKPT = os.path.join(_HERE, 'new_weights.ckpt')

# ---- signal params (mirror sleeplib/config.py) ---------------------------
FQ          = 128     # Hz
WINDOWSIZE  = 1       # s  -> 128 samples fed to the model
N_CHANNELS  = 37      # after CDAC_combine_montage (18 bipolar + 19 common-average)
BATCH_SIZE  = 64
LR          = 1e-4

# ---- preprocessing (reference: SpikeNet1 run_spikenet_tuev_split.py / NDL src/preprocess.py) ----
FLANK_SEC        = 0.5    # saved window = (WINDOWSIZE + 2*FLANK_SEC) s; SpikeNet2 crops to 1 s with jitter.
                          # 2026-12-25: raised from 0.25 to 0.5 s to ALIGN the TUH event
                          # segmentation with the NDL pipeline (0.5 s Z context) so every
                          # TUH-trained model uses the same 9,584-segment dev corpus
                          # (the previous 0.25 s flank kept 80 extra recording-edge events).
MICRO_VOLT_SCALE = 1e6    # mne get_data() is Volts -> µV (extremes_remover thresholds are in µV)
NEGATE           = True   # polarity flip, matching run_spikenet_tuev_split.read_edf_file
NOTCH_FREQ       = 60     # US mains
HP_FREQ          = 0.5    # high-pass (bp_freq = [0.5, None])
LP_FREQ          = None   # low-pass (None = none, matching run_spikenet)
# Train/Val/Test assignment now comes from the SpikeNet1 split CSV (see
# tuev_transfer_data.py); no local subject-level carving anymore.

# TUEV .rec event type in {1:SPSW, 2:GPED, 3:PLED} -> positive (IED);
#                         {4:EYEM, 5:ARTF, 6:BCKG} -> negative.
IED_TYPE_MAX_POSITIVE = 3

# ---- continuous (hard-mining) inference (mirrors continurous.py) ----------
TUEV_HARDMINE_PRED_DIR = os.path.join(TUEV_OUT_DIR, 'hardmine_preds')  # one score CSV per EDF
SNIPPET_STEP           = 32                       # samples between 1-s snippet starts (0.25 s hop)
TUEV_CONTINUOUS_CKPT   = os.path.join(MODEL_DIR, 'tuev_scratch_weights.ckpt')  # round-1 default
TUEV_HARDMINE_CKPT     = os.path.join(MODEL_DIR, 'tuev_hardmine_weights.ckpt') # retrained each round

# ---- hard mining (mirrors hard_mining.ipynb) ------------------------------
HARDMINE_THRESHOLD   = 0.4                        # score > this = candidate false positive
HARDMINE_CLUSTER_LEN = 2                          # min consecutive candidate snippets per cluster
HARDMINE_WINDOW_SEC  = 3                          # mined window length in seconds
HARDMINE_WINDOW      = HARDMINE_WINDOW_SEC * FQ   # 384 samples
HARDMINE_MIN_SPACING = 3 * FQ                     # 384 samples between mined window starts (dedup)
HARDMINE_NUM_POS_AUGMENTATIONS = 1                # Hardmine_BonoboDataset positive duplication
HARDMINE_TOTAL_VOTES = 3                          # total_votes_received for mined LUT rows


def lut_round_path(n):
    """LUT after n-1 mining rounds (n>=2); the base LUT is TUEV_LUT."""
    return os.path.join(TUEV_OUT_DIR, 'lut_tuev_round%d.csv' % n)

# 19 monopolar channels AS NAMED IN YOUR EDF, in SpikeNet2's montage order
# (Fp1,F3,C3,P3,F7,T3,T5,O1,Fz,Cz,Pz,Fp2,F4,C4,P4,F8,T4,T6,O2).
# This is the channel reorder: selection is by NAME, so extra channels / a different
# order in the EDF are fine. Edit if your EDF uses other labels (e.g. '-LE' or bare 'FP1').
ORG_CHANNELS = ['EEG FP1-REF', 'EEG F3-REF', 'EEG C3-REF', 'EEG P3-REF', 'EEG F7-REF',
                'EEG T3-REF', 'EEG T5-REF', 'EEG O1-REF', 'EEG FZ-REF', 'EEG CZ-REF',
                'EEG PZ-REF', 'EEG FP2-REF', 'EEG F4-REF', 'EEG C4-REF', 'EEG P4-REF',
                'EEG F8-REF', 'EEG T4-REF', 'EEG T6-REF', 'EEG O2-REF']
