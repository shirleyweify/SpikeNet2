# tuev_config.py — TUEV -> SpikeNet2 configuration (mirrors sleeplib/config.py)
#
# Central constants shared by tuev_transfer_data.py, tuev_train_initial_model.py,
# and tuev_prediction.py. EDIT THE PATHS before running.
import os

_HERE = os.path.dirname(os.path.abspath(__file__))

# ---- paths (EDIT THESE) --------------------------------------------------
# Raw TUEV v2.0.0 corpus. Must contain train/ and eval/ subdirs, each with
# <subject>/<id>.edf + <id>.rec  (same layout used by SpikeNet1 run_spikenet_tuev_split.py).
TUEV_EDF_DIR  = '/Volumes/WD1T/Data/EEG/real_data/tuev_v2.0.0/edf'
TUEV_NPY_DIR = '/Volumes/WD1T/Data/EEG/real_data/tuev37eeg128spikenet'  # optional, if you pre-converted to .npy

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
FLANK_SEC        = 0.25   # saved window = (WINDOWSIZE + 2*FLANK_SEC) s; SpikeNet2 crops to 1 s with jitter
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

# 19 monopolar channels AS NAMED IN YOUR EDF, in SpikeNet2's montage order
# (Fp1,F3,C3,P3,F7,T3,T5,O1,Fz,Cz,Pz,Fp2,F4,C4,P4,F8,T4,T6,O2).
# This is the channel reorder: selection is by NAME, so extra channels / a different
# order in the EDF are fine. Edit if your EDF uses other labels (e.g. '-LE' or bare 'FP1').
ORG_CHANNELS = ['EEG FP1-REF', 'EEG F3-REF', 'EEG C3-REF', 'EEG P3-REF', 'EEG F7-REF',
                'EEG T3-REF', 'EEG T5-REF', 'EEG O1-REF', 'EEG FZ-REF', 'EEG CZ-REF',
                'EEG PZ-REF', 'EEG FP2-REF', 'EEG F4-REF', 'EEG C4-REF', 'EEG P4-REF',
                'EEG F8-REF', 'EEG T4-REF', 'EEG T6-REF', 'EEG O2-REF']
