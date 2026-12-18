"""tuev_transfer_data.py  (mirrors transfer_data.ipynb)

Preprocess the raw TUEV EDF corpus into the data form SpikeNet2 consumes:
  * one bare .npy per event, shape (19, L) monopolar in SpikeNet2's channel order
    (SpikeNet2 applies its own 19->37 CDAC montage at train/predict time), and
  * a ';'-delimited lookup table (event_file;eeg_file;total_votes_received;
    fraction_of_yes;Mode;...).

The Train/Val/Test assignment is read from the SpikeNet1 NestedDeepLearning
split CSV (NLDL_OUTPUT_DIR/<folder_name>/splits/subject_split_info.csv),
replicating run_spikenet_tuev_split.py's subject selection exactly: every
(subject, source) row is processed from TUEV_EDF_DIR/<source>/<subject>/ and
its LUT Mode is test->'Test', train->'Train', val->'Val'.

The preprocessing logic is ported from SpikeNet1 run_spikenet_tuev_split.py
(read_edf_file / preprocess_eeg / .rec parsing / 1-s segmentation) and the EDF
helpers in NestedDeepLearning src/preprocess.py (read_edf_data).

Run where the EDF is mounted and `mne` is installed, e.g.:
    python tuev_transfer_data.py                 # default SpikeNet1 split folder
    python tuev_transfer_data.py <folder_name>   # another *_single folder
    python tuev_transfer_data.py --limit 10      # dry run: first 10 subject pairs
"""
import os
import argparse
import numpy as np
import pandas as pd
import mne
from mne.filter import filter_data, notch_filter, resample

import tuev_config as C

# SpikeNet1 split selection (mirrors run_spikenet_tuev_split.py).
# NLDL_OUTPUT_DIR and FOLDER_NAME_DEFAULT live in tuev_config.py
# ('default' folder = official TUEV train/eval division).
NLDL_OUTPUT_DIR = C.NLDL_OUTPUT_DIR
FOLDER_NAME_DEFAULT = C.FOLDER_NAME_DEFAULT
SPLIT_TO_MODE = {'test': 'Test', 'train': 'Train', 'val': 'Val'}


def read_edf_monopolar(path):
    """Return (19, T) monopolar µV signal resampled to FQ, channels in SpikeNet2 order.

    Mirrors run_spikenet_tuev_split.read_edf_file but keeps 19 monopolar channels
    (SpikeNet2 builds the 37-channel montage itself).
    """
    raw = mne.io.read_raw_edf(path, verbose=False)
    data = raw.get_data() * C.MICRO_VOLT_SCALE           # Volts -> µV
    data = np.where(np.isnan(data), 0, data)
    if C.NEGATE:
        data = -data
    chnames = raw.ch_names
    sfreq = raw.info['sfreq']

    # name-based select + reorder (handles >=19 channels / any order).
    missing = [c for c in C.ORG_CHANNELS if c not in chnames]
    if missing:
        raise RuntimeError(
            "EDF %s is missing required channels %s.\nAvailable channels: %s\n"
            "Edit ORG_CHANNELS in tuev_config.py to match your EDF labels."
            % (path, missing, chnames))
    idx = [chnames.index(c) for c in C.ORG_CHANNELS]
    data = data[idx]                                     # (19, T)

    if sfreq != C.FQ:
        data = resample(data, up=1, down=sfreq / C.FQ, verbose=False)
    return data


def preprocess(data):
    """High-pass + notch at FQ (reference: preprocess_eeg)."""
    data = filter_data(data, C.FQ, C.HP_FREQ, C.LP_FREQ, method='fir', verbose=False)
    data = notch_filter(data, C.FQ, C.NOTCH_FREQ, method='fir', verbose=False)
    return data


def read_rec(rec_path):
    """Parse a TUEV .rec file.

    Returns (rec, times) where rec has columns [ch, t_start, t_end, type, label(0/1)]
    and times is the unique set of (t_start, t_end) pairs. Returns (None, None) for
    an empty/unreadable file.
    """
    try:
        rec = np.loadtxt(rec_path, delimiter=',')
    except Exception:
        return None, None
    if rec.size == 0:
        return None, None
    rec = np.atleast_2d(rec)                              # single-row .rec -> 2D
    label = (rec[:, 3] <= C.IED_TYPE_MAX_POSITIVE).astype(int)
    rec = np.c_[rec, label]                               # [ch, t0, t1, type, lab]
    rec = np.round(rec, 1)
    rec = rec[rec[:, 1].argsort()]
    times = np.unique(rec[:, 1:3], axis=0)
    return rec, times


def process_pairs(pairs, rows):
    """Process EDF experiments for each (subject, source, Mode) triple from the
    SpikeNet1 split CSV; append LUT row dicts to `rows`."""
    flank = round(C.FLANK_SEC * C.FQ)
    n_events = 0

    for subject, source, mode in pairs:
        subj_dir = os.path.join(C.TUEV_EDF_DIR, source, subject)
        if not os.path.isdir(subj_dir):
            print('Missing subject dir (skipping): %s' % subj_dir)
            continue
        exps = sorted({f[:-4] for f in os.listdir(subj_dir) if f.endswith('.edf')})
        for exp in exps:                                 # exp e.g. '00000021_00000001'
            edf_path = os.path.join(subj_dir, exp + '.edf')
            rec_path = os.path.join(subj_dir, exp + '.rec')
            try:
                eeg = preprocess(read_edf_monopolar(edf_path))
            except RuntimeError:
                raise                                    # channel-config error -> fail loudly
            except Exception as e:
                print('skip (read/filter failed): %s (%s)' % (edf_path, e))
                continue

            rec, times = read_rec(rec_path)
            if rec is None:
                continue

            for t0, t1 in times:
                n0 = round(t0 * C.FQ)
                n1 = round(t1 * C.FQ)
                s0 = n0 - flank
                s1 = n1 + flank
                if s0 < 0 or s1 > eeg.shape[1]:
                    continue
                seg = eeg[:, s0:s1]                       # (19, ~ (1+2*FLANK_SEC)*FQ)
                info = rec[(rec[:, 1] == t0) & (rec[:, 2] == t1)]
                target = int(info[:, -1].max())          # 1 if any channel is an IED
                stem = '%s__%d_%d' % (exp, int(round(t0 * 10)), int(round(t1 * 10)))
                np.save(os.path.join(C.TUEV_NPY_DIR, stem + '.npy'), seg.astype(np.float32))
                rows.append(dict(event_file=stem, eeg_file=exp,
                                 total_votes_received=10, fraction_of_yes=float(target),
                                 Mode=mode, source=source, subject=subject,
                                 t_start=float(t0), t_end=float(t1)))
                n_events += 1
        print('  %s/%s [%s]: %d events so far' % (source, subject, mode, n_events))
    print('%d subject pairs -> %d events' % (len(pairs), n_events))


def split_csv_path(folder_name):
    return os.path.join(NLDL_OUTPUT_DIR, folder_name, 'splits', 'subject_split_info.csv')


def load_subject_pairs(folder_name):
    """Return sorted, deduplicated (subject, source, Mode) triples from the
    SpikeNet1 split CSV.

    Mirrors run_spikenet_tuev_split.load_subject_pairs: split 'test' -> 'Test',
    'train' -> 'Train', 'val' -> 'Val'.  Refuses CV folders ('train_pool')
    because SpikeNet2 needs per-subject Train/Val labels.
    """
    csv_path = split_csv_path(folder_name)
    try:
        df = pd.read_csv(csv_path, dtype={'subject': str, 'source': str, 'split': str})
    except FileNotFoundError:
        raise SystemExit('Split CSV not found: %s' % csv_path)
    if (df['split'] == 'train_pool').any():
        raise SystemExit(
            "Split CSV uses 'train_pool' (a cross-validation folder): %s\n"
            'tuev_transfer_data.py needs per-subject Train/Val labels; '
            'use a *_single folder, e.g.:\n'
            '  python tuev_transfer_data.py %s' % (csv_path, FOLDER_NAME_DEFAULT))
    unknown = sorted(set(df['split']) - set(SPLIT_TO_MODE))
    if unknown:
        raise SystemExit('Unknown split value(s) %s in %s' % (unknown, csv_path))
    triples = sorted({(s, c, SPLIT_TO_MODE[sp])
                      for s, c, sp in zip(df['subject'], df['source'], df['split'])})
    if not triples:
        print('Warning: no subject pairs selected from %s' % csv_path)
    return triples


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder_name', nargs='?', default=FOLDER_NAME_DEFAULT,
                    help='NestedDeepLearning output folder containing '
                         'splits/subject_split_info.csv')
    ap.add_argument('--limit', type=int, default=None,
                    help='cap number of (subject, source) pairs (dry run)')
    args = ap.parse_args()

    os.makedirs(C.TUEV_NPY_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(C.TUEV_LUT), exist_ok=True)

    pairs = load_subject_pairs(args.folder_name)
    print('Split CSV: %s  (%d subject pairs)'
          % (split_csv_path(args.folder_name), len(pairs)))
    if args.limit is not None:
        pairs = pairs[:args.limit]
        print('--limit %d: keeping first %d subject pairs' % (args.limit, len(pairs)))

    rows = []
    process_pairs(pairs, rows)

    if not rows:
        raise SystemExit('No events produced. Check TUEV_EDF_DIR (%s), '
                         'split CSV (%s), and ORG_CHANNELS.'
                         % (C.TUEV_EDF_DIR, split_csv_path(args.folder_name)))

    df = pd.DataFrame(rows)
    cols = ['event_file', 'eeg_file', 'total_votes_received', 'fraction_of_yes',
            'Mode', 'source', 'subject', 't_start', 't_end']
    df[cols].to_csv(C.TUEV_LUT, sep=';', index=False)

    print('\nWrote %d events to %s' % (len(df), C.TUEV_NPY_DIR))
    print('Lookup table: %s' % C.TUEV_LUT)
    print('Mode counts:\n%s' % df['Mode'].value_counts().to_string())
    print('Label (fraction_of_yes) counts:\n%s'
          % df['fraction_of_yes'].value_counts().to_string())


if __name__ == '__main__':
    main()
