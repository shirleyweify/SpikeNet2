"""tuev_relabel_lut.py

Re-assign the Mode column of the TUEV LUT from a SpikeNet1 split CSV without
re-running the (slow) EDF preprocessing. The event npy files do not depend on
the split, so only the Mode labels change.

Modes:
    python tuev_relabel_lut.py                        # split: remap TUEV_LUT in place
    python tuev_relabel_lut.py <folder_name>          # another *_single folder
    python tuev_relabel_lut.py --cv5                  # write lut_tuev_fold1..5.csv
    python tuev_relabel_lut.py --fulltrain            # write lut_tuev_fulltrain.csv

split mode: maps each LUT row's (subject, source) to the CSV's split
(test->'Test', train->'Train', val->'Val'; refuses 'train_pool' CV folders),
backs up the current LUT to tuev_spikenet2/lut_tuev_spikenet1_split.csv and
overwrites C.TUEV_LUT in place.

cv5 mode: one LUT per fold. In every fold the official eval subjects are
'Test'; the 290 train-source subjects get the fold's train/val assignment
(train_pool rows are ignored).

fulltrain mode: train source -> all 'Train' (290 subjects), eval source ->
'Test' (the NDL-style final retrain set).
"""
import os
import argparse
import pandas as pd

import tuev_config as C

SPLIT_TO_MODE = {'test': 'Test', 'train': 'Train', 'val': 'Val'}


def load_split_df(csv_path, allow_train_pool=False):
    try:
        df = pd.read_csv(csv_path, dtype={'subject': str, 'source': str,
                                          'split': str, 'fold': str})
    except FileNotFoundError:
        raise SystemExit('Split CSV not found: %s' % csv_path)
    if not allow_train_pool and (df['split'] == 'train_pool').any():
        raise SystemExit("Split CSV uses 'train_pool' (CV folder); for cv5 mode pass "
                         '--cv5, for a single split use a *_single folder:\n  %s' % csv_path)
    unknown = sorted(set(df['split']) - set(SPLIT_TO_MODE) - {'train_pool'})
    if unknown:
        raise SystemExit('Unknown split value(s) %s in %s' % (unknown, csv_path))
    return df


def load_lut():
    if not os.path.isfile(C.TUEV_LUT):
        raise SystemExit('LUT not found: %s' % C.TUEV_LUT)
    return pd.read_csv(C.TUEV_LUT, sep=';',
                       dtype={'eeg_file': str, 'source': str, 'subject': str})


def apply_mapping(df, mapping):
    """Return a copy of the LUT with Mode set from mapping[(subject, source)]."""
    missing = df[[(s, c) not in mapping for s, c in zip(df['subject'], df['source'])]]
    if len(missing):
        raise SystemExit('%d LUT rows have no (subject, source) in the split CSV:\n%s'
                         % (len(missing), missing[['subject', 'source']].to_string()))
    out = df.copy()
    out['Mode'] = [mapping[(s, c)] for s, c in zip(df['subject'], df['source'])]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('folder_name', nargs='?', default=None,
                    help='split CSV folder under NLDL_OUTPUT_DIR (default: config)')
    ap.add_argument('--cv5', action='store_true',
                    help='write lut_tuev_fold1..5.csv from the cv5 split CSV')
    ap.add_argument('--fulltrain', action='store_true',
                    help='write lut_tuev_fulltrain.csv (all 290 train subjects)')
    args = ap.parse_args()

    if args.cv5:
        folder = args.folder_name or C.FOLDER_NAME_CV5
        csv_path = os.path.join(C.NLDL_OUTPUT_DIR, folder, 'splits',
                                'subject_split_info.csv')
        split_df = load_split_df(csv_path, allow_train_pool=True)
        print('Split CSV: %s' % csv_path)

        folds = sorted({int(float(f)) for f in split_df['fold'].dropna()})
        test_map = {(s, c): 'Test' for s, c in
                    zip(split_df.loc[split_df['split'] == 'test', 'subject'],
                        split_df.loc[split_df['split'] == 'test', 'source'])}
        lut = load_lut()
        for f in folds:
            fold_rows = split_df[split_df['fold'] == str(float(f))]
            mapping = dict(test_map)
            mapping.update({(s, c): SPLIT_TO_MODE[sp]
                            for s, c, sp in zip(fold_rows['subject'],
                                                fold_rows['source'],
                                                fold_rows['split'])})
            out = apply_mapping(lut, mapping)
            path = os.path.join(C.TUEV_OUT_DIR, 'lut_tuev_fold%d.csv' % f)
            out.to_csv(path, sep=';', index=False)
            print('fold %d -> %s  (%s)' % (f, path,
                  out['Mode'].value_counts().to_dict()))
        raise SystemExit(0)

    if args.fulltrain:
        folder = args.folder_name or C.FOLDER_NAME_CV5
        csv_path = os.path.join(C.NLDL_OUTPUT_DIR, folder, 'splits',
                                'subject_split_info.csv')
        split_df = load_split_df(csv_path, allow_train_pool=True)
        print('Split CSV: %s' % csv_path)
        mapping = {(s, c): 'Train' if src == 'train' else 'Test'
                   for s, c, src in zip(split_df['subject'], split_df['source'],
                                        split_df['source'])}
        out = apply_mapping(load_lut(), mapping)
        path = os.path.join(C.TUEV_OUT_DIR, 'lut_tuev_fulltrain.csv')
        out.to_csv(path, sep=';', index=False)
        print('fulltrain -> %s  (%s)' % (path, out['Mode'].value_counts().to_dict()))
        raise SystemExit(0)

    # split mode (default): remap TUEV_LUT in place
    folder = args.folder_name or C.FOLDER_NAME_DEFAULT
    csv_path = os.path.join(C.NLDL_OUTPUT_DIR, folder, 'splits',
                            'subject_split_info.csv')
    split_df = load_split_df(csv_path)
    print('Split CSV: %s  (%d subjects)' % (csv_path, len(split_df)))
    mapping = {(s, c): SPLIT_TO_MODE[sp]
               for s, c, sp in zip(split_df['subject'], split_df['source'],
                                   split_df['split'])}
    lut = load_lut()
    backup = os.path.join(C.TUEV_OUT_DIR, 'lut_tuev_spikenet1_split.csv')
    lut.to_csv(backup, sep=';', index=False)
    print('Backup (old split): %s' % backup)

    out = apply_mapping(lut, mapping)
    out.to_csv(C.TUEV_LUT, sep=';', index=False)
    print('\nRelabelled LUT: %s' % C.TUEV_LUT)
    print('Mode counts:\n%s' % out['Mode'].value_counts().to_string())
    print('Subjects per (source, Mode):\n%s'
          % out.groupby(['source', 'Mode'])['subject'].nunique().to_string())
    print('Total rows: %d' % len(out))


if __name__ == '__main__':
    main()
