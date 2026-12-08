"""tuev_hard_mining.py  (mirrors hard_mining.ipynb cells 1+2)

Select hard-negative 3-s segments from the continuous TUEV EDFs of the
Mode=='Train' subjects, using the per-EDF snippet scores written by
tuev_continurous.py, then append them to the LUT for the next training round:

    python tuev_hard_mining.py --round 1          # lut_tuev.csv -> lut_tuev_round2.csv
    python tuev_hard_mining.py --round 2          # lut_tuev_round2.csv -> lut_tuev_round3.csv
    python tuev_hard_mining.py --limit 2 --dry-run  # smoke test, no writes

Selection logic (ported from hard_mining.ipynb, with two deliberate fixes):
  * score > HARDMINE_THRESHOLD (0.4) -> candidate snippet
  * consecutive candidate indices form clusters; clusters of length >=
    HARDMINE_CLUSTER_LEN (2) are kept
  * per cluster, keep the snippet with the maximum score
  * dedup in SAMPLE space: a kept start must be > HARDMINE_MIN_SPACING (384)
    samples from the previous kept start; if closer, the previous is popped
    and the current is NOT kept (original pop semantics, ported verbatim)
  * fix 1: snippet index -> sample offset is idx * SNIPPET_STEP (32), so the
    mapping matches tuev_continurous.py exactly (the original's time_step=8
    was inconsistent with its own 32-sample snippet hop)
  * fix 2: dedup spacing is measured in samples (3 s), not in snippet indices

Exclusions: a mined window [s, s+HARDMINE_WINDOW) is dropped if it runs past
the end of the EDF or overlaps ANY .rec-annotated interval (BCKG/EYEM/ARTF/IED
included - only pure background is mined, since annotated events are already
in the LUT). Mined windows are written directly to TUEV_NPY_DIR as
(19, HARDMINE_WINDOW) float32 npy; the appended LUT rows carry
total_votes_received=3, fraction_of_yes=0, Mode='Train'.

NOTE: reading the EDFs requires `mne` (via tuev_transfer_data); this step needs
numpy/pandas/mne only (no torch).
"""
import os
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm

import tuev_transfer_data          # read_edf_monopolar / preprocess / read_rec
import tuev_config as C

LUT_COLUMNS = ['event_file', 'eeg_file', 'total_votes_received', 'fraction_of_yes',
               'Mode', 'source', 'subject', 't_start', 't_end']


def hard_mine(scores, threshold, cluster_len):
    """Return ascending snippet indices of the cluster-maxima false positives."""
    cand = np.nonzero(scores > threshold)[0]                      # strict >
    if len(cand) == 0:
        return []
    runs = np.split(cand, np.nonzero(np.diff(cand) != 1)[0] + 1)  # consecutive runs
    maxima = [int(r[np.argmax(scores[r])]) for r in runs if len(r) >= cluster_len]
    return sorted(maxima)


def dedup_starts(starts, min_spacing):
    """Sample-space dedup with the original pop semantics: when a start is
    within min_spacing of the last kept one, the last kept one is popped and
    the current one is NOT appended (both are dropped)."""
    kept = []
    for s in starts:
        if not kept or s - kept[-1] > min_spacing:
            kept.append(s)
        else:                                  # s - kept[-1] <= min_spacing
            kept.pop()
    return kept


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--round', type=int, default=1,
                    help='mining round; in-LUT = TUEV_LUT (round 1) or '
                         'lut_tuev_round{N}.csv, out-LUT = lut_tuev_round{N+1}.csv')
    ap.add_argument('--in-lut', default=None, help='override the round-based in-LUT')
    ap.add_argument('--out-lut', default=None, help='override the round-based out-LUT')
    ap.add_argument('--pred-dir', default=C.TUEV_HARDMINE_PRED_DIR,
                    help='dir with <eeg_file>.csv score files from tuev_continurous.py')
    ap.add_argument('--npy-dir', default=C.TUEV_NPY_DIR,
                    help='where mined windows are written (same dir the datasets read)')
    ap.add_argument('--threshold', type=float, default=C.HARDMINE_THRESHOLD)
    ap.add_argument('--cluster-len', type=int, default=C.HARDMINE_CLUSTER_LEN)
    ap.add_argument('--min-spacing', type=int, default=C.HARDMINE_MIN_SPACING,
                    help='min samples between mined window starts (3 s = 384)')
    ap.add_argument('--window-sec', type=float, default=C.HARDMINE_WINDOW_SEC)
    ap.add_argument('--limit', type=int, default=None, help='cap number of EDFs')
    ap.add_argument('--dry-run', action='store_true',
                    help='run the full selection but write nothing')
    args = ap.parse_args()

    window = int(args.window_sec * C.FQ)

    in_lut = args.in_lut or (C.TUEV_LUT if args.round <= 1 else C.lut_round_path(args.round))
    out_lut = args.out_lut or C.lut_round_path(args.round + 1)
    if not os.path.isfile(in_lut):
        raise SystemExit('in-LUT not found: %s' % in_lut)

    df = pd.read_csv(in_lut, sep=';',
                     dtype={'eeg_file': str, 'source': str, 'subject': str})
    triples = sorted(
        df[df['Mode'] == 'Train'][['eeg_file', 'source', 'subject']]
        .drop_duplicates().itertuples(index=False, name=None), key=lambda x: x[0])
    if args.limit is not None:
        triples = triples[:args.limit]
    print('%d Train EDFs to mine (in-LUT %s -> out-LUT %s)'
          % (len(triples), in_lut, out_lut))

    if not args.dry_run:
        os.makedirs(args.npy_dir, exist_ok=True)

    rows = []
    n_files, n_cand, n_cluster, n_mined, n_excluded = 0, 0, 0, 0, 0
    for eeg_file, source, subject in tqdm(triples, desc='mining'):
        pred_csv = os.path.join(args.pred_dir, eeg_file + '.csv')
        if not os.path.isfile(pred_csv):
            print('  skip (score CSV not found): %s' % pred_csv)
            continue
        scores = pd.read_csv(pred_csv).iloc[:, 0].to_numpy()

        maxima = hard_mine(scores, args.threshold, args.cluster_len)
        starts = [int(m) * C.SNIPPET_STEP for m in maxima]
        kept = dedup_starts(starts, args.min_spacing)
        n_cand += int((scores > args.threshold).sum())
        n_cluster += len(maxima)
        if not kept:
            continue
        n_files += 1

        rec_path = os.path.join(C.TUEV_EDF_DIR, source, subject, eeg_file + '.rec')
        rec, times = tuev_transfer_data.read_rec(rec_path)
        intervals = ([(round(t0 * C.FQ), round(t1 * C.FQ)) for t0, t1 in times]
                     if times is not None else [])

        eeg = tuev_transfer_data.preprocess(
            tuev_transfer_data.read_edf_monopolar(
                os.path.join(C.TUEV_EDF_DIR, source, subject, eeg_file + '.edf')))

        for s in kept:
            if s + window > eeg.shape[1]:                       # bounds
                n_excluded += 1
                continue
            if any(s < b and s + window > a for a, b in intervals):  # overlaps .rec
                n_excluded += 1
                continue
            n_mined += 1
            if args.dry_run:
                continue
            np.save(os.path.join(args.npy_dir, '%s_%d.npy' % (eeg_file, s)),
                    eeg[:, s:s + window].astype(np.float32))
            rows.append(dict(event_file='%s_%d' % (eeg_file, s), eeg_file=eeg_file,
                             total_votes_received=C.HARDMINE_TOTAL_VOTES,
                             fraction_of_yes=0, Mode='Train',
                             source=source, subject=subject,
                             t_start=s / C.FQ, t_end=(s + window) / C.FQ))
        print('  %s: %d candidates, %d clusters, %d kept, %d mined'
              % (eeg_file, int((scores > args.threshold).sum()), len(maxima),
                 len(kept), n_mined))

    new_df = pd.DataFrame(rows, columns=LUT_COLUMNS)
    if not args.dry_run:
        # write the out-LUT even if nothing was mined, to keep round numbering monotonic
        pd.concat([df, new_df], ignore_index=True).to_csv(out_lut, sep=';', index=False)

    print('\nSummary: %d EDFs processed | %d candidates | %d clusters | %d mined | %d excluded'
          % (n_files, n_cand, n_cluster, n_mined, n_excluded))
    print('mined npy -> %s' % args.npy_dir)
    print('%s: %d rows -> %d rows' % (out_lut, len(df), len(df) + len(rows)))
    if len(rows) == 0:
        print('WARNING: nothing mined this round (threshold too strict?); '
              'out-LUT is a copy of the in-LUT.')


if __name__ == '__main__':
    main()
