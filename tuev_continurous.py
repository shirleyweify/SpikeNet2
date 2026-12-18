"""tuev_continurous.py  (mirrors continurous.py)

Run a trained SpikeNet2 checkpoint over the continuous TUEV EDFs of the
Mode=='Train' subjects (from the LUT produced by tuev_transfer_data.py) and
save one score CSV per EDF for the hard-mining step:

    python tuev_continurous.py                     # round 1: scratch checkpoint
    python tuev_continurous.py --ckpt tuev_spikenet2/Models/tuev_hardmine_weights.ckpt
    python tuev_continurous.py --limit 2 --accelerator cpu   # smoke test

Writes, under TUEV_HARDMINE_PRED_DIR, one CSV per EDF (<eeg_file>.csv) with a
single score column and no index: row i is the model score of the 1-s snippet
covering samples [i*SNIPPET_STEP, i*SNIPPET_STEP + FQ*WINDOWSIZE). The same
SNIPPET_STEP is used by tuev_hard_mining.py to map rows back to samples.

NOTE: reading the EDFs requires `mne` (via tuev_transfer_data); inference
requires the lightning/torch environment. Run where both are available.
"""
import os
import argparse
import numpy as np
import pandas as pd
import torch
import pytorch_lightning as pl
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

import tuev_transfer_data          # read_edf_monopolar / preprocess (needs mne)
from sleeplib.montages import CDAC_combine_montage
from sleeplib.transforms import extremes_remover
from sleeplib.Resnet_15.model import ResNet
import tuev_config as C


class TUEVContinuousSnippetDataset(Dataset):
    """numpy-array equivalent of sleeplib.datasets.ContinousToSnippetDataset:
    unfold a (19, T) monopolar signal into 1-s snippets at step SNIPPET_STEP,
    apply the 37-ch montage once on the full signal, then per-snippet
    extremes_remover + 95th-quantile normalization (same as the original).
    """
    def __init__(self, eeg, montage, transform, Fq=C.FQ, window_size=C.WINDOWSIZE,
                 step=C.SNIPPET_STEP):
        # montage on numpy (like BonoboDataset): CDAC_combine_montage uses
        # np.mean, which breaks on torch tensors via __array_function__.
        signal = torch.FloatTensor(montage(eeg))                    # (37, T)
        self.snippets = signal.unfold(
            dimension=1, size=window_size * Fq, step=step).permute(1, 0, 2)  # (n, 37, 128)
        self.transform = transform

    def __len__(self):
        return self.snippets.shape[0]

    def __getitem__(self, idx):
        # numpy path like BonoboDataset: extremes_remover uses numpy-only
        # attributes (signal.size), and the 95th-quantile normalization is
        # computed with np.quantile.
        sig = self.snippets[idx].numpy().copy()
        if self.transform is not None:
            sig = self.transform(sig)
        sig = sig / (np.quantile(np.abs(sig), q=0.95, method='linear',
                                 axis=-1, keepdims=True) + 1e-8)
        return torch.FloatTensor(sig), 0                            # dummy label


def train_eeg_files(lut_df):
    """Sorted unique (eeg_file, source, subject) triples for Mode=='Train' rows."""
    t = lut_df[lut_df['Mode'] == 'Train'][['eeg_file', 'source', 'subject']]
    t = t.drop_duplicates()
    return sorted(t.itertuples(index=False, name=None), key=lambda x: x[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ckpt', default=C.TUEV_CONTINUOUS_CKPT,
                    help='checkpoint used for inference (default: round-1 scratch weights)')
    ap.add_argument('--lut', default=C.TUEV_LUT, help='LUT with Mode/source/subject columns')
    ap.add_argument('--pred-dir', default=C.TUEV_HARDMINE_PRED_DIR)
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--num-workers', type=int, default=0,
                    help='DataLoader workers (0: one DataLoader per EDF is rebuilt, '
                         'worker spawn overhead dominates on Windows)')
    ap.add_argument('--limit', type=int, default=None,
                    help='cap number of EDFs (smoke test)')
    ap.add_argument('--accelerator', default='gpu', help="'gpu', 'cpu', or 'auto'")
    ap.add_argument('--devices', default=1)
    args = ap.parse_args()

    torch.set_float32_matmul_precision('medium')   # match training numerics

    model = ResNet.load_from_checkpoint(args.ckpt, lr=C.LR, n_channels=C.N_CHANNELS)
    model.eval()
    trainer = pl.Trainer(devices=args.devices, accelerator=args.accelerator,
                         enable_progress_bar=False, logger=False)

    df = pd.read_csv(args.lut, sep=';',
                     dtype={'eeg_file': str, 'source': str, 'subject': str})
    files = train_eeg_files(df)
    if args.limit is not None:
        files = files[:args.limit]
    print('%d Train EDFs to score (ckpt: %s)' % (len(files), args.ckpt))

    os.makedirs(args.pred_dir, exist_ok=True)
    montage = CDAC_combine_montage()
    transform = extremes_remover(signal_max=2000, signal_min=20)

    n_done = 0
    for eeg_file, source, subject in tqdm(files, desc='scoring EDFs'):
        edf_path = os.path.join(C.TUEV_EDF_DIR, source, subject, eeg_file + '.edf')
        if not os.path.isfile(edf_path):
            print('  skip (EDF not found): %s' % edf_path)
            continue
        eeg = tuev_transfer_data.preprocess(tuev_transfer_data.read_edf_monopolar(edf_path))
        if eeg.shape[1] < C.WINDOWSIZE * C.FQ:
            print('  skip (shorter than one window): %s' % eeg_file)
            continue

        ds = TUEVContinuousSnippetDataset(eeg, montage, transform)
        dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers)
        scores = np.concatenate(
            [p.detach().cpu().numpy() for p in trainer.predict(model, dl)]).ravel()

        out_csv = os.path.join(args.pred_dir, eeg_file + '.csv')
        pd.DataFrame(scores).to_csv(out_csv, index=False)
        n_done += 1
        print('  %s: %d snippets, %d with score > 0.5 -> %s'
              % (eeg_file, len(scores), int((scores > 0.5).sum()), out_csv))

    print('\nScored %d/%d EDFs -> %s' % (n_done, len(files), args.pred_dir))


if __name__ == '__main__':
    main()
