"""tuev_prediction.py  (mirrors prediction.ipynb)

Run a trained SpikeNet2 checkpoint over the TUEV data and save predictions +
ROC/AUC for BOTH the train set (Mode in {Train,Val}) and the eval set (Mode==Test):

    python tuev_prediction.py --ckpt tuev_spikenet2/Models/tuev_scratch_weights.ckpt
    python tuev_prediction.py --ckpt tuev_spikenet2/Models/tuev_finetune_weights.ckpt

Writes, under PRED_DIR:
    predictions_train.csv, predictions_eval.csv   (lut columns + `preds`)
    ROC_train.png, ROC_eval.png                   (when both classes are present)
"""
import os
import argparse
import numpy as np
import pandas as pd
import pytorch_lightning as pl
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.metrics import roc_curve, auc as sk_auc, roc_auc_score

from sleeplib.datasets import BonoboDataset
from sleeplib.montages import CDAC_combine_montage
from sleeplib.transforms import cut_and_jitter, extremes_remover
from sleeplib.Resnet_15.model import ResNet
import tuev_config as C

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    _HAVE_MPL = True
except Exception:
    _HAVE_MPL = False


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ckpt', default=os.path.join(C.MODEL_DIR, 'tuev_scratch_weights.ckpt'))
    ap.add_argument('--accelerator', default='gpu', help="'gpu', 'cpu', or 'auto'")
    ap.add_argument('--devices', default=1)
    args = ap.parse_args()

    os.makedirs(C.PRED_DIR, exist_ok=True)

    # load_from_checkpoint REQUIRES lr + n_channels (ResNet has no save_hyperparameters).
    model = ResNet.load_from_checkpoint(args.ckpt, lr=C.LR, n_channels=C.N_CHANNELS)
    model.eval()
    trainer = pl.Trainer(devices=args.devices, accelerator=args.accelerator,
                         enable_progress_bar=False, logger=False)

    df = pd.read_csv(C.TUEV_LUT, sep=';')   # note: original prediction.ipynb uses sep=','
    montage = CDAC_combine_montage()
    transform_val = transforms.Compose([
        cut_and_jitter(windowsize=C.WINDOWSIZE, max_offset=0, Fq=C.FQ),
        extremes_remover(signal_max=2000, signal_min=20),
    ])

    def run(mask, name):
        sdf = df[mask].copy()
        if len(sdf) == 0:
            print('%s: no rows, skipping' % name)
            return
        ds = BonoboDataset(sdf, C.TUEV_NPY_DIR, transform=transform_val,
                           montage=montage, window_size=C.WINDOWSIZE, fq=C.FQ)
        dl = DataLoader(ds, batch_size=C.BATCH_SIZE, shuffle=False, num_workers=os.cpu_count())
        preds = np.concatenate([p.detach().cpu().numpy() for p in trainer.predict(model, dl)]).ravel()
        sdf['preds'] = preds

        out_csv = os.path.join(C.PRED_DIR, 'predictions_%s.csv' % name)
        sdf.to_csv(out_csv, index=False)

        y = sdf['fraction_of_yes'].round().astype(int).values
        if len(np.unique(y)) > 1:
            a = roc_auc_score(y, preds)
            print('%s: n=%d pos=%d AUC=%.4f -> %s' % (name, len(sdf), int(y.sum()), a, out_csv))
            if _HAVE_MPL:
                fpr, tpr, _ = roc_curve(y, preds)
                plt.figure()
                plt.plot(fpr, tpr, label='AUC = %.3f' % sk_auc(fpr, tpr))
                plt.plot([0, 1], [0, 1], '--', color='grey')
                plt.xlabel('False positive rate')
                plt.ylabel('True positive rate')
                plt.title('TUEV %s ROC' % name)
                plt.legend(loc='lower right')
                plt.savefig(os.path.join(C.PRED_DIR, 'ROC_%s.png' % name), dpi=150,
                            bbox_inches='tight')
                plt.close()
        else:
            print('%s: n=%d single-class, AUC n/a -> %s' % (name, len(sdf), out_csv))

    run(df['Mode'].isin(['Train', 'Val']), 'train')   # TUEV train set (train + val)
    run(df['Mode'] == 'Test', 'eval')                 # TUEV eval set


if __name__ == '__main__':
    main()
