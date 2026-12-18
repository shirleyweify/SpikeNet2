"""tuev_prediction.py  (mirrors prediction.ipynb)

Run a trained SpikeNet2 checkpoint over the TUEV data and save predictions +
ROC/AUC for BOTH the train set (Mode in {Train,Val}) and the eval set (Mode==Test):

    python tuev_prediction.py --ckpt tuev_spikenet2/Models/tuev_scratch_weights.ckpt
    python tuev_prediction.py --ckpt tuev_spikenet2/Models/tuev_finetune_weights.ckpt

Writes, under PRED_DIR:
    predictions_train.csv, predictions_eval.csv   (lut columns + `preds`)
    ROC_train.png, ROC_eval.png                   (when both classes are present)
    PR_train.png, PR_eval.png                     (precision-recall, AUPRC)
    loss_curve_<mode>.png                         (train/val loss vs epoch, from
        tuev_spikenet2/loss_history_<mode>.csv + .json saved during training;
        marks best epoch and early-stop epoch)

Prints per set: accuracy, recall, precision, specificity, AUPRC, AUC
(threshold 0.5 for the point metrics).
"""
import os
import argparse
import json
import numpy as np
import pandas as pd
import torch
import pytorch_lightning as pl
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.metrics import (roc_curve, auc as sk_auc, roc_auc_score,
                             average_precision_score, precision_recall_curve)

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


def compute_metrics(y, preds):
    """Accuracy/recall/precision/specificity/F1 at threshold 0.5, plus AUPRC and AUC."""
    p = (preds >= 0.5).astype(int)
    tp = int(((p == 1) & (y == 1)).sum())
    tn = int(((p == 0) & (y == 0)).sum())
    fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum())
    n = len(y)
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) > 0 else 0.0)
    return {
        'accuracy': (tp + tn) / n,
        'recall': recall,
        'precision': precision,
        'specificity': tn / (tn + fp),
        'f1': f1,
        'auprc': average_precision_score(y, preds),
        'auc': roc_auc_score(y, preds),
    }


def plot_loss_curve(csv_path, json_path, out_png):
    """Plot train/val loss vs epoch from the training loss history, marking the
    best-model epoch and the epoch where early stopping fired."""
    if not os.path.isfile(csv_path):
        print('Loss history %s not found; skipping loss curve.' % csv_path)
        return
    if not _HAVE_MPL:
        return
    hist = pd.read_csv(csv_path)
    info = {}
    if os.path.isfile(json_path):
        with open(json_path) as f:
            info = json.load(f)
    plt.figure()
    plt.plot(hist['epoch'], hist['train_loss'], label='train loss', marker='.')
    plt.plot(hist['epoch'], hist['val_loss'], label='val loss', marker='.')
    best = info.get('best_epoch')
    stopped = info.get('stopped_epoch')
    if best is not None:
        plt.axvline(best, color='green', linestyle='--', alpha=0.7,
                    label='best epoch %s' % best)
    if stopped is not None and stopped != best:
        plt.axvline(stopped, color='red', linestyle=':', alpha=0.7,
                    label='early stop epoch %s' % stopped)
    plt.xlabel('epoch')
    plt.ylabel('loss')
    plt.title('TUEV train/val loss')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(out_png, dpi=150, bbox_inches='tight')
    plt.close()
    print('Loss curve: %s' % out_png)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ckpt', default=os.path.join(C.MODEL_DIR, 'tuev_scratch_weights.ckpt'))
    ap.add_argument('--tag', default=None,
                    help='suffix for output files (e.g. fold1): '
                         'predictions_<set>_<tag>.csv, ROC/PR_<set>_<tag>.png')
    ap.add_argument('--accelerator', default='gpu', help="'gpu', 'cpu', or 'auto'")
    ap.add_argument('--devices', default=1)
    args = ap.parse_args()

    # Match the matmul precision used in tuev_train_initial_model.py so
    # predictions are numerically consistent with training.
    torch.set_float32_matmul_precision('medium')

    os.makedirs(C.PRED_DIR, exist_ok=True)

    # load_from_checkpoint REQUIRES lr + n_channels (ResNet has no save_hyperparameters).
    model = ResNet.load_from_checkpoint(args.ckpt, lr=C.LR, n_channels=C.N_CHANNELS)
    model.eval()
    trainer = pl.Trainer(devices=args.devices, accelerator=args.accelerator,
                         enable_progress_bar=False, logger=False)

    df = pd.read_csv(C.TUEV_LUT, sep=';')   # note: original prediction.ipynb uses sep=','
    tag_suffix = ('_%s' % args.tag) if args.tag else ''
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
        dl = DataLoader(ds, batch_size=C.BATCH_SIZE, shuffle=False, num_workers=os.cpu_count(),
                        persistent_workers=True)
        preds = np.concatenate([p.detach().cpu().numpy() for p in trainer.predict(model, dl)]).ravel()
        sdf['preds'] = preds

        out_csv = os.path.join(C.PRED_DIR, 'predictions_%s%s.csv' % (name, tag_suffix))
        sdf.to_csv(out_csv, index=False)

        y = sdf['fraction_of_yes'].round().astype(int).values
        if len(np.unique(y)) > 1:
            m = compute_metrics(y, preds)
            print('%s: n=%d pos=%d | acc=%.4f rec=%.4f prec=%.4f spec=%.4f F1=%.4f AUPRC=%.4f AUC=%.4f -> %s'
                  % (name, len(sdf), int(y.sum()), m['accuracy'], m['recall'],
                     m['precision'], m['specificity'], m['f1'], m['auprc'], m['auc'], out_csv))
            if _HAVE_MPL:
                # ROC (AUC)
                fpr, tpr, _ = roc_curve(y, preds)
                plt.figure()
                plt.plot(fpr, tpr, label='AUC = %.3f' % sk_auc(fpr, tpr))
                plt.plot([0, 1], [0, 1], '--', color='grey')
                plt.xlabel('False positive rate')
                plt.ylabel('True positive rate')
                plt.title('TUEV %s ROC' % name)
                plt.legend(loc='lower right')
                plt.savefig(os.path.join(C.PRED_DIR, 'ROC_%s%s.png' % (name, tag_suffix)),
                            dpi=150, bbox_inches='tight')
                plt.close()
                # Precision-Recall (AUPRC)
                prec, rec, _ = precision_recall_curve(y, preds)
                plt.figure()
                plt.plot(rec, prec, label='AUPRC = %.3f' % m['auprc'])
                plt.xlabel('Recall')
                plt.ylabel('Precision')
                plt.title('TUEV %s Precision-Recall' % name)
                plt.legend(loc='lower left')
                plt.grid(alpha=0.3)
                plt.savefig(os.path.join(C.PRED_DIR, 'PR_%s%s.png' % (name, tag_suffix)),
                            dpi=150, bbox_inches='tight')
                plt.close()
        else:
            print('%s: n=%d single-class, metrics n/a -> %s' % (name, len(sdf), out_csv))

    run(df['Mode'].isin(['Train', 'Val']), 'train')   # TUEV train set (train + val)
    run(df['Mode'] == 'Test', 'eval')                 # TUEV eval set

    # Loss curve from training, marked with best/stopping epoch (mode from ckpt name).
    ckpt_name = os.path.basename(args.ckpt)
    mode = ('hardmine' if 'hardmine' in ckpt_name else
            'finetune' if 'finetune' in ckpt_name else 'scratch')
    plot_loss_curve(os.path.join(C.TUEV_OUT_DIR, 'loss_history_%s%s.csv' % (mode, tag_suffix)),
                    os.path.join(C.TUEV_OUT_DIR, 'loss_history_%s%s.json' % (mode, tag_suffix)),
                    os.path.join(C.PRED_DIR, 'loss_curve_%s%s.png' % (mode, tag_suffix)))


if __name__ == '__main__':
    main()
