"""tuev_train_hard_mining.py  (mirrors train_hard_mining.py)

Retrain SpikeNet2 (ResNet) on the hard-mining LUT produced by
tuev_hard_mining.py (original annotations + mined hard negatives):

    python tuev_train_hard_mining.py --lut tuev_spikenet2/lut_tuev_round2.csv
    python tuev_train_hard_mining.py --lut tuev_spikenet2/lut_tuev_round2.csv --fast-dev-run
    python tuev_train_hard_mining.py --lut tuev_spikenet2/lut_tuev_round2.csv \\
        --mode finetune --patience 10 --weight-decay 1e-4

Train set uses sleeplib's Hardmine_BonoboDataset (positives = fraction_of_yes
>= 0.75, Mode=='Train', with num_pos_augmentations duplications; the
transform= plus transform_pos/transform_neg double application is the
original's behavior and is kept verbatim). Val set is a plain BonoboDataset.

Checkpoint: tuev_spikenet2/Models/tuev_hardmine_weights.ckpt (stable name, no
epoch suffix, so the next round's tuev_continurous.py --ckpt path is fixed).
"""
import os
import argparse
import json
import re
import pandas as pd
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.callbacks.early_stopping import EarlyStopping
from torch.utils.data import DataLoader
from torchvision import transforms

from sleeplib.datasets import BonoboDataset, Hardmine_BonoboDataset
from sleeplib.montages import CDAC_combine_montage
from sleeplib.transforms import cut_and_jitter, channel_flip, extremes_remover
from sleeplib.Resnet_15.model import ResNet
import tuev_config as C


def build_model(mode, focal):
    """scratch -> fresh ResNet; finetune -> continue from the previous round's
    hard-mining checkpoint."""
    if mode == 'scratch':
        return ResNet(lr=C.LR, n_channels=C.N_CHANNELS, Focal_loss=focal)

    # finetune
    if not os.path.isfile(C.TUEV_HARDMINE_CKPT):
        raise SystemExit('finetune mode needs %s. Run a scratch round first '
                         'or pass --mode scratch.' % C.TUEV_HARDMINE_CKPT)
    try:
        model = ResNet.load_from_checkpoint(C.TUEV_HARDMINE_CKPT,
                                            lr=C.LR, n_channels=C.N_CHANNELS)
    except Exception as e:
        print('load_from_checkpoint failed (%s); trying raw state_dict' % e)
        model = ResNet(lr=C.LR, n_channels=C.N_CHANNELS)
        sd = torch.load(C.TUEV_HARDMINE_CKPT, map_location='cpu')
        if isinstance(sd, dict) and 'state_dict' in sd:
            sd = sd['state_dict']
        model.load_state_dict(sd)
    model.Focal_loss = focal
    model.lr = C.LR
    return model


class LossRecorder(pl.Callback):
    """Save per-epoch train/val losses to CSV (flushed every epoch so
    interrupted runs keep their history)."""
    def __init__(self, csv_path):
        super().__init__()
        self.csv_path = csv_path
        self.rows = []

    def on_validation_epoch_end(self, trainer, pl_module):
        m = trainer.callback_metrics
        self.rows.append({
            'epoch': trainer.current_epoch,
            'train_loss': float(m.get('train_loss_epoch', float('nan'))),
            'val_loss': float(m.get('val_loss', float('nan'))),
        })
        pd.DataFrame(self.rows).to_csv(self.csv_path, index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--lut', default=C.TUEV_LUT,
                    help='LUT to train on (e.g. tuev_spikenet2/lut_tuev_round2.csv)')
    ap.add_argument('--mode', choices=['scratch', 'finetune'], default='scratch',
                    help='finetune starts from TUEV_HARDMINE_CKPT (previous round)')
    ap.add_argument('--focal', action='store_true',
                    help='use WeightedFocalLoss (GPU only); default is BCELoss')
    ap.add_argument('--max-epochs', type=int, default=100)
    ap.add_argument('--min-epochs', type=int, default=5)
    ap.add_argument('--patience', type=int, default=5,
                    help='EarlyStopping patience: epochs without val_loss '
                         'improvement before stopping')
    ap.add_argument('--weight-decay', type=float, default=0,
                    help='Adam L2 regularization (e.g. 1e-4); default 0 = off')
    ap.add_argument('--accelerator', default='gpu', help="'gpu', 'cpu', or 'auto'")
    ap.add_argument('--devices', default=1)
    ap.add_argument('--fast-dev-run', action='store_true')
    args = ap.parse_args()

    # Use Tensor Cores on RTX 50xx: TF32/bf16 GEMMs instead of full fp32.
    torch.set_float32_matmul_precision('medium')

    os.makedirs(C.MODEL_DIR, exist_ok=True)

    # --- data ---
    df = pd.read_csv(args.lut, sep=';')
    sub = df[df['total_votes_received'] > 2]      # mined rows have 3 votes -> kept
    train_df = sub[sub['Mode'] == 'Train']
    val_df = sub[sub['Mode'] == 'Val']
    print('train events: %d | val events: %d' % (len(train_df), len(val_df)))
    if len(train_df) == 0 or len(val_df) == 0:
        raise SystemExit('Empty Train or Val split in %s. Run tuev_hard_mining.py first.'
                         % args.lut)

    montage = CDAC_combine_montage()
    transform_train_pos = transforms.Compose([
        cut_and_jitter(windowsize=C.WINDOWSIZE, max_offset=0.1, Fq=C.FQ),
        channel_flip(p=0.5),
        extremes_remover(signal_max=2000, signal_min=20),
    ])
    transform_train_neg = transforms.Compose([
        cut_and_jitter(windowsize=C.WINDOWSIZE, max_offset=0.1, Fq=C.FQ),
        channel_flip(p=0.5),
        extremes_remover(signal_max=2000, signal_min=20),
    ])
    transform_val = transforms.Compose([
        cut_and_jitter(windowsize=C.WINDOWSIZE, max_offset=0, Fq=C.FQ),
        extremes_remover(signal_max=2000, signal_min=20),
    ])

    # NOTE: transform= plus transform_pos/transform_neg double-applies the
    # compose (Hardmine_BonoboDataset._preprocess applies transform first,
    # then pos/neg by label). This mirrors train_hard_mining.py verbatim.
    train_ds = Hardmine_BonoboDataset(
        train_df, C.TUEV_NPY_DIR,
        transform=transform_train_pos,
        transform_pos=transform_train_pos,
        transform_neg=transform_train_neg,
        montage=montage, window_size=C.WINDOWSIZE, fq=C.FQ,
        num_pos_augmentations=C.HARDMINE_NUM_POS_AUGMENTATIONS)
    val_ds = BonoboDataset(val_df, C.TUEV_NPY_DIR, transform=transform_val,
                           montage=montage, window_size=C.WINDOWSIZE, fq=C.FQ)
    train_dl = DataLoader(train_ds, batch_size=C.BATCH_SIZE, shuffle=True,
                          num_workers=os.cpu_count(), persistent_workers=True)
    val_dl = DataLoader(val_ds, batch_size=C.BATCH_SIZE, shuffle=False,
                        num_workers=os.cpu_count(), persistent_workers=True)

    # --- model ---
    model = build_model(args.mode, args.focal)
    model.weight_decay = args.weight_decay

    # --- train ---
    ckpt_cb = ModelCheckpoint(dirpath=C.MODEL_DIR, filename='tuev_hardmine_weights',
                              monitor='val_loss', save_top_k=1)
    loss_rec = LossRecorder(os.path.join(C.TUEV_OUT_DIR, 'loss_history_hardmine.csv'))
    callbacks = [EarlyStopping(monitor='val_loss', patience=args.patience),
                 ckpt_cb, loss_rec]
    trainer = pl.Trainer(devices=args.devices, accelerator=args.accelerator,
                         min_epochs=args.min_epochs, max_epochs=args.max_epochs,
                         callbacks=callbacks, fast_dev_run=args.fast_dev_run)
    trainer.fit(model, train_dl, val_dl)
    print('best checkpoint: %s' % ckpt_cb.best_model_path)

    # --- record best/stopping epoch next to the loss history ---
    best_epoch = None
    m = re.search(r'epoch=(\d+)', ckpt_cb.best_model_path)
    if m:
        best_epoch = int(m.group(1))
    hist_json = os.path.join(C.TUEV_OUT_DIR, 'loss_history_hardmine.json')
    with open(hist_json, 'w') as f:
        json.dump({'best_epoch': best_epoch, 'stopped_epoch': trainer.current_epoch,
                   'best_model_path': ckpt_cb.best_model_path}, f, indent=2)
    print('best epoch: %s | stopped epoch: %s' % (best_epoch, trainer.current_epoch))


if __name__ == '__main__':
    main()
