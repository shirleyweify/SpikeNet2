"""tuev_train_initial_model.py  (mirrors train_initial_model.py)

Train SpikeNet2 (ResNet) on the TUEV data produced by tuev_transfer_data.py,
with a switch between training from scratch and fine-tuning the released weights:

    python tuev_train_initial_model.py --mode scratch
    python tuev_train_initial_model.py --mode finetune            # needs FINETUNE_CKPT
    python tuev_train_initial_model.py --mode scratch --fast-dev-run   # 1-batch smoke test
    python tuev_train_initial_model.py --mode scratch --accelerator cpu  # no GPU
    python tuev_train_initial_model.py --mode scratch --patience 10 --weight-decay 1e-4

Reuses SpikeNet2's own dataset/montage/model/transforms unchanged. No W&B logger
(Lightning's default CSV/TensorBoard logger is used), so no wandb login is needed.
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

from sleeplib.datasets import BonoboDataset
from sleeplib.montages import CDAC_combine_montage
from sleeplib.transforms import cut_and_jitter, channel_flip, extremes_remover
from sleeplib.Resnet_15.model import ResNet
import tuev_config as C


def build_model(mode, focal):
    """scratch -> fresh ResNet; finetune -> load released 37ch weights, then continue training."""
    if mode == 'scratch':
        return ResNet(lr=C.LR, n_channels=C.N_CHANNELS, Focal_loss=focal)

    # finetune
    try:
        model = ResNet.load_from_checkpoint(C.FINETUNE_CKPT, lr=C.LR, n_channels=C.N_CHANNELS)
    except Exception as e:
        # Fall back if the file is a bare state_dict rather than a Lightning checkpoint.
        print('load_from_checkpoint failed (%s); trying raw state_dict' % e)
        model = ResNet(lr=C.LR, n_channels=C.N_CHANNELS)
        sd = torch.load(C.FINETUNE_CKPT, map_location='cpu')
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
    ap.add_argument('--mode', choices=['scratch', 'finetune'], default='scratch')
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
    # Remove this line if you need bit-exact fp32 results.
    torch.set_float32_matmul_precision('medium')

    os.makedirs(C.MODEL_DIR, exist_ok=True)

    # --- data ---
    df = pd.read_csv(C.TUEV_LUT, sep=';')
    sub = df[df['total_votes_received'] > 2]
    train_df = sub[sub['Mode'] == 'Train']
    val_df = sub[sub['Mode'] == 'Val']
    print('train events: %d | val events: %d' % (len(train_df), len(val_df)))
    if len(train_df) == 0 or len(val_df) == 0:
        raise SystemExit('Empty Train or Val split in %s. Run tuev_transfer_data.py first.'
                         % C.TUEV_LUT)

    montage = CDAC_combine_montage()
    transform_train = transforms.Compose([
        cut_and_jitter(windowsize=C.WINDOWSIZE, max_offset=0.1, Fq=C.FQ),
        channel_flip(p=0.5),
        extremes_remover(signal_max=2000, signal_min=20),
    ])
    transform_val = transforms.Compose([
        cut_and_jitter(windowsize=C.WINDOWSIZE, max_offset=0, Fq=C.FQ),
        extremes_remover(signal_max=2000, signal_min=20),
    ])

    train_ds = BonoboDataset(train_df, C.TUEV_NPY_DIR, transform=transform_train,
                             montage=montage, window_size=C.WINDOWSIZE, fq=C.FQ)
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
    ckpt_cb = ModelCheckpoint(dirpath=C.MODEL_DIR, filename='tuev_%s_weights' % args.mode,
                              monitor='val_loss', save_top_k=1)
    loss_rec = LossRecorder(os.path.join(C.TUEV_OUT_DIR, 'loss_history_%s.csv' % args.mode))
    callbacks = [EarlyStopping(monitor='val_loss', patience=args.patience), ckpt_cb, loss_rec]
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
    hist_json = os.path.join(C.TUEV_OUT_DIR, 'loss_history_%s.json' % args.mode)
    with open(hist_json, 'w') as f:
        json.dump({'best_epoch': best_epoch, 'stopped_epoch': trainer.current_epoch,
                   'best_model_path': ckpt_cb.best_model_path}, f, indent=2)
    print('best epoch: %s | stopped epoch: %s' % (best_epoch, trainer.current_epoch))


if __name__ == '__main__':
    main()
