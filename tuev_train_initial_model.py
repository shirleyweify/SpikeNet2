"""tuev_train_initial_model.py  (mirrors train_initial_model.py)

Train SpikeNet2 (ResNet) on the TUEV data produced by tuev_transfer_data.py,
with a switch between training from scratch and fine-tuning the released weights:

    python tuev_train_initial_model.py --mode scratch
    python tuev_train_initial_model.py --mode finetune            # needs FINETUNE_CKPT
    python tuev_train_initial_model.py --mode scratch --fast-dev-run   # 1-batch smoke test
    python tuev_train_initial_model.py --mode scratch --accelerator cpu  # no GPU

Reuses SpikeNet2's own dataset/montage/model/transforms unchanged. No W&B logger
(Lightning's default CSV/TensorBoard logger is used), so no wandb login is needed.
"""
import os
import argparse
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


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mode', choices=['scratch', 'finetune'], default='scratch')
    ap.add_argument('--focal', action='store_true',
                    help='use WeightedFocalLoss (GPU only); default is BCELoss')
    ap.add_argument('--max-epochs', type=int, default=100)
    ap.add_argument('--min-epochs', type=int, default=5)
    ap.add_argument('--accelerator', default='gpu', help="'gpu', 'cpu', or 'auto'")
    ap.add_argument('--devices', default=1)
    ap.add_argument('--fast-dev-run', action='store_true')
    args = ap.parse_args()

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
                          num_workers=os.cpu_count())
    val_dl = DataLoader(val_ds, batch_size=C.BATCH_SIZE, shuffle=False,
                        num_workers=os.cpu_count())

    # --- model ---
    model = build_model(args.mode, args.focal)

    # --- train ---
    ckpt_cb = ModelCheckpoint(dirpath=C.MODEL_DIR, filename='tuev_%s_weights' % args.mode,
                              monitor='val_loss', save_top_k=1)
    callbacks = [EarlyStopping(monitor='val_loss', patience=5), ckpt_cb]
    trainer = pl.Trainer(devices=args.devices, accelerator=args.accelerator,
                         min_epochs=args.min_epochs, max_epochs=args.max_epochs,
                         callbacks=callbacks, fast_dev_run=args.fast_dev_run)
    trainer.fit(model, train_dl, val_dl)
    print('best checkpoint: %s' % ckpt_cb.best_model_path)


if __name__ == '__main__':
    main()
