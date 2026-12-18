"""tuev_cv_run.py

NDL-style 5-fold CV protocol for the TUEV initial-training stage, plus the
final retrain on all 290 train subjects:

    python tuev_cv_run.py

Flow:
  1. Generate lut_tuev_fold1..5.csv (cv5 split) and lut_tuev_fulltrain.csv.
  2. For each fold f: train from scratch on fold LUT (early stopping) and
     evaluate on the FIXED official Test (eval/ 80 subjects).
  3. Report per-fold metrics + mean/std -> predictions/metrics_cv5.csv.
  4. Final retrain on ALL train subjects (no val, fixed epochs = median of the
     folds' stopped epochs), then evaluate on the same Test set.

Hard mining is NOT part of this script (unchanged pipeline).
"""
import os
import subprocess
import sys
import json
import statistics
import numpy as np
import pandas as pd

import tuev_config as C

PY = sys.executable
REPO = os.path.dirname(os.path.abspath(__file__))
N_FOLDS = 5
TRAIN_ARGS = ['--mode', 'scratch', '--patience', '10', '--weight-decay', '1e-4']
CKPT_FMT = os.path.join(C.MODEL_DIR, 'tuev_scratch_fold%d_weights.ckpt')
FULLTRAIN_CKPT = os.path.join(C.MODEL_DIR, 'tuev_scratch_fulltrain_weights.ckpt')


def run(cmd, log_tail=6):
    print('$ ' + ' '.join(cmd))
    r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-2000:])
        print(r.stderr[-2000:])
        raise SystemExit('command failed: %s' % ' '.join(cmd))
    for line in r.stdout.strip().splitlines()[-log_tail:]:
        print('   ' + line)
    return r.stdout


def eval_metrics(ckpt, tag):
    out = run([PY, 'tuev_prediction.py', '--ckpt', ckpt, '--tag', tag])
    ev = pd.read_csv(os.path.join(C.PRED_DIR, 'predictions_eval_%s.csv' % tag))
    y = ev['fraction_of_yes'].round().astype(int).values
    p = ev['preds'].values
    from tuev_prediction import compute_metrics
    m = compute_metrics(y, p)
    m['tag'] = tag
    m['ckpt'] = ckpt
    return m


def main():
    # 1) fold LUTs + fulltrain LUT
    run([PY, 'tuev_relabel_lut.py', '--cv5'])
    run([PY, 'tuev_relabel_lut.py', '--fulltrain'])

    # 2) per-fold train + eval on the fixed official Test (resumable: a fold
    # with both its checkpoint and eval predictions already present is skipped)
    fold_rows = []
    stopped_epochs = []
    for f in range(1, N_FOLDS + 1):
        lut = os.path.join(C.TUEV_OUT_DIR, 'lut_tuev_fold%d.csv' % f)
        eval_csv = os.path.join(C.PRED_DIR, 'predictions_eval_fold%d.csv' % f)
        if os.path.isfile(CKPT_FMT % f):
            if not os.path.isfile(eval_csv):      # training done, eval missing
                eval_metrics(CKPT_FMT % f, 'fold%d' % f)
            else:
                print('fold %d already done, skipping' % f)
        else:
            run([PY, 'tuev_train_initial_model.py', '--lut', lut,
                 '--tag', 'fold%d' % f] + TRAIN_ARGS)
            eval_metrics(CKPT_FMT % f, 'fold%d' % f)
        hist = json.load(open(os.path.join(C.TUEV_OUT_DIR,
                                           'loss_history_scratch_fold%d.json' % f)))
        stopped_epochs.append(hist['stopped_epoch'])
        ev = pd.read_csv(eval_csv)
        y = ev['fraction_of_yes'].round().astype(int).values
        p = ev['preds'].values
        from tuev_prediction import compute_metrics
        m = compute_metrics(y, p)
        fold_rows.append(dict(fold=f, stopped_epoch=hist['stopped_epoch'],
                              accuracy=m['accuracy'], recall=m['recall'],
                              precision=m['precision'], specificity=m['specificity'],
                              F1=m['f1'], AUPRC=m['auprc'], AUC=m['auc']))
        print('fold %d done: AUC=%.4f AUPRC=%.4f (stopped epoch %s)'
              % (f, m['auc'], m['auprc'], hist['stopped_epoch']))

    # 3) per-fold + mean/std report
    cv = pd.DataFrame(fold_rows)
    mean_std = {col: '%.4f +/- %.4f' % (cv[col].mean(), cv[col].std(ddof=1))
                for col in ['accuracy', 'recall', 'precision', 'specificity',
                            'F1', 'AUPRC', 'AUC']}
    cv.loc[len(cv)] = {'fold': 'mean+/-std', **mean_std}
    cv.to_csv(os.path.join(C.PRED_DIR, 'metrics_cv5.csv'), index=False)
    print('\n=== 5-fold CV on fixed official Test ===')
    print(cv.to_string(index=False))

    # 4) final retrain on all train subjects (NDL style)
    epochs = int(round(statistics.median(stopped_epochs)))
    print('\nFinal retrain on ALL 290 train subjects, fixed %d epochs '
          '(median fold stop)' % epochs)
    run([PY, 'tuev_train_initial_model.py',
         '--lut', os.path.join(C.TUEV_OUT_DIR, 'lut_tuev_fulltrain.csv'),
         '--tag', 'fulltrain', '--all-train', '--max-epochs', str(epochs),
         '--mode', 'scratch', '--weight-decay', '1e-4'])

    m = eval_metrics(FULLTRAIN_CKPT, 'fulltrain')
    print('\n=== Full-train model on official Test ===')
    print(m)

    # combined CV + fulltrain summary row appended to the cv CSV
    cv2 = cv[cv['fold'] != 'mean+/-std']
    full = pd.DataFrame([dict(fold='fulltrain', stopped_epoch=epochs,
                              accuracy=m['accuracy'], recall=m['recall'],
                              precision=m['precision'], specificity=m['specificity'],
                              F1=m['f1'], AUPRC=m['auprc'], AUC=m['auc'])])
    pd.concat([cv, full], ignore_index=True).to_csv(
        os.path.join(C.PRED_DIR, 'metrics_cv5.csv'), index=False)
    print('saved -> %s' % os.path.join(C.PRED_DIR, 'metrics_cv5.csv'))


if __name__ == '__main__':
    main()
