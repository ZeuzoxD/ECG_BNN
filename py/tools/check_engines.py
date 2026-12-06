"""
Compare every inference engine with the trained model on every clip.

Run from the repository root:
    python py/tools/check_engines.py                 # both datasets, all engines
    python py/tools/check_engines.py --classes 5 --no-pure

Engines:
  float   the training forward pass in eval mode (the target), written from the training code
  torch   py/inf/inference.py   (reads the .pth)
  pure    py/inf_pure.py        (reads the .bin; slow, runs in parallel)
  c       inf_engine.c + main.c (5-class only; compiled into a small harness that also prints the int64 scores)

For each engine: accuracy, macro-F1, agreement with the float reference, and every mismatching clip.
The integer engines must also agree with each other on the prediction and on the exact int64 scores.
"""

import argparse
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import scipy.io as scio
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'py'))
sys.path.insert(0, str(ROOT / 'py' / 'inf'))
import inference  # noqa: E402
import inf_pure  # noqa: E402

DATASETS = {
    # counts_per_unit: ADC counts per stored unit (5-class .npy is in mV at 200 counts/mV; .mat holds counts)
    5: dict(pth='models/LP_ECG_BNN_5class.pth', data='ECG_Dataset/ECG-5', ext='.npy', counts_per_unit=200,
            bin='extracted_weights/ecg_5class/ecg_5class_weights.bin',
            labels=['N', 'S', 'V', 'F', 'Q']),
    17: dict(pth='models/LP_ECG_BNN_17class.pth', data='ECG_Dataset/ECG-17', ext='.mat', counts_per_unit=1,
             bin='extracted_weights/ecg_17class/ecg_17class_weights.bin',
             labels=['NSR', 'APB', 'AFL', 'AFIB', 'SVTA', 'WPW', 'PVC', 'Bigeminy', 'Trigeminy',
                     'VT', 'IVR', 'VFL', 'Fusion', 'LBBBB', 'RBBBB', 'SDHB', 'PR']),
}
STRIDES = [2, 1, 1, 1, 1, 1]


def list_clips(cfg):
    files = sorted(str(p.relative_to(ROOT)) for p in (ROOT / cfg['data']).glob('*/*' + cfg['ext']))
    labels = [int(Path(f).parent.name.split()[0]) - 1 for f in files]
    return files, np.array(labels)


def load_raw(path):
    # Same reading as py/train/dataset_binary.py
    if path.endswith('.mat'):
        return scio.loadmat(ROOT / path).get('val').tolist()[0]
    return np.load(ROOT / path).tolist()


# ---------------------------------------------------------------- float reference
def float_reference(cfg, files):
    """Training forward pass (eval mode). Also counts exact zeros, where sign() gives 0 in training
    but +1 in the engines, and the integer input rule N*x >= sum(x) that the engines use."""
    sd = torch.load(ROOT / cfg['pth'], map_location='cpu')
    raw = [load_raw(f) for f in files]
    X = torch.tensor(raw, dtype=torch.float32)
    X = (X - torch.mean(X, dim=1, keepdim=True)) / (torch.std(X, dim=1, keepdim=True) + 1e-8)
    x = torch.sign(X).unsqueeze(1)

    R = torch.tensor(raw, dtype=torch.float64) * cfg['counts_per_unit']
    Xi = R.round()
    assert (R - Xi).abs().max() < 1e-6, 'inputs are not whole ADC counts'
    Xi = Xi.to(torch.int64)
    int_bits = torch.where(Xi.shape[1] * Xi >= Xi.sum(dim=1, keepdim=True), 1, -1)
    input_bit_diff = (int_bits != x.squeeze(1)).sum(dim=1)
    input_zeros = (x == 0).sum(dim=(1, 2))

    bn_zeros = torch.zeros(len(files), dtype=torch.long)
    with torch.no_grad():
        for i in range(6):
            p = f'block{i+1}'
            x = F.pad(x, (5, 5), value=-1)
            x = F.conv1d(torch.sign(x), torch.sign(sd[f'{p}.conv.weight']), stride=STRIDES[i])
            x = F.max_pool1d(x, 7, 2)
            x = F.prelu(x, sd[f'{p}.prelu.weight'])
            x = F.batch_norm(x, sd[f'{p}.bn.running_mean'], sd[f'{p}.bn.running_var'],
                             sd[f'{p}.bn.weight'], sd[f'{p}.bn.bias'], training=False, eps=1e-5)
            if i < 5:
                bn_zeros += (x == 0).sum(dim=(1, 2))
        logits = x.mean(dim=2)
    pred = logits.argmax(dim=1).numpy()
    top2 = logits.topk(2, dim=1).values
    logit_ties = (top2[:, 0] == top2[:, 1]).numpy()
    return dict(pred=pred, logit_ties=logit_ties, input_zeros=input_zeros.numpy(),
                bn_zeros=bn_zeros.numpy(), input_bit_diff=input_bit_diff.numpy())


# ---------------------------------------------------------------- integer engines
def run_torch(cfg, files, num_classes):
    """py/inf/inference.py; the int64 scores are captured from its exact_head()."""
    captured = {}
    real_head = inference.exact_head

    def capture(*args, **kwargs):
        scores, logits = real_head(*args, **kwargs)
        captured['scores'] = scores.tolist()
        return scores, logits

    inference.exact_head = capture
    try:
        model = inference.ECG_BNN_MODEL(str(ROOT / cfg['pth']), num_classes, cfg['labels'])
        preds, scores = [], []
        for f in files:
            idx, _ = model.forward(inference.load_ecg(str(ROOT / f), num_classes))
            preds.append(idx)
            scores.append(captured['scores'])
    finally:
        inference.exact_head = real_head
    return np.array(preds), scores


_pure_model = None


def _pure_init(bin_path, num_classes, labels):
    global _pure_model
    with contextlib.redirect_stdout(io.StringIO()):
        _pure_model = inf_pure.ECG_BNN_INFERENCE(bin_path, num_classes, labels)
    real_head = _pure_model.exact_head

    def capture(*args, **kwargs):
        scores, logits = real_head(*args, **kwargs)
        _pure_model.last_scores = scores
        return scores, logits

    _pure_model.exact_head = capture


def _pure_one(args):
    path, num_classes = args
    idx, _ = _pure_model.forward(inf_pure.load_ecg(str(ROOT / path), num_classes))
    return idx, _pure_model.last_scores


def run_pure(cfg, files, num_classes, workers):
    with Pool(workers, _pure_init, (str(ROOT / cfg['bin']), num_classes, cfg['labels'])) as pool:
        out = pool.map(_pure_one, [(f, num_classes) for f in files], chunksize=4)
    return np.array([o[0] for o in out]), [o[1] for o in out]


C_HARNESS = r'''
/* Reads clip paths on stdin; prints "pred score0 score1 ..." per clip. Uses the engine's own
   forward() and then re-runs its exact_head() on the block-6 conv output left in conv_out. */
#define main ecg_main_unused
#include "main.c"
#undef main
#include "inf_engine.c"
#include <stdio.h>

int main(void) {
  static char line[4096];
  static SIGNAL_T signal[INPUT_LENGTH];
  while (fgets(line, sizeof line, stdin)) {
    line[strcspn(line, "\n")] = 0;
    int n = load_ecg_npy(line, signal, INPUT_LENGTH);
    if (n < 0) { printf("ERR\n"); continue; }
    float logits[NUM_CLASSES];
    int pred = predict(signal, n, logits);
    uint16_t len = (uint16_t)n;
    for (int b = 0; b < NUM_BLOCKS - 1; b++) {
      const BlockConfig *c = &block_configs[b];
      len = ((len + 2 * c->conv_p - c->conv_k) / c->conv_s + 1 - c->pool_k) / c->pool_s + 1;
    }
    const BlockConfig *c = &block_configs[NUM_BLOCKS - 1];
    uint16_t conv_len = (len + 2 * c->conv_p - c->conv_k) / c->conv_s + 1, pooled;
    int64_t scores[NUM_CLASSES];
    exact_head(conv_out, scores, c->cout, conv_len, c->pool_k, c->pool_s, &pooled);
    printf("%d", pred);
    for (int k = 0; k < NUM_CLASSES; k++) printf(" %lld", (long long)scores[k]);
    printf("\n");
  }
  return 0;
}
'''


def run_c(files):
    with tempfile.TemporaryDirectory() as tmp:
        src, exe = Path(tmp) / 'harness.c', Path(tmp) / 'harness'
        sig_t = 'int32_t' if 'const int32_t *signal' in (ROOT / 'main.c').read_text() else 'float'
        src.write_text(C_HARNESS.replace('SIGNAL_T', sig_t))
        subprocess.run(['gcc', '-O2', '-std=c99', f'-I{ROOT}', f'-I{ROOT}/extracted_weights/ecg_5class',
                        str(src), '-o', str(exe), '-lm'], check=True)
        out = subprocess.run([str(exe)], input='\n'.join(str(ROOT / f) for f in files) + '\n',
                             capture_output=True, text=True, check=True).stdout.split('\n')
    rows = [list(map(int, line.split())) for line in out if line]
    assert len(rows) == len(files)
    return np.array([r[0] for r in rows]), [r[1:] for r in rows]


# ---------------------------------------------------------------- report
def report(name, files, y, ref, pred):
    acc = (pred == y).mean() * 100
    f1 = f1_score(y, pred, average='macro') * 100
    diff = np.nonzero(pred != ref)[0]
    print(f'  {name:6s} acc {acc:6.2f}%  macro-F1 {f1:6.2f}%  agrees with float on '
          f'{len(files) - len(diff)}/{len(files)} ({(1 - len(diff) / len(files)) * 100:.2f}%)')
    for i in diff:
        print(f'         differs: {files[i]}  float={ref[i]} {name}={pred[i]} true={y[i]}')
    return dict(acc=acc, f1=f1, mismatches=[files[i] for i in diff])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--classes', type=int, nargs='+', choices=[5, 17], default=[5, 17])
    ap.add_argument('--no-pure', action='store_true', help='skip inf_pure.py (slow)')
    ap.add_argument('--no-c', action='store_true')
    ap.add_argument('--workers', type=int, default=os.cpu_count())
    ap.add_argument('--json', help='write per-clip predictions and scores to this file')
    args = ap.parse_args()
    os.chdir(ROOT)

    dump = {}
    for nc in args.classes:
        cfg = DATASETS[nc]
        files, y = list_clips(cfg)
        print(f'\n=== {nc}-class: {len(files)} clips')
        ref = float_reference(cfg, files)

        ties = [(files[i], int(ref['input_zeros'][i]), int(ref['bn_zeros'][i]), bool(ref['logit_ties'][i]))
                for i in range(len(files))
                if ref['input_zeros'][i] or ref['bn_zeros'][i] or ref['logit_ties'][i]]
        print(f'  float reference exact ties (sign(0)=0 in training, +1 in engines): {len(ties)} clips')
        for f, iz, bz, lt in ties:
            print(f'         tie: {f}  input zeros={iz}  BN zeros (blocks 1-5)={bz}  logit tie={lt}')
        nd = np.nonzero(ref['input_bit_diff'])[0]
        print(f'  integer input rule N*x >= sum(x) differs from float32 binarisation on {len(nd)} clips')
        for i in nd:
            print(f'         input bits differ: {files[i]}  samples={ref["input_bit_diff"][i]}')

        results = {'float': report('float', files, y, ref['pred'], ref['pred'])}
        preds, scores = {}, {}
        engines = [('torch', lambda: run_torch(cfg, files, nc))]
        if not args.no_pure:
            engines.append(('pure', lambda: run_pure(cfg, files, nc, args.workers)))
        if nc == 5 and not args.no_c:
            engines.append(('c', lambda: run_c(files)))
        for name, run in engines:
            preds[name], scores[name] = run()
            results[name] = report(name, files, y, ref['pred'], preds[name])

        names = list(preds)
        for a in names:
            for b in names[names.index(a) + 1:]:
                same_pred = int((preds[a] == preds[b]).sum())
                same_scores = sum(sa == sb for sa, sb in zip(scores[a], scores[b]))
                print(f'  {a} vs {b}: same prediction {same_pred}/{len(files)}, '
                      f'identical int64 scores {same_scores}/{len(files)}')
        dump[nc] = dict(files=files, results=results,
                        preds={k: v.tolist() for k, v in preds.items()}, scores=scores,
                        float_pred=ref['pred'].tolist())

    if args.json:
        Path(args.json).write_text(json.dumps(dump))


if __name__ == '__main__':
    main()
