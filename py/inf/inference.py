import torch
import numpy as np
import argparse
import random
import sys
from pathlib import Path

# Threshold folding is shared with the exporter so the .pth path and the .bin/.h path stay identical
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from export_weights import compute_thresholds, THR_GE, THR_LE, THR_ALWAYS_POS  # noqa: E402

PAD_VALUE = -1        # matches nn.ConstantPad1d(value=-1) used in training
HEAD_FRAC_BITS = 16   # fixed-point fractional bits of the output head (same as export_weights.py)
ADC_COUNTS_PER_MV = 200  # MIT-BIH gain: the 5-class .npy clips are in mV, multiples of 1/200 mV

def pad_1d(x, pad, val=1):
    if pad == 0: return x
    C, L = x.shape
    left = torch.full((C, pad), val, dtype=x.dtype, device=x.device)
    right = torch.full((C, pad), val, dtype=x.dtype, device=x.device)
    return torch.cat([left, x, right], dim=1)

def binary_conv1d(x, w, stride=1, padding=0):
    Cin, L = x.shape
    Cout, _, K = w.shape

    x = pad_1d(x, padding, val=PAD_VALUE)
    x_unf = x.unfold(1, K, stride).permute(1, 0, 2)
    xnor = (x_unf.unsqueeze(1) == w.unsqueeze(0))
    popcount = xnor.sum(dim=(2, 3))
    out = (2 * popcount - Cin * K).T
    return out

def maxpool_int(x, k=7, s=2):
    out = x.unfold(1, k, s).amax(dim=2)
    return out

def branch_rule(x, thr, mode):
    # +1 iff x >= thr (THR_GE), x <= thr (THR_LE), always (THR_ALWAYS_POS) or never (THR_ALWAYS_NEG)
    thr = thr.view(-1, 1)
    mode = mode.view(-1, 1)
    return torch.where(mode == THR_GE, x >= thr,
                       torch.where(mode == THR_LE, x <= thr, mode == THR_ALWAYS_POS))

def threshold_activation(x, params, pool_k=7, pool_s=2):
    # Exact fused PReLU + BatchNorm + sign on the pooled integers (same rule as inf_engine.c)
    thr_pos, thr_neg, mode_pos, mode_neg = params

    x_pool = maxpool_int(x, pool_k, pool_s)
    out_pos = branch_rule(x_pool, thr_pos, mode_pos)
    out_neg = branch_rule(x_pool, thr_neg, mode_neg)
    plus = torch.where(x_pool >= 0, out_pos, out_neg)

    out = torch.where(plus,
                      torch.ones_like(x_pool),
                      -torch.ones_like(x_pool))
    return out

def compute_head(bn_w, bn_b, bn_m, bn_v, prelu_w, eps=1e-5):
    # Same computation as WeightExtractor.compute_head in export_weights.py
    one = 2 ** HEAD_FRAC_BITS
    s = torch.sqrt(bn_v + eps)
    scale = bn_w / s
    bias = bn_b - bn_w * bn_m / s
    slope = prelu_w.expand_as(bn_m)
    to_fixed = lambda t: (t * one).round().to(torch.int32).to(torch.int64)
    return to_fixed(scale), to_fixed(slope), to_fixed(bias)

def exact_head(x, head, pool_k=7, pool_s=2):
    """Last block: MaxPool + PReLU + BatchNorm + mean, in integers (mirrors exact_head in inf_engine.c).
    scores = logit * L * 2^(2*HEAD_FRAC_BITS); logits are for display only."""
    scale, slope, bias = head
    one = 2 ** HEAD_FRAC_BITS
    x_pool = maxpool_int(x, pool_k, pool_s).to(torch.int64)
    L = x_pool.shape[1]
    sum_pos = x_pool.clamp(min=0).sum(dim=1)
    sum_neg = x_pool.clamp(max=0).sum(dim=1)
    scores = scale * (sum_pos * one + slope * sum_neg) + bias * L * one
    logits = scores.double() / (L * one * one)
    return scores, logits

class ECG_BNN_MODEL:
    def __init__(self, pth_path, num_classes=5, labels=['N', 'S', 'V', 'F', 'Q']):
        self.LABELS = labels
        self.num_classes = num_classes
        self.blocks = [
            [1, 8, 7, 2, 5, 7, 2],
            [8, 16, 7, 1, 5, 7, 2],
            [16, 32, 7, 1, 5, 7, 2],
            [32, 32, 7, 1, 5, 7, 2],
            [32, 64, 7, 1, 5, 7, 2],
            [64, num_classes, 7, 1, 5, 7, 2],
        ]
        self._load_params(pth_path)

    def _load_params(self, pth_path):
        sd = torch.load(pth_path, map_location="cpu")
        self.weights = [torch.sign(sd[f'block{i+1}.conv.weight']) for i in range(6)]
        self.thresholds = []
        for i in range(5):  # block 6 uses the exact head
            bn = f'block{i+1}'
            _, cin, k = self.weights[i].shape
            params = compute_thresholds(
                sd[f'{bn}.bn.weight'],
                sd[f'{bn}.bn.bias'],
                sd[f'{bn}.bn.running_mean'],
                sd[f'{bn}.bn.running_var'],
                sd[f'{bn}.prelu.weight'],
                max_abs=cin * k,
            )
            self.thresholds.append(tuple(torch.from_numpy(p).long() for p in params))
        self.head = compute_head(
            sd['block6.bn.weight'],
            sd['block6.bn.bias'],
            sd['block6.bn.running_mean'],
            sd['block6.bn.running_var'],
            sd['block6.prelu.weight'],
        )

    def preprocess(self, sig):
        # sign((x - mean) / (std + eps)) without floating point: x >= mean  <=>  N*x >= sum(x).
        # The samples must be whole numbers (ADC counts).
        x = torch.from_numpy(np.asarray(sig, dtype=np.float64))
        xi = x.to(torch.int64)
        if not torch.equal(xi.double(), x):
            raise ValueError("input samples must be whole numbers")
        bits = torch.where(xi.numel() * xi >= xi.sum(), 1.0, -1.0)
        return bits.unsqueeze(0)

    def forward(self, sig):
        x = self.preprocess(sig)
        for i in range(6):
            cfg = self.blocks[i]
            in_ch, out_ch, conv_k, conv_s, conv_p, pool_k, pool_s = cfg
            x = binary_conv1d(x, self.weights[i], stride=conv_s, padding=conv_p)
            if i == 5:
                # Last block: exact output head instead of binarizing
                scores, logits = exact_head(x, self.head, pool_k, pool_s)
                break
            x = threshold_activation(x, self.thresholds[i], pool_k, pool_s)

        pred_idx = torch.argmax(scores).item()
        return pred_idx, logits

    def predict(self, sig, debug=False):
        idx, logits = self.forward(sig)
        return idx, self.LABELS[idx], logits

def load_ecg(path, classes_num=5):
    if classes_num == 17:
        import scipy.io as scio
        data_train = scio.loadmat(path)
        data_arr = data_train.get('val')
        return np.asarray(data_arr).squeeze()
    else:
        arr = np.load(path, allow_pickle=True)
        if arr.dtype == object:
            arr = np.array(arr.tolist())
        # mV -> whole ADC counts (exact: every sample is a multiple of 1/200 mV)
        scaled = np.asarray(arr, dtype=np.float64).squeeze() * ADC_COUNTS_PER_MV
        counts = np.round(scaled)
        if np.abs(scaled - counts).max() > 1e-6:
            raise ValueError(f"{path}: samples are not whole multiples of 1/{ADC_COUNTS_PER_MV} mV")
        return counts.astype(np.int64)

def sample_files(root, n=50, classes_num=5):
    files = []
    file_ext = '*.npy' if classes_num == 5 else '*.mat'
    for d in sorted(Path(root).glob('*')):
        if d.is_dir():
            files.extend(d.glob(file_ext))
    random.seed(62)
    return random.sample(files, min(n, len(files)))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--c', type=int, choices=[5, 17], default=5)
    parser.add_argument('--n', type=int, default=100)
    args = parser.parse_args()

    if args.c == 17:
        pth_path = "models/LP_ECG_BNN_17class.pth"
        data_path = "ECG_Dataset/ECG-17"
        labels = ['NSR', 'APB', 'AFL', 'AFIB', 'SVTA', 'WPW', 'PVC', 'Bigeminy',
                  'Trigeminy', 'VT', 'IVR', 'VFL', 'Fusion', 'LBBBB', 'RBBBB', 'SDHB', 'PR']
    else:
        pth_path = "models/LP_ECG_BNN_5class.pth"
        data_path = "ECG_Dataset/ECG-5"
        labels = ['N', 'S', 'V', 'F', 'Q']

    model = ECG_BNN_MODEL(pth_path=pth_path, num_classes=args.c, labels=labels)
    files = sample_files(data_path, args.n, args.c)
    correct = 0

    for i, f in enumerate(files, 1):
        sig = load_ecg(f, args.c)
        gt = int(Path(f).parent.name.split()[0]) - 1
        idx, lbl, logits = model.predict(sig)
        if idx == gt:
            correct += 1
        logits_str = "[" + ", ".join(f"{v:7.3f}" for v in logits.tolist()) + "]"
        print(f"{i:3d}: GT={labels[gt]} Pred={lbl} {'✓' if idx == gt else '✗'} | Logits: {logits_str}")
    print(f"\nAccuracy: {correct/len(files)*100:.2f}% ({correct}/{len(files)})")

if __name__ == "__main__":
    main()
