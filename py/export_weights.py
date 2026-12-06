"""
Weight Extractor - extracts weights and computes thresholds from PyTorch .pth files
Outputs: .bin and .h
"""

import torch
import struct
import math
import numpy as np
import os
from fractions import Fraction
from pathlib import Path

# Weight file format version (4 = bit-packed weights; 3 = exact integer thresholds, blocks 1-5 only)
FORMAT_VERSION = 4

# Packed weights: each kernel row of K <= 8 weights takes one 8-bit lane (bit k = weight k,
# 1 = +1, 0 = -1; bits K..7 are 0 padding). Lanes are numbered n = co * cin + ci and stored
# least significant first in 32-bit little-endian words: lane n is bits 8*(n % 4) .. 8*(n % 4) + 7
# of word n // 4. Equivalently, stream bit j = n * 8 + k is bit j % 32 of word j // 32.
KERNEL_BITS = 8

# Fixed-point fractional bits for the exact output head of the last block
HEAD_FRAC_BITS = 16

# Threshold modes. For a pooled integer x on one branch (x >= 0 or x < 0), the output is +1 iff:
THR_GE = 0          # x >= threshold
THR_LE = 1          # x <= threshold
THR_ALWAYS_POS = 2  # always (+1)
THR_ALWAYS_NEG = 3  # never (-1)

BN_EPS = 1e-5


def branch_threshold(k, b, bound):
    """
    Exact integer threshold for sign(k*x + b) on integers x, with sign(0) = +1 (paper eq. 1).
    k, b are float64. Returns (mode, t) with t clamped to [-bound, bound]; when every reachable
    x lies in (-bound, bound) the clamp never changes a result.
      k > 0: +1 iff x >= ceil(-b/k)      k < 0: +1 iff x <= floor(-b/k)      k == 0: +1 iff b >= 0
    -b/k is evaluated exactly (as a fraction of the two float64 values), so an exact integer
    boundary is never lost to floating-point division.
    """
    if k == 0:
        return (THR_ALWAYS_POS if b >= 0 else THR_ALWAYS_NEG), 0
    q = Fraction(-b) / Fraction(k)
    if k > 0:
        mode, t = THR_GE, math.ceil(q)
    else:
        mode, t = THR_LE, math.floor(q)
    return mode, max(-bound, min(bound, t))


def threshold_rule(x, mode, t):
    """+1/-1 output of one branch for pooled integer x (same rule as all engines)."""
    if mode == THR_GE:
        return 1 if x >= t else -1
    if mode == THR_LE:
        return 1 if x <= t else -1
    return 1 if mode == THR_ALWAYS_POS else -1


def bn_prelu_nonneg_exact(x, a, gamma, beta, mean, var, eps=BN_EPS):
    """
    Reference truth: BN(PReLU(x)) >= 0 in exact rational arithmetic (no rounding at all).
    All parameters are the exact values of the stored floats. With s = sqrt(var + eps) > 0:
    gamma*(z - mean)/s + beta >= 0  <=>  A + beta*s >= 0, where A = gamma*(z - mean).
    """
    z = Fraction(x) if x >= 0 else Fraction(a) * x
    A = Fraction(gamma) * (z - Fraction(mean))
    B = Fraction(beta)
    S2 = Fraction(var) + Fraction(eps)
    if A >= 0 and B >= 0:
        return True
    if A <= 0 and B <= 0:
        return A == 0 and B == 0
    if A > 0:                       # B < 0: A >= -B*s  <=>  A^2 >= B^2 * s^2
        return A * A >= B * B * S2
    return B * B * S2 >= A * A      # A < 0 < B: B*s >= -A


def pack_weights(weight_sign):
    """Pack a [cout, cin, K] array of +-1 into uint32 words (layout: see KERNEL_BITS above)."""
    cout, cin, k = weight_sign.shape
    if k > KERNEL_BITS:
        raise ValueError(f"kernel size {k} does not fit in a {KERNEL_BITS}-bit lane")
    if not np.all(np.abs(weight_sign) == 1):
        raise ValueError("weights must be +-1 (a zero weight cannot be stored in one bit)")
    lanes = np.zeros((cout * cin, KERNEL_BITS), dtype=np.uint8)
    lanes[:, :k] = (weight_sign.reshape(cout * cin, k) > 0)
    bits = lanes.reshape(-1)
    bits = np.concatenate([bits, np.zeros(-len(bits) % 32, dtype=np.uint8)])
    return np.packbits(bits, bitorder='little').view('<u4').copy()


def unpack_weights(words, shape):
    """Inverse of pack_weights: uint32 words -> [cout, cin, K] array of +-1."""
    cout, cin, k = shape
    bits = np.unpackbits(np.asarray(words, dtype='<u4').view(np.uint8), bitorder='little')
    lanes = bits[:cout * cin * KERNEL_BITS].reshape(cout * cin, KERNEL_BITS)
    if lanes[:, k:].any():
        raise ValueError("padding bits of packed weights must be 0")
    return (lanes[:, :k].astype(np.int8) * 2 - 1).reshape(cout, cin, k)


def fix_boundary(mode, t, exact, lo, hi):
    """Move threshold t to the exact boundary of exact(x) on the branch domain [lo, hi].
    exact() is monotone on a branch (BN(PReLU(x)) is linear there), so one or two steps suffice."""
    inside = lambda x: lo <= x <= hi
    if mode == THR_GE:      # +1 iff x >= t: t must be true, t-1 false
        while inside(t - 1) and exact(t - 1):
            t -= 1
        while inside(t) and not exact(t):
            t += 1
    elif mode == THR_LE:    # +1 iff x <= t: t must be true, t+1 false
        while inside(t + 1) and exact(t + 1):
            t += 1
        while inside(t) and not exact(t):
            t -= 1
    return t


def compute_thresholds(bn_weight, bn_bias, bn_mean, bn_var, prelu_weight, max_abs, eps=BN_EPS):
    """
    Fold PReLU + BatchNorm + sign of one block into exact integer thresholds (paper eqs. 2-8):
        x >= 0:  k*x + b,   x < 0:  a*k*x + b,   k = gamma/sqrt(var+eps),  b = beta - mean*k
    max_abs = cin*K is the largest possible |pooled value|; thresholds are clamped to +-(max_abs+1).
    Every channel is then checked against the exact rational BN(PReLU(x)) >= 0 for every
    reachable x in [-max_abs, max_abs]; a disagreement raises instead of exporting a wrong rule.
    Returns numpy arrays (thr_pos, thr_neg, mode_pos, mode_neg).
    """
    to64 = lambda t: t.detach().double().cpu().numpy()
    gamma, beta, mean, var = to64(bn_weight), to64(bn_bias), to64(bn_mean), to64(bn_var)
    a = to64(prelu_weight.expand_as(bn_mean))
    k = gamma / np.sqrt(var + eps)
    b = beta - mean * k
    ak = a * k
    bound = max_abs + 1
    assert bound <= 32767, "thresholds must fit in int16"

    thr_pos, thr_neg, mode_pos, mode_neg = [], [], [], []
    corrections = 0
    for c in range(len(gamma)):
        exact = lambda x: bn_prelu_nonneg_exact(x, a[c], gamma[c], beta[c], mean[c], var[c], eps)
        mp, tp = branch_threshold(float(k[c]), float(b[c]), bound)
        mn, tn = branch_threshold(float(ak[c]), float(b[c]), bound)
        # Boundary check: k and b carry float64 rounding, so when -b/k is at (or within rounding
        # of) an integer the threshold can be off by one. Move it to the exact boundary.
        tp2 = fix_boundary(mp, tp, exact, 0, max_abs)
        tn2 = fix_boundary(mn, tn, exact, -max_abs, -1)
        corrections += (tp2 != tp) + (tn2 != tn)
        tp, tn = tp2, tn2
        for x in range(-max_abs, max_abs + 1):
            got = threshold_rule(x, mp, tp) if x >= 0 else threshold_rule(x, mn, tn)
            want = 1 if bn_prelu_nonneg_exact(x, a[c], gamma[c], beta[c], mean[c], var[c], eps) else -1
            if got != want:
                raise ValueError(f"channel {c}: threshold rule gives {got} at x={x}, exact BN gives {want}")
        thr_pos.append(tp); thr_neg.append(tn); mode_pos.append(mp); mode_neg.append(mn)

    if corrections:
        print(f"    note: {corrections} threshold(s) moved by the exact boundary check")
    return (np.array(thr_pos, dtype=np.int16), np.array(thr_neg, dtype=np.int16),
            np.array(mode_pos, dtype=np.int8), np.array(mode_neg, dtype=np.int8))


class WeightExtractor:
    def __init__(self, pth_path, output_dir="extracted_weights"):
        self.pth_path = pth_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)
        self.state_dict = None
        self.weights = []
        self.thresholds = []
        self.head = None

    def load_model(self):
        print(f"\n Loading Model: {self.pth_path}")
        self.state_dict = torch.load(self.pth_path, map_location='cpu')
        print(f" Loaded {len(self.state_dict.keys())} parameters")

    def extract_weights(self):
        print(f"\n Extracting Weights ")
        for i in range(6):
            block_name = f'block{i+1}'
            weight_key = f'{block_name}.conv.weight'

            weight = self.state_dict[weight_key]
            weight_binary = torch.sign(weight).to(torch.int8)

            shape = tuple(weight_binary.shape)
            num_params = weight_binary.numel()

            packed = pack_weights(weight_binary.numpy())
            assert np.array_equal(unpack_weights(packed, shape), weight_binary.numpy())

            print(f"    Block {i+1}: shape={shape}, params={num_params:,}, packed words={len(packed)}")
            self.weights.append({
                'shape': shape,
                'data': weight_binary.flatten().numpy(),
                'packed': packed,
            })

        total_params = sum(len(w['data']) for w in self.weights)
        print(f"    ✓ Extracted {len(self.weights)} blocks, {total_params:,} total weight parameters")

    def compute_thresholds(self):
        # Blocks 1-5 only: block 6 uses the exact output head (compute_head), never a threshold.
        print(f"\n Computing Thresholds")
        for i in range(5):
            block_name = f'block{i+1}'
            _, cin, k = self.weights[i]['shape']

            thr_pos, thr_neg, mode_pos, mode_neg = compute_thresholds(
                self.state_dict[f'{block_name}.bn.weight'],
                self.state_dict[f'{block_name}.bn.bias'],
                self.state_dict[f'{block_name}.bn.running_mean'],
                self.state_dict[f'{block_name}.bn.running_var'],
                self.state_dict[f'{block_name}.prelu.weight'],
                max_abs=cin * k,
            )
            num_channels = len(thr_pos)

            print(f"    Block {i+1}: {num_channels} channels, |x| <= {cin * k}, "
                  f"thr+ range=[{thr_pos.min()}, {thr_pos.max()}], "
                  f"thr- range=[{thr_neg.min()}, {thr_neg.max()}], "
                  f"modes+ {np.bincount(mode_pos, minlength=4).tolist()}, "
                  f"modes- {np.bincount(mode_neg, minlength=4).tolist()} (GE, LE, +1, -1)")

            self.thresholds.append({
                'num_channels': num_channels,
                'thr_pos': thr_pos,
                'thr_neg': thr_neg,
                'mode_pos': mode_pos,
                'mode_neg': mode_neg,
            })

        total_threshold_params = sum(
            t['num_channels'] * 4 for t in self.thresholds
        )
        print(f"    ✓ Computed {len(self.thresholds)} blocks, {total_threshold_params:,} total threshold parameters")

    def compute_head(self):
        """
        Exact output head for the last block, matching training (pool -> PReLU -> BN -> mean over length):
            logit[c] = scale[c] * (S+[c] + slope[c] * S-[c]) / L + bias[c]
        where S+/S- are the sums of the positive/negative pooled integers of channel c and L is the
        pooled length. scale = gamma/s, bias = beta - gamma*mean/s. Stored with HEAD_FRAC_BITS fractional bits.
        """
        print(f"\n Computing Output Head")
        p = 'block6'
        bn_weight = self.state_dict[f'{p}.bn.weight']
        bn_bias = self.state_dict[f'{p}.bn.bias']
        bn_mean = self.state_dict[f'{p}.bn.running_mean']
        bn_var = self.state_dict[f'{p}.bn.running_var']
        prelu_weight = self.state_dict[f'{p}.prelu.weight']

        one = 2 ** HEAD_FRAC_BITS
        s = torch.sqrt(bn_var + 1e-5)
        scale = bn_weight / s
        bias = bn_bias - bn_weight * bn_mean / s
        slope = prelu_weight.expand_as(bn_mean)

        self.head = {
            'num_classes': len(bn_weight),
            'scale': (scale * one).round().to(torch.int32).numpy(),
            'slope': (slope * one).round().to(torch.int32).numpy(),
            'bias': (bias * one).round().to(torch.int32).numpy(),
        }
        print(f"    ✓ {self.head['num_classes']} classes, {HEAD_FRAC_BITS} fractional bits")

    def save_binary(self, filename):
        output_path = self.output_dir / filename

        with open(output_path, 'wb') as f:
            # Header
            f.write(b'ECGBNN') # Magic Identifier
            f.write(struct.pack('<H', FORMAT_VERSION)) # Version, little-endian
            f.write(struct.pack('<H', 6)) # Num blocks

            for i in range(6):
                w = self.weights[i]

                cout, cin, k = w['shape']
                f.write(struct.pack('<HHH', cout, cin, k))
                f.write(w['packed'].astype('<u4').tobytes())  # ceil(cout*cin*8 / 32) words

                if i == 5:
                    break  # block 6: no thresholds (exact output head below)
                t = self.thresholds[i]
                num_ch = t['num_channels']
                f.write(struct.pack('<H', num_ch))

                f.write(t['thr_pos'].astype('<i2').tobytes())
                f.write(t['thr_neg'].astype('<i2').tobytes())
                f.write(t['mode_pos'].tobytes())
                f.write(t['mode_neg'].tobytes())

            # Output head
            h = self.head
            f.write(struct.pack('<HH', h['num_classes'], HEAD_FRAC_BITS))
            f.write(h['scale'].astype('<i4').tobytes())
            f.write(h['slope'].astype('<i4').tobytes())
            f.write(h['bias'].astype('<i4').tobytes())

        size = output_path.stat().st_size
        print(f"    ✓ Binary: {output_path.name} ({size:,} bytes = {size/1024:.2f} KB)")
        return size

    
    def save_c_header(self, filename):
        output_path = self.output_dir / filename

        with open (output_path, 'w') as f:
            guard = filename.upper().replace('.', '_').replace('-', '_')
            f.write(f"/* Auto-generated ECG BNN weights - DO NOT EDIT */\n")
            f.write(f"#ifndef {guard}\n")
            f.write(f"#define {guard}\n\n")
            f.write(f"#include <stdint.h>\n\n")

            # Configuration
            f.write(f"#define WEIGHTS_FORMAT_VERSION {FORMAT_VERSION}\n")
            f.write(f"#define KERNEL_BITS {KERNEL_BITS}  /* bits per packed kernel lane */\n")
            f.write(f"#define NUM_BLOCKS 6\n")
            f.write(f"#define NUM_CLASSES {self.head['num_classes']}\n")
            f.write(f"#define HEAD_FRAC_BITS {HEAD_FRAC_BITS}\n\n")

            f.write("/* Threshold modes: on each branch (x >= 0 / x < 0) the output is +1 iff */\n")
            f.write(f"#define THR_GE {THR_GE}          /* x >= threshold */\n")
            f.write(f"#define THR_LE {THR_LE}          /* x <= threshold */\n")
            f.write(f"#define THR_ALWAYS_POS {THR_ALWAYS_POS}  /* always +1 */\n")
            f.write(f"#define THR_ALWAYS_NEG {THR_ALWAYS_NEG}  /* always -1 */\n\n")

            # Block dimensions
            f.write("/* Block dimensions: [Cout, Cin, K] */\n")
            f.write("const uint16_t block_dims[NUM_BLOCKS][3] = {\n")
            for i, w in enumerate(self.weights):
                cout, cin, k = w['shape']
                f.write(f"    {{{cout:3d}, {cin:3d}, {k}}}")
                if i < len(self.weights) - 1:
                    f.write(",")
                f.write(f"  /* Block {i+1} */\n")
            f.write("};\n\n")

            # Total weight counts for memory allocation
            f.write("/* Total weights per block */\n")
            f.write("const uint32_t block_weight_counts[NUM_BLOCKS] = {\n    ")
            counts = [len(w['data']) for w in self.weights]
            f.write(", ".join(str(c) for c in counts))
            f.write("\n};\n\n")

            f.write("/* Packed 32-bit words per block */\n")
            f.write("const uint32_t block_weight_words[NUM_BLOCKS] = {\n    ")
            f.write(", ".join(str(len(w['packed'])) for w in self.weights))
            f.write("\n};\n\n")

            # Write packed weights for each block
            f.write("/* Packed weights: lane n = co*cin + ci holds kernel row [co][ci] in bits\n")
            f.write(" * 8*(n%4) + k of word n/4 (k = 0..K-1; 1 = +1, 0 = -1; lane bits K..7 are 0). */\n")
            for i in range(6):
                w = self.weights[i]
                cout, cin, k = w['shape']
                words = w['packed']
                f.write(f"/* Block {i+1} weights: [{cout}, {cin}, {k}] = {len(words)} words */\n")
                f.write(f"const uint32_t block{i+1}_weights[{len(words)}] = {{\n")

                for idx in range(0, len(words), 6):
                    chunk = words[idx:idx+6]
                    f.write("    ")
                    f.write(", ".join(f"0x{int(val):08X}u" for val in chunk))
                    if idx + 6 < len(words):
                        f.write(",")
                    f.write("\n")
                f.write("};\n\n")

            # Thresholds (blocks 1-5; block 6 uses the output head)
            for i in range(5):
                t = self.thresholds[i]
                num_ch = t['num_channels']

                f.write(f"/* Block {i+1} thresholds: {num_ch} channels */\n")
                for key, ctype in (('thr_pos', 'int16_t'), ('thr_neg', 'int16_t'),
                                   ('mode_pos', 'int8_t'), ('mode_neg', 'int8_t')):
                    f.write(f"const {ctype} block{i+1}_{key}[{num_ch}] = {{\n    ")
                    f.write(", ".join(str(x) for x in t[key]))
                    f.write("\n};\n")
                f.write("\n")

            # Output head (last block)
            h = self.head
            f.write("/* Output head for the last block, fixed point with HEAD_FRAC_BITS fractional bits:\n")
            f.write(" *   logit[c] = head_scale[c] * (S+[c] + head_slope[c] * S-[c]) / L + head_bias[c]\n")
            f.write(" * S+/S- = sums of positive/negative pooled values of channel c, L = pooled length */\n")
            for key in ('scale', 'slope', 'bias'):
                f.write(f"const int32_t head_{key}[NUM_CLASSES] = {{\n    ")
                f.write(", ".join(str(x) for x in h[key]))
                f.write("\n};\n")
            f.write("\n")


            # Pointer arrays for easy access
            f.write("/* Pointer arrays for convenient access */\n")
            f.write("const uint32_t* const block_weights[NUM_BLOCKS] = {\n")
            for i in range(6):
                f.write(f"    block{i+1}_weights")
                if i < 5:
                    f.write(",")
                f.write("\n")
            f.write("};\n\n")

            for key, ctype in (('thr_pos', 'int16_t'), ('thr_neg', 'int16_t'),
                               ('mode_pos', 'int8_t'), ('mode_neg', 'int8_t')):
                f.write(f"const {ctype}* const block_{key}[NUM_BLOCKS - 1] = {{\n")
                f.write(",\n".join(f"    block{i+1}_{key}" for i in range(5)))
                f.write("\n};\n\n")

            f.write(f"#endif /* {guard} */\n")

        size = output_path.stat().st_size
        print(f"    ✓ Header: {output_path.name} ({size:,} bytes = {size/1024:.2f} KB)")
        return size

    def print_summary(self):
        total_weights = sum(len(w['data']) for w in self.weights)
        total_thresholds = sum(
            t['num_channels'] * 4 for t in self.thresholds
        )

        total_words = sum(len(w['packed']) for w in self.weights)
        weight_storage = total_words * 4 # packed uint32
        threshold_storage = sum(
            t['num_channels'] * 2 + # thr_pos int16
            t['num_channels'] * 2 + # thr_neg int16
            t['num_channels'] * 1 + # mode_pos int8
            t['num_channels'] * 1   # mode_neg int8
            for t in self.thresholds
        )
        header_storage = 10 # Magic(6) + version(2) + num_blocks(2)
        block_headers = 6 * (2 + 2 + 2) + 5 * 2 # dims(6) per block + num_ch(2) for blocks 1-5
        head_storage = 4 + 3 * 4 * self.head['num_classes'] # num_classes(2) + frac_bits(2) + 3 int32 per class
        total_storage = header_storage + block_headers + weight_storage + threshold_storage + head_storage

        print(f"\n Extraction Summary")
        print(f"   {'─' * 50}")
        print(f"   Model: {Path(self.pth_path).name}")
        print(f"   Blocks: {len(self.weights)}")
        print(f"   Format version: {FORMAT_VERSION}")
        print(f"\n   Parameters:")
        print(f"     Weights:    {total_weights:6,} bits in {total_words:,} words (K padded to {KERNEL_BITS}) = {weight_storage:6,} bytes")
        print(f"     Thresholds: {total_thresholds:6,} params   = {threshold_storage:6,} bytes")
        print(f"     Head:       {'':6} {'':7} = {head_storage:6,} bytes")
        print(f"     Overhead:   {'':6} {'':7} = {header_storage + block_headers:6,} bytes")
        print(f"     {'─' * 50}")
        print(f"     TOTAL:      {'':6} {'':7} = {total_storage:6,} bytes ({total_storage/1024:.2f} KB)")
        print(f"\n   Output: {self.output_dir.absolute()}")
 
def main():
    models = [
        {
            'name': '5-class',
            'pth': 'models/LP_ECG_BNN_5class.pth',
            'output_dir': 'extracted_weights/ecg_5class',
            'prefix': 'ecg_5class'
        },
        {
            'name': '17-class',
            'pth': 'models/LP_ECG_BNN_17class.pth',
            'output_dir': 'extracted_weights/ecg_17class',
            'prefix': 'ecg_17class'
        }
    ]

    for model_info in models:
        print(f"\n{'═' * 60}")
        print(f" {model_info['name'].upper()} MODEL ".center(60, '═'))
        print(f"{'═' * 60}")

        if not os.path.exists(model_info['pth']):
            print(f"   ⚠️  Model file not found: {model_info['pth']}")
            print(f"   Skipping...")
            continue

        try:
            extractor = WeightExtractor(
                pth_path=model_info['pth'],
                output_dir=model_info['output_dir'],
            )

            # Extract
            extractor.load_model()
            extractor.extract_weights()
            extractor.compute_thresholds()
            extractor.compute_head()

            # Save files
            print(f"\n💾 Saving files...")
            extractor.save_binary(f"{model_info['prefix']}_weights.bin")
            extractor.save_c_header(f"{model_info['prefix']}_weights.h")

            # Summary
            extractor.print_summary()

        except Exception as e:
            print(f"\n   ❌ Error processing {model_info['name']} model:")
            print(f"   {type(e).__name__}: {e}")
            continue

    print(f"\n{'═' * 60}")
    print("✅ Extraction Complete".center(60))
    print(f"{'═' * 60}\n")

if __name__ == "__main__":
    main()
