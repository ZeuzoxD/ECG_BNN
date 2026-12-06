"""
Unit checks for the fused PReLU + BatchNorm + sign thresholds (blocks 1-5).
Run from the repository root:  python py/tools/test_thresholds.py
"""

import random
import struct
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'py'))
sys.path.insert(0, str(ROOT / 'py' / 'inf'))
from export_weights import (THR_GE, THR_LE, THR_ALWAYS_POS, THR_ALWAYS_NEG, FORMAT_VERSION,  # noqa: E402
                            branch_threshold, threshold_rule, bn_prelu_nonneg_exact, compute_thresholds)
import inference  # noqa: E402
import inf_pure  # noqa: E402

MODELS = {5: 'models/LP_ECG_BNN_5class.pth', 17: 'models/LP_ECG_BNN_17class.pth'}
BINS = {5: 'extracted_weights/ecg_5class/ecg_5class_weights.bin',
        17: 'extracted_weights/ecg_17class/ecg_17class_weights.bin'}


def exact_sign(k, b, x):
    """sign(k*x + b) with sign(0) = +1, in exact rational arithmetic on the float64 values."""
    return 1 if Fraction(k) * x + Fraction(b) >= 0 else -1


def check_branch(k, b, bound=100):
    mode, t = branch_threshold(k, b, bound)
    for x in range(-bound + 1, bound):
        assert threshold_rule(x, mode, t) == exact_sign(k, b, x), (k, b, x, mode, t)
    return mode, t


def test_branch_threshold():
    # k > 0: +1 iff x >= ceil(-b/k)
    assert check_branch(0.5, -1.2) == (THR_GE, 3)
    # k < 0: +1 iff x <= floor(-b/k)
    assert check_branch(-0.5, 1.2) == (THR_LE, 2)
    # k == 0: constant, sign(0) = +1
    assert check_branch(0.0, 0.3)[0] == THR_ALWAYS_POS
    assert check_branch(0.0, -0.3)[0] == THR_ALWAYS_NEG
    assert check_branch(0.0, 0.0)[0] == THR_ALWAYS_POS
    # -b/k exactly an integer: BN == 0 at x = 3 must give +1 on both sides
    assert check_branch(0.25, -0.75) == (THR_GE, 3)
    assert check_branch(-0.25, 0.75) == (THR_LE, 3)
    assert threshold_rule(3, THR_GE, 3) == 1 and threshold_rule(2, THR_GE, 3) == -1
    assert threshold_rule(3, THR_LE, 3) == 1 and threshold_rule(4, THR_LE, 3) == -1
    # float64 division would round -b/k = 3.0000000000000001665 down to 3.0 (wrong: k*3 + b < 0)
    k = 1 / 3
    assert 1.0 / k == 3.0 and exact_sign(k, -1.0, 3) == -1
    assert check_branch(k, -1.0) == (THR_GE, 4)
    assert check_branch(-k, 1.0) == (THR_LE, 3)
    # clamping: a tiny k puts -b/k far outside the reachable range
    assert check_branch(1e-30, 1.0) == (THR_GE, -100)
    assert check_branch(1e-30, -1.0) == (THR_GE, 100)
    assert check_branch(-1e-30, 1.0) == (THR_LE, 100)
    # random cases, including exact integer boundaries
    rng = random.Random(0)
    for _ in range(2000):
        k = rng.choice([1, -1]) * rng.uniform(1e-3, 10)
        b = -k * rng.randint(-120, 120) if rng.random() < 0.3 else rng.uniform(-200, 200)
        check_branch(k, b, bound=150)


def bn_params(gamma, a, beta=0.3, mean=2.0, var=4.0):
    t = lambda v: torch.tensor(v, dtype=torch.float32)
    return t([gamma]), t([beta]), t([mean]), t([var]), t([a])


def test_signs_of_k_and_ak():
    # (gamma, PReLU a) -> expected (mode_pos, mode_neg); compute_thresholds also checks every
    # reachable x against the exact rational BN(PReLU(x)) >= 0 and raises on any disagreement
    cases = {
        (1.5, 0.25): (THR_GE, THR_GE),     # k > 0, ak > 0
        (1.5, -0.25): (THR_GE, THR_LE),    # k > 0, ak < 0
        (-1.5, 0.25): (THR_LE, THR_LE),    # k < 0, ak < 0
        (-1.5, -0.25): (THR_LE, THR_GE),   # k < 0, ak > 0
    }
    for (gamma, a), modes in cases.items():
        tp, tn, mp, mn = compute_thresholds(*bn_params(gamma, a), max_abs=56)
        assert (int(mp[0]), int(mn[0])) == modes, (gamma, a, mp, mn)
    # gamma == 0: k == ak == 0, output is sign(beta) everywhere
    for beta, mode in ((0.3, THR_ALWAYS_POS), (-0.3, THR_ALWAYS_NEG)):
        _, _, mp, mn = compute_thresholds(*bn_params(0.0, 0.25, beta=beta), max_abs=56)
        assert int(mp[0]) == int(mn[0]) == mode
    # a == 0: negative branch is constant BN(0) = beta - mean*k
    _, _, mp, mn = compute_thresholds(*bn_params(1.5, 0.0, beta=0.3, mean=2.0), max_abs=56)
    assert int(mp[0]) == THR_GE and int(mn[0]) == THR_ALWAYS_NEG
    # BN exactly 0 at an integer (x == mean, beta == 0): sign(0) = +1 on both sides of the tie
    for gamma, mode in ((1.5, THR_GE), (-1.5, THR_LE)):
        tp, _, mp, _ = compute_thresholds(*bn_params(gamma, 0.25, beta=0.0, mean=3.0), max_abs=56)
        assert (int(mp[0]), int(tp[0])) == (mode, 3)
    assert bn_prelu_nonneg_exact(3, 0.25, 1.5, 0.0, 3.0, 4.0)
    assert not bn_prelu_nonneg_exact(2, 0.25, 1.5, 0.0, 3.0, 4.0)


def test_engines_share_rule():
    # the rule as written in inference.py and inf_pure.py matches export_weights.threshold_rule
    xs = torch.arange(-30, 31)
    for mode in (THR_GE, THR_LE, THR_ALWAYS_POS, THR_ALWAYS_NEG):
        for t in (-31, -5, 0, 7, 31):
            want = [threshold_rule(int(x), mode, t) for x in xs]
            got_torch = inference.branch_rule(xs.view(1, -1), torch.tensor([t]), torch.tensor([mode]))
            assert [1 if g else -1 for g in got_torch[0].tolist()] == want
            assert [inf_pure.ECG_BNN_INFERENCE.branch_rule(int(x), t, mode) for x in xs] == want


def test_models():
    for nc, pth in MODELS.items():
        sd = torch.load(ROOT / pth, map_location='cpu')
        loaded = inf_pure.BinaryWeightLoader(str(ROOT / BINS[nc]))
        _, bin_thresholds, _ = loaded.load()
        lo, hi = 0, 0
        for i in range(5):
            p = f'block{i+1}'
            _, cin, k = sd[f'{p}.conv.weight'].shape
            params = compute_thresholds(sd[f'{p}.bn.weight'], sd[f'{p}.bn.bias'], sd[f'{p}.bn.running_mean'],
                                        sd[f'{p}.bn.running_var'], sd[f'{p}.prelu.weight'], max_abs=cin * k)
            assert all(abs(int(v)) <= cin * k + 1 for v in list(params[0]) + list(params[1]))
            # the exported .bin holds exactly these values
            assert [list(map(int, p_)) for p_ in params] == [list(v) for v in bin_thresholds[i]]
            lo = min(lo, int(params[0].min()), int(params[1].min()))
            hi = max(hi, int(params[0].max()), int(params[1].max()))
        assert -32768 <= lo and hi <= 32767
        print(f'  {nc}-class: thresholds in [{lo}, {hi}] (int16)')


def test_old_version_rejected():
    with tempfile.NamedTemporaryFile(suffix='.bin') as f:
        f.write(b'ECGBNN' + struct.pack('<HH', FORMAT_VERSION - 1, 6))
        f.flush()
        try:
            inf_pure.BinaryWeightLoader(f.name).load()
        except ValueError as e:
            assert 'version' in str(e)
        else:
            raise AssertionError('old weight file accepted')


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print(f'ok  {name}')
