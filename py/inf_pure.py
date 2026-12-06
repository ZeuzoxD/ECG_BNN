import struct
import random
import glob
import os

PAD_VALUE = -1  # matches nn.ConstantPad1d(value=-1) used in training
FORMAT_VERSION = 4  # weight file version this loader reads (see py/export_weights.py)
KERNEL_BITS = 8     # packed weights: one 8-bit lane per kernel row (see py/export_weights.py)
ADC_COUNTS_PER_MV = 200  # MIT-BIH gain: the 5-class .npy clips are in mV, multiples of 1/200 mV

# Threshold modes (same values as py/export_weights.py and the .h): +1 iff
THR_GE = 0          # x >= threshold
THR_LE = 1          # x <= threshold
THR_ALWAYS_POS = 2  # always
THR_ALWAYS_NEG = 3  # never

class BinaryWeightLoader:
    def __init__(self, bin_path):
        self.bin_path = bin_path
        self.weights = []
        self.thresholds = []
        self.head = None

    def load(self):
        with open(self.bin_path, 'rb') as f:
            magic = f.read(6)
            if magic != b'ECGBNN':
                raise ValueError(f"Invalid binary file format. Expected 'ECGBNN', got {magic}")

            version = struct.unpack('<H', f.read(2))[0]
            if version != FORMAT_VERSION:
                raise ValueError(f"Weights file is version {version}, this loader needs version "
                                 f"{FORMAT_VERSION}. Re-run py/export_weights.py")
            num_blocks = struct.unpack('<H', f.read(2))[0]
            print(f"Loading binary weights: version={version}, blocks={num_blocks}")

            for block_idx in range(num_blocks):
                cout = struct.unpack('<H', f.read(2))[0]
                cin = struct.unpack('<H', f.read(2))[0]
                k = struct.unpack('<H', f.read(2))[0]

                # Packed: kernel row [co][ci] is lane n = co*cin + ci, bits n*8 + ki of the
                # little-endian 32-bit word stream (1 = +1, 0 = -1, lane bits k..7 are 0)
                num_words = (cout * cin * KERNEL_BITS + 31) // 32
                words = struct.unpack(f'<{num_words}I', f.read(num_words * 4))
                bit = lambda j: (words[j // 32] >> (j % 32)) & 1

                weights = []
                for co in range(cout):
                    cout_list = []
                    for ci in range(cin):
                        base = (co * cin + ci) * KERNEL_BITS
                        if any(bit(base + ki) for ki in range(k, KERNEL_BITS)):
                            raise ValueError("padding bits of packed weights must be 0")
                        cout_list.append([1 if bit(base + ki) else -1 for ki in range(k)])
                    weights.append(cout_list)

                self.weights.append(weights)
                print(f"  Block {block_idx + 1}: weights=[{cout}, {cin}, {k}]")
                if block_idx == num_blocks - 1:
                    break  # last block: no thresholds, the output head follows

                num_channels = struct.unpack('<H', f.read(2))[0]
                thr_pos = list(struct.unpack(f'<{num_channels}h', f.read(num_channels * 2)))
                thr_neg = list(struct.unpack(f'<{num_channels}h', f.read(num_channels * 2)))
                mode_pos = list(struct.unpack(f'{num_channels}b', f.read(num_channels)))
                mode_neg = list(struct.unpack(f'{num_channels}b', f.read(num_channels)))
                self.thresholds.append((thr_pos, thr_neg, mode_pos, mode_neg))

            num_classes, frac_bits = struct.unpack('<HH', f.read(4))
            head_scale = list(struct.unpack(f'<{num_classes}i', f.read(num_classes * 4)))
            head_slope = list(struct.unpack(f'<{num_classes}i', f.read(num_classes * 4)))
            head_bias = list(struct.unpack(f'<{num_classes}i', f.read(num_classes * 4)))
            self.head = (head_scale, head_slope, head_bias, frac_bits)
            print(f"  Output head: {num_classes} classes, {frac_bits} fractional bits")

            print(f"Loaded {len(self.weights)} blocks successfully\n")
            return self.weights, self.thresholds, self.head

class ECG_BNN_INFERENCE:
    def __init__(self, bin_path, num_classes=5, labels=None):
        self.num_classes = num_classes
        self.labels = labels 

        self.blocks = [
            [1, 8, 7, 2, 5, 7, 2],
            [8, 16, 7, 1, 5, 7, 2],
            [16, 32, 7, 1, 5, 7, 2],
            [32, 32, 7, 1, 5, 7, 2],
            [32, 64, 7, 1, 5, 7, 2],
            [64, num_classes, 7, 1, 5, 7, 2],
        ]

        loader = BinaryWeightLoader(bin_path)
        self.weights, self.thresholds, self.head = loader.load()

    def pad_1d(self, x, pad, val=1):
        if pad == 0:
            return x
        C = len(x)
        padded = []
        for c in range(C):
            row = [val] * pad + x[c] + [val] * pad
            padded.append(row)
        return padded

    def binary_conv1d(self, x, w, stride=1, padding=0):
        Cin = len(x)
        L = len(x[0])
        Cout = len(w)
        K = len(w[0][0])

        x = self.pad_1d(x, padding, val=PAD_VALUE)
        L_padded = len(x[0])

        L_out = (L_padded - K) // stride + 1
        output = [[0 for _ in range(L_out)] for _ in range(Cout)]

        for i in range(L_out):
            start = i * stride
            for co in range(Cout):
                popcount = 0
                for ci in range(Cin):
                    for ki in range(K):
                        if x[ci][start + ki] == w[co][ci][ki]:
                            popcount += 1
                output[co][i] = 2 * popcount - Cin * K

        return output

    def maxpool_int(self, x, k=7, s=2):
        C = len(x)
        L = len(x[0])
        L_out = (L - k) // s + 1
        output = [[0 for _ in range(L_out)] for _ in range(C)]

        for c in range(C):
            for i in range(L_out):
                start = i * s
                max_val = x[c][start]
                for j in range(1, k):
                    if x[c][start + j] > max_val:
                        max_val = x[c][start + j]
                output[c][i] = max_val
        return output

    @staticmethod
    def branch_rule(val, thr, mode):
        if mode == THR_GE:
            return 1 if val >= thr else -1
        if mode == THR_LE:
            return 1 if val <= thr else -1
        return 1 if mode == THR_ALWAYS_POS else -1

    def threshold_activation(self, x, params, pool_k=7, pool_s=2):
        # Exact fused PReLU + BatchNorm + sign on the pooled integers (same rule as inf_engine.c)
        thr_pos, thr_neg, mode_pos, mode_neg = params

        x_pool = self.maxpool_int(x, pool_k, pool_s)
        C = len(x_pool)
        L = len(x_pool[0])

        output  = [[0 for _ in range(L)] for _ in range(C)]
        for c in range(C):
            for l in range(L):
                val = x_pool[c][l]
                if val >= 0:
                    output[c][l] = self.branch_rule(val, thr_pos[c], mode_pos[c])
                else:
                    output[c][l] = self.branch_rule(val, thr_neg[c], mode_neg[c])

        return output

    def exact_head(self, x, pool_k=7, pool_s=2):
        # Last block: MaxPool + PReLU + BatchNorm + mean, in integers (mirrors exact_head in inf_engine.c).
        # scores = logit * L * 2^(2*frac_bits); logits are for display only.
        head_scale, head_slope, head_bias, frac_bits = self.head
        one = 2 ** frac_bits
        x_pool = self.maxpool_int(x, pool_k, pool_s)
        L = len(x_pool[0])

        scores = []
        for c in range(len(x_pool)):
            sum_pos = sum(v for v in x_pool[c] if v >= 0)
            sum_neg = sum(v for v in x_pool[c] if v < 0)
            prelu_sum = sum_pos * one + head_slope[c] * sum_neg
            scores.append(head_scale[c] * prelu_sum + head_bias[c] * L * one)

        logits = [s / (L * one * one) for s in scores]
        return scores, logits

    def preprocess(self, signal):
        # sign((x - mean) / (std + eps)) without floating point: x >= mean  <=>  N*x >= sum(x).
        # The samples must be whole numbers (ADC counts).
        samples = [int(x) for x in signal]
        if any(s != x for s, x in zip(samples, signal)):
            raise ValueError("input samples must be whole numbers")
        n = len(samples)
        total = sum(samples)
        return [[1 if n * s >= total else -1 for s in samples]]

    def forward(self, signal):
        x = self.preprocess(signal)
        for i in range(6):
            cin, cout, conv_k, conv_s, conv_p, pool_k, pool_s = self.blocks[i]
            x = self.binary_conv1d(x, self.weights[i], stride=conv_s, padding=conv_p)
            if i == 5:
                # Last block: exact output head instead of binarizing
                scores, logits = self.exact_head(x, pool_k, pool_s)
                break
            x = self.threshold_activation(x, self.thresholds[i], pool_k, pool_s)

        pred_idx = scores.index(max(scores))
        return pred_idx, logits

    def predict(self, signal):
        pred_idx, logits = self.forward(signal)
        pred_label = self.labels[pred_idx]
        return pred_idx, pred_label, logits

def load_ecg_numpy(path):
    with open(path, 'rb') as f:
        magic = f.read(6)
        if magic[:6] != b'\x93NUMPY':
            raise ValueError("Not a valid NPY file")

        major = struct.unpack('B', f.read(1))[0]
        minor = struct.unpack('B', f.read(1))[0]

        if major == 1:
            header_len = struct.unpack('<H', f.read(2))[0]
        else:
            header_len = struct.unpack('<I', f.read(4))[0]

        header = f.read(header_len).decode('latin1')

        data = []
        try: 
            while True:
                bytes_data = f.read(8)
                if not bytes_data:
                    break
                value = struct.unpack('<d', bytes_data)[0]
                data.append(value)
        except:
            pass

        return data

def load_ecg_mat(path):
    try:
        import scipy.io as scio
        data_train = scio.loadmat(path)
        data_arr = data_train.get('val')
        if hasattr(data_arr, 'flatten'):
            return data_arr.flatten().tolist()
        return list(data_arr)
    except ImportError:
        print("Warning: scipy not available, cannot load .mat files")
        return None

def mv_to_counts(samples, path):
    # mV -> whole ADC counts (exact: every sample is a multiple of 1/200 mV)
    counts = []
    for v in samples:
        c = round(v * ADC_COUNTS_PER_MV)
        if abs(v * ADC_COUNTS_PER_MV - c) > 1e-6:
            raise ValueError(f"{path}: samples are not whole multiples of 1/{ADC_COUNTS_PER_MV} mV")
        counts.append(c)
    return counts

def load_ecg(path, classes_num=5):
    if classes_num == 17:
        return load_ecg_mat(path)
    else:
        return mv_to_counts(load_ecg_numpy(path), path)

def sample_files(root, n=50, classes_num=5):
    files = []
    file_ext = '.npy' if classes_num == 5 else '.mat'
    for dirpath, dirnames, filenames in os.walk(root):
        for filename in filenames:
            if filename.endswith(file_ext):
                files.append(os.path.join(dirpath, filename))
    random.seed(62)
    return random.sample(files, min(n, len(files)))

def main():
    NUM_CLASSES = 5
    NUM_SAMPLES = 10

    if NUM_CLASSES == 17:
        bin_path = "extracted_weights/ecg_17class/ecg_17class_weights.bin"
        data_path = "ECG_Dataset/ECG-17"
        labels = ['NSR', 'APB', 'AFL', 'AFIB', 'SVTA', 'WPW', 'PVC', 'Bigeminy',
                  'Trigeminy', 'VT', 'IVR', 'VFL', 'Fusion', 'LBBBB', 'RBBBB', 'SDHB', 'PR']
    else:
        bin_path = "extracted_weights/ecg_5class/ecg_5class_weights.bin"
        data_path = "ECG_Dataset/ECG-5"
        labels = ['N', 'S', 'V', 'F', 'Q']

    model = ECG_BNN_INFERENCE(bin_path, NUM_CLASSES, labels)
    files = sample_files(data_path, NUM_SAMPLES, NUM_CLASSES)
    correct = 0

    for i, f in enumerate(files, 1):
        sig = load_ecg(f, NUM_CLASSES)
        dir_name = os.path.basename(os.path.dirname(f))
        gt_idx = int(dir_name.split()[0]) - 1
        gt_label = labels[gt_idx]
        pred_idx, pred_label, logits = model.predict(sig)
        is_correct = (pred_idx == gt_idx)
        if is_correct:
            correct += 1
        status = "✓" if is_correct else "✗"
        logits_str = "[" + ", ".join(f"{x:7.3f}" for x in logits) + "]"
        print(f"{i:3d}: GT={gt_label:8s} Pred={pred_label:8s} {status} | Logits: {logits_str}")

    accuracy = correct / len(files) * 100 if files else 0
    print("\nResults:")
    print(f"  Correct: {correct}/{len(files)}")
    print(f"  Accuracy: {accuracy:.2f}%")

if __name__ == "__main__":
    main()
