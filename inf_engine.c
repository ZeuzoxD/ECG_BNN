#include <stdint.h>
#include <string.h>

#include <ecg_5class_weights.h>

#if !defined(WEIGHTS_FORMAT_VERSION) || WEIGHTS_FORMAT_VERSION != 4
#error "Weights header must be format version 4. Re-run py/export_weights.py"
#endif

#define INPUT_LENGTH 3600
#define MAX_CHANNELS 64
#define MAX_LENGTH 3616
#define PAD_VALUE (-1) // matches nn.ConstantPad1d(value=-1) used in training

// Packed activations: one row of 32-bit words per channel. Bit l of a row (word l / 32,
// bit l % 32) is the activation at padded position l: 1 = +1, 0 = -1. A cleared row is
// therefore already padded with -1; data starts at bit `pad`.
#if PAD_VALUE != -1
#error "packed activations encode the padding value -1 as a 0 bit"
#endif
// +1 word: a kernel window may straddle two words
#define ACT_WORDS ((MAX_LENGTH + 31) / 32 + 1)

// Packed weights (see the weights header): each kernel row of K weights takes one
// KERNEL_BITS-bit lane, so a 32-bit word holds LANES consecutive input channels.
#if KERNEL_BITS != 8
#error "this engine expects 8-bit kernel lanes"
#endif
#define LANES (32 / KERNEL_BITS)

typedef struct {
  uint16_t cin;
  uint16_t cout;
  uint16_t conv_k;
  uint16_t conv_s;
  uint16_t conv_p;
  uint16_t pool_k;
  uint16_t pool_s;
} BlockConfig;

static const BlockConfig block_configs[NUM_BLOCKS] = {
    {1, 8, 7, 2, 5, 7, 2},   // Block1: 3600 -> 898
    {8, 16, 7, 1, 5, 7, 2},  // Block2: 898 -> 448
    {16, 32, 7, 1, 5, 7, 2}, // Block3: 448 -> 223
    {32, 32, 7, 1, 5, 7, 2}, // Block4: 223 -> 111
    {32, 64, 7, 1, 5, 7, 2}, // Block5: 111 -> 55
    {64, 5, 7, 1, 5, 7, 2},  // Block5: 55 -> 27
};

static uint32_t act_a[MAX_CHANNELS][ACT_WORDS];
static uint32_t act_b[MAX_CHANNELS][ACT_WORDS];
static int32_t conv_out[MAX_CHANNELS][MAX_LENGTH];

// Number of set bits (portable; compilers turn this into a popcount instruction)
static uint32_t popcount32(uint32_t v) {
  v = v - ((v >> 1) & 0x55555555u);
  v = (v & 0x33333333u) + ((v >> 2) & 0x33333333u);
  v = (v + (v >> 4)) & 0x0F0F0F0Fu;
  return (v * 0x01010101u) >> 24;
}

static void set_bit(uint32_t *row, uint32_t pos) { row[pos >> 5] |= 1u << (pos & 31); }

// Preprocessing: standardize and binarize, in integers only.
// sign((x - mean) / (std + eps)) is +1 iff x >= mean, i.e. iff N*x >= sum(x).
// Writes the bits into row 0 starting at bit `pad`; the padding bits stay 0 (-1).
void preprocess(const int32_t *signal, int length, uint32_t output[][ACT_WORDS],
                uint16_t pad) {
  int64_t sum = 0;
  for (int i = 0; i < length; i++) {
    sum += signal[i];
  }

  memset(output[0], 0, sizeof(output[0]));
  for (int i = 0; i < length; i++) {
    if ((int64_t)length * signal[i] >= sum) {
      set_bit(output[0], pad + i);
    }
  }
}

// The k activation bits of one channel starting at padded position pos, in the low bits
static uint32_t kernel_window(const uint32_t *row, uint32_t pos, uint16_t k) {
  uint64_t two = (uint64_t)row[pos >> 5] | ((uint64_t)row[(pos >> 5) + 1] << 32);
  return (uint32_t)(two >> (pos & 31)) & ((1u << k) - 1u);
}

// Weight lanes of input channels ci0 .. ci0+lanes-1 for one output channel, as one word.
// byte_idx = co * cin + ci0 is the index of the first kernel lane in the weight stream.
static uint32_t weight_lanes(const uint32_t *w, uint32_t byte_idx, uint16_t lanes) {
  if (lanes == LANES && (byte_idx % LANES) == 0) {
    return w[byte_idx / LANES]; // aligned: the stored word is used as is
  }
  uint32_t word = 0;
  for (uint16_t l = 0; l < lanes; l++) {
    uint32_t b = byte_idx + l;
    uint32_t lane = (w[b / LANES] >> (KERNEL_BITS * (b % LANES))) & 0xFFu;
    word |= lane << (KERNEL_BITS * l);
  }
  return word;
}

// Binary Convolution 1D, XNOR + popcount on 32-bit words.
// Each word holds LANES input channels x one KERNEL_BITS-bit lane each; only the low
// kernel_size bits of a lane are real, so the rest (weight pad bit 7, unused lanes) is
// masked out before the popcount and can never be counted.
void binary_conv1d(const uint32_t input[][ACT_WORDS], const uint32_t *weights,
                   int32_t output[MAX_CHANNELS][MAX_LENGTH], uint16_t cin,
                   uint16_t cout, uint16_t padded_length, uint16_t kernel_size,
                   uint16_t stride) {
  static uint32_t x_words[MAX_CHANNELS / LANES];
  uint16_t groups = (cin + LANES - 1) / LANES;
  uint32_t kernel_mask = (1u << kernel_size) - 1u;
  uint16_t out_length = (padded_length - kernel_size) / stride + 1;

  for (uint16_t i = 0; i < out_length; i++) {
    uint32_t start = (uint32_t)i * stride;

    // Pack the input windows of all channels into words with the weight layout
    for (uint16_t g = 0; g < groups; g++) {
      uint16_t ci0 = g * LANES;
      uint16_t lanes = (cin - ci0 < LANES) ? cin - ci0 : LANES;
      uint32_t word = 0;
      for (uint16_t l = 0; l < lanes; l++) {
        word |= kernel_window(input[ci0 + l], start, kernel_size) << (KERNEL_BITS * l);
      }
      x_words[g] = word;
    }

    for (uint16_t co = 0; co < cout; co++) {
      int32_t popcount = 0;
      for (uint16_t g = 0; g < groups; g++) {
        uint16_t ci0 = g * LANES;
        uint16_t lanes = (cin - ci0 < LANES) ? cin - ci0 : LANES;
        uint32_t mask = 0;
        for (uint16_t l = 0; l < lanes; l++) {
          mask |= kernel_mask << (KERNEL_BITS * l);
        }
        uint32_t w = weight_lanes(weights, (uint32_t)co * cin + ci0, lanes);
        // XNOR: a bit is 1 where activation and weight have the same sign
        popcount += (int32_t)popcount32(~(x_words[g] ^ w) & mask);
      }

      // Convert popcount to output: 2*popcount - cin*k
      output[co][i] = 2 * popcount - (int32_t)(cin * kernel_size);
    }
  }
}

// MaxPool
void maxpool_int(const int32_t input[MAX_CHANNELS][MAX_LENGTH],
                 int32_t output[MAX_CHANNELS][MAX_LENGTH], uint16_t channels,
                 uint16_t length, uint16_t kernel_size, uint16_t stride) {

  uint16_t out_length = (length - kernel_size) / stride + 1;

  for (uint16_t c = 0; c < channels; c++) {
    for (uint16_t i = 0; i < out_length; i++) {
      uint16_t start = i * stride;
      int32_t max_val = input[c][start];

      for (uint16_t j = 1; j < kernel_size; j++) {
        if (input[c][start + j] > max_val) {
          max_val = input[c][start + j];
        }
      }

      output[c][i] = max_val;
    }
  }
}

// One branch of the fused threshold: +1 iff x >= thr, x <= thr, always or never
static int8_t branch_rule(int32_t x, int16_t thr, int8_t mode) {
  switch (mode) {
  case THR_GE:
    return (x >= thr) ? 1 : -1;
  case THR_LE:
    return (x <= thr) ? 1 : -1;
  case THR_ALWAYS_POS:
    return 1;
  default: // THR_ALWAYS_NEG
    return -1;
  }
}

// Threshold Activation (PReLU + BatchNorm + sign fused, exact on the pooled integers).
// Writes packed bits into the next block's input rows, starting at bit out_pad; the
// padding bits on both sides stay 0 (-1).
void threshold_activation(const int32_t input[MAX_CHANNELS][MAX_LENGTH],
                          uint32_t output[][ACT_WORDS],
                          const int16_t *thr_pos, const int16_t *thr_neg,
                          const int8_t *mode_pos, const int8_t *mode_neg,
                          uint16_t channels, uint16_t length, uint16_t pool_k,
                          uint16_t pool_s, uint16_t out_pad) {

  // Max pooling first
  static int32_t pooled[MAX_CHANNELS][MAX_LENGTH];
  maxpool_int(input, pooled, channels, length, pool_k, pool_s);

  uint16_t pooled_length = (length - pool_k) / pool_s + 1;

  // Apply threshold
  for (uint16_t c = 0; c < channels; c++) {
    memset(output[c], 0, sizeof(output[c]));
    for (uint16_t l = 0; l < pooled_length; l++) {
      int32_t val = pooled[c][l];
      int8_t bit = (val >= 0) ? branch_rule(val, thr_pos[c], mode_pos[c])
                              : branch_rule(val, thr_neg[c], mode_neg[c]);
      if (bit > 0) {
        set_bit(output[c], (uint32_t)out_pad + l);
      }
    }
  }
}
// Exact output head for the last block (MaxPool + PReLU + BatchNorm + mean),
// pooling on the fly. Per channel c, with S+/S- the sums of the positive/negative
// pooled values and L the pooled length:
//   logit[c] = scale[c] * (S+ + slope[c] * S-) / L + bias[c]
// Parameters have HEAD_FRAC_BITS fractional bits. To avoid division, scores[c]
// holds logit[c] * L * 2^(2*HEAD_FRAC_BITS), the same positive factor for every
// class, so argmax over scores equals argmax over logits.
void exact_head(const int32_t input[MAX_CHANNELS][MAX_LENGTH], int64_t *scores,
                uint16_t channels, uint16_t length, uint16_t pool_k,
                uint16_t pool_s, uint16_t *pooled_length_out) {
  const int64_t one = (int64_t)1 << HEAD_FRAC_BITS;
  uint16_t pooled_length = (length - pool_k) / pool_s + 1;

  for (uint16_t c = 0; c < channels; c++) {
    int64_t sum_pos = 0;
    int64_t sum_neg = 0;

    for (uint16_t i = 0; i < pooled_length; i++) {
      uint16_t start = i * pool_s;
      int32_t max_val = input[c][start];
      for (uint16_t j = 1; j < pool_k; j++) {
        if (input[c][start + j] > max_val) {
          max_val = input[c][start + j];
        }
      }
      if (max_val >= 0) {
        sum_pos += max_val;
      } else {
        sum_neg += max_val;
      }
    }

    int64_t prelu_sum = sum_pos * one + (int64_t)head_slope[c] * sum_neg;
    scores[c] = (int64_t)head_scale[c] * prelu_sum +
                (int64_t)head_bias[c] * pooled_length * one;
  }

  *pooled_length_out = pooled_length;
}

// Forward pass through all blocks
int forward(const int32_t *signal, int signal_length, float *logits) {
  uint32_t (*current_input)[ACT_WORDS] = act_a;
  uint32_t (*current_output)[ACT_WORDS] = act_b;

  // Preprocess: packed input bits, already padded for block 1
  preprocess(signal, signal_length, current_input, block_configs[0].conv_p);

  uint16_t current_length = signal_length;

  int64_t scores[NUM_CLASSES];
  uint16_t num_classes = block_configs[NUM_BLOCKS - 1].cout;

  // Process each block
  for (int block = 0; block < NUM_BLOCKS; block++) {
    const BlockConfig *cfg = &block_configs[block];

    // Binary convolution on the padded packed input
    uint16_t padded_len = current_length + 2 * cfg->conv_p;
    binary_conv1d(current_input, block_weights[block], conv_out, cfg->cin,
                  cfg->cout, padded_len, cfg->conv_k, cfg->conv_s);

    // Calculate conv output length
    uint16_t conv_out_len = (padded_len - cfg->conv_k) / cfg->conv_s + 1;

    if (block == NUM_BLOCKS - 1) {
      // Last block: exact output head instead of binarizing (includes pooling)
      exact_head(conv_out, scores, cfg->cout, conv_out_len, cfg->pool_k,
                 cfg->pool_s, &current_length);
      break;
    }

    // Threshold activation (includes pooling), packed and padded for the next block
    threshold_activation(conv_out, current_output, block_thr_pos[block],
                         block_thr_neg[block], block_mode_pos[block],
                         block_mode_neg[block], cfg->cout, conv_out_len,
                         cfg->pool_k, cfg->pool_s, block_configs[block + 1].conv_p);

    // Calculate output length after pooling
    current_length = (conv_out_len - cfg->pool_k) / cfg->pool_s + 1;

    // Swap buffers for next iteration
    uint32_t (*temp)[ACT_WORDS] = current_input;

    current_input = current_output;
    current_output = temp;
  }

  // Argmax over the integer scores
  int max_idx = 0;
  for (int i = 1; i < num_classes; i++) {
    if (scores[i] > scores[max_idx]) {
      max_idx = i;
    }
  }

  // Logits for display only: undo the common scale factor
  double denom = (double)current_length * (double)((int64_t)1 << HEAD_FRAC_BITS) *
                 (double)((int64_t)1 << HEAD_FRAC_BITS);
  for (uint16_t c = 0; c < num_classes; c++) {
    logits[c] = (float)((double)scores[c] / denom);
  }

  return max_idx;
}

// Predict
int predict(const int32_t *signal, int signal_length, float *logits_out) {
  return forward(signal, signal_length, logits_out);
}
