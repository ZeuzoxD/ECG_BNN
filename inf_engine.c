#include <math.h>
#include <stdint.h>
#include <string.h>

#include <ecg_5class_weights.h>

#define INPUT_LENGTH 3600
#define MAX_CHANNELS 64
#define MAX_LENGTH 3616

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

static int8_t buffer_a[MAX_CHANNELS][MAX_LENGTH];
static int8_t buffer_b[MAX_CHANNELS][MAX_LENGTH];
static int32_t conv_out[MAX_CHANNELS][MAX_LENGTH];

// Preprocessing: standardize signal and binarize
void preprocess(const float *signal, int length, int8_t output[1][MAX_LENGTH]) {
  // mean
  float sum = 0.0f;
  for (int i = 0; i < length; i++) {
    sum += signal[i];
  }
  float mean = sum / length;

  // standard devation
  float var = 0.0f;
  for (int i = 0; i < length; i++) {
    float diff = signal[i] - mean;
    var += diff * diff;
  }
  float std = sqrtf(var / length);

  // standardize and binarize
  for (int i = 0; i < length; i++) {
    float normalized = (signal[i] - mean) / (std + 1e-8f);
    output[0][i] = (normalized >= 0) ? 1 : -1;
  }
}

// 1D Padding with binary values
void pad_1d(const int8_t input[MAX_CHANNELS][MAX_LENGTH],
            int8_t output[MAX_CHANNELS][MAX_LENGTH], uint16_t channels,
            uint16_t length, uint16_t pad, int8_t pad_val) {

  if (pad == 0) {
    for (uint16_t c = 0; c < channels; c++) {
      memcpy(output[c], input[c], length * sizeof(int8_t));
    }
    return;
  }

  for (uint16_t c = 0; c < channels; c++) {
    // left pad
    for (uint16_t i = 0; i < pad; i++) {
      output[c][i] = pad_val;
    }
    memcpy(&output[c][pad], input[c], length * sizeof(int8_t));
    // right pad
    for (uint16_t i = 0; i < pad; i++) {
      output[c][pad + length + i] = pad_val;
    }
  }
}

// Binary Convolution 1D XNOR-POPCOUNT
void binary_conv1d(const int8_t input[MAX_CHANNELS][MAX_LENGTH],
                   const int8_t *weights,
                   int32_t output[MAX_CHANNELS][MAX_LENGTH], uint16_t cin,
                   uint16_t cout, uint16_t length, uint16_t kernel_size,
                   uint16_t stride, uint16_t padding) {

  // Pad input if needed
  static int8_t padded[MAX_CHANNELS][MAX_LENGTH];
  uint16_t padded_length = length + 2 * padding;

  if (padding > 0) {
    pad_1d(input, padded, cin, length, padding, 1);
  } else {
    memcpy(padded, input, sizeof(int8_t) * cin * length);
  }

  // Calculate output length
  uint16_t out_length = (padded_length - kernel_size) / stride + 1;

  // Convolution
  for (uint16_t i = 0; i < out_length; i++) {
    uint16_t start = i * stride;

    for (uint16_t co = 0; co < cout; co++) {
      int32_t popcount = 0;
      // XNOR-popcount operation
      for (uint16_t ci = 0; ci < cin; ci++) {
        for (uint16_t k = 0; k < kernel_size; k++) {
          // Weight index: weights[co][ci][k] in flattened format
          uint32_t w_idx = co * cin * kernel_size + ci * kernel_size + k;
          // XNOR: increment if both same sign
          if (padded[ci][start + k] == weights[w_idx]) {
            popcount++;
          }
        }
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

// Threshold Activation (BatchNorm + PReLU fused)
void threshold_activation(const int32_t input[MAX_CHANNELS][MAX_LENGTH],
                          int8_t output[MAX_CHANNELS][MAX_LENGTH],
                          const int32_t *delta_plus, const int32_t *delta_minus,
                          const int8_t *a_sign, uint16_t channels,
                          uint16_t length, uint16_t pool_k, uint16_t pool_s) {

  // Max pooling first
  static int32_t pooled[MAX_CHANNELS][MAX_LENGTH];
  maxpool_int(input, pooled, channels, length, pool_k, pool_s);

  uint16_t pooled_length = (length - pool_k) / pool_s + 1;

  // Scale and apply threshold
  for (uint16_t c = 0; c < channels; c++) {
    int32_t dp = delta_plus[c];
    int32_t dm = delta_minus[c];
    int8_t a_s = a_sign[c];

    for (uint16_t l = 0; l < pooled_length; l++) {
      int32_t val = pooled[c][l] * THRESHOLD_SCALE;

      if (val >= 0) {
        output[c][l] = (val >= dp) ? 1 : -1;
      } else {
        if (a_s >= 0) {
          output[c][l] = (val >= dm) ? 1 : -1;
        } else {
          output[c][l] = (val <= dm) ? 1 : -1;
        }
      }
    }
  }
}

// Forward pass through all blocks
int forward(const float *signal, int signal_length, int32_t *logits) {
  // Preprocess
  static int8_t preprocessed[1][MAX_LENGTH];
  preprocess(signal, signal_length, preprocessed);

  // Copy to buffer_a
  memcpy(buffer_a, preprocessed, sizeof(int8_t) * MAX_LENGTH);

  uint16_t current_length = signal_length;
  int8_t *current_input = (int8_t *)buffer_a;
  int8_t *current_output = (int8_t *)buffer_b;

  // Process each block
  for (int block = 0; block < NUM_BLOCKS; block++) {
    const BlockConfig *cfg = &block_configs[block];

    // Binary convolution
    binary_conv1d((int8_t (*)[MAX_LENGTH])current_input, block_weights[block],
                  conv_out, cfg->cin, cfg->cout, current_length, cfg->conv_k,
                  cfg->conv_s, cfg->conv_p);

    // Calculate conv output length
    uint16_t padded_len = current_length + 2 * cfg->conv_p;
    uint16_t conv_out_len = (padded_len - cfg->conv_k) / cfg->conv_s + 1;

    // Threshold activation (includes pooling)
    threshold_activation(conv_out, (int8_t (*)[MAX_LENGTH])current_output,
                         block_delta_plus[block], block_delta_minus[block],
                         block_a_sign[block], cfg->cout, conv_out_len,
                         cfg->pool_k, cfg->pool_s);

    // Calculate output length after pooling
    current_length = (conv_out_len - cfg->pool_k) / cfg->pool_s + 1;

    // Swap buffers for next iteration
    int8_t *temp = current_input;

    current_input = current_output;
    current_output = temp;
  }

  // Calculate logits (sum across length dimension)
  uint16_t num_classes = block_configs[NUM_BLOCKS - 1].cout;
  for (uint16_t c = 0; c < num_classes; c++) {
    int32_t sum = 0;
    for (uint16_t l = 0; l < current_length; l++) {

      sum += current_input[c * MAX_LENGTH + l];
    }
    logits[c] = sum;
  }

  // Find argmax
  int32_t max_logit = logits[0];
  int max_idx = 0;
  for (int i = 1; i < num_classes; i++) {
    if (logits[i] > max_logit) {
      max_logit = logits[i];
      max_idx = i;
    }
  }

  return max_idx;
}

// Predict
int predict(const float *signal, int signal_length, int32_t *logits_out) {
  return forward(signal, signal_length, logits_out);
}
