#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Forward declarations from inf_engine.c
int predict(const int32_t *signal, int signal_length, float *logits_out);

// The 5-class .npy clips are in mV, every sample a multiple of 1/200 mV (MIT-BIH gain).
// The loader converts them to whole ADC counts, which is what the engine takes.
#define ADC_COUNTS_PER_MV 200

// 5-class labels
static const char *labels_5class[] = {"N", "S", "V", "F", "Q"};

/*
 * Load ECG signal from .npy file (float64, in mV) as whole ADC counts
 * Returns number of samples loaded, or -1 on error
 */
int load_ecg_npy(const char *filename, int32_t *buffer, int max_samples) {
  FILE *f = fopen(filename, "rb");
  if (!f) {
    printf("Error: Cannot open file %s\n", filename);
    return -1;
  }

  // Read NPY header
  uint8_t magic[6];
  if (fread(magic, 1, 6, f) != 6) {
    fclose(f);
    return -1;
  }

  // Check magic number
  if (magic[0] != 0x93 || strncmp((char *)&magic[1], "NUMPY", 5) != 0) {
    printf("Error: Not a valid NPY file\n");
    fclose(f);
    return -1;
  }

  uint8_t major, minor;
  if (fread(&major, 1, 1, f) != 1 || fread(&minor, 1, 1, f) != 1) {
    fclose(f);
    return -1;
  }

  // Read header length
  uint16_t header_len;
  if (major == 1) {
    if (fread(&header_len, 2, 1, f) != 1) {
      fclose(f);
      return -1;
    }
  } else {
    uint32_t header_len_32;
    if (fread(&header_len_32, 4, 1, f) != 1) {
      fclose(f);
      return -1;
    }
    header_len = (uint16_t)header_len_32;
  }

  // Skip header
  fseek(f, header_len, SEEK_CUR);

  // Read data (assuming float64/double)
  int count = 0;
  double value;
  while (fread(&value, sizeof(double), 1, f) == 1 && count < max_samples) {
    double scaled = value * ADC_COUNTS_PER_MV;
    int32_t sample = (int32_t)(scaled >= 0 ? scaled + 0.5 : scaled - 0.5);
    double err = scaled - (double)sample;
    if (err > 1e-6 || err < -1e-6) {
      printf("Error: sample %d is not a whole ADC count in %s\n", count, filename);
      fclose(f);
      return -1;
    }
    buffer[count++] = sample;
  }

  fclose(f);
  return count;
}

/*
 * Simple test with hardcoded ECG file
 */
void test_single_file(const char *filepath) {
  printf("\n===========================================\n");
  printf("Testing single ECG file\n");
  printf("===========================================\n");

  // Allocate buffer for signal
  int32_t *signal = (int32_t *)malloc(3600 * sizeof(int32_t));
  if (!signal) {
    printf("Error: Cannot allocate memory\n");
    return;
  }

  // Load signal
  int num_samples = load_ecg_npy(filepath, signal, 3600);
  if (num_samples < 0) {
    free(signal);
    return;
  }

  printf("Loaded %d samples from: %s\n", num_samples, filepath);

  // Run inference
  float logits[5];
  int pred_idx = predict(signal, num_samples, logits);

  // Print results
  printf("\nPrediction: %s (class %d)\n", labels_5class[pred_idx], pred_idx);
  printf("Logits: [");
  for (int i = 0; i < 5; i++) {
    printf("%7.3f%s", logits[i], i < 4 ? ", " : "");
  }
  printf("]\n");

  free(signal);
}

/*
 * Test with multiple files
 */
void test_multiple_files(const char **filepaths, int num_files,
                         const int *ground_truth) {
  printf("\n===========================================\n");
  printf("Testing %d ECG files\n", num_files);
  printf("===========================================\n\n");

  int32_t *signal = (int32_t *)malloc(3600 * sizeof(int32_t));
  if (!signal) {
    printf("Error: Cannot allocate memory\n");
    return;
  }

  int correct = 0;

  for (int i = 0; i < num_files; i++) {
    // Load signal
    int num_samples = load_ecg_npy(filepaths[i], signal, 3600);
    if (num_samples < 0) {
      continue;
    }

    // Run inference
    float logits[5];
    int pred_idx = predict(signal, num_samples, logits);

    // Get ground truth
    int gt_idx = ground_truth[i];
    const char *gt_label = labels_5class[gt_idx];
    const char *pred_label = labels_5class[pred_idx];

    // Check correctness
    int is_correct = (pred_idx == gt_idx);
    if (is_correct)
      correct++;

    // Print result
    printf("%3d: GT=%-8s Pred=%-8s %s | Logits: [", i + 1, gt_label, pred_label,
           is_correct ? "✓" : "✗");
    for (int j = 0; j < 5; j++) {
      printf("%7.3f%s", logits[j], j < 4 ? ", " : "");
    }
    printf("]\n");
  }

  float accuracy = num_files > 0 ? (100.0f * correct / num_files) : 0.0f;
  printf("\nResults:\n");
  printf("  Correct: %d/%d\n", correct, num_files);
  printf("  Accuracy: %.2f%%\n", accuracy);

  free(signal);
}

/*
 * Main function
 */
int main(int argc, char **argv) {
  if (argc > 1) {
    // Test with user-provided file
    test_single_file(argv[1]);
  } else {
    const char *test_files[] = {
        "ECG_Dataset/ECG-5/1 N/N_1.npy",   "ECG_Dataset/ECG-5/2 S/S_100.npy",
        "ECG_Dataset/ECG-5/3 V/V_100.npy", "ECG_Dataset/ECG-5/4 F/F_30.npy",
        "ECG_Dataset/ECG-5/5 Q/Q_18.npy",
    };

    // Ground truth indices (0-based: N=0, S=1, V=2, F=3, Q=4)
    const int ground_truth[] = {0, 1, 2, 3, 4};

    // Uncomment below to test multiple files (after updating paths)
    test_multiple_files(test_files, 5, ground_truth);
  }

  return 0;
}
