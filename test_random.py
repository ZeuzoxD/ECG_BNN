#!/usr/bin/env python3
"""
Test ECG inference with random files - mimics inf_pure.py
"""

import random
import os
import subprocess
import sys

def sample_files(root, n=50):
    """Sample N random .npy files from the dataset"""
    files = []
    for dirpath, dirnames, filenames in os.walk(root):
        for filename in filenames:
            if filename.endswith('.npy'):
                files.append(os.path.join(dirpath, filename))
    
    random.seed(62)  # Same seed as inf_pure.py
    return random.sample(files, min(n, len(files)))

def main():
    # Get number of samples from command line
    num_samples = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    
    # Dataset configuration
    data_path = "ECG_Dataset/ECG-5"
    labels = ['N', 'S', 'V', 'F', 'Q']
    
    # Check if C executable exists
    if not os.path.exists('./ecg_inference'):
        print("Error: ./ecg_inference not found. Please run 'make' first.")
        sys.exit(1)
    
    # Sample files
    files = sample_files(data_path, num_samples)
    
    print(f"\n{'='*60}")
    print(f"Testing {len(files)} random ECG files")
    print(f"{'='*60}\n")
    
    correct = 0
    
    for i, f in enumerate(files, 1):
        # Get ground truth from directory name
        dir_name = os.path.basename(os.path.dirname(f))
        gt_idx = int(dir_name.split()[0]) - 1
        gt_label = labels[gt_idx]
        
        # Run C inference
        result = subprocess.run(['./ecg_inference', f], 
                              capture_output=True, text=True)
        
        # Parse output
        lines = result.stdout.strip().split('\n')
        pred_line = [l for l in lines if 'Prediction:' in l]
        logits_line = [l for l in lines if 'Logits:' in l]
        
        if pred_line and logits_line:
            # Extract prediction
            pred_label = pred_line[0].split()[1]
            pred_idx = labels.index(pred_label)
            
            # Check correctness
            is_correct = (pred_idx == gt_idx)
            if is_correct:
                correct += 1
            
            status = "✓" if is_correct else "✗"
            
            # Extract logits
            logits = logits_line[0].split('[')[1].split(']')[0]
            
            # Print result
            print(f"{i:3d}: GT={gt_label:8s} Pred={pred_label:8s} {status} | Logits: [{logits}]")
        else:
            print(f"{i:3d}: Error processing {f}")
    
    # Print summary
    accuracy = correct / len(files) * 100 if files else 0
    print(f"\nResults:")
    print(f"  Correct: {correct}/{len(files)}")
    print(f"  Accuracy: {accuracy:.2f}%\n")

if __name__ == "__main__":
    main()
