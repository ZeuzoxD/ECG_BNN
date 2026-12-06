"""
Train the LP (Low Power) binary-input model. Run from the repository root (the dataset is read
from ./ECG_Dataset and checkpoints are written to ./models_LP):

    python py/train/train_binary_input.py --classes 5
    python py/train/train_binary_input.py --classes 17
"""
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import os

from dataset_binary import LoaderBinaryInput
from model_binary_input import ECG_XNOR_Full_Bin_BinaryInput

DEFAULT_EPOCHS = {5: 1000, 17: 1500}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--classes', type=int, choices=[5, 17], required=True)
    parser.add_argument('--epochs', type=int, default=None,
                        help='default: 1000 for 5 classes, 1500 for 17 classes')
    parser.add_argument('--save-threshold', type=float, default=0.88,
                        help='save a checkpoint when the best test accuracy reaches this value')
    args = parser.parse_args()

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    print("=" * 60)
    print("CORRECTED LP (Low Power) Binary Input Training")
    print("=" * 60)

    # Configuration for TRUE LP (Low Power) model
    classes_num = args.classes
    test_size = 0.2
    batch_size = 512
    lr = 0.01
    seed = 169

    # Set seeds
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    # Load data with CORRECT binary dataset
    print("Loading data with dataset_binary.py (binary input preprocessing)...")
    loader = LoaderBinaryInput(batch_size=batch_size, classes_num=classes_num, device=device, test_size=test_size)
    labels, train_loader, test_loader = loader.loader()

    print("Data split summary:")
    loader.plot_train_test_splits()

    # Model architecture
    kernel_size, padding, poolsize = 7, 5, 7
    padding_value = -1  # Critical for binary inputs

    A = [[1, 8, kernel_size, 2, padding, padding_value, poolsize, 2],
         [8, 16, kernel_size, 1, padding, padding_value, poolsize, 2],
         [16, 32, kernel_size, 1, padding, padding_value, poolsize, 2],
         [32, 32, kernel_size, 1, padding, padding_value, poolsize, 2],
         [32, 64, kernel_size, 1, padding, padding_value, poolsize, 2],
         [64, classes_num, kernel_size, 1, padding, padding_value, poolsize, 2],
    ]

    # Create TRUE binary input model
    model = ECG_XNOR_Full_Bin_BinaryInput(
        block1=A[0], block2=A[1], block3=A[2], block4=A[3],
        block5=A[4], block6=A[5], block7=None,
        device=device
    ).to(device)

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print("Expected LP Model Accuracy: ~91.5% (binary inputs + binary weights)")

    # Loss and optimizer
    loss_fn = nn.CrossEntropyLoss().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # Train for more epochs since LP model is harder to train
    num_epochs = args.epochs if args.epochs is not None else DEFAULT_EPOCHS[classes_num]
    print(f"Training for {num_epochs} epochs...")
    print("-" * 60)

    # Modified training function to save models properly

    def train_lp_model():
        best_test_acc = 0.0
        best_train_acc = 0.0

        for epoch in range(num_epochs):
            # Training step
            model.train()
            train_loss, train_acc = 0, 0
            correct, total = 0, 0

            for X, y in train_loader:
                X, y = X.to(device), y.to(device)

                optimizer.zero_grad()
                y_pred = model(X)
                loss = loss_fn(y_pred, y)
                loss.backward()
                optimizer.step()

                train_loss += loss.item()
                _, predicted = torch.max(y_pred.data, dim=1)
                total += len(y)
                correct += (predicted == y).sum().cpu().item()

            train_loss = train_loss / len(train_loader)
            train_acc = correct / total

            # Test step
            model.eval()
            test_loss, test_acc = 0, 0
            correct, total = 0, 0

            with torch.no_grad():
                for X, y in test_loader:
                    X, y = X.to(device), y.to(device)
                    y_pred = model(X)
                    loss = loss_fn(y_pred, y)

                    test_loss += loss.item()
                    _, predicted = torch.max(y_pred.data, dim=1)
                    total += len(y)
                    correct += (predicted == y).sum().cpu().item()

            test_loss = test_loss / len(test_loader)
            test_acc = correct / total

            # Save best models
            if test_acc > best_test_acc:
                best_test_acc = test_acc
                if test_acc >= args.save_threshold:
                    acc_str = f"{test_acc*100:.2f}"
                    model_name = f"LP_ECG_BNN_{classes_num}class_{acc_str}.pth"

                    # Save both state_dict and full model
                    os.makedirs("models_LP", exist_ok=True)
                    torch.save(model.state_dict(), f"models_LP/{model_name}")
                    torch.save(model, f"models_LP/full_{model_name}")
                    print(f"Saved LP model: {model_name} (acc: {acc_str}%)")

            if train_acc > best_train_acc:
                best_train_acc = train_acc

            # Print progress every 50 epochs
            if epoch % 50 == 0 or epoch < 10:
                print(f"Epoch {epoch:4d}: train_acc={train_acc:.4f}, test_acc={test_acc:.4f}, "
                      f"train_loss={train_loss:.4f}, test_loss={test_loss:.4f}")

        print("=" * 60)
        print(f"Best test accuracy:  {best_test_acc*100:.2f}%")
        print(f"Best train accuracy: {best_train_acc*100:.2f}%")
        print(f"Expected LP accuracy: 91.50%")

        if best_test_acc >= 0.915:
            print("SUCCESS: Achieved expected LP model performance!")
        else:
            print(f"Note: LP model accuracy may need more training or hyperparameter tuning")

    # Run training
    train_lp_model()

if __name__ == "__main__":
    main()
