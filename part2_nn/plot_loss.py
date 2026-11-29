
"""
Plots the training and test loss of the neural network
using the data saved in training_history.csv.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


# Get the directory containing this script
HERE = Path(__file__).resolve().parent

# Input and output files
HISTORY_PATH = HERE / "training_history.csv"
OUTPUT_PATH = HERE / "nn_loss_over_epochs.png"


def plot_loss():
    """Load training history and plot training and test loss."""

    if not HISTORY_PATH.exists():
        raise FileNotFoundError(
            f"Training history not found: {HISTORY_PATH}\n"
            "Run train_and_plot.py first to generate it."
        )

    # Load the CSV file
    history = pd.read_csv(HISTORY_PATH)

    # Check that the required columns exist
    required_columns = {"epoch", "loss", "val_loss"}

    if not required_columns.issubset(history.columns):
        raise ValueError(
            "CSV must contain the columns: epoch, loss, val_loss."
        )

    epochs = history["epoch"]
    training_loss = history["loss"]
    test_loss = history["val_loss"]

    # Create the graph
    plt.figure(figsize=(10, 6))

    plt.plot(
        epochs,
        training_loss,
        label="Training Loss",
        linewidth=2
    )

    plt.plot(
        epochs,
        test_loss,
        label="Test Loss",
        linewidth=2
    )

    plt.xlabel("Epochs", fontsize=12)
    plt.ylabel("Mean Squared Error (MSE)", fontsize=12)

    plt.title(
        "Neural Network Training and Test Loss",
        fontsize=14
    )

    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_PATH, dpi=300)
    plt.close()

    print("Loss graph successfully generated.")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    plot_loss()
