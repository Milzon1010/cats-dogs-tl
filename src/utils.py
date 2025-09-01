# src/utils.py
import os, json
import matplotlib.pyplot as plt

def save_history(history, out_path: str):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(history.history, f, indent=2)

def _plot_metric(history, metric, out_file):
    plt.figure()
    plt.plot(history.history.get(metric, []), label=f"train_{metric}")
    val_key = f"val_{metric}"
    if val_key in history.history:
        plt.plot(history.history[val_key], label=f"val_{metric}")
    plt.xlabel("Epoch")
    plt.ylabel(metric.capitalize())
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_file, dpi=150)
    plt.close()

def save_plots(history, plots_dir: str):
    os.makedirs(plots_dir, exist_ok=True)
    _plot_metric(history, "accuracy", os.path.join(plots_dir, "acc.png"))
    _plot_metric(history, "loss", os.path.join(plots_dir, "loss.png"))
