# src/train_compare.py
import argparse, os, random
import numpy as np
import tensorflow as tf

from .data import get_datasets
from .aug import build_augmenter
from .model_baseline import build_baseline
from .model_tl import build_mobilenetv2
from .callbacks import build_callbacks
from .utils import save_history, save_plots

# Fix seeds for a bit more reproducibility
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

def compile_binary(model, lr=1e-3):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )
    return model

def run_experiment(
    name: str,
    out_dir: str,
    img_size: int,
    batch_size: int,
    epochs: int,
    val_split: float,
    limit_batches: int,
    train_last_n: int = 0,
    seed: int = 42,
):
    set_seed(seed)

    ds_train, ds_val = get_datasets(
        root_dir=".", img_size=(img_size, img_size), batch_size=batch_size,
        val_split=val_split, seed=seed, limit_batches=limit_batches
    )

    augmenter = build_augmenter()

    # Decide model
    if name == "baseline":
        model = build_baseline(input_shape=(img_size, img_size, 3))
        lr = 1e-3
        x = tf.keras.Input(shape=(img_size, img_size, 3))
        y = augmenter(x)
        y = model(y)
        model = tf.keras.Model(x, y, name="baseline_with_aug")
    elif name == "tl_finetune":
        model = build_mobilenetv2(input_shape=(img_size, img_size, 3), train_last_n=train_last_n)
        lr = 3e-4 if train_last_n > 0 else 1e-3
        x = tf.keras.Input(shape=(img_size, img_size, 3))
        y = augmenter(x)
        y = model(y)
        model = tf.keras.Model(x, y, name="tl_with_aug")
    else:
        raise ValueError("Unknown experiment name")

    compile_binary(model, lr=lr)

    cbs = build_callbacks(out_dir)
    hist = model.fit(
        ds_train,
        validation_data=ds_val,
        epochs=epochs,
        callbacks=cbs,
        verbose=1,
    )

    # Save artifacts
    save_history(hist, os.path.join(out_dir, "history.json"))
    save_plots(hist, os.path.join(out_dir, "plots"))

    # Print a short summary line for convenience
    best_val_acc = max(hist.history.get("val_accuracy", [0]))
    print(f"[{name}] best val_acc: {best_val_acc:.4f}")
    return best_val_acc

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image-size", type=int, default=160)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--val-split", type=float, default=0.2)
    p.add_argument("--limit-batches", type=int, default=None, help="cap number of batches per epoch for quick tests")
    p.add_argument("--train-last-n", type=int, default=0, help="unfreeze last N layers of MobileNetV2")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    os.makedirs("outputs/baseline/plots", exist_ok=True)
    os.makedirs("outputs/tl_finetune/plots", exist_ok=True)

    # Baseline
    run_experiment(
        name="baseline",
        out_dir="outputs/baseline",
        img_size=args.image_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        val_split=args.val_split,
        limit_batches=args.limit_batches,
        seed=args.seed,
    )

    # Transfer Learning
    run_experiment(
        name="tl_finetune",
        out_dir="outputs/tl_finetune",
        img_size=args.image_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        val_split=args.val_split,
        limit_batches=args.limit_batches,
        train_last_n=args.train_last_n,
        seed=args.seed,
    )

if __name__ == "__main__":
    main()
