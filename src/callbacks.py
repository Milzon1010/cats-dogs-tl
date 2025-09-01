# src/callbacks.py
import os
import tensorflow as tf
from typing import List

def build_callbacks(out_dir: str) -> List[tf.keras.callbacks.Callback]:
    os.makedirs(out_dir, exist_ok=True)
    ckpt = tf.keras.callbacks.ModelCheckpoint(
        filepath=os.path.join(out_dir, "best_model.keras"),
        monitor="val_loss",
        save_best_only=True,
        save_weights_only=False,
    )
    es = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
    )
    csv = tf.keras.callbacks.CSVLogger(os.path.join(out_dir, "training_log.csv"))
    return [ckpt, es, csv]
