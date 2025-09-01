# src/data.py
import os
import numpy as np
import tensorflow as tf
from typing import Tuple, Optional

AUTOTUNE = tf.data.AUTOTUNE

def _has_local_petimages(data_dir: str) -> bool:
    cat = os.path.join(data_dir, "Cat")
    dog = os.path.join(data_dir, "Dog")
    return os.path.isdir(cat) and os.path.isdir(dog)

def _dataset_from_directory(
    data_dir: str,
    img_size: Tuple[int, int] = (160, 160),
    batch_size: int = 32,
    val_split: float = 0.2,
    seed: int = 42,
):
    ds_train = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        labels="inferred",
        label_mode="binary",
        validation_split=val_split,
        subset="training",
        seed=seed,
        image_size=img_size,
        batch_size=batch_size,
        shuffle=True,
    )
    ds_val = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        labels="inferred",
        label_mode="binary",
        validation_split=val_split,
        subset="validation",
        seed=seed,
        image_size=img_size,
        batch_size=batch_size,
        shuffle=False,
    )
    return ds_train, ds_val

def _dataset_from_cifar10(
    img_size: Tuple[int, int] = (160, 160),
    batch_size: int = 32,
    val_split: float = 0.2,
    seed: int = 42,
):
    # Fallback: use CIFAR-10 (filter cat=3, dog=5)
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    y_train = y_train.squeeze()
    y_test = y_test.squeeze()

    def filter_cd(x, y):
        mask = np.isin(y, [3, 5])
        return x[mask], (y[mask] == 5).astype(np.float32)  # dog=1, cat=0

    x_tr, y_tr = filter_cd(x_train, y_train)
    x_te, y_te = filter_cd(x_test, y_test)

    # Merge then split again (to respect val_split)
    x = np.concatenate([x_tr, x_te], axis=0)
    y = np.concatenate([y_tr, y_te], axis=0)

    # Shuffle deterministically
    rng = np.random.default_rng(seed)
    idx = np.arange(len(x))
    rng.shuffle(idx)
    x, y = x[idx], y[idx]

    # Train/val split
    n_val = int(len(x) * val_split)
    x_val, y_val = x[:n_val], y[:n_val]
    x_train, y_train = x[n_val:], y[n_val:]

    def make_ds(xa, ya, training=False):
        ds = tf.data.Dataset.from_tensor_slices((xa, ya))
        def _prep(img, label):
            img = tf.image.resize(tf.cast(img, tf.float32), img_size)
            img = img / 255.0
            return img, tf.expand_dims(tf.cast(label, tf.float32), -1)
        ds = ds.map(_prep, num_parallel_calls=AUTOTUNE)
        if training:
            ds = ds.shuffle(2048, seed=seed, reshuffle_each_iteration=True)
        ds = ds.batch(batch_size).prefetch(AUTOTUNE)
        return ds

    return make_ds(x_train, y_train, True), make_ds(x_val, y_val, False)

def get_datasets(
    root_dir: str,
    img_size: Tuple[int, int] = (160, 160),
    batch_size: int = 32,
    val_split: float = 0.2,
    seed: int = 42,
    limit_batches: Optional[int] = None,
):
    data_dir = os.path.join(root_dir, "data", "PetImages")
    if _has_local_petimages(data_dir):
        ds_train, ds_val = _dataset_from_directory(
            data_dir=data_dir,
            img_size=img_size,
            batch_size=batch_size,
            val_split=val_split,
            seed=seed,
        )
        # Normalize [0,255] -> [0,1]
        norm = tf.keras.layers.Rescaling(1./255)
        ds_train = ds_train.map(lambda x,y:(norm(x), y), num_parallel_calls=AUTOTUNE)
        ds_val   = ds_val.map(lambda x,y:(norm(x), y),   num_parallel_calls=AUTOTUNE)
    else:
        print("[data] Local PetImages not found — falling back to CIFAR‑10 (cats vs dogs).")
        ds_train, ds_val = _dataset_from_cifar10(
            img_size=img_size, batch_size=batch_size, val_split=val_split, seed=seed
        )

    if limit_batches is not None:
        ds_train = ds_train.take(limit_batches)
        ds_val = ds_val.take(max(1, limit_batches // 5))  # keep some val batches
    return ds_train.cache().prefetch(AUTOTUNE), ds_val.cache().prefetch(AUTOTUNE)
