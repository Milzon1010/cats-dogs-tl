# src/model_tl.py
import tensorflow as tf

def build_mobilenetv2(
    input_shape=(160,160,3),
    train_last_n: int = 0,
) -> tf.keras.Model:
    base = tf.keras.applications.MobileNetV2(
        input_shape=input_shape, include_top=False, weights="imagenet"
    )
    base.trainable = False
    if train_last_n and train_last_n > 0:
        # Unfreeze last N layers
        for layer in base.layers[-train_last_n:]:
            layer.trainable = True

    inputs = tf.keras.Input(shape=input_shape)
    # Expect inputs already rescaled to [0,1]; scale to [-1,1] for MobileNetV2
    x = tf.keras.layers.Rescaling(scale=2.0, offset=-1.0)(inputs)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    model = tf.keras.Model(inputs, outputs, name="mobilenetv2_head")
    return model
