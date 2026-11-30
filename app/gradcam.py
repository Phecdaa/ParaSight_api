from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
import tensorflow as tf


@dataclass
class GradCamBundle:
    rescaling: tf.keras.layers.Layer
    grad_model: tf.keras.Model
    gap: tf.keras.layers.Layer
    dense: tf.keras.layers.Layer
    single_output: bool = False


_BUNDLE_CACHE: dict[tuple[int, str], GradCamBundle] = {}


def _find_layer_by_type(model: tf.keras.Model, cls: type) -> tf.keras.layers.Layer:
    for layer in model.layers:
        if isinstance(layer, cls):
            return layer
    raise ValueError(f"Layer bertipe {cls.__name__} tidak ditemukan pada model.")


def get_gradcam_bundle(
    model: tf.keras.Model,
    last_conv_layer_name: str = "out_relu",
) -> GradCamBundle:
    """Bangun & simpan sub-model Grad-CAM sekali saja agar tidak terjadi memory leak."""
    key = (id(model), last_conv_layer_name)
    cached = _BUNDLE_CACHE.get(key)
    if cached is not None:
        return cached

    rescaling = _find_layer_by_type(model, tf.keras.layers.Rescaling)
    gap = _find_layer_by_type(model, tf.keras.layers.GlobalAveragePooling2D)
    dense = _find_layer_by_type(model, tf.keras.layers.Dense)

    try:
        base_model = model.get_layer("mobilenetv2_1.00_224")
    except ValueError:
        base_model = next(
            layer for layer in model.layers if isinstance(layer, tf.keras.Model) and layer is not model.layers[0]
        )

    conv_output = base_model.get_layer(last_conv_layer_name).output
    base_output = base_model.output[0] if isinstance(base_model.output, (list, tuple)) else base_model.output
    single_output = conv_output is base_output

    grad_model = tf.keras.models.Model(
        inputs=base_model.inputs,
        outputs=conv_output if single_output else [conv_output, base_output],
    )

    bundle = GradCamBundle(
        rescaling=rescaling,
        grad_model=grad_model,
        gap=gap,
        dense=dense,
        single_output=single_output,
    )
    _BUNDLE_CACHE[key] = bundle
    return bundle


def compute_gradcam_batch(
    img_batch: np.ndarray | tf.Tensor,
    model: tf.keras.Model,
    last_conv_layer_name: str = "out_relu",
    threshold: float = 0.5,
    bundle: Optional[GradCamBundle] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Hitung probabilitas sigmoid dan heatmap Grad-CAM secara batch dalam satu pass.
    Menggunakan pre-sigmoid logit sesuai kelas terprediksi:
      - prob < threshold (Parasitized) -> gradien terhadap -logit (mendorong ke arah 0)
      - prob >= threshold (Uninfected) -> gradien terhadap +logit (mendorong ke arah 1)
    """
    b = bundle or get_gradcam_bundle(model, last_conv_layer_name)
    x_in = tf.cast(img_batch, tf.float32)

    with tf.GradientTape() as tape:
        tape.watch(x_in)
        x = b.rescaling(x_in)
        if b.single_output:
            out = b.grad_model(x, training=False)
            conv_outputs = out[0] if isinstance(out, (list, tuple)) else out
            base_out = conv_outputs
        else:
            conv_outputs, base_out = b.grad_model(x, training=False)
            if isinstance(base_out, (list, tuple)):
                base_out = base_out[0]
        tape.watch(conv_outputs)

        pooled = b.gap(base_out)
        logits = tf.matmul(pooled, b.dense.kernel) + b.dense.bias
        probs = tf.math.sigmoid(logits)[:, 0]

        signs = tf.where(probs < threshold, -1.0, 1.0)
        target_score = tf.reduce_sum(logits[:, 0] * signs)

    grads = tape.gradient(target_score, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    heatmaps = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)
    heatmaps = tf.maximum(heatmaps, 0.0)
    max_vals = tf.reduce_max(heatmaps, axis=(1, 2), keepdims=True)
    heatmaps = heatmaps / (max_vals + 1e-8)

    return probs.numpy(), heatmaps.numpy()


def make_gradcam_heatmap(
    img_array: np.ndarray | tf.Tensor,
    model: tf.keras.Model,
    last_conv_layer_name: str = "out_relu",
    threshold: float = 0.5,
    bundle: Optional[GradCamBundle] = None,
) -> np.ndarray:
    """Kompatibel untuk pemanggilan 1 gambar (1, H, W, 3)."""
    _, heatmaps = compute_gradcam_batch(
        img_array,
        model,
        last_conv_layer_name=last_conv_layer_name,
        threshold=threshold,
        bundle=bundle,
    )
    return heatmaps[0]


def overlay_gradcam(orig_img: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    heatmap_resized = cv2.resize(heatmap, (orig_img.shape[1], orig_img.shape[0]))
    heatmap_colored = np.uint8(255 * np.clip(heatmap_resized, 0.0, 1.0))
    heatmap_colored = cv2.applyColorMap(heatmap_colored, cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

    superimposed = np.uint8(heatmap_colored * alpha + orig_img * (1.0 - alpha))
    return superimposed
