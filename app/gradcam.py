from __future__ import annotations

import cv2
import numpy as np


def compute_cam_from_features(
    conv_out: np.ndarray,
    dense_kernel_1d: np.ndarray,
    raw_prob: float,
    threshold: float = 0.5,
) -> np.ndarray:
    """
    Hitung Grad-CAM secara eksak untuk arsitektur MobileNetV2 -> GAP -> Dense(1, sigmoid).
    Karena layer setelah konvolusi terakhir adalah GlobalAveragePooling2D + linear logit,
    gradien d(±logit)/d(A_ijc) sebanding persis dengan ±dense_kernel[c].
      - raw_prob < threshold (Parasitized) -> arah -logit (-kernel)
      - raw_prob >= threshold (Uninfected) -> arah +logit (+kernel)
    """
    sign = -1.0 if raw_prob < threshold else 1.0
    heatmap = conv_out @ (dense_kernel_1d * sign)
    heatmap = np.maximum(heatmap, 0.0)
    heatmap = heatmap / (float(np.max(heatmap)) + 1e-8)
    return heatmap.astype(np.float32)


def make_gradcam_heatmap(
    img_array: np.ndarray,
    model,
    last_conv_layer_name: str = "out_relu",
    threshold: float = 0.5,
) -> np.ndarray:
    """Fallback Grad-CAM menggunakan TensorFlow/Keras (untuk eksekusi lokal langsung dari .keras)."""
    import tensorflow as tf

    rescaling = next(l for l in model.layers if isinstance(l, tf.keras.layers.Rescaling))
    gap = next(l for l in model.layers if isinstance(l, tf.keras.layers.GlobalAveragePooling2D))
    dense = next(l for l in model.layers if isinstance(l, tf.keras.layers.Dense))
    try:
        base_model = model.get_layer("mobilenetv2_1.00_224")
    except ValueError:
        base_model = next(
            l for l in model.layers if isinstance(l, tf.keras.Model) and l is not model.layers[0]
        )

    conv_output = base_model.get_layer(last_conv_layer_name).output
    base_output = base_model.output[0] if isinstance(base_model.output, (list, tuple)) else base_model.output
    single_out = conv_output is base_output
    grad_model = tf.keras.models.Model(
        inputs=base_model.inputs,
        outputs=conv_output if single_out else [conv_output, base_output],
    )

    x_in = tf.cast(img_array, tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(x_in)
        x = rescaling(x_in)
        if single_out:
            out = grad_model(x, training=False)
            conv_outputs = out[0] if isinstance(out, (list, tuple)) else out
            base_out = conv_outputs
        else:
            conv_outputs, base_out = grad_model(x, training=False)
            if isinstance(base_out, (list, tuple)):
                base_out = base_out[0]
        tape.watch(conv_outputs)

        pooled = gap(base_out)
        logits = tf.matmul(pooled, dense.kernel) + dense.bias
        probs = tf.math.sigmoid(logits)[:, 0]
        signs = tf.where(probs < threshold, -1.0, 1.0)
        target_score = tf.reduce_sum(logits[:, 0] * signs)

    grads = tape.gradient(target_score, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    heatmaps = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)
    heatmaps = tf.maximum(heatmaps, 0.0)
    max_vals = tf.reduce_max(heatmaps, axis=(1, 2), keepdims=True)
    heatmaps = heatmaps / (max_vals + 1e-8)
    return heatmaps[0].numpy()


def overlay_gradcam(orig_img: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    heatmap_resized = cv2.resize(heatmap, (orig_img.shape[1], orig_img.shape[0]))
    heatmap_colored = np.uint8(255 * np.clip(heatmap_resized, 0.0, 1.0))
    heatmap_colored = cv2.applyColorMap(heatmap_colored, cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

    superimposed = np.uint8(heatmap_colored * alpha + orig_img * (1.0 - alpha))
    return superimposed
