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
    Hitung Parasite-Focused Grad-CAM dari peta fitur konvolusi terakhir (7x7x1280).
    Pada model ini:
      - prob -> 0.0 adalah Parasitized (arah bobot -dense_kernel_1d)
      - prob -> 1.0 adalah Uninfected  (arah bobot +dense_kernel_1d)
    Dengan selalu memetakan aktivasi ke arah kelas Parasitized (-dense_kernel_1d)
    dan menormalisasi terhadap kekuatan sinyal sel:
      - Sel terinfeksi / sel mencurigakan -> merah menyala tepat pada lokasi parasit.
      - Sel sehat murni -> biru dingin merata (menandakan tidak ada aktivasi parasit).
    """
    parasite_map = np.maximum(conv_out @ (-dense_kernel_1d), 0.0)
    healthy_peak = float(np.max(np.maximum(conv_out @ dense_kernel_1d, 0.0)))
    parasite_peak = float(np.max(parasite_map))

    # Cegah noise sangat kecil pada sel 100% sehat ikut terangkat menjadi merah penuh
    denom = max(parasite_peak, healthy_peak * 0.35, 1e-8)
    heatmap = parasite_map / denom
    return np.clip(heatmap, 0.0, 1.0).astype(np.float32)


def make_gradcam_heatmap(
    img_array: np.ndarray,
    model,
    last_conv_layer_name: str = "out_relu",
    threshold: float = 0.5,
) -> np.ndarray:
    """Fallback Grad-CAM menggunakan TensorFlow/Keras (untuk eksekusi lokal langsung dari .keras)."""
    import tensorflow as tf

    rescaling = next(l for l in model.layers if isinstance(l, tf.keras.layers.Rescaling))
    dense = next(l for l in model.layers if isinstance(l, tf.keras.layers.Dense))
    try:
        base_model = model.get_layer("mobilenetv2_1.00_224")
    except ValueError:
        base_model = next(
            l for l in model.layers if isinstance(l, tf.keras.Model) and l is not model.layers[0]
        )

    conv_output = base_model.get_layer(last_conv_layer_name).output
    extractor = tf.keras.Model(inputs=base_model.inputs, outputs=conv_output)

    x_in = tf.cast(img_array, tf.float32)
    x = rescaling(x_in)
    out = extractor(x, training=False)
    conv_tensor = out[0] if isinstance(out, (list, tuple)) else out
    conv_out = np.asarray(conv_tensor, dtype=np.float32)[0]

    kernel_1d = dense.get_weights()[0].astype(np.float32).reshape(-1)
    bias = float(dense.get_weights()[1].reshape(-1)[0])
    logit = float(np.dot(conv_out.mean(axis=(0, 1)), kernel_1d) + bias)
    prob = float(1.0 / (1.0 + np.exp(-np.clip(logit, -60.0, 60.0))))

    return compute_cam_from_features(conv_out, kernel_1d, raw_prob=prob, threshold=threshold)


def overlay_gradcam(orig_img: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    heatmap_resized = cv2.resize(heatmap, (orig_img.shape[1], orig_img.shape[0]))
    heatmap_colored = np.uint8(255 * np.clip(heatmap_resized, 0.0, 1.0))
    heatmap_colored = cv2.applyColorMap(heatmap_colored, cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

    superimposed = np.uint8(heatmap_colored * alpha + orig_img * (1.0 - alpha))
    return superimposed
