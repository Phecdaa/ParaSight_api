"""
Konversi models/malaria_model.keras menjadi model ringan LiteRT (.tflite) + bobot kepala Dense (.npz)
saat tahap Docker build, sehingga container produksi hanya membutuhkan ~90 MB RAM (tanpa TensorFlow).
"""
import tempfile
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf
from ai_edge_litert.interpreter import Interpreter

BASE_DIR = Path(__file__).resolve().parent.parent
KERAS_PATH = BASE_DIR / "models" / "malaria_model.keras"
TFLITE_PATH = BASE_DIR / "models" / "malaria_backbone.tflite"
HEAD_PATH = BASE_DIR / "models" / "head_weights.npz"


def main() -> None:
    print(f"Loading Keras model from {KERAS_PATH} ...")
    model = keras.models.load_model(KERAS_PATH, compile=False)

    rescaling = next(l for l in model.layers if isinstance(l, keras.layers.Rescaling))
    try:
        base_model = model.get_layer("mobilenetv2_1.00_224")
    except ValueError:
        base_model = next(
            l for l in model.layers if isinstance(l, keras.Model) and l is not model.layers[0]
        )
    dense = next(l for l in model.layers if isinstance(l, keras.layers.Dense))

    kernel, bias = dense.get_weights()
    np.savez(
        HEAD_PATH,
        kernel=kernel.astype(np.float32),
        bias=bias.astype(np.float32),
    )
    print(f"Saved head weights to {HEAD_PATH} (kernel={kernel.shape}, bias={bias.shape})")

    conv_output = base_model.get_layer("out_relu").output
    backbone_extractor = keras.Model(inputs=base_model.inputs, outputs=conv_output)

    inp = keras.Input(shape=(224, 224, 3), batch_size=1, dtype="float32", name="rgb")
    x = rescaling(inp)
    out = backbone_extractor(x, training=False)
    if isinstance(out, (list, tuple)):
        out = out[0]
    full_backbone = keras.Model(inputs=inp, outputs=out, name="malaria_backbone")

    with tempfile.TemporaryDirectory() as saved_dir:
        archive = keras.export.ExportArchive()
        archive.track(full_backbone)
        archive.add_endpoint(
            name="serve",
            fn=lambda rgb: full_backbone(rgb, training=False),
            input_signature=[tf.TensorSpec(shape=(1, 224, 224, 3), dtype=tf.float32, name="rgb")],
        )
        archive.write_out(saved_dir)

        converter = tf.lite.TFLiteConverter.from_saved_model(saved_dir)
        tflite_bytes = converter.convert()

    TFLITE_PATH.write_bytes(tflite_bytes)
    print(f"Saved LiteRT backbone to {TFLITE_PATH} ({len(tflite_bytes) / 1048576:.2f} MB)")

    # Self-test: pastikan hasil prediksi LiteRT identik dengan model Keras asli
    rng = np.random.default_rng(42)
    sample = rng.integers(0, 256, size=(1, 224, 224, 3), dtype=np.uint8).astype(np.float32)
    keras_prob = float(np.asarray(model(sample, training=False)).reshape(-1)[0])

    interp = Interpreter(model_path=str(TFLITE_PATH))
    interp.allocate_tensors()
    inp_idx = interp.get_input_details()[0]["index"]
    out_idx = interp.get_output_details()[0]["index"]
    interp.set_tensor(inp_idx, sample)
    interp.invoke()
    conv_out = interp.get_tensor(out_idx)[0]
    pooled = conv_out.mean(axis=(0, 1))
    logit = float(np.dot(pooled, kernel[:, 0]) + bias[0])
    litert_prob = float(1.0 / (1.0 + np.exp(-logit)))

    diff = abs(keras_prob - litert_prob)
    print(f"Verification -> Keras={keras_prob:.6f}, LiteRT={litert_prob:.6f}, diff={diff:.6e}")
    if diff > 1e-3:
        raise RuntimeError(f"Selisih konversi terlalu besar: {diff}")
    print("Conversion & verification succeeded!")

    yolo_path = BASE_DIR / "models" / "malaria_yolo.tflite"
    if yolo_path.exists():
        y_interp = Interpreter(model_path=str(yolo_path))
        y_interp.allocate_tensors()
        y_in = y_interp.get_input_details()[0]
        y_out = y_interp.get_output_details()[0]
        print(f"Verified YOLO LiteRT model -> input={y_in['shape']} ({y_in['dtype']}), output={y_out['shape']}")


if __name__ == "__main__":
    main()
