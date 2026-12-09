import os
import sys
import json
import struct
import numpy as np
import tensorflow as tf

DEFAULT_KERAS_PATH = r"C:\Users\Asus\Documents\Tensorflow\model_intel_cnn.keras"
DEFAULT_RCNN_PATH = "model_intel.rcnn"


def get_activation_name(layer):
    act = getattr(layer, "activation", None)
    if act is None:
        return "linear"
    name = getattr(act, "__name__", None)
    if name:
        return name.lower()
    cfg = str(act).lower()
    for k in ["relu6", "leaky_relu", "relu", "softmax", "sigmoid", "tanh", "silu", "swish"]:
        if k in cfg:
            return k
    return "linear"


def flatten_layers(model):
    flat = []
    for layer in model.layers:
        if hasattr(layer, "layers") and len(getattr(layer, "layers", [])) > 0:
            flat.extend(flatten_layers(layer))
        else:
            flat.append(layer)
    return flat


def normalize_padding(pad):
    p = str(pad).lower()
    return "same" if "same" in p else "valid"


def export_keras_to_rcnn(keras_path: str, out_path: str):
    if not os.path.exists(keras_path):
        raise FileNotFoundError(f"File model .keras tidak ditemukan: {keras_path}")

    print(f"Memuat model Keras dari: {keras_path}")
    model = tf.keras.models.load_model(keras_path)
    dummy = np.zeros((1, 150, 150, 3), dtype=np.float32)
    ref_out = model(dummy, training=False).numpy()

    raw_layers = flatten_layers(model)
    layers_meta = []
    weights_chunks = []
    cur_offset = 0

    def append_f32(arr: np.ndarray):
        nonlocal cur_offset
        flat = np.ascontiguousarray(arr.astype(np.float32)).ravel()
        off = cur_offset
        ln = int(flat.size)
        weights_chunks.append(flat)
        cur_offset += ln
        return off, ln

    h, w, c = 150, 150, 3
    is_spatial = True
    flat_dim = 150 * 150 * 3

    skip_types = (
        tf.keras.layers.InputLayer,
        tf.keras.layers.Dropout,
        tf.keras.layers.SpatialDropout2D,
    )
    aug_names = (
        "RandomFlip",
        "RandomRotation",
        "RandomZoom",
        "RandomContrast",
        "RandomTranslation",
        "RandomBrightness",
    )

    for layer in raw_layers:
        cls_name = type(layer).__name__

        if isinstance(layer, skip_types) or cls_name in aug_names:
            continue

        elif isinstance(layer, tf.keras.layers.Rescaling):
            scale = float(getattr(layer, "scale", 1.0))
            offset = float(getattr(layer, "offset", 0.0))
            layers_meta.append({
                "kind": "rescaling",
                "name": str(layer.name),
                "scale": scale,
                "offset": offset,
            })

        elif isinstance(layer, tf.keras.layers.ZeroPadding2D):
            pad = layer.padding
            if isinstance(pad, int):
                pt = pb = pl = pr = pad
            elif isinstance(pad[0], int):
                pt = pb = int(pad[0])
                pl = pr = int(pad[1])
            else:
                pt, pb = int(pad[0][0]), int(pad[0][1])
                pl, pr = int(pad[1][0]), int(pad[1][1])
            h += pt + pb
            w += pl + pr
            layers_meta.append({
                "kind": "zero_padding2d",
                "name": str(layer.name),
                "pad_top": pt,
                "pad_bottom": pb,
                "pad_left": pl,
                "pad_right": pr,
            })

        elif isinstance(layer, tf.keras.layers.Conv2D):
            kh, kw = int(layer.kernel_size[0]), int(layer.kernel_size[1])
            sh, sw = int(layer.strides[0]), int(layer.strides[1])
            padding = normalize_padding(layer.padding)
            act = get_activation_name(layer)
            ws = layer.get_weights()
            kernel = ws[0]  # (kh, kw, in_c, out_c)
            in_c = int(kernel.shape[2])
            out_c = int(kernel.shape[3])
            bias = ws[1] if len(ws) > 1 else np.zeros((out_c,), dtype=np.float32)

            # Transpose ke (out_c, kh, kw, in_c) untuk kecepatan inferensi di Rust
            kernel_t = np.transpose(kernel, (3, 0, 1, 2))
            w_off, w_len = append_f32(kernel_t)
            b_off, b_len = append_f32(bias)

            if padding == "valid":
                h = (h - kh) // sh + 1
                w = (w - kw) // sw + 1
            else:
                h = (h + sh - 1) // sh
                w = (w + sw - 1) // sw
            c = out_c

            layers_meta.append({
                "kind": "conv2d",
                "name": str(layer.name),
                "in_c": in_c,
                "out_c": out_c,
                "kh": kh,
                "kw": kw,
                "sh": sh,
                "sw": sw,
                "padding": padding,
                "activation": act,
                "w_offset": w_off,
                "w_len": w_len,
                "b_offset": b_off,
                "b_len": b_len,
            })

        elif isinstance(layer, tf.keras.layers.DepthwiseConv2D):
            kh, kw = int(layer.kernel_size[0]), int(layer.kernel_size[1])
            sh, sw = int(layer.strides[0]), int(layer.strides[1])
            padding = normalize_padding(layer.padding)
            act = get_activation_name(layer)
            ws = layer.get_weights()
            kernel = ws[0]  # (kh, kw, in_c, depth_mult)
            in_c = int(kernel.shape[2])
            depth_mult = int(kernel.shape[3])
            out_c = in_c * depth_mult
            bias = ws[1] if len(ws) > 1 else np.zeros((out_c,), dtype=np.float32)

            w_off, w_len = append_f32(kernel)
            b_off, b_len = append_f32(bias)

            if padding == "valid":
                h = (h - kh) // sh + 1
                w = (w - kw) // sw + 1
            else:
                h = (h + sh - 1) // sh
                w = (w + sw - 1) // sw
            c = out_c

            layers_meta.append({
                "kind": "depthwise_conv2d",
                "name": str(layer.name),
                "in_c": in_c,
                "depth_mult": depth_mult,
                "kh": kh,
                "kw": kw,
                "sh": sh,
                "sw": sw,
                "padding": padding,
                "activation": act,
                "w_offset": w_off,
                "w_len": w_len,
                "b_offset": b_off,
                "b_len": b_len,
            })

        elif isinstance(layer, tf.keras.layers.BatchNormalization):
            ws = layer.get_weights()
            idx = 0
            channels = int(c if is_spatial else flat_dim)
            if getattr(layer, "scale", True):
                gamma = ws[idx]
                idx += 1
            else:
                gamma = np.ones((channels,), dtype=np.float32)
            if getattr(layer, "center", True):
                beta = ws[idx]
                idx += 1
            else:
                beta = np.zeros((channels,), dtype=np.float32)
            moving_mean = ws[idx]
            moving_var = ws[idx + 1]
            eps = float(getattr(layer, "epsilon", 1e-3))

            scale = gamma / np.sqrt(moving_var + eps)
            shift = beta - moving_mean * scale
            s_off, _ = append_f32(scale)
            sh_off, _ = append_f32(shift)

            layers_meta.append({
                "kind": "batch_norm",
                "name": str(layer.name),
                "channels": int(len(scale)),
                "scale_offset": s_off,
                "shift_offset": sh_off,
            })

        elif isinstance(layer, tf.keras.layers.ReLU):
            neg = float(getattr(layer, "negative_slope", 0.0))
            act = "leaky_relu" if neg > 0.0 else "relu"
            layers_meta.append({
                "kind": "activation",
                "name": str(layer.name),
                "activation": act,
                "alpha": neg,
            })

        elif isinstance(layer, tf.keras.layers.LeakyReLU):
            alpha = float(getattr(layer, "negative_slope", getattr(layer, "alpha", 0.3)))
            layers_meta.append({
                "kind": "activation",
                "name": str(layer.name),
                "activation": "leaky_relu",
                "alpha": alpha,
            })

        elif isinstance(layer, tf.keras.layers.Softmax):
            layers_meta.append({
                "kind": "activation",
                "name": str(layer.name),
                "activation": "softmax",
                "alpha": 0.0,
            })

        elif isinstance(layer, tf.keras.layers.Activation):
            act = get_activation_name(layer)
            layers_meta.append({
                "kind": "activation",
                "name": str(layer.name),
                "activation": act,
                "alpha": 0.01,
            })

        elif isinstance(layer, tf.keras.layers.MaxPooling2D):
            ph, pw = int(layer.pool_size[0]), int(layer.pool_size[1])
            sh, sw = int(layer.strides[0]), int(layer.strides[1])
            padding = normalize_padding(layer.padding)
            if padding == "valid":
                h = (h - ph) // sh + 1
                w = (w - pw) // sw + 1
            else:
                h = (h + sh - 1) // sh
                w = (w + sw - 1) // sw
            layers_meta.append({
                "kind": "max_pool2d",
                "name": str(layer.name),
                "ph": ph,
                "pw": pw,
                "sh": sh,
                "sw": sw,
                "padding": padding,
            })

        elif isinstance(layer, tf.keras.layers.AveragePooling2D):
            ph, pw = int(layer.pool_size[0]), int(layer.pool_size[1])
            sh, sw = int(layer.strides[0]), int(layer.strides[1])
            padding = normalize_padding(layer.padding)
            if padding == "valid":
                h = (h - ph) // sh + 1
                w = (w - pw) // sw + 1
            else:
                h = (h + sh - 1) // sh
                w = (w + sw - 1) // sw
            layers_meta.append({
                "kind": "avg_pool2d",
                "name": str(layer.name),
                "ph": ph,
                "pw": pw,
                "sh": sh,
                "sw": sw,
                "padding": padding,
            })

        elif isinstance(layer, tf.keras.layers.GlobalAveragePooling2D):
            is_spatial = False
            flat_dim = c
            layers_meta.append({
                "kind": "global_avg_pool2d",
                "name": str(layer.name),
            })

        elif isinstance(layer, tf.keras.layers.GlobalMaxPooling2D):
            is_spatial = False
            flat_dim = c
            layers_meta.append({
                "kind": "global_max_pool2d",
                "name": str(layer.name),
            })

        elif isinstance(layer, tf.keras.layers.Flatten):
            if is_spatial:
                flat_dim = h * w * c
                is_spatial = False
            layers_meta.append({
                "kind": "flatten",
                "name": str(layer.name),
            })

        elif isinstance(layer, tf.keras.layers.Dense):
            if is_spatial:
                flat_dim = h * w * c
                is_spatial = False
            act = get_activation_name(layer)
            ws = layer.get_weights()
            kernel = ws[0]  # (in_units, out_units)
            in_u, out_u = int(kernel.shape[0]), int(kernel.shape[1])
            bias = ws[1] if len(ws) > 1 else np.zeros((out_u,), dtype=np.float32)

            # Transpose ke (out_units, in_units) agar baris kontigu di Rust
            kernel_t = np.transpose(kernel, (1, 0))
            w_off, w_len = append_f32(kernel_t)
            b_off, b_len = append_f32(bias)
            flat_dim = out_u

            layers_meta.append({
                "kind": "dense",
                "name": str(layer.name),
                "in_units": in_u,
                "out_units": out_u,
                "activation": act,
                "w_offset": w_off,
                "w_len": w_len,
                "b_offset": b_off,
                "b_len": b_len,
            })

        else:
            raise ValueError(
                f"Layer '{layer.name}' ({cls_name}) belum didukung oleh ekspor sekuensial murni."
            )

    all_weights = (
        np.concatenate(weights_chunks).astype("<f4")
        if weights_chunks
        else np.zeros((0,), dtype="<f4")
    )
    header = {
        "version": 1,
        "input_shape": [150, 150, 3],
        "num_classes": 6,
        "layers": layers_meta,
    }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")

    with open(out_path, "wb") as f:
        f.write(b"RCNN")
        f.write(struct.pack("<I", len(header_bytes)))
        f.write(header_bytes)
        f.write(all_weights.tobytes())

    size_mb = os.path.getsize(out_path) / (1024.0 * 1024.0)
    print(f"\nBerhasil mengekspor {len(layers_meta)} layer ke '{out_path}' ({size_mb:.2f} MB)!")
    print(f"Prediksi dummy Keras (referensi): {np.round(ref_out[0], 4).tolist()}")


if __name__ == "__main__":
    in_p = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_KERAS_PATH
    out_p = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_RCNN_PATH
    export_keras_to_rcnn(in_p, out_p)