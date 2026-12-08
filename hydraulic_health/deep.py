"""Deep-learning part (TensorFlow / Keras): multi-task residual 1D CNN,
sensor-failure training, explanations (Grad-CAM, gradient x input) and the
TensorFlow Lite / int8 edge versions.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from .data import N_CLASSES, SENSOR_NAMES, TARGET_ORDER

LAST_CONV = "last_conv_block"


# --------------------------------------------------------------------------- model
# Candidate designs; the run picks one on the VALIDATION set (never on test).
CONFIGS = {
    # pure 1D CNN on the 10 Hz signals
    "cnn_10hz": {"stats_branch": False},
    # hybrid: the same CNN plus a branch of cycle statistics computed inside the network
    "hybrid_10hz": {"stats_branch": True},
}
L2 = 1e-4
LABEL_SMOOTHING = 0.1
N_SEGMENTS = 6          # 10-second segments of the 60-second cycle


def _reg():
    return keras.regularizers.l2(L2)


def _serializable(cls):
    try:
        return keras.saving.register_keras_serializable(package="hydraulic_health")(cls)
    except Exception:  # older Keras
        return cls


@_serializable
class SensorFailureAugment(layers.Layer):
    """Training only: switches off random whole sensors, adds small noise and gain error.

    At prediction time (training=False) it passes the data through unchanged, so it can stay
    inside the deployed model.
    """

    def __init__(self, sensor_matrix, p_apply=0.5, p_drop=0.10, noise_std=0.03, gain=0.02,
                 **kwargs):
        super().__init__(**kwargs)
        self.sensor_matrix_np = np.asarray(sensor_matrix, dtype=np.float32)   # sensors x channels
        self.p_apply, self.p_drop = float(p_apply), float(p_drop)
        self.noise_std, self.gain = float(noise_std), float(gain)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"sensor_matrix": self.sensor_matrix_np.tolist(), "p_apply": self.p_apply,
                    "p_drop": self.p_drop, "noise_std": self.noise_std, "gain": self.gain})
        return cfg

    def call(self, x, training=None):
        if not training:
            return x
        m = tf.constant(self.sensor_matrix_np)
        batch = tf.shape(x)[0]
        n_sensors = self.sensor_matrix_np.shape[0]
        n_channels = self.sensor_matrix_np.shape[1]
        drop = tf.cast(tf.random.uniform((batch, n_sensors)) < self.p_drop, x.dtype)
        apply = tf.cast(tf.random.uniform((batch, 1)) < self.p_apply, x.dtype)
        channel_drop = tf.clip_by_value(tf.matmul(drop * apply, m), 0.0, 1.0)
        keep = 1.0 - channel_drop
        gain = tf.random.uniform((batch, 1, n_channels), 1.0 - self.gain, 1.0 + self.gain)
        noise = tf.random.normal(tf.shape(x), stddev=self.noise_std)
        return (x * gain + noise) * keep[:, None, :]


@_serializable
class CycleStatistics(layers.Layer):
    """Per channel: mean, spread, min, max, trend, roughness, skewness, kurtosis and the
    average of each 10-second segment - the same kind of summary numbers engineers use,
    computed inside the network so they also see the simulated sensor failures."""

    def call(self, x):
        steps = x.shape[1]
        mean = tf.reduce_mean(x, axis=1)
        centred = x - mean[:, None, :]
        std = tf.sqrt(tf.reduce_mean(centred * centred, axis=1) + 1e-6)
        t = tf.linspace(-1.0, 1.0, steps)
        slope = tf.reduce_mean(centred * t[None, :, None], axis=1) / tf.reduce_mean(t * t)
        rough = tf.reduce_mean(tf.abs(x[:, 1:, :] - x[:, :-1, :]), axis=1)
        z = tf.clip_by_value(centred / std[:, None, :], -8.0, 8.0)
        skew = tf.reduce_mean(z * z * z, axis=1)
        kurt = tf.reduce_mean(z * z * z * z, axis=1) - 3.0
        seg = tf.reshape(x, (-1, N_SEGMENTS, steps // N_SEGMENTS, x.shape[2]))
        seg = tf.reshape(tf.reduce_mean(seg, axis=2), (-1, N_SEGMENTS * x.shape[2]))
        return tf.concat([mean, std, tf.reduce_min(x, axis=1), tf.reduce_max(x, axis=1), slope,
                          rough, skew, kurt, seg], axis=-1)


def _res_block(x, filters: int, dilation: int, stride: int, name: str):
    shortcut = x
    y = layers.Conv1D(filters, 5, strides=stride, dilation_rate=1 if stride > 1 else dilation,
                      padding="same", use_bias=False, kernel_regularizer=_reg(),
                      name=f"{name}_conv1")(x)
    y = layers.BatchNormalization(name=f"{name}_bn1")(y)
    y = layers.ReLU(name=f"{name}_relu1")(y)
    y = layers.Conv1D(filters, 5, dilation_rate=dilation, padding="same", use_bias=False,
                      kernel_regularizer=_reg(), name=f"{name}_conv2")(y)
    y = layers.BatchNormalization(name=f"{name}_bn2")(y)
    if stride > 1 or shortcut.shape[-1] != filters:
        shortcut = layers.Conv1D(filters, 1, strides=stride, use_bias=False,
                                 kernel_regularizer=_reg(), name=f"{name}_skip")(shortcut)
        shortcut = layers.BatchNormalization(name=f"{name}_skip_bn")(shortcut)
    y = layers.Add(name=f"{name}_add")([y, shortcut])
    return layers.ReLU(name=name)(y)


def build_backbone(time_steps: int, channels: int, config: str = "cnn_10hz",
                   augment_matrix=None) -> keras.Model:
    """One model, five output heads. If augment_matrix is given, the training-only
    sensor-failure layer sits at the input (it does nothing at prediction time)."""
    cfg = CONFIGS[config]
    inp = keras.Input(shape=(time_steps, channels), name="sensor_sequence")
    x = inp
    if augment_matrix is not None:
        x = SensorFailureAugment(augment_matrix, name="sensor_failure_augment")(x)
    signal = x
    x = layers.Conv1D(48, 7, strides=2, padding="same", use_bias=False,
                      kernel_regularizer=_reg(), name="stem_conv")(x)
    x = layers.BatchNormalization(name="stem_bn")(x)
    x = layers.ReLU(name="stem_relu")(x)
    x = _res_block(x, 48, 1, 1, "block1")
    x = _res_block(x, 48, 2, 1, "block2")
    x = _res_block(x, 96, 1, 2, "block3")
    x = _res_block(x, 96, 2, 1, "block4")
    x = _res_block(x, 96, 4, 1, LAST_CONV)
    x = layers.SpatialDropout1D(0.2, name="feature_dropout")(x)
    parts = [layers.GlobalAveragePooling1D(name="gap")(x)]
    if cfg["stats_branch"]:
        st = CycleStatistics(name="cycle_statistics")(signal)
        st = layers.BatchNormalization(name="stats_bn")(st)
        st = layers.Dense(128, activation="relu", kernel_regularizer=_reg(),
                          name="stats_dense")(st)
        st = layers.Dropout(0.3, name="stats_dropout")(st)
        parts.append(st)
    merged = parts[0] if len(parts) == 1 else layers.Concatenate(name="merge")(parts)
    shared = layers.Dense(96, activation="relu", kernel_regularizer=_reg(),
                          name="shared_dense")(merged)
    shared = layers.Dropout(0.4, name="shared_dropout")(shared)
    outputs = [layers.Dense(N_CLASSES[t], activation="softmax", name=t)(shared)
               for t in TARGET_ORDER]
    return keras.Model(inp, outputs, name=f"hydraulic_health_{config}")


def sensor_matrix(sensor_channels: dict[str, list[int]], n_channels: int) -> np.ndarray:
    m = np.zeros((len(SENSOR_NAMES), n_channels), dtype=np.float32)
    for i, s in enumerate(SENSOR_NAMES):
        m[i, sensor_channels[s]] = 1.0
    return m


def weighted_ce(class_weights: np.ndarray, smoothing: float = LABEL_SMOOTHING):
    """Class-weighted cross-entropy with label smoothing (discourages over-confidence)."""
    cw = tf.constant(np.asarray(class_weights, dtype=np.float32))
    n = len(class_weights)

    def loss(y_true, y_pred):
        y = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        target = tf.one_hot(y, n) * (1.0 - smoothing) + smoothing / n
        p = tf.clip_by_value(y_pred, 1e-7, 1.0)
        ce = -tf.reduce_sum(target * tf.math.log(p), axis=-1)
        return ce * tf.gather(cw, y)
    return loss


def balanced_weights(y: np.ndarray, n: int) -> np.ndarray:
    counts = np.bincount(y, minlength=n).astype(np.float64)
    counts = np.where(counts == 0, 1.0, counts)
    return (len(y) / (n * counts)).astype(np.float32)


def _macro_f1_mean(model, x, y: dict, batch: int = 128) -> tuple[float, dict]:
    from sklearn.metrics import f1_score
    probs = make_predict(model, batch)(x)
    per = {t: float(f1_score(y[t], p.argmax(1), average="macro"))
           for t, p in zip(TARGET_ORDER, probs)}
    return float(np.mean(list(per.values()))), per


class ValidationF1Stopping(keras.callbacks.Callback):
    """Keeps the weights with the best average validation macro-F1 over the five checks.

    Validation LOSS was a poor guide: one head growing over-confident made the total loss
    rise while the other heads were still improving, so training stopped far too early.
    """

    def __init__(self, x_val, y_val, tag, patience=25, min_epochs=30, lr_patience=8):
        super().__init__()
        self.x_val, self.y_val, self.tag = x_val, y_val, tag
        self.patience, self.min_epochs, self.lr_patience = patience, min_epochs, lr_patience
        self.best, self.best_epoch, self.best_weights, self.wait = -1.0, 0, None, 0
        self.trace = []

    def on_epoch_end(self, epoch, logs=None):
        score, per = _macro_f1_mean(self.model, self.x_val, self.y_val)
        self.trace.append({"epoch": epoch + 1, "val_mean_macro_f1": score,
                           **{f"val_f1_{k}": v for k, v in per.items()}})
        if score > self.best + 1e-4:
            self.best, self.best_epoch, self.wait = score, epoch + 1, 0
            self.best_weights = self.model.get_weights()
        else:
            self.wait += 1
            if self.wait % self.lr_patience == 0:
                _scale_lr(self.model.optimizer, 0.5)
        if (epoch + 1) % 10 == 0:
            print(f"    [{self.tag}] epoch {epoch + 1}: validation macro-F1 {score:.3f} "
                  f"(best {self.best:.3f} at epoch {self.best_epoch})", flush=True)
        if epoch + 1 >= self.min_epochs and self.wait >= self.patience:
            self.model.stop_training = True

    def on_train_end(self, logs=None):
        if self.best_weights is not None:
            self.model.set_weights(self.best_weights)


def _scale_lr(optimizer, factor: float, floor: float = 1e-5):
    try:
        lr = optimizer.learning_rate
        new = max(float(np.asarray(lr.numpy() if hasattr(lr, "numpy") else lr)) * factor, floor)
        if hasattr(lr, "assign"):
            lr.assign(new)
        else:
            optimizer.learning_rate = new
    except Exception:
        pass


def train(x_train, y_train: dict, x_val, y_val: dict, seed: int, augment: bool,
          s_matrix: np.ndarray, epochs: int = 150, batch_size: int = 32, tag: str = "",
          config: str = "cnn_10hz"):
    keras.utils.set_random_seed(seed)
    model = build_backbone(x_train.shape[1], x_train.shape[2], config,
                           augment_matrix=s_matrix if augment else None)
    losses = [weighted_ce(balanced_weights(y_train[t], N_CLASSES[t])) for t in TARGET_ORDER]
    model.compile(optimizer=keras.optimizers.Adam(7e-4), loss=losses, jit_compile=False)
    stopper = ValidationF1Stopping(x_val, y_val, tag, min_epochs=min(30, epochs))
    started = time.time()
    history = model.fit(x_train, [y_train[t] for t in TARGET_ORDER],
                        epochs=epochs, batch_size=batch_size, shuffle=True,
                        callbacks=[stopper], verbose=0)
    seconds = time.time() - started
    hist = {k: list(v) for k, v in history.history.items()}
    trace = {k: [row[k] for row in stopper.trace] for k in stopper.trace[0]} if stopper.trace else {}
    n = min([len(v) for v in hist.values()] + [len(v) for v in trace.values()] or [0])
    merged = {k: v[:n] for k, v in {**hist, **trace}.items()}
    merged["best_epoch"] = [stopper.best_epoch] * n
    return model, merged, seconds


def make_predict(model: keras.Model, batch: int = 128):
    """Direct batched calls instead of model.predict().

    model.predict() lets Keras XLA-compile the network ("jit_compile=auto"); on Colab's
    T4 that compilation tried to reserve ~24 GB and stalled. Plain calls avoid XLA.
    """
    def predict(x):
        parts = []
        for start in range(0, len(x), batch):
            out = model(tf.convert_to_tensor(x[start:start + batch]), training=False)
            if isinstance(out, dict):
                out = [out[t] for t in TARGET_ORDER]
            parts.append([np.asarray(o) for o in out])
        return [np.concatenate([p[k] for p in parts], axis=0) for k in range(len(TARGET_ORDER))]
    return predict


# --------------------------------------------------------------------------- explanations
def grad_cam(model: keras.Model, x: np.ndarray, batch: int = 64) -> dict[str, np.ndarray]:
    """Per health check: importance of each moment of the cycle, shape [cycles, time_steps]."""
    conv = model.get_layer(LAST_CONV)
    grad_model = keras.Model(model.inputs, [conv.output, *model.outputs])
    time_steps = x.shape[1]
    result = {}
    for k, target in enumerate(TARGET_ORDER):
        maps = []
        for start in range(0, len(x), batch):
            xb = tf.convert_to_tensor(x[start:start + batch])
            with tf.GradientTape() as tape:
                outs = grad_model(xb, training=False)
                feats, probs = outs[0], outs[1 + k]
                cls = tf.argmax(probs, axis=1)
                picked = tf.gather(probs, cls, batch_dims=1)
                score = tf.reduce_sum(tf.math.log(picked + 1e-8))
            grads = tape.gradient(score, feats)
            weights = tf.reduce_mean(grads, axis=1, keepdims=True)
            cam = tf.nn.relu(tf.reduce_sum(weights * feats, axis=-1)).numpy()
            cam = cam / (cam.max(axis=1, keepdims=True) + 1e-8)
            factor = int(np.ceil(time_steps / cam.shape[1]))
            maps.append(np.repeat(cam, factor, axis=1)[:, :time_steps])
        result[target] = np.concatenate(maps, axis=0)
    return result


def gradient_x_input(model: keras.Model, x: np.ndarray, sensor_channels: dict[str, list[int]],
                     batch: int = 64) -> dict[str, np.ndarray]:
    """Per health check: contribution of each sensor at each second, shape [cycles, sensors, 60]."""
    result = {}
    seconds = x.shape[1] // 10
    for k, target in enumerate(TARGET_ORDER):
        parts = []
        for start in range(0, len(x), batch):
            xb = tf.convert_to_tensor(x[start:start + batch])
            with tf.GradientTape() as tape:
                tape.watch(xb)
                probs = model(xb, training=False)[k]
                cls = tf.argmax(probs, axis=1)
                score = tf.reduce_sum(tf.math.log(tf.gather(probs, cls, batch_dims=1) + 1e-8))
            g = tape.gradient(score, xb).numpy()
            contrib = np.abs(g * xb.numpy())                              # cycles x time x channels
            per_sensor = np.stack([contrib[:, :, sensor_channels[s]].sum(axis=2)
                                   for s in SENSOR_NAMES], axis=1)       # cycles x sensors x time
            per_sensor = per_sensor[:, :, :seconds * 10].reshape(len(xb), len(SENSOR_NAMES),
                                                                  seconds, 10).mean(axis=3)
            parts.append(per_sensor)
        result[target] = np.concatenate(parts, axis=0)
    return result


# --------------------------------------------------------------------------- edge
def _exportable(model: keras.Model, time_steps: int, channels: int):
    class Exportable(tf.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        @tf.function(input_signature=[tf.TensorSpec([1, time_steps, channels], tf.float32,
                                                    name="sensor_sequence")])
        def serve(self, x):
            out = self.m(x, training=False)
            if isinstance(out, dict):
                out = [out[t] for t in TARGET_ORDER]
            return {"health_probabilities": tf.concat(list(out), axis=-1)}
    module = Exportable(model)
    return module, module.serve.get_concrete_function()


def _frozen_function(model: keras.Model, time_steps: int, channels: int):
    """Concrete function with all weights baked in as constants.

    Without this the converted model kept the weights as variables (READ_VARIABLE ops)
    and failed at run time with 'variable != nullptr'.
    """
    module, fn = _exportable(model, time_steps, channels)
    from tensorflow.python.framework.convert_to_constants import (
        convert_variables_to_constants_v2)
    return convert_variables_to_constants_v2(fn), module


def convert_tflite(model: keras.Model, representative: np.ndarray, out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frozen, module = _frozen_function(model, representative.shape[1], representative.shape[2])

    def converter():
        return tf.lite.TFLiteConverter.from_concrete_functions([frozen])

    def rep_data():
        for sample in representative:
            yield [sample[None].astype(np.float32)]

    paths = {}
    conv = converter()
    paths["TFLite float32"] = out_dir / "health_model_float32.tflite"
    paths["TFLite float32"].write_bytes(conv.convert())

    conv = converter()
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    paths["TFLite dynamic-range (int8 weights)"] = out_dir / "health_model_dynamic_int8.tflite"
    paths["TFLite dynamic-range (int8 weights)"].write_bytes(conv.convert())

    conv = converter()
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep_data
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    target = out_dir / "health_model_full_int8.tflite"
    try:
        target.write_bytes(conv.convert())
        paths["TFLite full int8"] = target
    except Exception as exc:          # a few ops (e.g. square root) have no int8 kernel
        print(f"     strict int8 not possible ({type(exc).__name__}); "
              "using int8 with float fallback for the unsupported ops")
        conv = converter()
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.representative_dataset = rep_data
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8,
                                          tf.lite.OpsSet.TFLITE_BUILTINS]
        target.write_bytes(conv.convert())
        paths["TFLite int8 (float fallback for a few ops)"] = target
    return paths


def tflite_predict_fn(path: Path):
    interpreter = tf.lite.Interpreter(model_path=str(path), num_threads=1)
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    sizes = [N_CLASSES[t] for t in TARGET_ORDER]
    offsets = np.cumsum([0, *sizes])

    def run_one(sample):
        interpreter.set_tensor(inp["index"], sample[None].astype(np.float32))
        interpreter.invoke()
        return interpreter.get_tensor(out["index"])[0]

    def predict(x):
        rows = np.stack([run_one(s) for s in x])
        return [rows[:, offsets[i]:offsets[i + 1]] for i in range(len(sizes))]

    return predict, run_one


def latency_ms(run_one, samples: np.ndarray, repeats: int = 200) -> float:
    for s in samples[:5]:
        run_one(s)
    started = time.perf_counter()
    for i in range(repeats):
        run_one(samples[i % len(samples)])
    return (time.perf_counter() - started) / repeats * 1000.0


def keras_latency_ms(model: keras.Model, samples: np.ndarray, repeats: int = 100) -> float:
    fn = tf.function(lambda t: model(t, training=False))
    tensors = [tf.convert_to_tensor(s[None]) for s in samples[:20]]
    for t in tensors[:3]:
        fn(t)
    started = time.perf_counter()
    for i in range(repeats):
        fn(tensors[i % len(tensors)])
    return (time.perf_counter() - started) / repeats * 1000.0
