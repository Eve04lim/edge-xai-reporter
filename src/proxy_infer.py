from __future__ import annotations
import numpy as np
from pathlib import Path

def _load_tflite_interpreter(model_path: str):
    try:
        from tflite_runtime.interpreter import Interpreter
        return Interpreter(model_path=model_path)
    except Exception:
        try:
            import tensorflow as tf  # type: ignore
            return tf.lite.Interpreter(model_path=model_path)
        except Exception as e:
            raise RuntimeError("TFLite Interpreter load failed. Install tflite-runtime or tensorflow.") from e

def load_tflite_model(model_path: str):
    model_path = str(Path(model_path))
    interp = _load_tflite_interpreter(model_path)
    interp.allocate_tensors()
    in_details = interp.get_input_details()
    out_details = interp.get_output_details()
    return interp, in_details, out_details

def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))

def proxy_predict_scores(Xn: np.ndarray, interpreter, input_details, output_details, batch_size: int = 128):
    in_idx = input_details[0]["index"]
    in_dtype = input_details[0]["dtype"]
    in_scale, in_zero = input_details[0].get("quantization", (0.0, 0))

    n = Xn.shape[0]
    probs = np.zeros(n, dtype=np.float32)
    scores = np.zeros(n, dtype=np.float32)

    out_indices = [d["index"] for d in output_details]

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        chunk = Xn[start:end].astype(np.float32)

        required_shape = input_details[0]["shape"]
        if len(required_shape) == 2 and required_shape[1] == Xn.shape[1] and required_shape[0] in (1, -1):
            # (N, D) batch
            if in_dtype == np.int8 and in_scale and in_scale > 0:
                inp = np.round(chunk / in_scale + in_zero).astype(np.int8)
            else:
                inp = chunk.astype(in_dtype)
            interpreter.resize_tensor_input(in_idx, [end - start, Xn.shape[1]])
            interpreter.allocate_tensors()
            interpreter.set_tensor(in_idx, inp)
            interpreter.invoke()
            outs = [interpreter.get_tensor(i) for i in out_indices]
        else:
            # per-sample
            tmp_probs, tmp_scores = [], []
            for i in range(chunk.shape[0]):
                x = chunk[i:i+1]
                if in_dtype == np.int8 and in_scale and in_scale > 0:
                    xq = np.round(x / in_scale + in_zero).astype(np.int8)
                else:
                    xq = x.astype(in_dtype)
                interpreter.resize_tensor_input(in_idx, xq.shape)
                interpreter.allocate_tensors()
                interpreter.set_tensor(in_idx, xq)
                interpreter.invoke()
                outs = [interpreter.get_tensor(i) for i in out_indices]
                if len(outs) == 2:
                    a, b = outs[0], outs[1]
                    s0, z0 = output_details[0].get("quantization", (0.0, 0))
                    s1, z1 = output_details[1].get("quantization", (0.0, 0))
                    if output_details[0]["dtype"] == np.int8 and s0 and s0 > 0:
                        a = (a.astype(np.float32) - z0) * s0
                    if output_details[1]["dtype"] == np.int8 and s1 and s1 > 0:
                        b = (b.astype(np.float32) - z1) * s1
                    tmp_probs.append(float(_sigmoid(a.reshape(-1)[0])))
                    tmp_scores.append(float(b.reshape(-1)[0]))
                else:
                    y = outs[0]
                    s, z = output_details[0].get("quantization", (0.0, 0))
                    if output_details[0]["dtype"] == np.int8 and s and s > 0:
                        y = (y.astype(np.float32) - z) * s
                    y = y.reshape(-1)[0]
                    tmp_scores.append(float(y))
                    tmp_probs.append(float(_sigmoid(y)))
            probs[start:end] = np.asarray(tmp_probs, dtype=np.float32)
            scores[start:end] = np.asarray(tmp_scores, dtype=np.float32)
            continue

        if len(outs) == 2:
            a, b = outs[0], outs[1]
            s0, z0 = output_details[0].get("quantization", (0.0, 0))
            s1, z1 = output_details[1].get("quantization", (0.0, 0))
            if output_details[0]["dtype"] == np.int8 and s0 and s0 > 0:
                a = (a.astype(np.float32) - z0) * s0
            if output_details[1]["dtype"] == np.int8 and s1 and s1 > 0:
                b = (b.astype(np.float32) - z1) * s1
            a = a.reshape(a.shape[0], -1)
            b = b.reshape(b.shape[0], -1)
            probs[start:end] = _sigmoid(a[:, 0])
            scores[start:end] = b[:, 0]
        else:
            y = outs[0]
            s, z = output_details[0].get("quantization", (0.0, 0))
            if output_details[0]["dtype"] == np.int8 and s and s > 0:
                y = (y.astype(np.float32) - z) * s
            y = y.reshape(y.shape[0], -1)[:, 0]
            scores[start:end] = y
            probs[start:end] = _sigmoid(y)

    return probs, scores