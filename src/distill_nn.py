from __future__ import annotations
import numpy as np
import pandas as pd
import joblib
import os
import argparse
from typing import Tuple, Optional
import matplotlib.pyplot as plt

# TensorFlow imports (Windows-friendly)
try:
    import tensorflow as tf
    from tensorflow.keras import layers, models, optimizers, callbacks
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("TensorFlow not available. Please install with: pip install tensorflow")

try:
    from .features import window_features, align_dataframe
    from .train_if import fit_and_score
except ImportError:
    from src.features import window_features, align_dataframe
    from src.train_if import fit_and_score


class AnomalyProxyModel:
    """Small MLP proxy model for anomaly detection distillation"""

    def __init__(self, input_dim: int = 4, hidden_dim: int = 16):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.model = None
        self.history = None

    def build_model(self):
        """Build multi-task MLP model"""
        inputs = layers.Input(shape=(self.input_dim,))

        # Shared hidden layers
        x = layers.Dense(self.hidden_dim, activation='relu', name='hidden1')(inputs)
        x = layers.Dropout(0.2)(x)
        x = layers.Dense(self.hidden_dim // 2, activation='relu', name='hidden2')(x)
        x = layers.Dropout(0.1)(x)

        # Classification head (binary anomaly detection)
        class_output = layers.Dense(1, activation='sigmoid', name='classification')(x)

        # Regression head (anomaly score)
        score_output = layers.Dense(1, activation='linear', name='regression')(x)

        self.model = models.Model(inputs=inputs, outputs=[class_output, score_output])

        # Multi-task loss with weights
        self.model.compile(
            optimizer=optimizers.Adam(learning_rate=0.001),
            loss={
                'classification': 'binary_crossentropy',
                'regression': 'mse'
            },
            loss_weights={
                'classification': 1.0,
                'regression': 0.5
            },
            metrics={
                'classification': ['accuracy'],
                'regression': ['mae']
            }
        )
        return self.model

    def create_representative_dataset(self, X: np.ndarray, y_labels: np.ndarray,
                                      y_scores: np.ndarray, n_samples: int = 2000):
        """Create representative dataset for quantization"""
        normal_idx = np.where(y_labels == 0)[0]
        anomaly_idx = np.where(y_labels == 1)[0]

        n_normal = int(n_samples * 0.8)
        n_anomaly = n_samples - n_normal

        normal_sample = np.random.choice(normal_idx, min(len(normal_idx), n_normal), replace=False) if len(normal_idx) else np.array([], dtype=int)
        anomaly_sample = np.random.choice(anomaly_idx, min(len(anomaly_idx), n_anomaly), replace=False) if len(anomaly_idx) else np.array([], dtype=int)

        representative_idx = np.concatenate([normal_sample, anomaly_sample]) if (len(normal_sample)+len(anomaly_sample))>0 else np.arange(min(n_samples, len(X)))
        np.random.shuffle(representative_idx)
        return X[representative_idx].astype(np.float32)

    def train(self, X: np.ndarray, y_labels: np.ndarray, y_scores: np.ndarray,
              epochs: int = 50, validation_split: float = 0.2, early_stopping_patience: int = 10):
        """Train the proxy model with early stopping"""
        if self.model is None:
            self.build_model()

        X = X.astype(np.float32)
        y_labels = y_labels.astype(np.float32)
        y_scores = y_scores.astype(np.float32)

        early_stop = callbacks.EarlyStopping(monitor='val_loss', patience=early_stopping_patience, restore_best_weights=True, verbose=1)
        lr_reduce = callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6, verbose=1)

        print(f"Training proxy model with {len(X)} samples...")
        print(f"Input shape: {X.shape}")
        print(f"Labels distribution: Normal={np.sum(y_labels==0)}, Anomaly={np.sum(y_labels==1)}")

        self.history = self.model.fit(
            X,
            {'classification': y_labels, 'regression': y_scores},
            epochs=epochs,
            validation_split=validation_split,
            batch_size=32,
            callbacks=[early_stop, lr_reduce],
            verbose=1
        )
        return self.history

    def convert_to_tflite(self, X_representative: np.ndarray, output_path: str = "models/proxy_int8.tflite"):
        """
        Convert the Keras model to TFLite.
        1) Try full INT8 quantization with representative dataset.
        2) If it fails, fallback to Float16 weights quantization.
        """
        if self.model is None:
            raise ValueError("Model must be trained before conversion")

        def representative_data_gen():
            for sample in X_representative.astype(np.float32):
                yield [sample.reshape(1, -1)]

        # ---- Try full INT8 quantization ----
        try:
            converter = tf.lite.TFLiteConverter.from_keras_model(self.model)
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.representative_dataset = representative_data_gen
            converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            converter.inference_input_type = tf.int8
            converter.inference_output_type = tf.int8

            tflite_model = converter.convert()
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            with open(output_path, 'wb') as f:
                f.write(tflite_model)
            print(f"TFLite INT8 model saved to {output_path} ({len(tflite_model)/1024:.2f} KB)")
            return output_path
        except Exception as e:
            print(f"INT8 quantization failed: {e}")
            print("Falling back to Float16...")

        # ---- Fallback: Float16 weights quantization (I/O float32) ----
        converter = tf.lite.TFLiteConverter.from_keras_model(self.model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
        tflite_model = converter.convert()
        out_fp16 = output_path.replace(".tflite", "_float16.tflite")
        os.makedirs(os.path.dirname(out_fp16), exist_ok=True)
        with open(out_fp16, 'wb') as f:
            f.write(tflite_model)
        print(f"TFLite Float16 model saved to {out_fp16} ({len(tflite_model)/1024:.2f} KB)")
        return out_fp16

    def plot_training_curves(self, save_path: Optional[str] = None):
        if self.history is None:
            print("No training history available")
            return
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        axes[0, 0].plot(self.history.history['loss'], label='Train Loss')
        axes[0, 0].plot(self.history.history['val_loss'], label='Val Loss')
        axes[0, 0].set_title('Total Loss'); axes[0, 0].legend(); axes[0, 0].grid(True)
        axes[0, 1].plot(self.history.history['classification_accuracy'], label='Train Acc')
        axes[0, 1].plot(self.history.history['val_classification_accuracy'], label='Val Acc')
        axes[0, 1].set_title('Classification Accuracy'); axes[0, 1].legend(); axes[0, 1].grid(True)
        axes[1, 0].plot(self.history.history['classification_loss'], label='Train BCE')
        axes[1, 0].plot(self.history.history['val_classification_loss'], label='Val BCE')
        axes[1, 0].set_title('Classification Loss (BCE)'); axes[1, 0].legend(); axes[1, 0].grid(True)
        axes[1, 1].plot(self.history.history['regression_loss'], label='Train MSE')
        axes[1, 1].plot(self.history.history['val_regression_loss'], label='Val MSE')
        axes[1, 1].set_title('Regression Loss (MSE)'); axes[1, 1].legend(); axes[1, 1].grid(True)
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Training curves saved to {save_path}")
        return fig


def load_teacher_model_and_data(csv_path: str, w: int = 64, contamination: float = 0.02):
    df = pd.read_csv(csv_path)
    df['timestamp'] = pd.to_datetime(df['timestamp'])

    if not (os.path.exists('models/if_model.pkl') and os.path.exists('models/scaler.pkl')):
        print("Training IsolationForest teacher model...")
        _ = fit_and_score(df, w=w, contamination=contamination)
    else:
        print("Loading existing teacher model...")

    teacher_model = joblib.load('models/if_model.pkl')
    scaler = joblib.load('models/scaler.pkl')
    metadata = joblib.load('models/meta.pkl')

    series = df['feat_1'].values
    X = window_features(series, w)
    Xn = scaler.transform(X)

    scores = -teacher_model.score_samples(Xn)
    thr = metadata['threshold']
    labels = (scores > thr).astype(int)

    print(f"Generated {len(Xn)} training samples")
    print(f"Anomaly distribution: {labels.sum()} anomalies, {len(labels)-labels.sum()} normal")
    return Xn, labels, scores, metadata


def main():
    if not TF_AVAILABLE:
        print("TensorFlow is required for distillation. pip install tensorflow")
        return

    p = argparse.ArgumentParser(description='Distill IsolationForest to TinyML proxy model')
    p.add_argument('--csv', required=True)
    p.add_argument('--w', type=int, default=64)
    p.add_argument('--contamination', type=float, default=0.02)
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--hidden', type=int, default=16)
    p.add_argument('--out', default='models/proxy_int8.tflite')
    p.add_argument('--repr-samples', type=int, default=2000)
    args = p.parse_args()

    try:
        Xn, y_lbl, y_scr, meta = load_teacher_model_and_data(args.csv, args.w, args.contamination)
        proxy = AnomalyProxyModel(input_dim=Xn.shape[1], hidden_dim=args.hidden)
        _ = proxy.train(Xn, y_lbl, y_scr, epochs=args.epochs)
        proxy.plot_training_curves('models/training_curves.png')

        Xrepr = proxy.create_representative_dataset(Xn, y_lbl, y_scr, n_samples=args.repr_samples)
        tfl_path = proxy.convert_to_tflite(Xrepr, args.out)

        proxy_meta = {
            'input_dim': int(Xn.shape[1]),
            'hidden_dim': args.hidden,
            'teacher_threshold': float(meta['threshold']),
            'window_size': args.w,
            'feature_names': ['mean', 'std', 'diff_mean', 'maxmin_range'],
            'model_path': tfl_path
        }
        joblib.dump(proxy_meta, 'models/proxy_meta.pkl')

        print("\n=== Distillation Complete ===")
        print(f"TFLite model: {tfl_path}")
        print(f"Training curves: models/training_curves.png")
        print(f"Proxy metadata: models/proxy_meta.pkl")

        # Quick eval
        preds = proxy.model.predict(Xn, verbose=0)
        cls = (preds[0].flatten() > 0.5).astype(int)
        mse = np.mean((preds[1].flatten() - y_scr) ** 2)
        acc = (cls == y_lbl).mean()
        print(f"Classification Accuracy: {acc:.4f}")
        print(f"Score Regression MSE: {mse:.4f}")

    except Exception as e:
        print(f"Distillation failed: {e}")
        import traceback; traceback.print_exc()


if __name__ == "__main__":
    main()