#!/usr/bin/env python3
"""
Raspberry Pi Edge Inference for Anomaly Detection
Supports both IsolationForest (scikit-learn) and TFLite (lightweight) modes
"""
import argparse
import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

# Dependency checks
SKLEARN_AVAILABLE = False
TFLITE_AVAILABLE = False
JOBLIB_AVAILABLE = False

try:
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import StandardScaler
    import joblib
    SKLEARN_AVAILABLE = True
    JOBLIB_AVAILABLE = True
except ImportError as e:
    print(f"Warning: scikit-learn/joblib not available: {e}")

# Unified Lite interpreter loader
try:
    from src.tflite_loader import get_interpreter
    TFLITE_AVAILABLE = True
except Exception:
    TFLITE_AVAILABLE = False

try:
    from src.features import window_features, align_dataframe
except ImportError:
    print("Error: Cannot import src.features")
    sys.exit(1)

class RaspberryPiInferenceEngine:
    def __init__(self, mode: str = 'if'):
        self.mode = mode.lower()
        self.model = None
        self.scaler = None
        self.metadata = None
        self.tflite_interpreter = None
        
    def load_isolation_forest_model(self, models_dir: str = 'models'):
        if not SKLEARN_AVAILABLE or not JOBLIB_AVAILABLE:
            raise ImportError("scikit-learn and joblib are required for IsolationForest mode")

        model_path = os.path.join(models_dir, 'if_model.pkl')
        scaler_path = os.path.join(models_dir, 'scaler.pkl')
        meta_path = os.path.join(models_dir, 'meta.pkl')
        if not os.path.exists(model_path): raise FileNotFoundError(model_path)
        if not os.path.exists(scaler_path): raise FileNotFoundError(scaler_path)
        if not os.path.exists(meta_path): raise FileNotFoundError(meta_path)

        print("Loading IsolationForest model...")
        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)
        self.metadata = joblib.load(meta_path)
        print(f"Model loaded - Window size: {self.metadata.get('window_size', 'N/A')}")
        print(f"Contamination: {self.metadata.get('contamination', 'N/A')}")
        print(f"Threshold: {self.metadata.get('threshold', 0.0):.4f}")
        
    def load_tflite_model(self, models_dir: str = 'models'):
        if not TFLITE_AVAILABLE:
            raise ImportError("TFLite runtime is required for TFLite mode")

        candidates = [
            os.path.join(models_dir, 'proxy_int8.tflite'),
            os.path.join(models_dir, 'proxy_int8_float16.tflite'),
            os.path.join(models_dir, 'proxy_float16.tflite'),
        ]
        tflite_path = next((p for p in candidates if os.path.exists(p)), None)
        if tflite_path is None:
            raise FileNotFoundError(f"No TFLite model in {models_dir}")

        meta_path = os.path.join(models_dir, 'proxy_meta.pkl')
        if os.path.exists(meta_path) and JOBLIB_AVAILABLE:
            self.metadata = joblib.load(meta_path)

        print(f"Loading TFLite model: {tflite_path}")
        self.tflite_interpreter = get_interpreter(tflite_path)
        self.tflite_interpreter.allocate_tensors()

        self.input_details = self.tflite_interpreter.get_input_details()
        self.output_details = self.tflite_interpreter.get_output_details()

        self.in_dtype = self.input_details[0]["dtype"]
        self.in_scale, self.in_zero = self.input_details[0].get("quantization", (0.0, 0))

        size_kb = os.path.getsize(tflite_path) / 1024
        print(f"TFLite model loaded - Size: {size_kb:.2f} KB")
        print(f"Input shape: {self.input_details[0]['shape']} | Outputs: {len(self.output_details)}")
    
    def preprocess_data(self, csv_path: str, window_size: int = 64):
        print(f"Loading data from: {csv_path}")
        df = pd.read_csv(csv_path)

        required = ['timestamp', 'feat_1']
        miss = [c for c in required if c not in df.columns]
        if miss: raise ValueError(f"Missing required columns: {miss}")

        df['timestamp'] = pd.to_datetime(df['timestamp'])
        if df['feat_1'].isna().sum() > 0:
            print(f"Interpolating {df['feat_1'].isna().sum()} NaNs...")
            df['feat_1'] = df['feat_1'].interpolate()

        if len(df) < window_size:
            raise ValueError(f"Insufficient data: {len(df)} < {window_size}")

        series = df['feat_1'].values
        X = window_features(series, window_size)
        df_aligned = align_dataframe(df, window_size, X)
        print(f"Features: {X.shape[0]} windows × {X.shape[1]} dims")
        return X, df_aligned
    
    def predict_isolation_forest(self, X: np.ndarray):
        if self.model is None or self.scaler is None:
            raise ValueError("IsolationForest model not loaded")
        Xn = self.scaler.transform(X)
        scores = -self.model.score_samples(Xn)
        thr = self.metadata.get('threshold', np.percentile(scores, 98))
        labels = (scores > thr).astype(int)
        return scores, labels, thr
    
    def predict_tflite(self, X: np.ndarray):
        if self.tflite_interpreter is None:
            raise ValueError("TFLite model not loaded")

        # scale with saved scaler if available
        if JOBLIB_AVAILABLE and os.path.exists('models/scaler.pkl'):
            self.scaler = joblib.load('models/scaler.pkl')
            Xn = self.scaler.transform(X).astype(np.float32)
        else:
            Xn = ((X - X.mean(0)) / (X.std(0) + 1e-8)).astype(np.float32)

        n = Xn.shape[0]
        probs = np.zeros(n, dtype=np.float32)
        scores = np.zeros(n, dtype=np.float32)

        in_idx = self.input_details[0]['index']

        for i in range(n):
            x = Xn[i:i+1].astype(np.float32)
            if self.in_dtype == np.int8 and self.in_scale and self.in_scale > 0:
                xq = np.round(x / self.in_scale + self.in_zero).astype(np.int8)
                self.tflite_interpreter.resize_tensor_input(in_idx, xq.shape)
                self.tflite_interpreter.allocate_tensors()
                self.tflite_interpreter.set_tensor(in_idx, xq)
            else:
                self.tflite_interpreter.resize_tensor_input(in_idx, x.shape)
                self.tflite_interpreter.allocate_tensors()
                self.tflite_interpreter.set_tensor(in_idx, x)

            self.tflite_interpreter.invoke()

            if len(self.output_details) >= 2:
                o0 = self.tflite_interpreter.get_tensor(self.output_details[0]['index'])
                o1 = self.tflite_interpreter.get_tensor(self.output_details[1]['index'])
                s0, z0 = self.output_details[0].get("quantization", (0.0, 0))
                s1, z1 = self.output_details[1].get("quantization", (0.0, 0))
                if self.output_details[0]["dtype"] == np.int8 and s0 and s0 > 0:
                    o0 = (o0.astype(np.float32) - z0) * s0
                if self.output_details[1]["dtype"] == np.int8 and s1 and s1 > 0:
                    o1 = (o1.astype(np.float32) - z1) * s1
                logit = float(o0.reshape(-1)[0])
                score = float(o1.reshape(-1)[0])
                probs[i] = 1.0 / (1.0 + np.exp(-logit))
                scores[i] = score
            else:
                out = self.tflite_interpreter.get_tensor(self.output_details[0]['index'])
                s, z = self.output_details[0].get("quantization", (0.0, 0))
                if self.output_details[0]["dtype"] == np.int8 and s and s > 0:
                    out = (out.astype(np.float32) - z) * s
                logit = float(out.reshape(-1)[0])
                prob = 1.0 / (1.0 + np.exp(-logit))
                probs[i] = prob
                scores[i] = prob

        if self.metadata and 'teacher_threshold' in self.metadata:
            thr = float(self.metadata['teacher_threshold'])
            labels = (scores > thr).astype(int)
        else:
            thr = 0.5
            labels = (probs > 0.5).astype(int)
        return scores, labels, thr
    
    def run_inference(self, csv_path: str, window_size: int = 64, contamination: float = 0.02, output_path: str | None = None):
        if self.mode == 'if':
            self.load_isolation_forest_model()
        elif self.mode == 'tflite':
            self.load_tflite_model()
            try:
                if JOBLIB_AVAILABLE and os.path.exists('models/scaler.pkl'):
                    self.scaler = joblib.load('models/scaler.pkl')
                    print("Scaler loaded for TFLite preprocessing")
            except Exception:
                print("Warning: Could not load scaler, using fallback normalization")
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

        X, df_aligned = self.preprocess_data(csv_path, window_size)

        t0 = datetime.now()
        if self.mode == 'if':
            scores, labels, thr = self.predict_isolation_forest(X)
        else:
            scores, labels, thr = self.predict_tflite(X)
        dt = (datetime.now() - t0).total_seconds()

        out_df = df_aligned.copy()
        out_df['anomaly_score'] = scores
        out_df['anomaly_label'] = labels

        self.print_summary(out_df, thr, dt)
        if output_path:
            out_df.to_csv(output_path, index=False)
            print(f"\nResults saved to: {output_path}")
        return out_df
    
    def print_summary(self, result_df: pd.DataFrame, threshold: float, inference_time: float):
        anomalies = result_df[result_df['anomaly_label'] == 1]
        print("\n" + "="*60)
        print("RASPBERRY PI ANOMALY DETECTION SUMMARY")
        print("="*60)
        print(f"Mode: {self.mode.upper()}")
        print(f"Total samples: {len(result_df)}")
        print(f"Anomalies detected: {len(anomalies)} ({len(anomalies)/len(result_df)*100:.2f}%)")
        print(f"Threshold: {threshold:.4f}")
        print(f"Inference time: {inference_time:.3f}s | Throughput: {len(result_df)/inference_time:.1f} samples/s")
        if len(anomalies) > 0:
            print("\nTOP 5 ANOMALIES")
            print("-"*50)
            top = anomalies.nlargest(5, 'anomaly_score')
            for i, (_, row) in enumerate(top.iterrows(), 1):
                ts = row['timestamp'].strftime('%Y-%m-%d %H:%M:%S')
                print(f"{i}. {ts} | Score: {row['anomaly_score']:.4f} | Value: {row['feat_1']:.3f}")
        else:
            print("\nNo anomalies detected.")
        print("="*60)

def main():
    ap = argparse.ArgumentParser(description='Raspberry Pi Anomaly Detection Inference')
    ap.add_argument('--mode', choices=['if', 'tflite'], default='if')
    ap.add_argument('--csv', required=True)
    ap.add_argument('--w', type=int, default=64)
    ap.add_argument('--contamination', type=float, default=0.02)
    ap.add_argument('--out')
    ap.add_argument('--models-dir', default='models')
    args = ap.parse_args()

    try:
        eng = RaspberryPiInferenceEngine(mode=args.mode)
        res = eng.run_inference(csv_path=args.csv, window_size=args.w, contamination=args.contamination, output_path=args.out)
        print("\nInference completed successfully!")
    except Exception as e:
        print(f"Error: {e}")
        import traceback; traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()