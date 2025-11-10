import os
import sys
from pathlib import Path

# プロジェクトルートを import パスに追加（Streamlit直実行対策）
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import io
import base64
from datetime import datetime
# LiteRT/TFLite helper (robust fallbacks)
from src.tflite_loader import (
    get_interpreter,
    check_interpreter_availability,
    get_installation_guide,
)

from src.train_if import fit_and_score
from src.gen_data import generate_synthetic_data
from src.features import window_features, align_dataframe
from src.explain import compute_permutation_importance, analyze_sample_contributions
from src.report import format_anomaly_report, generate_markdown_report

# Set page config
st.set_page_config(
    page_title="Edge AI × XAI レポーター",
    page_icon="🔍",
    layout="wide"
)

# CSS styling
st.markdown("""
<style>
.main-header {
    font-size: 2.5rem;
    font-weight: bold;
    color: #1e3a8a;
    text-align: center;
    margin-bottom: 1rem;
    border-bottom: 3px solid #3b82f6;
    padding-bottom: 1rem;
}

.section-header {
    font-size: 1.5rem;
    font-weight: bold;
    color: #1f2937;
    margin-top: 2rem;
    margin-bottom: 1rem;
    padding-left: 0.5rem;
    border-left: 4px solid #3b82f6;
}

.metric-card {
    background-color: #f8fafc;
    padding: 1rem;
    border-radius: 0.5rem;
    border: 1px solid #e2e8f0;
    text-align: center;
}

.divider {
    margin: 2rem 0;
    border-bottom: 1px solid #e2e8f0;
}

.anomaly-card {
    border: 1px solid #ddd;
    border-radius: 8px;
    padding: 15px;
    margin: 10px 0;
    background: linear-gradient(135deg, #f9f9f9 0%, #ffffff 100%);
    box-shadow: 0 2px 4px rgba(0,0,0,0.1);
}
</style>
""", unsafe_allow_html=True)

# Caching functions
@st.cache_data
def load_csv_with_validation(file_content, filename):
    """Load and validate CSV data with caching"""
    try:
        df = pd.read_csv(io.StringIO(file_content.decode('utf-8')))
        
        # Validate required columns
        required_columns = ['timestamp', 'feat_1']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            return None, f"必須列が不足しています: {missing_columns}"
        
        # Convert timestamp
        try:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        except Exception as e:
            return None, f"timestamp列の日時変換に失敗しました: {e}"
        
        # Check for NaN values
        if df['feat_1'].isna().sum() > 0:
            nan_count = df['feat_1'].isna().sum()
            st.warning(f"feat_1列に{nan_count}個の欠損値があります。補間します。")
            df['feat_1'] = df['feat_1'].interpolate()
        
        # Check minimum data length
        if len(df) < 64:
            return None, f"データ点数が不足しています。最低64点必要ですが、{len(df)}点しかありません。"
        
        return df, None
        
    except Exception as e:
        return None, f"CSVファイルの読み込みに失敗しました: {e}"

@st.cache_data
def generate_cached_data():
    """Generate synthetic data with caching"""
    return generate_synthetic_data()

@st.cache_resource
def load_models():
    """Load trained models with caching"""
    import joblib
    import os
    
    try:
        if not (os.path.exists('models/if_model.pkl') and 
                os.path.exists('models/scaler.pkl') and 
                os.path.exists('models/meta.pkl')):
            return None, None, None, "モデルファイルが見つかりません"
        
        model = joblib.load('models/if_model.pkl')
        scaler = joblib.load('models/scaler.pkl')
        metadata = joblib.load('models/meta.pkl')
        
        return model, scaler, metadata, None
        
    except Exception as e:
        return None, None, None, f"モデル読み込みエラー: {e}"

def create_html_report(result_df, metadata, reports, language="ja"):
    """Create HTML report"""
    
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    
    if language == "en":
        title = "Anomaly Detection Report"
        summary_title = "Detection Summary"
        reports_title = "Individual Anomaly Reports"
        generated_at = f"Generated at: {timestamp}"
    else:
        title = "異常検知レポート"
        summary_title = "検知サマリー"
        reports_title = "個別異常レポート"
        generated_at = f"生成日時: {timestamp}"
    
    # Create HTML
    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="UTF-8">
        <title>{title}</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 40px; }}
            .header {{ color: #1e3a8a; border-bottom: 2px solid #3b82f6; padding-bottom: 10px; }}
            .summary {{ background-color: #f8fafc; padding: 20px; border-radius: 8px; margin: 20px 0; }}
            .metric {{ display: inline-block; margin-right: 30px; }}
            .anomaly-item {{ border: 1px solid #ddd; padding: 15px; margin: 10px 0; border-radius: 5px; }}
            .timestamp {{ color: #666; font-size: 0.9em; }}
        </style>
    </head>
    <body>
        <h1 class="header">{title}</h1>
        
        <div class="summary">
            <h2>{summary_title}</h2>
            <div class="metric"><strong>検出異常数:</strong> {metadata.get('n_anomalies', 'N/A')}</div>
            <div class="metric"><strong>閾値:</strong> {metadata.get('threshold', 'N/A'):.4f}</div>
            <div class="metric"><strong>ウィンドウサイズ:</strong> {metadata.get('window_size', 'N/A')}</div>
        </div>
        
        <h2>{reports_title}</h2>
    """
    
    # Add individual reports
    for i, report in enumerate(reports[:10]):
        html_content += f"""
        <div class="anomaly-item">
            <strong>異常 #{i+1}</strong>
            <p>{report}</p>
        </div>
        """
    
    html_content += f"""
        <hr>
        <p class="timestamp">{generated_at}</p>
    </body>
    </html>
    """
    
    return html_content

def fig_to_png_bytes(fig):
    """Convert matplotlib figure to PNG bytes"""
    img_buffer = io.BytesIO()
    fig.savefig(img_buffer, format='png', dpi=300, bbox_inches='tight')
    img_buffer.seek(0)
    return img_buffer.getvalue()

# === TinyML Proxy Inference (TFLite) ===
def _run_tflite_proxy_inference(df: pd.DataFrame, w: int = 64):
    """
    TFLite プロキシ（蒸留 MLP）で異常スコア/ラベルを推論。
    - 入力: timestamp, feat_1 を持つ DataFrame
    - 戻り値: result_df, metadata（fit_and_score と互換のキーを持つ）
    """
    import joblib
    import numpy as np
    import os

    # 必要ファイル
    scaler_path = 'models/scaler.pkl'
    meta_if_path = 'models/meta.pkl'
    proxy_meta_path = 'models/proxy_meta.pkl'

    if not (os.path.exists(scaler_path) and os.path.exists(proxy_meta_path)):
        raise FileNotFoundError("models/scaler.pkl または models/proxy_meta.pkl が見つかりません。先に蒸留を実行してください。")

    # scikit-learn バージョン互換性チェック
    # NOTE: モデル保存時とロード時でscikit-learnバージョンが異なると警告が出る場合があります
    # 解決法: pip install -U scikit-learn==1.5.0 (保存時バージョンと一致させる)

    scaler = joblib.load(scaler_path)
    proxy_meta = joblib.load(proxy_meta_path)
    teacher_threshold = float(proxy_meta.get('teacher_threshold', 0.5))
    tflite_path = proxy_meta.get('model_path', 'models/proxy_int8.tflite')
    if not os.path.exists(tflite_path):
        raise FileNotFoundError(f"TFLite モデルが見つかりません: {tflite_path}")

    # 特徴抽出
    series = df['feat_1'].values
    X = window_features(series, w)
    df_aligned = align_dataframe(df, w, X)

    # スケール
    Xn = scaler.transform(X).astype(np.float32)

    # Interpreter 準備（LiteRT → tflite_runtime → TF Lite の順で取得）
    try:
        interpreter = get_interpreter(tflite_path)
        interpreter.allocate_tensors()
    except ImportError:
        # ユーザー向けインストールガイドを提示
        st.error("🚫 TFLite/LiteRT インタープリタが見つかりません。")
        with st.expander("📦 インストールガイド", expanded=True):
            st.markdown(get_installation_guide())
            available, current = check_interpreter_availability()
            if available:
                st.success(f"✅ 使用可能: {current}")
            else:
                st.warning("❌ 利用可能なインタープリタがありません。")
        # 再送出して通常のエラーハンドリングへ
        raise
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    in_idx = input_details[0]['index']
    in_dtype = input_details[0]['dtype']
    in_scale, in_zero = input_details[0].get('quantization', (0.0, 0))

    n = Xn.shape[0]
    probs = np.zeros(n, dtype=np.float32)
    scores = np.zeros(n, dtype=np.float32)

    # 事前に (1, D) に固定してアロケート（毎ループの再アロケートを回避）
    input_shape = (1, Xn.shape[1])
    try:
        # 一部ランタイムは明示リサイズが必要
        interpreter.resize_tensor_input(in_idx, input_shape)
        interpreter.allocate_tensors()
    except Exception:
        pass

    # 推論（1サンプルずつ：TFLiteは固定バッチの方が安定）
    for i in range(n):
        x = Xn[i:i+1]  # (1, D)
        if in_dtype == np.int8 and in_scale and in_scale > 0:
            xq = np.round(x / in_scale + in_zero).astype(np.int8)
            interpreter.set_tensor(in_idx, xq)
        else:
            interpreter.set_tensor(in_idx, x)

        interpreter.invoke()

        # 出力は [class(logit or prob), score] の2本想定。1本のみの場合はそれをスコア扱い。
        outs = [interpreter.get_tensor(od['index']) for od in output_details]
        if len(outs) >= 2:
            o0, o1 = outs[0], outs[1]
            s0, z0 = output_details[0].get('quantization', (0.0, 0))
            s1, z1 = output_details[1].get('quantization', (0.0, 0))
            if output_details[0]['dtype'] == np.int8 and s0 and s0 > 0:
                o0 = (o0.astype(np.float32) - z0) * s0
            if output_details[1]['dtype'] == np.int8 and s1 and s1 > 0:
                o1 = (o1.astype(np.float32) - z1) * s1
            logit = float(o0.reshape(-1)[0])
            score = float(o1.reshape(-1)[0])
            prob = 1.0 / (1.0 + np.exp(-logit))
        else:
            y = outs[0]
            s, z = output_details[0].get('quantization', (0.0, 0))
            if output_details[0]['dtype'] == np.int8 and s and s > 0:
                y = (y.astype(np.float32) - z) * s
            y = float(y.reshape(-1)[0])
            # 1出力なら y をロジット相当とみなし、確率化
            logit = y
            prob = 1.0 / (1.0 + np.exp(-logit))
            score = y

        probs[i] = prob
        scores[i] = score

    labels = (scores > teacher_threshold).astype(int)

    result_df = df_aligned.copy()
    result_df['anomaly_score'] = scores
    result_df['anomaly_label'] = labels

    # IF と合わせたメタ
    metadata = {
        'window_size': w,
        'contamination': None,
        'threshold': teacher_threshold,
        'n_anomalies': int(labels.sum()),
        'feature_names': ['mean', 'std', 'diff_mean', 'maxmin_range'],
        'backend': 'tflite_proxy'
    }
    return result_df, metadata

def plot_time_series_with_anomalies(df):
    """Plot time series data with anomaly highlights"""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    
    # Plot 1: Time series with anomaly points
    ax1.plot(df['timestamp'], df['feat_1'], 'b-', alpha=0.7, label='feat_1')
    
    # Highlight anomalies
    anomalies = df[df['anomaly_label'] == 1]
    if not anomalies.empty:
        ax1.scatter(anomalies['timestamp'], anomalies['feat_1'], 
                   color='red', s=50, alpha=0.8, label='Anomalies', zorder=5)
    
    ax1.set_title('Time Series with Anomaly Detection')
    ax1.set_xlabel('Timestamp')
    ax1.set_ylabel('feat_1')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Anomaly scores
    ax2.plot(df['timestamp'], df['anomaly_score'], 'g-', label='Anomaly Score')
    
    # Add threshold line if available
    if 'threshold' in st.session_state:
        ax2.axhline(y=st.session_state.threshold, color='r', linestyle='--', 
                   label=f'Threshold: {st.session_state.threshold:.4f}')
    
    ax2.set_title('Anomaly Scores')
    ax2.set_xlabel('Timestamp')
    ax2.set_ylabel('Score')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

def plot_feature_importance(importance_df):
    """Plot feature importance as horizontal bar chart"""
    fig, ax = plt.subplots(figsize=(8, 4))
    
    y_pos = np.arange(len(importance_df))
    ax.barh(y_pos, importance_df['importance'], alpha=0.7)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(importance_df['feature'])
    ax.set_xlabel('Permutation Importance')
    ax.set_title('Feature Importance (Permutation-based)')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

def plot_contribution_heatmap(contributions_df):
    """Plot contribution heatmap for top anomalous samples"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Extract contribution values for each feature
    feature_names = ["mean", "std", "diff_mean", "maxmin_range"]
    contrib_matrix = []
    
    for _, row in contributions_df.iterrows():
        contrib_str = row['top_contributions']
        contrib_dict = {}
        
        # Parse contribution string
        for item in contrib_str.split(', '):
            if ': ' in item:
                name, value = item.split(': ')
                contrib_dict[name] = float(value)
        
        # Create row for this sample
        contrib_row = [contrib_dict.get(name, 0.0) for name in feature_names]
        contrib_matrix.append(contrib_row)
    
    if contrib_matrix:
        contrib_array = np.array(contrib_matrix)
        
        im = ax.imshow(contrib_array, cmap='YlOrRd', aspect='auto')
        
        # Set ticks and labels
        ax.set_xticks(np.arange(len(feature_names)))
        ax.set_xticklabels(feature_names, rotation=45)
        ax.set_yticks(np.arange(len(contributions_df)))
        ax.set_yticklabels([f"Sample {i+1}" for i in range(len(contributions_df))])
        
        # Add colorbar
        plt.colorbar(im, ax=ax, label='Contribution Score')
        
        # Add text annotations
        for i in range(len(contributions_df)):
            for j in range(len(feature_names)):
                text = ax.text(j, i, f'{contrib_array[i, j]:.2f}',
                             ha="center", va="center", color="black", fontsize=8)
        
        ax.set_title('Feature Contributions for Top Anomalous Samples')
    
    plt.tight_layout()
    return fig

def main():
    st.markdown('<h1 class="main-header">🔍 Edge AI × XAI レポーター</h1>', unsafe_allow_html=True)
    st.markdown("**エッジ異常検知＋説明付きレポート**", unsafe_allow_html=True)
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    
    # Sidebar for data selection
    st.sidebar.header("データ選択")
    data_source = st.sidebar.radio(
        "データソースを選択:",
        ["擬似データ（同梱）", "CSVアップロード"]
    )
    
    # Data loading
    df = None
    
    if data_source == "擬似データ（同梱）":
        if st.sidebar.button("擬似データ生成"):
            with st.spinner("擬似データを生成中..."):
                df = generate_cached_data()
                st.success("擬似データが生成されました")
                st.info(f"生成データ: {len(df)}点, 期間: {df['timestamp'].min()} - {df['timestamp'].max()}")
    
    else:  # CSV Upload
        uploaded_file = st.sidebar.file_uploader(
            "CSVファイルを選択", 
            type=['csv'],
            help="timestamp, feat_1 列を含むCSVファイルをアップロードしてください"
        )
        
        if uploaded_file is not None:
            file_content = uploaded_file.read()
            df, error_msg = load_csv_with_validation(file_content, uploaded_file.name)
            
            if error_msg:
                st.error(error_msg)
                st.info("必要な列: timestamp, feat_1")
                st.info("データ形式例:")
                st.code("""timestamp,feat_1
2024-01-01 00:00:00,1.5
2024-01-01 00:01:00,1.8
...""")
            else:
                st.success("CSVファイルが正常に読み込まれました")
                st.info(f"読み込みデータ: {len(df)}点, 期間: {df['timestamp'].min()} - {df['timestamp'].max()}")
    
    # IsolationForest parameters
    st.sidebar.header("IsolationForest パラメータ")
    window_size = st.sidebar.slider("ウィンドウサイズ (w)", 16, 128, 64)
    contamination = st.sidebar.slider("異常率 (contamination)", 0.01, 0.1, 0.02, 0.001)
    
    # Settings section
    st.sidebar.header("設定")
    language = st.sidebar.selectbox(
        "言語 / Language",
        ["ja", "en"],
        index=0,
        format_func=lambda x: "日本語" if x == "ja" else "English"
    )
    
    # TinyML Proxy Model Settings
    st.sidebar.subheader("🔧 TinyML設定")
    
    # Check if proxy model exists
    proxy_model_exists = os.path.exists('models/proxy_int8.tflite') or os.path.exists('models/proxy_int8_float16.tflite')
    
    if proxy_model_exists:
        use_proxy_model = st.sidebar.checkbox(
            "🚀 プロキシモデルを使用 (TFLite)",
            value=False,
            help="軽量なTFLiteモデルで高速推論"
        )
        # サイドバーにインタープリタ可用性を表示
        available, interp_desc = check_interpreter_availability()
        if available:
            st.sidebar.success(f"LiteRT/TFLite: {interp_desc}")
        else:
            st.sidebar.error("LiteRT/TFLite 未インストール")
            if st.sidebar.button("📦 インストール手順を表示"):
                with st.expander("TFLite / LiteRT の導入方法", expanded=True):
                    st.markdown(get_installation_guide())
    else:
        st.sidebar.info("📋 プロキシモデル未生成")
        st.sidebar.code("python -m src.distill_nn --csv data/sim_series.csv", language="bash")
        
        if st.sidebar.button("🧠 蒸留実行", help="IsolationForestからTinyMLモデルを生成"):
            st.sidebar.warning("CLI コマンドを実行してください")
    
    # Run inference button
    if st.sidebar.button("推論実行", type="primary"):
        if df is not None:
            with st.spinner("異常検知を実行中..."):
                try:
                    if 'use_proxy_model' in locals() and use_proxy_model:
                        # === TFLite Proxy ===
                        st.info("TFLite プロキシモデルで推論中…")
                        result_df, metadata = _run_tflite_proxy_inference(df, w=window_size)
                    else:
                        # === IsolationForest ===
                        result_df, metadata = fit_and_score(df, w=window_size, contamination=contamination)
                    
                    # Store in session state
                    st.session_state.result_df = result_df
                    st.session_state.metadata = metadata
                    st.session_state.threshold = metadata['threshold']
                    st.session_state.window_size = window_size
                    st.session_state.contamination = contamination
                    st.session_state.raw_df = df
                    st.session_state.language = language
                    
                    st.success("異常検知が完了しました")
                    
                except Exception as e:
                    st.error(f"推論エラー: {e}")
        else:
            st.warning("まずデータを読み込んでください")
    
    # Display results
    if 'result_df' in st.session_state:
        result_df = st.session_state.result_df
        metadata = st.session_state.metadata
        
        # Summary metrics with improved styling
        st.markdown('<div class="section-header">📊 検知サマリー</div>', unsafe_allow_html=True)
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown("""
            <div class="metric-card">
                <h3>総データ点数</h3>
                <h2 style="color: #3b82f6;">{}</h2>
            </div>
            """.format(len(result_df)), unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="metric-card">
                <h3>検出異常数</h3>
                <h2 style="color: #ef4444;">{}</h2>
            </div>
            """.format(metadata['n_anomalies']), unsafe_allow_html=True)
        
        with col3:
            anomaly_rate = metadata['n_anomalies']/len(result_df)*100
            st.markdown("""
            <div class="metric-card">
                <h3>異常率</h3>
                <h2 style="color: #f59e0b;">{:.2f}%</h2>
            </div>
            """.format(anomaly_rate), unsafe_allow_html=True)
        
        with col4:
            st.markdown("""
            <div class="metric-card">
                <h3>異常閾値</h3>
                <h2 style="color: #10b981;">{:.4f}</h2>
            </div>
            """.format(metadata['threshold']), unsafe_allow_html=True)
        
        # Visualization with 3-column layout
        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
        st.markdown('<div class="section-header">📈 データ可視化</div>', unsafe_allow_html=True)
        
        # Create main visualization
        fig_main = plot_time_series_with_anomalies(result_df)
        
        # Display with PNG export option
        viz_col1, viz_col2 = st.columns([3, 1])
        
        with viz_col1:
            st.pyplot(fig_main)
            
        with viz_col2:
            st.markdown("**可視化エクスポート**")
            
            # PNG download
            if st.button("📷 PNG保存", key="png_main"):
                png_bytes = fig_to_png_bytes(fig_main)
                st.download_button(
                    label="可視化をPNGでダウンロード",
                    data=png_bytes,
                    file_name=f"anomaly_visualization_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
                    mime="image/png"
                )
        
        # Top anomalies table
        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
        st.markdown('<div class="section-header">🚨 異常スコア上位10件</div>', unsafe_allow_html=True)
        top_anomalies = result_df.nlargest(10, 'anomaly_score')[
            ['timestamp', 'feat_1', 'anomaly_score', 'anomaly_label']
        ]
        
        # Format for display
        display_df = top_anomalies.copy()
        display_df['timestamp'] = display_df['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S')
        display_df['feat_1'] = display_df['feat_1'].round(4)
        display_df['anomaly_score'] = display_df['anomaly_score'].round(4)
        
        st.dataframe(
            display_df,
            column_config={
                "timestamp": "タイムスタンプ",
                "feat_1": "特徴値",
                "anomaly_score": "異常スコア",
                "anomaly_label": "異常ラベル"
            },
            hide_index=True,
            use_container_width=True
        )
        
        # XAI Analysis Section with 3-column layout
        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
        st.markdown('<div class="section-header">🧠 寄与度分析（簡易XAI）</div>', unsafe_allow_html=True)
        
        try:
            # Load models for XAI analysis using cached function
            model, scaler, cached_metadata, error_msg = load_models()
            
            if error_msg:
                st.warning(error_msg)
                st.info("推論を実行してモデルを生成してください。")
            else:
                # Get features for XAI
                from src.features import window_features, align_dataframe
                raw_df = st.session_state.raw_df
                w = st.session_state.window_size
                
                series = raw_df['feat_1'].values
                X = window_features(series, w)
                X_scaled = scaler.transform(X)
                
                # 3-column layout for XAI
                xai_col1, xai_col2, xai_col3 = st.columns([1, 1, 1])
                
                with xai_col1:
                    st.subheader("📊 特徴重要度")
                    
                    # Compute permutation importance
                    def anomaly_score_mean(scores):
                        return np.mean(scores)
                    
                    importance_df = compute_permutation_importance(
                        model, X_scaled, anomaly_score_mean
                    )
                    
                    # Plot feature importance
                    fig_importance = plot_feature_importance(importance_df)
                    st.pyplot(fig_importance)
                    
                    # PNG export for importance plot
                    if st.button("📷 重要度PNG保存", key="png_importance"):
                        png_bytes = fig_to_png_bytes(fig_importance)
                        st.download_button(
                            label="重要度グラフをダウンロード",
                            data=png_bytes,
                            file_name=f"feature_importance_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
                            mime="image/png"
                        )
                
                with xai_col2:
                    st.subheader("🎯 異常サンプル寄与度")
                    
                    # Analyze top anomalous samples
                    anomaly_scores = result_df['anomaly_score'].values
                    contributions_df = analyze_sample_contributions(
                        X_scaled, anomaly_scores, top_n=10, k=3
                    )
                    
                    # Plot contribution heatmap
                    fig_heatmap = plot_contribution_heatmap(contributions_df)
                    st.pyplot(fig_heatmap)
                    
                    # PNG export for heatmap
                    if st.button("📷 ヒートマップPNG保存", key="png_heatmap"):
                        png_bytes = fig_to_png_bytes(fig_heatmap)
                        st.download_button(
                            label="ヒートマップをダウンロード",
                            data=png_bytes,
                            file_name=f"contribution_heatmap_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
                            mime="image/png"
                        )
                
                with xai_col3:
                    st.subheader("📋 寄与度詳細")
                    
                    # Display feature importance table
                    st.markdown("**特徴重要度ランキング**")
                    st.dataframe(
                        importance_df.round(4),
                        column_config={
                            "feature": "特徴名",
                            "importance": "重要度"
                        },
                        hide_index=True
                    )
                    
                    # Display top contributions summary
                    st.markdown("**上位異常の主要因**")
                    display_contrib = contributions_df.head(5).copy()
                    display_contrib['anomaly_score'] = display_contrib['anomaly_score'].round(4)
                    
                    st.dataframe(
                        display_contrib[['sample_idx', 'top_feature', 'anomaly_score']],
                        column_config={
                            "sample_idx": "サンプル#",
                            "top_feature": "主要因",
                            "anomaly_score": "スコア"
                        },
                        hide_index=True,
                        use_container_width=True
                    )
        
        except Exception as e:
            st.warning(f"XAI分析でエラーが発生しました: {e}")
            st.info("推論を再実行してください。")
        
        # Anomaly Reports Section
        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
        st.markdown('<div class="section-header">📝 異常レポート</div>', unsafe_allow_html=True)
        
        # Get language from session state
        current_lang = st.session_state.get('language', 'ja')
        
        # Generate reports for top anomalies
        top_anomalies = result_df.nlargest(10, 'anomaly_score')
        threshold = st.session_state.get('threshold')
        
        # Get top contributing features for each anomaly
        try:
            if 'X_scaled' in locals():
                anomaly_scores = result_df['anomaly_score'].values
                contributions_df = analyze_sample_contributions(
                    X_scaled, anomaly_scores, top_n=10, k=1
                )
                
                # Create reports
                reports = []
                for idx, row in top_anomalies.iterrows():
                    # Find corresponding contribution data
                    contrib_row = contributions_df[contributions_df['sample_idx'] == idx]
                    top_feature = contrib_row['top_feature'].iloc[0] if not contrib_row.empty else None
                    
                    # Generate report
                    report_text = format_anomaly_report(
                        row, lang=current_lang, top_feature=top_feature, threshold=threshold
                    )
                    reports.append(report_text)
                    
                    # Display as styled card
                    with st.container():
                        st.markdown(f"""
                        <div class="anomaly-card">
                        {report_text}
                        </div>
                        """, unsafe_allow_html=True)
            
            else:
                # Fallback without XAI data
                reports = []
                for _, row in top_anomalies.iterrows():
                    report_text = format_anomaly_report(row, lang=current_lang, threshold=threshold)
                    reports.append(report_text)
                    
                    # Display as styled card
                    with st.container():
                        st.markdown(f"""
                        <div class="anomaly-card">
                        {report_text}
                        </div>
                        """, unsafe_allow_html=True)
            
        except Exception as e:
            st.warning(f"レポート生成でエラーが発生しました: {e}")
            reports = []
        
        # TinyML Section
        if proxy_model_exists:
            st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
            st.markdown('<div class="section-header">🤖 TinyML情報</div>', unsafe_allow_html=True)
            
            try:
                import joblib
                if os.path.exists('models/proxy_meta.pkl'):
                    proxy_meta = joblib.load('models/proxy_meta.pkl')
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.markdown("**モデル情報**")
                        st.write(f"入力次元: {proxy_meta.get('input_dim', 'N/A')}")
                        st.write(f"隠れ層: {proxy_meta.get('hidden_dim', 'N/A')}")
                        
                    with col2:
                        st.markdown("**モデルファイル**")
                        model_path = proxy_meta.get('model_path', 'N/A')
                        if model_path != 'N/A' and os.path.exists(model_path):
                            model_size_kb = os.path.getsize(model_path) / 1024
                            st.write(f"サイズ: {model_size_kb:.2f} KB")
                            st.write(f"パス: {os.path.basename(model_path)}")
                        
                    with col3:
                        st.markdown("**パフォーマンス**")
                        st.info("軽量モデルで高速推論可能")
                        if st.button("📊 学習曲線表示"):
                            if os.path.exists('models/training_curves.png'):
                                st.image('models/training_curves.png', caption='蒸留学習曲線')
                            else:
                                st.warning("学習曲線画像が見つかりません")
                                
            except Exception as e:
                st.warning(f"TinyMLメタデータ読み込みエラー: {e}")
        
        # Enhanced Download Section
        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
        st.markdown('<div class="section-header">💾 エクスポート＆ダウンロード</div>', unsafe_allow_html=True)
        
        download_col1, download_col2, download_col3, download_col4 = st.columns(4)
        
        with download_col1:
            st.markdown("**📊 データエクスポート**")
            # CSV download
            csv_data = result_df.to_csv(index=False)
            st.download_button(
                label="📄 結果CSV",
                data=csv_data,
                file_name=f"anomaly_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True
            )
        
        with download_col2:
            st.markdown("**📋 レポートファイル**")
            # Markdown report download
            if reports:
                try:
                    markdown_report = generate_markdown_report(
                        top_anomalies, reports, metadata, current_lang
                    )
                    st.download_button(
                        label="📝 Markdownレポート",
                        data=markdown_report,
                        file_name=f"anomaly_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
                        mime="text/markdown",
                        use_container_width=True
                    )
                except Exception as e:
                    st.error(f"MDエラー: {e}")
        
        with download_col3:
            st.markdown("**🌐 HTMLレポート**")
            # HTML report download
            if reports:
                try:
                    html_report = create_html_report(result_df, metadata, reports, current_lang)
                    st.download_button(
                        label="🌐 HTMLレポート",
                        data=html_report,
                        file_name=f"anomaly_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html",
                        mime="text/html",
                        use_container_width=True
                    )
                except Exception as e:
                    st.error(f"HTMLエラー: {e}")
        
        with download_col4:
            st.markdown("**📋 構造化データ**")
            # Report CSV download (structured)
            if reports:
                try:
                    reports_df = pd.DataFrame({
                        'timestamp': top_anomalies['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S'),
                        'feat_1': top_anomalies['feat_1'].round(3),
                        'anomaly_score': top_anomalies['anomaly_score'].round(4),
                        'report': reports
                    })
                    reports_csv = reports_df.to_csv(index=False)
                    st.download_button(
                        label="📊 レポート詳細CSV",
                        data=reports_csv,
                        file_name=f"anomaly_reports_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv",
                        use_container_width=True
                    )
                except Exception as e:
                    st.error(f"レポートCSVエラー: {e}")
    
    else:
        st.info("サイドバーからデータを選択し、推論を実行してください。")

if __name__ == "__main__":
    main()