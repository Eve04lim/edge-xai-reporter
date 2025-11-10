# Edge AI × XAI レポーター

エッジ異常検知＋説明付きレポート生成システム

![Python](https://img.shields.io/badge/python-3.11+-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![Platform](https://img.shields.io/badge/platform-Windows%20|%20Linux-lightgrey.svg)

## 概要

本プロジェクトは、時系列データの異常検知から説明可能AI（XAI）、自然言語レポート生成、軽量エッジ推論まで対応した統合システムです。

### 主な機能

- **異常検知**: IsolationForest による教師なし学習
- **XAI分析**: Permutation Importance + 寄与度分析
- **自動レポート**: 日本語・英語対応の異常説明文生成
- **TinyML**: TensorFlow Lite による軽量モデル蒸留
- **エッジ推論**: Raspberry Pi 対応の高速推論エンジン
- **Web UI**: Streamlit による直感的な操作画面

## 環境要件

### 推奨環境
- **OS**: Windows 10/11, Linux, macOS
- **Python**: 3.11+
- **メモリ**: 4GB以上
- **ディスク**: 1GB以上の空き容量

### 主要依存関係
- scikit-learn 1.4.2+
- TensorFlow 2.15+ (TinyML用)
- Streamlit 1.36.0+
- pandas, numpy, matplotlib

## セットアップ

### 1. リポジトリのクローン

```bash
git clone <repository-url>
cd edge-xai-reporter
```

### 2. 仮想環境の作成

#### Windows (PowerShell)
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

#### Linux/macOS
```bash
python -m venv venv
source venv/bin/activate
```

### 3. 依存関係のインストール

```bash
# メイン依存関係
pip install -r requirements.txt

# 開発・テスト用（オプション）
pip install -r requirements-dev.txt
```

## クイックスタート

### Step 1: 擬似データ生成
```bash
python src/gen_data.py
```
- `data/sim_series.csv` に1440点の時系列データを生成
- スパイク異常10箇所 + ステップ異常1箇所を注入

### Step 2: 異常検知モデル学習
```bash
python -m src.train_if --csv data/sim_series.csv --w 64 --contamination 0.02
```
- IsolationForest モデルを学習・保存
- `models/` ディレクトリに各種ファイルを出力

### Step 3: Streamlit UI 起動
```bash
streamlit run src/streamlit_app.py
```
- ブラウザで `http://localhost:8501` にアクセス
- GUI で異常検知・可視化・レポート生成

## 主要コマンド

### データ生成
```bash
# 標準的な擬似データ（1440点）
python src/gen_data.py

# カスタムデータでの学習
python -m src.train_if --csv your_data.csv --w 32 --contamination 0.05 --out data/results.csv
```

### TinyML モデル蒸留（高度な機能）
```bash
# 軽量MLPモデルの生成
python -m src.distill_nn --csv data/sim_series.csv --epochs 50 --hidden 16 --out models/proxy_int8.tflite

# 学習済みモデルがあれば数KB のTFLiteファイルを生成
```

### エッジ推論（Raspberry Pi等）
```bash
# IsolationForest モード
python edge/rpi_infer.py --mode if --csv data/sim_series.csv --out results.csv

# TinyML モード（TFLite軽量推論）
python edge/rpi_infer.py --mode tflite --csv data/sim_series.csv --out results_tflite.csv
```

### テスト実行
```bash
# 全テストの実行
pytest tests/ -v

# 高速実行
pytest -q
```

## Streamlit UI の使い方

### 基本操作
1. **データ選択**: 擬似データ生成 or CSVアップロード
2. **パラメータ調整**: ウィンドウサイズ・異常率の設定
3. **推論実行**: IsolationForest or TFLite プロキシの選択
4. **結果確認**: 時系列グラフ・異常スコア・寄与度分析
5. **レポート生成**: 自然言語での異常説明文
6. **エクスポート**: CSV・HTML・PNG形式での結果保存

### TinyML プロキシ機能
- 軽量MLPモデル（1-5KB）による高速推論
- INT8量子化対応でエッジデバイス最適化
- IsolationForest と同等の精度を維持

## 拡張ポイント

### XAI（説明可能AI）
- **Permutation Importance**: 特徴重要度の算出
- **SHAP統合**: `src/explain.py` での SHAP Values 対応
- **寄与度可視化**: ヒートマップ・棒グラフでの直感的表示

```python
# カスタム説明手法の追加例
from src.explain import compute_permutation_importance

def custom_explainer(model, X, feature_names):
    # 独自の説明手法を実装
    return importance_scores
```

### NLG（自然言語生成）
- **多言語対応**: `src/report.py` での言語拡張
- **LLM統合**: OpenAI API / ローカルLLM との連携準備
- **レポート形式**: HTML・Markdown・PDF出力

```python
# LLM による高度なレポート生成
def llm_enhance(text: str, lang: str = "ja") -> str:
    # OpenAI API や Hugging Face Transformers
    enhanced = call_llm_api(text, lang)
    return enhanced
```

### TinyML・エッジ最適化
- **量子化手法**: INT8・INT16・混合精度の対応
- **モデル圧縮**: プルーニング・知識蒸留の改良
- **ハードウェア最適化**: NPU・GPU・専用チップ対応

```bash
# 高度な量子化オプション
python -m src.distill_nn --quantization int16 --compression pruning
```

## トラブルシューティング

### Windows 固有の問題

#### 1. 文字コードエラー (cp932)
```
UnicodeDecodeError: 'cp932' codec can't decode
```

**解決法**:
```powershell
# 環境変数でUTF-8を強制
$env:PYTHONIOENCODING="utf-8"
python src/gen_data.py
```

#### 2. PowerShell 実行ポリシー
```
cannot be loaded because running scripts is disabled
```

**解決法**:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
.\venv\Scripts\Activate.ps1
```

#### 3. TensorFlow インストールエラー
```
Could not install packages due to an EnvironmentError
```

**解決法**:
```bash
# CPU版の明示的インストール
pip install tensorflow-cpu>=2.15,<2.18

# または軽量版（Raspberry Pi等）
pip install tflite-runtime
```

### 共通問題

#### 1. メモリ不足
- ウィンドウサイズを削減: `--w 32`
- バッチサイズ調整: 推論時のデータ分割

#### 2. モデルファイル不在
```
FileNotFoundError: models/if_model.pkl
```

**解決法**:
```bash
# モデル再学習
python -m src.train_if --csv data/sim_series.csv
```

#### 3. Streamlit ポート競合
```bash
# 別ポートで起動
streamlit run src/streamlit_app.py --server.port 8502
```

## ファイル構成

```
edge-xai-reporter/
├── src/                    # メインソースコード
│   ├── gen_data.py        # 擬似データ生成
│   ├── features.py        # 特徴抽出
│   ├── train_if.py        # IsolationForest 学習
│   ├── distill_nn.py      # TinyML 蒸留
│   ├── explain.py         # XAI 分析
│   ├── report.py          # レポート生成
│   ├── proxy_infer.py     # TFLite 推論ユーティリティ
│   ├── tflite_loader.py   # TFLite インタープリター
│   └── streamlit_app.py   # Web UI
├── edge/                   # エッジ推論
│   └── rpi_infer.py       # Raspberry Pi CLI
├── tests/                  # テストコード
│   ├── test_features.py   # 特徴抽出テスト
│   └── test_train_if.py   # 学習パイプラインテスト
├── data/                   # データディレクトリ
├── models/                 # 学習済みモデル
├── notebooks/              # Jupyter ノートブック
├── requirements.txt        # 基本依存関係
├── requirements-dev.txt    # 開発用依存関係
├── pyproject.toml         # プロジェクト設定
└── README.md              # このファイル
```

## 貢献

プルリクエストや Issue の報告を歓迎します。

### 開発環境セットアップ
```bash
# 開発用依存関係のインストール
pip install -r requirements.txt
pip install -r requirements-dev.txt

# テスト実行
pytest tests/ -v

# コード品質チェック（推奨）
# pip install black isort flake8
# black src/ tests/
# isort src/ tests/
```

## ライセンス

MIT License

```
Copyright (c) 2024 Edge AI Team

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 謝辞

本プロジェクトは以下のオープンソースライブラリを使用しています：
- scikit-learn (異常検知)
- TensorFlow (TinyML)
- Streamlit (Web UI)
- matplotlib (可視化)

---

**更新情報**: 最新の機能・修正については [CHANGELOG.md] を参照してください。