# Sephora スキンケアレコメンダーシステム - ALSデモ

DatabricksでALS (Alternating Least Squares) を使用した、スケーラブルなスキンケア製品レコメンデーションシステムのデモです。

## このデモの特徴

- **2つのノートブック構成**: データ準備 + モデルトレーニング
- **実行時間**: データ準備5-10分 + モデルトレーニング20-30分
- **データセット**: Sephora Products and Skincare Reviews（約110万レビュー、8,500製品）
- **アルゴリズム**: Apache Spark MLlibのALS（行列分解）
- **Unity Catalog統合**: テーブル・モデル・リネージの一元管理
- **MLflow統合**: 実験管理とモデル記録を自動化
- **SQL + Python**: ダッシュボード・Genie対応のEDA
- **スケーラビリティ**: 100万から10億評価まで同じコードで対応可能

## ノートブック構成

### 1. sephora_data_preparation.py
**データ準備とUnity Catalogテーブル作成**

- Unity Catalog VolumeからCSV読み込み
- データクリーニングとID変換
- 6つのテーブルを作成:
  - `products` - 製品マスター
  - `reviews` - レビューデータ
  - `products_indexed` - 数値ID付き製品情報
  - `ratings` - 評価データ（ALSモデル用）
  - `user_mapping` - ユーザーIDマッピング
  - `product_mapping` - 製品IDマッピング

**実行時間**: 約5-10分

### 2. sephora_recommender_als_demo.py
**ALSモデルのトレーニングと推薦生成**

1. データセットの準備（Unity Catalogテーブル読み込み）
2. データの探索的分析（SQL・Python）
3. データの分割（トレーニング/テスト）
4. ALSモデルのトレーニング
5. モデルの評価と可視化
6. レコメンデーションの生成
7. MLflow統合
8. Unity Catalogモデル登録
9. まとめ

**実行時間**: 約20-30分

## データセット情報

### 出典
- **名前**: Sephora Products and Skincare Reviews
- **出典**: [Kaggle Dataset](https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews)
- **ライセンス**: CC0: Public Domain

### データ規模
- **レビュー数**: 約1,102,920件（**Skincareカテゴリのみ**）
- **製品数**: 約8,495製品（製品マスターには全カテゴリ含む、レビューはSkincareのみ）
- **ユーザー数**: 約67万人
- **評価範囲**: 1〜5（星）

### データ構成の注意点
Kaggleデータセットは以下の2つのCSVから構成されます：
- **product_info.csv**: Sephoraの全製品（Skincare、Makeup、Haircare、Fragrance等）
- **reviews_*.csv**: **Skincareカテゴリのみ**のレビュー（約100万件、2,000+製品）

このため、レコメンダーシステムはSkincareカテゴリに特化しています。

### 製品タイプ
レビューデータに含まれるスキンケア製品は、`secondary_category`に詳細な製品タイプが含まれます：
- モイスチャライザー
- クレンザー
- セラム
- フェイスマスク
- アイクリーム
- トナー
など

## なぜALS × Sparkなのか

### ALSの考え方

**根本的なアプローチの違い**:

```
メモリベースCF:  「似たユーザー/製品を見つける」→ 類似度を直接計算
ALS:            「ユーザーと製品の相性を予測する」→ 隠れた特徴を学習
```

**具体例（スキンケア版）**:

従来のCF（メモリベース）:
```
ユーザーA: モイスチャライザーA★5, クレンザーB★5, セラムC★2
ユーザーB: モイスチャライザーA★5, クレンザーB★4, セラムC★2
→ 「AとBは似ている」→ BがアイクリームDに★5 → Aにも推薦
```

ALS（モデルベース）:
```
レビューデータから学習:
  製品の特徴を発見 → モイスチャライザーA = [保湿力: 高, アンチエイジング: 中, 敏感肌向け: 低, ...]
  ユーザーの嗜好   → ユーザーA = [保湿好き: 高, アンチエイジング好き: 中, 敏感肌: 低, ...]

推薦時:
  アイクリームD = [保湿力: 高, アンチエイジング: 中, ...]
  ユーザーAの嗜好との相性 = 内積計算 → 高スコア → 推薦！
```

**この「隠れた特徴」を「潜在因子」と呼び、ALSが自動的に発見します**

**ALSが強力な理由**:
- **圧縮**: 110万の評価を数万のパラメータで表現
- **汎化**: 未評価の製品にも予測可能
- **スケール**: O(n²) → O(n)に計算量削減
- **パーソナライゼーション**: ユーザーごとに異なる推薦

### Sparkを使うメリット

1. **スケーラビリティ**: 100万〜10億レコードまで対応
2. **統合パイプライン**: データ取得からモデル配信まで同一プラットフォーム
3. **本番移行が容易**: 開発コードをそのまま本番環境へ
4. **コスト効率**: オートスケーリングとスポットインスタンス
5. **エンタープライズ対応**: Unity Catalog、監査ログ、ガバナンス

## 使い方

### 前提条件

1. **Databricksワークスペース**: Runtime 14.3 LTS ML以降
2. **Unity Catalog**: 有効化済み
3. **データセット**: KaggleからダウンロードしてVolume準備

### ステップ1: データの準備

1. Kaggleから[Sephora Dataset](https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews)をダウンロード

2. ノートブック `sephora_data_preparation.py` を実行
   - Unity Catalog VolumeとSchemaを自動作成
   - データアップロード手順が表示される
   - 6つのテーブルを自動作成

3. 必要なファイル（Volumeにアップロード）:
   - `product_info.csv`
   - `reviews_0-250.csv`
   - `reviews_250-500.csv`
   - `reviews_500-750.csv`
   - `reviews_750-1250.csv`
   - `reviews_1250-end.csv`

### ステップ2: モデルのトレーニング

1. ノートブック `sephora_recommender_als_demo.py` を実行

2. 自動的に以下が実行される:
   - Unity CatalogテーブルからDE読み込み
   - SQL + Pythonでの探索的分析
   - ALSモデルのトレーニング
   - モデル評価と可視化
   - Unity Catalogへのモデル登録（リネージ付き）

## 推奨クラスタ設定

### データ準備用（最小構成）
- **Runtime**: Databricks Runtime 14.3 LTS以降
- **ドライバー**: 4コア、16GB RAM
- **ワーカー**: 2ノード、各4コア、16GB RAM

### モデルトレーニング用（推奨構成）
- **Runtime**: Databricks Runtime 14.3 LTS ML以降
- **ドライバー**: 8コア、32GB RAM
- **ワーカー**: 2-4ノード、各8コア、32GB RAM
- **総コア数**: 24-40コア

## 作成されるアセット

### Unity Catalogテーブル
```
takaakiyayoi_catalog.sephora.
├── products              # 製品マスター（全カテゴリ: Skincare、Makeup、Haircare等）
├── reviews               # レビューデータ（Skincareカテゴリのみ）
├── products_indexed      # 数値ID付き製品情報（レビューがある製品 = Skincareのみ）
├── ratings               # 評価データ（ALSモデル用、Skincareのみ）
├── user_mapping          # ユーザーIDマッピング
└── product_mapping       # 製品IDマッピング（レビューがある製品のみ）
```

**注**: レビューデータはSkincareカテゴリのみですが、製品マスター(`products`)には全カテゴリが含まれます。レコメンダーシステムで使用するテーブル(`products_indexed`、`ratings`)はレビューがある製品（Skincare）のみです。

### Unity Catalogモデル
```
takaakiyayoi_catalog.sephora.sephora_als_recommender
├── Version 1
│   ├── Signature（入力/出力スキーマ）
│   ├── Parameters（rank, maxIter, regParam）
│   ├── Metrics（RMSE, MAE）
│   └── Lineage（ratingsテーブルへのリンク）
└── Alias: Champion（本番用）
```

### MLflow Experiment
```
/Users/takaaki.yayoi@databricks.com/20251104_sephora_als/sephora_recommender_experiment
└── Run: sephora_als_baseline
    ├── Parameters
    ├── Metrics
    ├── Artifacts
    └── Dataset Info（トレーニング/テストデータ）
```

## データリネージ

Unity Catalogモデル登録により、以下のリネージが自動追跡されます：

```
ratings テーブル
    ↓
ALSモデル（トレーニング）
    ↓
sephora_als_recommender（Unity Catalogモデル）
    ↓
推薦結果
```

Unity CatalogのUIで視覚的に確認可能。

## 出力例

### モデル性能
```
テストデータのRMSE = 0.85前後
テストデータのMAE = 0.65前後
```

### 可視化（Plotly使用）

ノートブックには以下のインタラクティブな可視化が含まれます：

1. **予測精度の可視化**
   - 予測 vs 実際の評価の散布図
   - 予測誤差のヒストグラム
   - 評価分布の比較
   - 評価値ごとの予測分布（ボックスプロット）

2. **データ分析**
   - 製品の人気度分布（ロングテール）
   - レビュー数 vs 平均評価の散布図

3. **推薦結果**
   - ユーザーごとのトップ10推薦とスコア
   - 全推薦スコアの分布
   - 最も推薦された製品トップ20
   - 推薦カバレッジ（円グラフ）
   - 製品タイプ別推薦分布
   - ブランド別推薦分布

## 次のステップ

このデモを完了したら、以下の拡張を検討してください：

### 1. **Databricks SQLダッシュボード**（優先）
Unity Catalogテーブルを使用して：
- 推薦結果の可視化
- ビジネスメトリクスの監視
- リアルタイムでのインサイト共有

### 2. **Genie**（優先）
自然言語でデータ分析：
- 「最も人気のあるブランドは？」
- 「価格帯別の平均評価を教えて」
- 「レビュー数の多い製品タイプは？」

### 3. **Model Serving**（優先）
Unity Catalogモデルをデプロイ：
- リアルタイム推薦API
- REST エンドポイント
- スケーラブルな本番環境

### 4. **ハイパーパラメータチューニング**
```python
from pyspark.ml.tuning import ParamGridBuilder, CrossValidator

paramGrid = ParamGridBuilder() \
    .addGrid(als.rank, [10, 20, 30]) \
    .addGrid(als.regParam, [0.01, 0.1, 1.0]) \
    .build()
```

### 5. **ユーザー属性の活用**
ハイブリッド推薦システム：
- 肌タイプ（skin_type）別の推薦
- 肌の色（skin_tone）に合わせた製品推薦
- ALSとコンテンツベースのスコアを組み合わせ

### 6. **A/Bテスト**
推薦アルゴリズムの効果測定：
- クリック率の向上
- コンバージョン率の改善
- ユーザーエンゲージメントの分析

## トラブルシューティング

### データ読み込みエラー
```
Error: Path does not exist
```
→ Unity Catalog Volumeのパスを確認
→ データファイルが正しくアップロードされているか確認

### モデル登録エラー（Signature不足）
```
Model passed for registration did not contain any signature
```
→ ノートブックを最新版に更新（signatureは自動生成されます）

### メモリ不足エラー
- クラスタのサイズを大きくする
- `als.setCheckpointInterval(10)` を設定
- ワーカー数を増やす

### RMSE値が高い場合
- `maxIter` を増やす（10 → 20）
- `rank` を調整する（デフォルトは10）
- データの品質を確認
- 外れ値を除去

## 参考資料

- [Apache Spark MLlib - Collaborative Filtering](https://spark.apache.org/docs/latest/ml-collaborative-filtering.html)
- [Sephora Dataset on Kaggle](https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews)
- [Databricks Machine Learning](https://docs.databricks.com/machine-learning/index.html)
- [MLflow Documentation](https://mlflow.org/docs/latest/index.html)
- [Unity Catalog](https://docs.databricks.com/data-governance/unity-catalog/index.html)

## ライセンス

このコードはデモ目的で提供されています。Sephoraデータセットは CC0: Public Domain ライセンスに従います。
