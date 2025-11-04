# Sephora製品レコメンダーシステム - ALSデモ

DatabricksでALS (Alternating Least Squares) を使用した、スケーラブルな化粧品・スキンケア製品レコメンデーションシステムのデモノートブックです。

## このノートブックの特徴

- **実行時間**: 約20-30分で完了
- **データセット**: Sephora Products and Skincare Reviews（約110万レビュー）
- **アルゴリズム**: Apache Spark MLlibのALS（行列分解）
- **MLflow統合**: 実験管理とモデル記録を自動化
- **スケーラビリティ**: 100万から10億評価まで同じコードで対応可能
- **難易度**: 初級〜中級

## データセット情報

### 出典
- **名前**: Sephora Products and Skincare Reviews
- **出典**: [Kaggle Dataset](https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews)
- **ライセンス**: CC0: Public Domain

### データ規模
- **レビュー数**: 約1,102,920件
- **製品数**: 約8,495製品
- **ユーザー数**: 約67万人（推定）
- **評価範囲**: 1〜5（星）

### データ構造

#### product_info.csv（製品情報）
- `product_id`: 製品ID
- `product_name`: 製品名
- `brand_name`: ブランド名
- `price_usd`: 価格（USD）
- `rating`: 平均評価
- `reviews`: レビュー数
- `primary_category`: 主カテゴリ
- `secondary_category`: 副カテゴリ
- `tertiary_category`: 詳細カテゴリ

#### reviews_*.csv（レビューデータ、5ファイルに分割）
- `author_id`: レビュアーID（ユーザーID）
- `rating`: 評価（1-5）
- `is_recommended`: 推奨フラグ
- `review_text`: レビュー本文
- `submission_time`: 投稿日時
- `product_id`: 製品ID
- `product_name`: 製品名
- `brand_name`: ブランド名
- `price_usd`: 価格
- `skin_tone`: 肌の色
- `eye_color`: 瞳の色
- `skin_type`: 肌質
- `hair_color`: 髪の色

## なぜALS × Sparkなのか

### ALSの考え方

**根本的なアプローチの違い**:

```
メモリベースCF:  「似たユーザー/製品を見つける」→ 類似度を直接計算
ALS:            「ユーザーと製品の相性を予測する」→ 隠れた特徴を学習
```

**具体例（化粧品版）**:

従来のCF（メモリベース）:
```
ユーザーA: リップA★5, マスカラB★5, ファンデC★2
ユーザーB: リップA★5, マスカラB★4, ファンデC★2
→ 「AとBは似ている」→ BがアイシャドウDに★5 → Aにも推薦
```

ALS（モデルベース）:
```
レビューデータから学習:
  製品の特徴を発見 → リップA = [発色: 高, 保湿: 中, マット: 低, ...]
  ユーザーの嗜好   → ユーザーA = [発色好き: 高, 保湿好き: 中, マット好き: 低, ...]

推薦時:
  アイシャドウD = [発色: 高, マット: 中, ...]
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

**小規模データで学習 → そのまま本番スケールへ拡張可能！**

## 内容

このノートブックには以下が含まれています:

1. **データセットの準備**
   - Unity Catalog Volumeからデータ読み込み
   - 複数のレビューファイルを統合
   - 文字列IDを数値IDに変換

2. **データ探索**
   - 基本統計情報の表示
   - 人気製品のランキング
   - カテゴリ別・ブランド別の分析

3. **ALSモデルのトレーニング**
   - 協調フィルタリングの実装
   - シンプルなパラメータ設定

4. **モデル評価**
   - RMSE・MAEによる性能評価
   - 予測結果の確認

5. **レコメンデーション生成**
   - ユーザーへの製品推薦
   - 類似製品の検索
   - カテゴリ別・ブランド別の推薦分析

6. **MLflow統合**
   - パラメータの自動記録
   - メトリクス（RMSE, MAE）の追跡
   - モデルの自動保存
   - 実験の比較と管理

7. **結果の可視化**（Plotlyでインタラクティブ）
   - 予測精度の散布図・誤差分布
   - データのロングテール分析
   - ユーザーごとの推薦スコア
   - 推薦の多様性とカバレッジ分析
   - カテゴリ別・ブランド別の推薦分布
   - 日本語完全対応・ズーム可能な対話型グラフ

## 使い方

### 前提条件

1. **データの配置**
   - Unity Catalog VolumeにSephoraデータを配置
   - パス: `/Volumes/takaakiyayoi_catalog/recommender/sephora/`
   - 必要なファイル:
     - `product_info.csv`
     - `reviews_0-250.csv`
     - `reviews_250-500.csv`
     - `reviews_500-750.csv`
     - `reviews_750-1250.csv`
     - `reviews_1250-end.csv`

### Databricksでの実行

1. Databricksワークスペースにログイン

2. ノートブックをインポート:
   - 左サイドバーの「Workspace」をクリック
   - 「Import」を選択
   - `sephora_recommender_als_demo.py` をアップロード

3. クラスタを作成/選択:
   - Runtime: Databricks Runtime 13.3 LTS以上推奨
   - ノードタイプ: 中規模クラスタ推奨（例: i3.xlarge × 4）

4. ノートブックをクラスタにアタッチ

5. 「Run All」で全セルを実行

## 推奨クラスタ設定

このデモは約110万レビューを処理するため、中規模のクラスタを推奨します:

- **Databricks Runtime**: 13.3 LTS以上
- **ワーカー数**: 4台
- **ノードタイプ**:
  - AWS: i3.xlarge または m5.xlarge
  - Azure: Standard_DS4_v2
  - GCP: n1-standard-8

**注**: 小規模クラスタでも実行可能ですが、処理時間が長くなります。

## 出力例

### モデル性能
```
テストデータのRMSE = 0.85前後
テストデータのMAE = 0.65前後
```

### 可視化グラフ（Plotly使用）

ノートブックには以下のような**インタラクティブな可視化**が含まれます：

1. **予測精度の可視化**
   - 予測 vs 実際の評価の散布図（ズーム・ホバー可能）
   - 予測誤差のヒストグラム
   - 評価分布の比較（重ねて表示）
   - 評価値ごとの予測分布（ボックスプロット）

2. **データ分析**
   - 製品の人気度分布（ロングテール、対数スケール）
   - レビュー数 vs 平均評価の散布図（インタラクティブ）

3. **推薦結果**
   - ユーザーごとのトップ10推薦とスコア（横棒グラフ、ホバーで詳細表示）
   - 全推薦スコアの分布
   - 最も推薦された製品トップ20（ホバーで製品名全表示）
   - 推薦カバレッジ（円グラフ）
   - カテゴリ別推薦分布
   - ブランド別推薦分布

**Plotlyの利点:**
- 日本語が完全に表示される（文字化けなし）
- グラフのズーム、パン、ホバーで詳細確認が可能
- Databricksノートブックと完全互換

### ユーザーへの推薦
各ユーザーに対して、予測評価スコアの高い製品トップ10を推薦します。

### 類似製品検索
指定した製品に類似した製品を検索できます。

## MLflowでの実験管理

このノートブックはMLflowと統合されており、以下が自動的に記録されます：

### 実験の確認方法

1. Databricksワークスペースで左サイドバーの **「Experiments」** をクリック
2. 実験名: `/Users/takaaki.yayoi@databricks.com/20251104_sephora_als/sephora_recommender_experiment`
3. 各Runをクリックすると確認できる内容:
   - **Parameters**: maxIter, regParam, rank, training/test件数
   - **Metrics**: RMSE, MAE
   - **Artifacts**: 保存されたALSモデル

### モデルの読み込み

```python
import mlflow

# Run IDを指定してモデルをロード
logged_model = "runs:/<run_id>/als-model"
loaded_model = mlflow.spark.load_model(logged_model)

# 推薦を生成
recommendations = loaded_model.recommendForAllUsers(10)
```

### 複数の実験を比較

MLflow UIで複数のRunを選択し、パラメータとメトリクスを比較できます:
- どのパラメータ設定が最良のRMSEを達成したか
- ハイパーパラメータチューニングの効果
- 実験の再現性の確保

## 次のステップ

このデモノートブックを理解したら、以下の拡張を検討してください:

1. **ハイパーパラメータチューニング**

   グリッドサーチで最適なパラメータを探索
   ```python
   from pyspark.ml.tuning import ParamGridBuilder, CrossValidator

   paramGrid = ParamGridBuilder() \
       .addGrid(als.rank, [10, 20, 30]) \
       .addGrid(als.regParam, [0.01, 0.1, 1.0]) \
       .build()
   ```

2. **Unity Catalogへのモデル登録**
   ```python
   # モデルをUnity Catalogに登録
   mlflow.spark.log_model(
       model,
       "als-model",
       registered_model_name="catalog.schema.sephora_recommender"
   )
   ```

3. **コンテンツベースフィルタリングとのハイブリッド**
   - 製品カテゴリ、ブランド、価格帯を活用
   - ALSとコンテンツベースのスコアを組み合わせ

4. **ユーザー属性の活用**
   - 肌タイプ（skin_type）別の推薦
   - 肌の色（skin_tone）に合わせた製品推薦
   - デモグラフィック情報を考慮

5. **Delta Lakeでのデータ管理**
   ```python
   # Delta形式で保存
   reviews.write.format("delta").mode("overwrite").save("/delta/reviews")

   # Delta形式で読み込み
   reviews = spark.read.format("delta").load("/delta/reviews")
   ```

6. **Model Servingでリアルタイム推薦API**
   - MLflowに登録したモデルをModel Servingにデプロイ
   - REST APIとしてリアルタイム推薦を提供
   - Databricks Workflowsでの定期実行・再トレーニング

7. **A/Bテストフレームワーク**
   - 異なるアルゴリズムの効果測定
   - 推薦の多様性とクリック率のトレードオフ分析

## トラブルシューティング

### データ読み込みエラー
```
Error: Path does not exist
```
→ Unity Catalog Volumeのパスを確認してください
→ データファイルが正しくアップロードされているか確認

### メモリ不足エラー
- クラスタのサイズを大きくする
- `als.setCheckpointInterval(10)` を設定
- ワーカー数を増やす

### RMSE値が高い場合
- `maxIter` を増やす（10 → 20）
- `rank` を調整する（デフォルトは10）
- データの品質を確認
- 外れ値（極端に低い/高い評価）を除去

### 実行時間が長い場合
- クラスタのサイズを大きくする
- データをキャッシュ: `ratings.cache()`
- チェックポイント間隔を調整

## 参考資料

- [Apache Spark MLlib - Collaborative Filtering](https://spark.apache.org/docs/latest/ml-collaborative-filtering.html)
- [Sephora Dataset on Kaggle](https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews)
- [Databricks Machine Learning](https://docs.databricks.com/machine-learning/index.html)
- [MLflow Documentation](https://mlflow.org/docs/latest/index.html)

## ライセンス

このコードはデモ目的で提供されています。Sephoraデータセットは CC0: Public Domain ライセンスに従います。
