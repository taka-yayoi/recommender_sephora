# Databricks notebook source
# MAGIC %md
# MAGIC # Sephora スキンケアレコメンダーシステム - ALSデモ
# MAGIC
# MAGIC このノートブックでは、Apache Spark MLlibのALS (Alternating Least Squares) アルゴリズムを使用して、
# MAGIC スキンケア製品のレコメンダーシステムを構築します。
# MAGIC
# MAGIC **データセット**: [Sephora Products and Skincare Reviews](https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews)
# MAGIC - 約110万件のレビュー
# MAGIC - 約8,500製品（スキンケア製品）
# MAGIC - ブランド、製品タイプ（モイスチャライザー、クレンザーなど）、価格情報
# MAGIC - ユーザー属性（肌タイプ、肌色など）
# MAGIC
# MAGIC **実行時間: 約20-30分**
# MAGIC
# MAGIC ---
# MAGIC
# MAGIC ## 推奨クラスタースペック
# MAGIC
# MAGIC このノートブックを効率的に実行するための推奨クラスター構成:
# MAGIC
# MAGIC ### 最小構成（開発・検証用）
# MAGIC - **ランタイム**: Databricks Runtime 14.3 LTS ML以降
# MAGIC - **ドライバー**: 8コア、32GB RAM (例: m5.2xlarge)
# MAGIC - **ワーカー**: 2ノード、各8コア、32GB RAM (例: m5.2xlarge)
# MAGIC - **総コア数**: 24コア
# MAGIC
# MAGIC ### 推奨構成（本番・大規模データ用）
# MAGIC - **ランタイム**: Databricks Runtime 14.3 LTS ML以降
# MAGIC - **ドライバー**: 16コア、64GB RAM (例: m5.4xlarge)
# MAGIC - **ワーカー**: 4-8ノード、各16コア、64GB RAM (例: m5.4xlarge)
# MAGIC - **総コア数**: 80-144コア
# MAGIC - **オートスケーリング**: 有効（4-8ノード）推奨
# MAGIC
# MAGIC ### クラスター設定のポイント
# MAGIC - **Spark構成**: デフォルトのまま（自動チューニングが有効）
# MAGIC - **適応型クエリ実行（AQE）**: 有効（Databricks Runtime 10.4以降はデフォルト有効）
# MAGIC - **スポットインスタンス**: コスト削減のため、ワーカーに使用可能
# MAGIC
# MAGIC ---
# MAGIC
# MAGIC ## Sparkの並列度が処理速度に効く箇所
# MAGIC
# MAGIC このノートブックでは、以下の処理でSparkの並列度が処理時間に大きく影響します：
# MAGIC
# MAGIC ### 1. ALSモデルのトレーニング（最重要）⚡
# MAGIC ```python
# MAGIC model = als.fit(training)
# MAGIC ```
# MAGIC - **影響度**: 最大
# MAGIC - ALSは反復アルゴリズムで、ユーザー因子と製品因子を交互に更新
# MAGIC - 各イテレーションで大規模な行列演算が並列実行される
# MAGIC - データ量（110万レビュー）が多いため、並列度が処理時間に直結
# MAGIC - **推奨**: `numUserBlocks`と`numItemBlocks`をクラスタのパーティション数に合わせて調整
# MAGIC
# MAGIC ### 2. 全ユーザーへの推薦生成
# MAGIC ```python
# MAGIC user_recs_raw = model.recommendForAllUsers(10)
# MAGIC ```
# MAGIC - **影響度**: 大
# MAGIC - 全ユーザー（数十万人）に対して並列で推薦を計算
# MAGIC - 各ユーザーごとに全製品とのスコア計算が必要
# MAGIC
# MAGIC ### 3. Window関数によるID変換
# MAGIC ```python
# MAGIC user_window = Window.orderBy("author_id")
# MAGIC user_indexer = reviews_clean.select("author_id").distinct()
# MAGIC     .withColumn("userId", (row_number().over(user_window) - 1).cast("int"))
# MAGIC ```
# MAGIC - **影響度**: 中〜大
# MAGIC - `distinct()` + `row_number().over(Window)` は全データのシャッフルが発生
# MAGIC - ソート処理が必要なため、パーティション数が影響
# MAGIC
# MAGIC ### 4. 集約処理（groupBy + agg）
# MAGIC ```python
# MAGIC review_stats = ratings.groupBy("productId").agg(
# MAGIC     count("rating").alias("num_reviews"),
# MAGIC     avg("rating").alias("avg_rating")
# MAGIC )
# MAGIC ```
# MAGIC - **影響度**: 中
# MAGIC - `groupBy().agg()` はシャッフルを伴う並列集約
# MAGIC - パーティション間でデータを再分散
# MAGIC
# MAGIC ### 5. 類似製品の類似度計算
# MAGIC ```python
# MAGIC similar_products = item_factors
# MAGIC     .withColumn("similarity", cosine_similarity_udf(col("features")))
# MAGIC ```
# MAGIC - **影響度**: 中
# MAGIC - UDFによる全製品の類似度計算が並列実行
# MAGIC
# MAGIC ### 並列度を調整する方法
# MAGIC
# MAGIC 必要に応じて、以下のような調整が可能です：
# MAGIC
# MAGIC ```python
# MAGIC # 現在のパーティション数を確認
# MAGIC print(f"Training data partitions: {training.rdd.getNumPartitions()}")
# MAGIC
# MAGIC # 再パーティション化（クラスタのコア数の2-3倍が目安）
# MAGIC training = training.repartition(200)
# MAGIC
# MAGIC # ALS並列度の設定
# MAGIC als = ALS(
# MAGIC     maxIter=10,
# MAGIC     regParam=0.1,
# MAGIC     rank=10,
# MAGIC     numUserBlocks=50,   # ユーザー行列のブロック数
# MAGIC     numItemBlocks=50,   # 製品行列のブロック数
# MAGIC     ...
# MAGIC )
# MAGIC ```
# MAGIC
# MAGIC ---
# MAGIC
# MAGIC ## 協調フィルタリングとALS
# MAGIC
# MAGIC ### ALSの仕組み
# MAGIC
# MAGIC **根本的なアプローチ**:
# MAGIC
# MAGIC ```
# MAGIC メモリベースCF:  「似たユーザー/製品を見つける」→ 類似度を直接計算
# MAGIC ALS:            「ユーザーと製品の相性を予測する」→ 隠れた特徴を学習
# MAGIC ```
# MAGIC
# MAGIC **具体例（スキンケア版）**:
# MAGIC
# MAGIC 従来のCF:
# MAGIC ```
# MAGIC ユーザーA: モイスチャライザーA★5, クレンザーB★5, セラムC★2
# MAGIC ユーザーB: モイスチャライザーA★5, クレンザーB★4, セラムC★2
# MAGIC → 「AとBは似ている」→ BがアイクリームDに★5 → Aにも推薦
# MAGIC ```
# MAGIC
# MAGIC ALS:
# MAGIC ```
# MAGIC レビューデータから学習:
# MAGIC   製品の特徴を発見 → モイスチャライザーA = [保湿力: 高, アンチエイジング: 中, 敏感肌向け: 低, ...]
# MAGIC   ユーザーの嗜好   → ユーザーA = [保湿好き: 高, アンチエイジング好き: 中, 敏感肌: 低, ...]
# MAGIC
# MAGIC 推薦時:
# MAGIC   アイクリームD = [保湿力: 高, アンチエイジング: 中, ...]
# MAGIC   ユーザーAの嗜好との相性 = 内積計算 → 高スコア → 推薦！
# MAGIC ```
# MAGIC
# MAGIC **この「隠れた特徴」を「潜在因子」と呼びます**
# MAGIC
# MAGIC ### ALSのメリット
# MAGIC
# MAGIC - ✅ **スケーラブル**: 数百万ユーザー・製品に対応可能
# MAGIC - ✅ **高精度**: 潜在因子による汎化性能
# MAGIC - ✅ **スパース性に強い**: 評価データが少なくても機能
# MAGIC - ✅ **並列化可能**: Sparkで分散処理
# MAGIC
# MAGIC ### Sparkを使うメリット
# MAGIC
# MAGIC 1. **大規模データ処理**: 110万レビューを効率的に処理
# MAGIC 2. **統合パイプライン**: データ読み込みから推薦生成まで一貫
# MAGIC 3. **本番移行が容易**: 開発コードをそのまま本番へ
# MAGIC 4. **コスト効率**: オートスケーリングとスポットインスタンス
# MAGIC
# MAGIC ---
# MAGIC
# MAGIC ## 内容
# MAGIC 1. データセットの準備（Unity Catalogテーブル）
# MAGIC 2. データの探索的分析（SQL・Python）
# MAGIC 3. データの分割（トレーニング/テスト）
# MAGIC 4. ALSモデルのトレーニング
# MAGIC 5. モデルの評価
# MAGIC 6. レコメンデーションの生成
# MAGIC 7. MLflow統合
# MAGIC 8. Unity Catalogモデル登録
# MAGIC 9. まとめ

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. データセットの準備
# MAGIC
# MAGIC Unity Catalogテーブルから事前に準備されたデータを読み込みます。
# MAGIC
# MAGIC **前提条件**: `sephora_data_preparation.py` ノートブックを先に実行してください。

# COMMAND ----------

from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, IntegerType, StringType, DoubleType, LongType
from pyspark.sql.functions import col, count, avg, desc, row_number
from pyspark.sql.window import Window

# Unity Catalogの設定
CATALOG_NAME = "takaakiyayoi_catalog"
SCHEMA_NAME = "sephora"

print("Unity CatalogからSephoraデータセットを読み込み中...")

# Unity Catalogテーブルからデータを読み込み
products_indexed = spark.table(f"{CATALOG_NAME}.{SCHEMA_NAME}.products_indexed")
ratings = spark.table(f"{CATALOG_NAME}.{SCHEMA_NAME}.ratings")
reviews = spark.table(f"{CATALOG_NAME}.{SCHEMA_NAME}.reviews")
user_mapping = spark.table(f"{CATALOG_NAME}.{SCHEMA_NAME}.user_mapping")
product_mapping = spark.table(f"{CATALOG_NAME}.{SCHEMA_NAME}.product_mapping")

print("データ読み込み完了!")
print(f"製品データ件数: {products_indexed.count():,}")
print(f"評価データ件数: {ratings.count():,}")
print(f"レビューデータ件数: {reviews.count():,}")
print(f"ユニークユーザー数: {user_mapping.count():,}")
print(f"ユニーク製品数: {product_mapping.count():,}")

# COMMAND ----------

# データの確認
print("=== 評価データサンプル ===")
display(ratings.limit(10))

# COMMAND ----------

print("=== 製品データサンプル ===")
display(products_indexed.limit(10))

# COMMAND ----------

print("=== レビューデータサンプル ===")
display(reviews.limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. データの探索的分析
# MAGIC
# MAGIC ### 2.1 SQLを使用した基本統計

# COMMAND ----------

# MAGIC %sql
# MAGIC -- 基本統計情報
# MAGIC SELECT
# MAGIC   '評価データ' as metric_name,
# MAGIC   COUNT(*) as total_ratings,
# MAGIC   COUNT(DISTINCT userId) as unique_users,
# MAGIC   COUNT(DISTINCT productId) as unique_products,
# MAGIC   ROUND(AVG(rating), 2) as avg_rating,
# MAGIC   MIN(rating) as min_rating,
# MAGIC   MAX(rating) as max_rating
# MAGIC FROM takaakiyayoi_catalog.sephora.ratings

# COMMAND ----------

# MAGIC %sql
# MAGIC -- 評価値の分布
# MAGIC SELECT
# MAGIC   rating,
# MAGIC   COUNT(*) as count,
# MAGIC   ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) as percentage
# MAGIC FROM takaakiyayoi_catalog.sephora.ratings
# MAGIC GROUP BY rating
# MAGIC ORDER BY rating DESC

# COMMAND ----------

# MAGIC %md
# MAGIC ### 2.2 最もレビューされた製品

# COMMAND ----------

# MAGIC %sql
# MAGIC -- 最もレビューされた製品トップ10
# MAGIC SELECT
# MAGIC   p.product_name,
# MAGIC   p.brand_name,
# MAGIC   COUNT(*) as num_reviews,
# MAGIC   ROUND(AVG(r.rating), 2) as avg_rating,
# MAGIC   p.price_usd,
# MAGIC   p.primary_category
# MAGIC FROM takaakiyayoi_catalog.sephora.ratings r
# MAGIC JOIN takaakiyayoi_catalog.sephora.products_indexed p
# MAGIC   ON r.productId = p.productId
# MAGIC GROUP BY p.productId, p.product_name, p.brand_name, p.price_usd, p.primary_category
# MAGIC ORDER BY num_reviews DESC
# MAGIC LIMIT 10

# COMMAND ----------

# MAGIC %md
# MAGIC ### 2.3 カテゴリ別分析（製品タイプ別）
# MAGIC
# MAGIC このデータセットはスキンケア製品に特化しており、`secondary_category`に詳細な製品タイプ（モイスチャライザー、クレンザー、セラムなど）が含まれています。

# COMMAND ----------

# MAGIC %sql
# MAGIC -- 製品タイプ別の統計（secondary_category）
# MAGIC SELECT
# MAGIC   p.secondary_category as product_type,
# MAGIC   COUNT(DISTINCT p.productId) as product_count,
# MAGIC   COUNT(r.rating) as total_reviews,
# MAGIC   ROUND(AVG(r.rating), 2) as avg_rating,
# MAGIC   ROUND(AVG(p.price_usd), 2) as avg_price
# MAGIC FROM takaakiyayoi_catalog.sephora.products_indexed p
# MAGIC LEFT JOIN takaakiyayoi_catalog.sephora.ratings r
# MAGIC   ON p.productId = r.productId
# MAGIC WHERE p.secondary_category IS NOT NULL
# MAGIC   AND p.secondary_category != ''
# MAGIC GROUP BY p.secondary_category
# MAGIC ORDER BY product_count DESC
# MAGIC LIMIT 15

# COMMAND ----------

# MAGIC %md
# MAGIC ### 2.4 ブランド別分析

# COMMAND ----------

# MAGIC %sql
# MAGIC -- 人気ブランドトップ15（レビュー数順）
# MAGIC SELECT
# MAGIC   p.brand_name,
# MAGIC   COUNT(DISTINCT p.productId) as product_count,
# MAGIC   COUNT(r.rating) as total_reviews,
# MAGIC   ROUND(AVG(r.rating), 2) as avg_rating,
# MAGIC   ROUND(AVG(p.price_usd), 2) as avg_price
# MAGIC FROM takaakiyayoi_catalog.sephora.products_indexed p
# MAGIC JOIN takaakiyayoi_catalog.sephora.ratings r
# MAGIC   ON p.productId = r.productId
# MAGIC WHERE p.brand_name IS NOT NULL
# MAGIC GROUP BY p.brand_name
# MAGIC ORDER BY total_reviews DESC
# MAGIC LIMIT 15

# COMMAND ----------

# MAGIC %md
# MAGIC ### 2.5 価格帯別分析

# COMMAND ----------

# MAGIC %sql
# MAGIC -- 価格帯別の製品数とレビュー統計
# MAGIC SELECT
# MAGIC   CASE
# MAGIC     WHEN price_usd < 20 THEN '0-19ドル'
# MAGIC     WHEN price_usd < 40 THEN '20-39ドル'
# MAGIC     WHEN price_usd < 60 THEN '40-59ドル'
# MAGIC     WHEN price_usd < 80 THEN '60-79ドル'
# MAGIC     WHEN price_usd < 100 THEN '80-99ドル'
# MAGIC     ELSE '100ドル以上'
# MAGIC   END as price_range,
# MAGIC   COUNT(DISTINCT p.productId) as product_count,
# MAGIC   COUNT(r.rating) as total_reviews,
# MAGIC   ROUND(AVG(r.rating), 2) as avg_rating
# MAGIC FROM takaakiyayoi_catalog.sephora.products_indexed p
# MAGIC LEFT JOIN takaakiyayoi_catalog.sephora.ratings r
# MAGIC   ON p.productId = r.productId
# MAGIC WHERE p.price_usd IS NOT NULL
# MAGIC GROUP BY
# MAGIC   CASE
# MAGIC     WHEN price_usd < 20 THEN '0-19ドル'
# MAGIC     WHEN price_usd < 40 THEN '20-39ドル'
# MAGIC     WHEN price_usd < 60 THEN '40-59ドル'
# MAGIC     WHEN price_usd < 80 THEN '60-79ドル'
# MAGIC     WHEN price_usd < 100 THEN '80-99ドル'
# MAGIC     ELSE '100ドル以上'
# MAGIC   END
# MAGIC ORDER BY
# MAGIC   CASE price_range
# MAGIC     WHEN '0-19ドル' THEN 1
# MAGIC     WHEN '20-39ドル' THEN 2
# MAGIC     WHEN '40-59ドル' THEN 3
# MAGIC     WHEN '60-79ドル' THEN 4
# MAGIC     WHEN '80-99ドル' THEN 5
# MAGIC     ELSE 6
# MAGIC   END

# COMMAND ----------

# MAGIC %md
# MAGIC ### 2.6 高評価製品の分析

# COMMAND ----------

# MAGIC %sql
# MAGIC -- 高評価製品トップ10（レビュー数10件以上）
# MAGIC SELECT
# MAGIC   p.product_name,
# MAGIC   p.brand_name,
# MAGIC   COUNT(*) as num_reviews,
# MAGIC   ROUND(AVG(r.rating), 2) as avg_rating,
# MAGIC   p.price_usd,
# MAGIC   p.primary_category
# MAGIC FROM takaakiyayoi_catalog.sephora.ratings r
# MAGIC JOIN takaakiyayoi_catalog.sephora.products_indexed p
# MAGIC   ON r.productId = p.productId
# MAGIC GROUP BY p.productId, p.product_name, p.brand_name, p.price_usd, p.primary_category
# MAGIC HAVING COUNT(*) >= 10
# MAGIC ORDER BY avg_rating DESC, num_reviews DESC
# MAGIC LIMIT 10

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. データの分割
# MAGIC
# MAGIC トレーニングデータとテストデータに分割します（80:20）

# COMMAND ----------

# データをトレーニングとテストに分割
(training, test) = ratings.randomSplit([0.8, 0.2], seed=42)

print(f"トレーニングデータ: {training.count():,} 件")
print(f"テストデータ: {test.count():,} 件")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. ALSモデルのトレーニング
# MAGIC
# MAGIC 製品レコメンデーションのためにALSモデルをトレーニングします。
# MAGIC
# MAGIC **パラメータ:**
# MAGIC - `maxIter`: イテレーション数
# MAGIC - `regParam`: 正則化パラメータ（過学習を防ぐ）
# MAGIC - `rank`: 潜在因子の数
# MAGIC - `coldStartStrategy`: 新規ユーザー/製品の扱い

# COMMAND ----------

from pyspark.ml.recommendation import ALS
from pyspark.ml.evaluation import RegressionEvaluator
import mlflow
import mlflow.spark

# MLflow実験の設定
mlflow.set_experiment("/Users/takaaki.yayoi@databricks.com/20251104_sephora_als/sephora_recommender_experiment")

print("ALSモデルのトレーニング開始...")

# MLflowで実験を記録
with mlflow.start_run(run_name="sephora_als_baseline") as run:

    # パラメータの設定
    max_iter = 10
    reg_param = 0.1
    rank = 10

    # データセットのリネージを記録
    training_dataset = mlflow.data.from_spark(
        training,
        table_name=f"{CATALOG_NAME}.{SCHEMA_NAME}.ratings",
        version="0"
    )
    mlflow.log_input(training_dataset, context="training")

    test_dataset = mlflow.data.from_spark(
        test,
        table_name=f"{CATALOG_NAME}.{SCHEMA_NAME}.ratings",
        version="0"
    )
    mlflow.log_input(test_dataset, context="validation")

    # ALSモデルの構築
    als = ALS(
        maxIter=max_iter,
        regParam=reg_param,
        rank=rank,
        userCol="userId",
        itemCol="productId",
        ratingCol="rating",
        coldStartStrategy="drop",
        nonnegative=True
    )

    # パラメータをMLflowにロギング
    mlflow.log_param("maxIter", max_iter)
    mlflow.log_param("regParam", reg_param)
    mlflow.log_param("rank", rank)
    mlflow.log_param("coldStartStrategy", "drop")
    mlflow.log_param("nonnegative", True)

    # データセット情報をロギング
    mlflow.log_param("training_count", training.count())
    mlflow.log_param("test_count", test.count())

    # モデルのトレーニング
    model = als.fit(training)

    print("トレーニング完了!")
    print(f"MLflow Run ID: {run.info.run_id}")

    # 評価指標の計算用evaluatorを準備
    evaluator = RegressionEvaluator(
        metricName="rmse",
        labelCol="rating",
        predictionCol="prediction"
    )

    # テストデータで予測
    predictions = model.transform(test)

    # RMSEを計算
    rmse = evaluator.evaluate(predictions)

    # メトリクスをMLflowにロギング
    mlflow.log_metric("rmse", rmse)
    mlflow.log_metric("test_rmse", rmse)

    # 追加のメトリクス（MAE）も計算してロギング
    evaluator_mae = RegressionEvaluator(
        metricName="mae",
        labelCol="rating",
        predictionCol="prediction"
    )
    mae = evaluator_mae.evaluate(predictions)
    mlflow.log_metric("mae", mae)

    # モデルのsignatureを作成（Unity Catalog登録用）
    from mlflow.models import infer_signature

    # サンプル入力データ（userId, productId）
    sample_input = test.select("userId", "productId").limit(10).toPandas()
    # サンプル出力データ（予測結果）
    sample_output = predictions.select("userId", "productId", "prediction").limit(10).toPandas()

    # signatureを推論
    signature = infer_signature(sample_input, sample_output)

    # モデルをMLflowに保存（signatureを含める）
    mlflow.spark.log_model(
        model,
        "als-model",
        signature=signature,
        registered_model_name=None
    )

    print(f"テストデータのRMSE = {rmse:.3f}")
    print(f"テストデータのMAE = {mae:.3f}")
    print(f"✓ モデルをsignature付きで保存しました")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. モデルの評価
# MAGIC
# MAGIC RMSE (Root Mean Squared Error) を使用してモデルの性能を評価します。

# COMMAND ----------

# 予測結果の確認
print("=== 予測結果サンプル ===")
display(
    predictions
    .join(products_indexed, "productId")
    .select("userId", "product_name", "brand_name", "rating", "prediction")
    .limit(10)
)

# COMMAND ----------

# MAGIC %md
# MAGIC ### 5.1 モデル結果の可視化

# COMMAND ----------

import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import numpy as np

# Pandasに変換して可視化（サンプリングして軽量化）
predictions_pd = predictions.select("rating", "prediction").sample(fraction=0.1, seed=42).limit(10000).toPandas()
errors = predictions_pd['rating'] - predictions_pd['prediction']

# サブプロット作成
fig = make_subplots(
    rows=2, cols=2,
    subplot_titles=(
        '予測 vs 実際の評価（散布図）',
        f'予測誤差の分布（平均: {errors.mean():.3f}）',
        '評価分布の比較',
        '評価値ごとの予測分布'
    ),
    specs=[[{"type": "scatter"}, {"type": "histogram"}],
           [{"type": "histogram"}, {"type": "box"}]]
)

# 1. 予測 vs 実際の評価 - 散布図
fig.add_trace(
    go.Scatter(
        x=predictions_pd['rating'],
        y=predictions_pd['prediction'],
        mode='markers',
        marker=dict(size=3, opacity=0.3, color='blue'),
        name='予測',
        showlegend=True
    ),
    row=1, col=1
)
# 理想的な予測線
fig.add_trace(
    go.Scatter(
        x=[1, 5], y=[1, 5],
        mode='lines',
        line=dict(color='red', dash='dash', width=2),
        name='理想的な予測',
        showlegend=True
    ),
    row=1, col=1
)

# 2. 予測誤差のヒストグラム
fig.add_trace(
    go.Histogram(
        x=errors,
        nbinsx=50,
        marker=dict(color='skyblue', line=dict(color='black', width=1)),
        name='誤差分布',
        showlegend=False
    ),
    row=1, col=2
)

# 3. 実際の評価の分布 vs 予測の評価の分布
fig.add_trace(
    go.Histogram(
        x=predictions_pd['rating'],
        nbinsx=5,
        marker=dict(color='green', opacity=0.5, line=dict(color='black', width=1)),
        name='実際の評価'
    ),
    row=2, col=1
)
fig.add_trace(
    go.Histogram(
        x=predictions_pd['prediction'],
        nbinsx=20,
        marker=dict(color='orange', opacity=0.5, line=dict(color='black', width=1)),
        name='予測評価'
    ),
    row=2, col=1
)

# 4. 評価値ごとの予測分布（ボックスプロット）
for rating in sorted(predictions_pd['rating'].unique()):
    fig.add_trace(
        go.Box(
            y=predictions_pd[predictions_pd['rating'] == rating]['prediction'],
            name=f'評価{int(rating)}',
            marker=dict(color='lightblue'),
            showlegend=False
        ),
        row=2, col=2
    )

# レイアウト設定
fig.update_xaxes(title_text="実際の評価", row=1, col=1)
fig.update_yaxes(title_text="予測評価", row=1, col=1)
fig.update_xaxes(title_text="誤差（実際 - 予測）", row=1, col=2)
fig.update_yaxes(title_text="頻度", row=1, col=2)
fig.update_xaxes(title_text="評価値", row=2, col=1)
fig.update_yaxes(title_text="頻度", row=2, col=1)
fig.update_xaxes(title_text="実際の評価", row=2, col=2)
fig.update_yaxes(title_text="予測評価の分布", row=2, col=2)

fig.update_layout(
    height=900,
    width=1400,
    title_text="<b>モデル評価の可視化（サンプル）</b>",
    showlegend=True,
    font=dict(size=12)
)

fig.show(config={'displayModeBar': True})

print(f"\n=== 予測精度の統計 ===")
print(f"誤差の平均: {errors.mean():.3f}")
print(f"誤差の標準偏差: {errors.std():.3f}")
print(f"平均絶対誤差 (MAE): {abs(errors).mean():.3f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 5.2 データ分析の可視化

# COMMAND ----------

# レビュー数の分析
product_stats = ratings.groupBy("productId").agg(
    count("rating").alias("num_reviews"),
    avg("rating").alias("avg_rating")
).toPandas()

# サブプロット作成
fig = make_subplots(
    rows=1, cols=2,
    subplot_titles=(
        '製品の人気度分布（ロングテール）',
        'レビュー数 vs 平均評価'
    )
)

# 1. 製品ごとのレビュー数分布
sorted_counts = product_stats['num_reviews'].sort_values(ascending=False).values
fig.add_trace(
    go.Scatter(
        x=list(range(len(sorted_counts))),
        y=sorted_counts,
        mode='lines',
        line=dict(color='blue', width=2),
        name='レビュー数',
        showlegend=True
    ),
    row=1, col=1
)
# 中央値の線
median_val = product_stats['num_reviews'].median()
fig.add_trace(
    go.Scatter(
        x=[0, len(sorted_counts)],
        y=[median_val, median_val],
        mode='lines',
        line=dict(color='red', dash='dash', width=2),
        name=f'中央値: {median_val:.0f}',
        showlegend=True
    ),
    row=1, col=1
)

# 2. 平均評価とレビュー数の関係
fig.add_trace(
    go.Scatter(
        x=product_stats['num_reviews'],
        y=product_stats['avg_rating'],
        mode='markers',
        marker=dict(size=5, opacity=0.5, color='purple'),
        name='製品',
        showlegend=True
    ),
    row=1, col=2
)

# レイアウト設定
fig.update_xaxes(title_text="製品のランク", row=1, col=1)
fig.update_yaxes(title_text="レビュー数", type="log", row=1, col=1)
fig.update_xaxes(title_text="レビュー数", type="log", row=1, col=2)
fig.update_yaxes(title_text="平均評価", row=1, col=2)

fig.update_layout(
    height=600,
    width=1400,
    title_text="<b>レビューデータの分析</b>",
    showlegend=True,
    font=dict(size=12)
)

fig.show(config={'displayModeBar': True})

print(f"\n=== データセットの特徴 ===")
print(f"レビュー数の中央値: {product_stats['num_reviews'].median():.0f}")
print(f"上位20%の製品が全レビューの{(product_stats.nlargest(int(len(product_stats)*0.2), 'num_reviews')['num_reviews'].sum() / product_stats['num_reviews'].sum() * 100):.1f}%を占める")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. レコメンデーションの生成
# MAGIC
# MAGIC 各ユーザーにトップ10の製品を推薦します。
# MAGIC
# MAGIC ### 予測評価スコアとは
# MAGIC
# MAGIC **予測評価スコア = 「このユーザーがこの製品を使用したら、何点の評価をつけるか」の予測値**

# COMMAND ----------

# 全ユーザーに対してトップ10の製品を推薦
user_recs_raw = model.recommendForAllUsers(10)

# 推薦スコアを1-5の範囲にクリップする（構造体の配列を展開して処理）
from pyspark.sql.functions import explode, struct, collect_list, least, greatest, lit

user_recs = (
    user_recs_raw
    .select(col("userId"), explode(col("recommendations")).alias("rec"))
    .select(
        col("userId"),
        col("rec.productId").alias("productId"),
        # スコアを1-5にクリップ
        least(greatest(col("rec.rating"), lit(1.0)), lit(5.0)).alias("rating")
    )
    # 再度構造体に変換
    .groupBy("userId")
    .agg(collect_list(struct(col("productId"), col("rating"))).alias("recommendations"))
)

# 存在するユーザーIDをサンプル取得（トレーニングデータに存在するユーザー）
sample_user_id = training.select("userId").distinct().first()[0]
print(f"=== ユーザー{sample_user_id}への推薦製品 ===")

# 推薦結果を見やすく表示
user_recs_expanded = (
    user_recs
    .filter(col("userId") == sample_user_id)
    .select(col("userId"), explode(col("recommendations")).alias("rec"))
    .select(
        col("userId"),
        col("rec.productId").alias("productId"),
        col("rec.rating").alias("predicted_rating")
    )
    .join(products_indexed, "productId")
    .select("userId", "product_name", "brand_name", "price_usd", "predicted_rating")
)

display(user_recs_expanded)

# COMMAND ----------

# MAGIC %md
# MAGIC ### 6.1 推薦結果の可視化

# COMMAND ----------

# 複数ユーザーの推薦スコアを可視化
# トレーニングデータから実際に存在するユーザーを3人サンプル
sample_users = [row[0] for row in training.select("userId").distinct().limit(3).collect()]

# サブプロット作成（2x2レイアウト）
fig = make_subplots(
    rows=2, cols=2,
    subplot_titles=[f'ユーザー {uid} への推薦' for uid in sample_users] + ['全推薦スコアの分布'],
    specs=[[{"type": "bar"}, {"type": "bar"}],
           [{"type": "bar"}, {"type": "histogram"}]]
)

# 各ユーザーの推薦を可視化
positions = [(1,1), (1,2), (2,1)]
for idx, (user_id, pos) in enumerate(zip(sample_users, positions)):
    # ユーザーの推薦を取得
    user_rec_pd = (
        user_recs
        .filter(col("userId") == user_id)
        .select(explode(col("recommendations")).alias("rec"))
        .select(
            col("rec.productId").alias("productId"),
            col("rec.rating").alias("predicted_rating")
        )
        .join(products_indexed, "productId")
        .select("product_name", "predicted_rating")
        .toPandas()
    )

    # タイトルを短縮（より長く表示）
    user_rec_pd['short_name'] = user_rec_pd['product_name'].apply(
        lambda x: x[:40] + '...' if len(x) > 40 else x
    )

    # 横棒グラフで表示
    fig.add_trace(
        go.Bar(
            y=user_rec_pd['short_name'][::-1],
            x=user_rec_pd['predicted_rating'][::-1],
            orientation='h',
            marker=dict(color='steelblue'),
            showlegend=False,
            hovertemplate='<b>%{y}</b><br>スコア: %{x:.2f}<extra></extra>'
        ),
        row=pos[0], col=pos[1]
    )

    fig.update_xaxes(title_text="予測評価スコア", row=pos[0], col=pos[1])

# 6番目のサブプロット：全体の推薦スコア分布（サンプリングして軽量化）
all_recs_pd = (
    user_recs
    .sample(fraction=0.1, seed=42)  # 10%をサンプリング
    .select(explode(col("recommendations")).alias("rec"))
    .select(col("rec.rating").alias("predicted_rating"))
    .limit(10000)  # 最大10,000件に制限
    .toPandas()
)

fig.add_trace(
    go.Histogram(
        x=all_recs_pd['predicted_rating'],
        nbinsx=50,
        marker=dict(color='coral', line=dict(color='black', width=1)),
        showlegend=False
    ),
    row=2, col=2
)

fig.update_xaxes(title_text="予測評価スコア", row=2, col=2)
fig.update_yaxes(title_text="頻度", row=2, col=2)

# レイアウト設定（見やすく大きく）
fig.update_layout(
    height=900,
    width=1400,
    title_text="<b>ユーザーへの推薦結果（サンプル）</b>",
    showlegend=False,
    font=dict(size=12)
)

# 軽量化設定
fig.show(config={'displayModeBar': True})

print(f"\n=== 推薦スコアの統計 ===")
print(f"最小値: {all_recs_pd['predicted_rating'].min():.3f}")
print(f"最大値: {all_recs_pd['predicted_rating'].max():.3f}")
print(f"平均値: {all_recs_pd['predicted_rating'].mean():.3f}")
print(f"中央値: {all_recs_pd['predicted_rating'].median():.3f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 6.2 推薦の多様性とカバレッジ分析

# COMMAND ----------

# 推薦された製品の統計
recommended_products = (
    user_recs
    .select(explode(col("recommendations")).alias("rec"))
    .select(col("rec.productId").alias("productId"))
    .distinct()
)

total_products = products_indexed.count()
recommended_count = recommended_products.count()
coverage = (recommended_count / total_products) * 100

# 推薦頻度の分析
rec_frequency = (
    user_recs
    .select(explode(col("recommendations")).alias("rec"))
    .groupBy(col("rec.productId").alias("productId"))
    .agg(count("*").alias("recommendation_count"))
    .join(products_indexed, "productId")
    .orderBy(desc("recommendation_count"))
)

top_recommended = rec_frequency.limit(20).toPandas()

# タイトルを短縮
top_recommended['short_name'] = top_recommended['product_name'].apply(
    lambda x: x[:40] + '...' if len(x) > 40 else x
)

# サブプロット作成
fig = make_subplots(
    rows=1, cols=2,
    subplot_titles=(
        '最も推薦された製品トップ20',
        f'推薦カバレッジ: {coverage:.1f}%'
    ),
    specs=[[{"type": "bar"}, {"type": "pie"}]]
)

# 1. 最も推薦された製品トップ20
fig.add_trace(
    go.Bar(
        y=top_recommended['short_name'][::-1],
        x=top_recommended['recommendation_count'][::-1],
        orientation='h',
        marker=dict(color='teal'),
        showlegend=False,
        hovertemplate='<b>%{y}</b><br>推薦回数: %{x}<extra></extra>'
    ),
    row=1, col=1
)

fig.update_xaxes(title_text="推薦回数", row=1, col=1)

# 2. 推薦カバレッジ（円グラフ）
fig.add_trace(
    go.Pie(
        labels=[f'推薦された ({recommended_count}製品)', f'推薦されない ({total_products - recommended_count}製品)'],
        values=[recommended_count, total_products - recommended_count],
        marker=dict(colors=['#ff9999', '#66b3ff']),
        textinfo='percent+label',
        textfont=dict(size=11),
        pull=[0.1, 0],
        showlegend=True
    ),
    row=1, col=2
)

# レイアウト設定
fig.update_layout(
    height=700,
    width=1400,
    title_text="<b>推薦の多様性とカバレッジ分析</b>",
    font=dict(size=12)
)

fig.show(config={'displayModeBar': True})

print(f"\n=== 推薦の多様性 ===")
print(f"全製品数: {total_products}")
print(f"推薦された製品数: {recommended_count}")
print(f"カバレッジ: {coverage:.1f}%")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 6.3 製品タイプ別・ブランド別の推薦分析

# COMMAND ----------

# 推薦されている製品の製品タイプ分布（secondary_category）
rec_type_dist = (
    user_recs
    .select(explode(col("recommendations")).alias("rec"))
    .select(col("rec.productId").alias("productId"))
    .join(products_indexed, "productId")
    .filter(col("secondary_category").isNotNull())
    .filter(col("secondary_category") != "")
    .groupBy("secondary_category")
    .agg(count("*").alias("recommendation_count"))
    .orderBy(desc("recommendation_count"))
    .limit(10)
    .toPandas()
)

# 製品タイプ分布を表示
print(f"\n=== 製品タイプ分布 ===")
print(rec_type_dist)

# 推薦されている製品のブランド分布
rec_brand_dist = (
    user_recs
    .select(explode(col("recommendations")).alias("rec"))
    .select(col("rec.productId").alias("productId"))
    .join(products_indexed, "productId")
    .groupBy("brand_name")
    .agg(count("*").alias("recommendation_count"))
    .orderBy(desc("recommendation_count"))
    .limit(10)
    .toPandas()
)

# サブプロット作成
fig = make_subplots(
    rows=1, cols=2,
    subplot_titles=(
        '推薦製品の製品タイプ分布トップ10',
        '推薦製品のブランド分布トップ10'
    ),
    specs=[[{"type": "bar"}, {"type": "bar"}]]
)

# 1. 製品タイプ分布
fig.add_trace(
    go.Bar(
        y=rec_type_dist['secondary_category'][::-1],
        x=rec_type_dist['recommendation_count'][::-1],
        orientation='h',
        marker=dict(color='lightcoral'),
        showlegend=False,
        hovertemplate='<b>%{y}</b><br>推薦回数: %{x}<extra></extra>'
    ),
    row=1, col=1
)

# 2. ブランド分布
fig.add_trace(
    go.Bar(
        y=rec_brand_dist['brand_name'][::-1],
        x=rec_brand_dist['recommendation_count'][::-1],
        orientation='h',
        marker=dict(color='lightgreen'),
        showlegend=False,
        hovertemplate='<b>%{y}</b><br>推薦回数: %{x}<extra></extra>'
    ),
    row=1, col=2
)

fig.update_xaxes(title_text="推薦回数", row=1, col=1)
fig.update_xaxes(title_text="推薦回数", row=1, col=2)

# レイアウト設定
fig.update_layout(
    height=700,
    width=1400,
    title_text="<b>推薦製品の分布分析</b>",
    font=dict(size=12)
)

fig.show(config={'displayModeBar': True})

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. MLflowでのモデル管理
# MAGIC
# MAGIC **モデルは既にMLflowに保存されています！**
# MAGIC
# MAGIC ### MLflowでの確認方法
# MAGIC
# MAGIC 1. 左サイドバーの「Experiments」をクリック
# MAGIC 2. 実験名: `/Users/takaaki.yayoi@databricks.com/20251104_sephora_als/sephora_recommender_experiment`
# MAGIC 3. 各Runをクリックすると以下が確認できます：
# MAGIC    - **Parameters**: maxIter, regParam, rank など
# MAGIC    - **Metrics**: RMSE, MAE
# MAGIC    - **Artifacts**: 保存されたモデル

# COMMAND ----------

print("モデルはMLflowに保存されています。")
print("Experimentsページから確認・ロードできます。")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Unity Catalogへのモデル登録
# MAGIC
# MAGIC モデルをUnity Catalogに登録することで、以下のメリットがあります：
# MAGIC - **バージョン管理**: モデルのバージョンを一元管理
# MAGIC - **ガバナンス**: アクセス制御とリネージ追跡
# MAGIC - **本番デプロイ**: Model Servingとの統合
# MAGIC - **共同作業**: チーム間でのモデル共有

# COMMAND ----------

import mlflow
from mlflow.tracking import MlflowClient

# Unity Catalogのモデル名
UC_MODEL_NAME = f"{CATALOG_NAME}.{SCHEMA_NAME}.sephora_als_recommender"

# 最新のMLflow Runを取得
client = MlflowClient()
experiment = mlflow.get_experiment_by_name("/Users/takaaki.yayoi@databricks.com/20251104_sephora_als/sephora_recommender_experiment")

if experiment:
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["start_time DESC"],
        max_results=1
    )

    if runs:
        latest_run = runs[0]
        run_id = latest_run.info.run_id

        print(f"最新のRun ID: {run_id}")
        print(f"Run開始時刻: {latest_run.info.start_time}")
        print(f"RMSE: {latest_run.data.metrics.get('rmse', 'N/A')}")
        print(f"MAE: {latest_run.data.metrics.get('mae', 'N/A')}")

        # モデルのURIを構築
        model_uri = f"runs:/{run_id}/als-model"

        print(f"\nUnity Catalogにモデルを登録中...")
        print(f"モデル名: {UC_MODEL_NAME}")

        # Unity Catalogにモデルを登録
        model_version = mlflow.register_model(
            model_uri=model_uri,
            name=UC_MODEL_NAME,
            tags={
                "model_type": "ALS",
                "dataset": "Sephora Skincare Reviews",
                "use_case": "Product Recommendation"
            }
        )

        print(f"\n✓ モデル登録完了!")
        print(f"  モデル名: {UC_MODEL_NAME}")
        print(f"  バージョン: {model_version.version}")

        # モデルの説明を追加
        client.update_registered_model(
            name=UC_MODEL_NAME,
            description=f"""
# Sephora スキンケア製品レコメンダーモデル (ALS)

## モデル概要
- **アルゴリズム**: Alternating Least Squares (ALS)
- **目的**: ユーザーの好みに基づいたスキンケア製品の推薦
- **データセット**: 約110万件のレビュー、8,500製品

## パラメータ
- **rank**: {latest_run.data.params.get('rank', 'N/A')} (潜在因子の数)
- **maxIter**: {latest_run.data.params.get('maxIter', 'N/A')}
- **regParam**: {latest_run.data.params.get('regParam', 'N/A')}

## 性能指標
- **RMSE**: {latest_run.data.metrics.get('rmse', 'N/A'):.4f}
- **MAE**: {latest_run.data.metrics.get('mae', 'N/A'):.4f}

## 使用方法
```python
import mlflow

# モデルのロード
model = mlflow.spark.load_model(f"models:/{UC_MODEL_NAME}/{model_version.version}")

# 推薦生成
user_recs = model.recommendForAllUsers(10)
```
            """
        )

        # バージョンにエイリアスを設定（Champion）
        client.set_registered_model_alias(
            name=UC_MODEL_NAME,
            alias="Champion",
            version=model_version.version
        )

        print(f"\n✓ モデルに 'Champion' エイリアスを設定しました")

    else:
        print("MLflow Runが見つかりません。")
else:
    print("MLflow Experimentが見つかりません。")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Unity Catalogでのモデル確認
# MAGIC
# MAGIC 1. 左サイドバーの「Catalog」をクリック
# MAGIC 2. `takaakiyayoi_catalog` → `sephora` → `Models` に移動
# MAGIC 3. `sephora_als_recommender` モデルをクリック
# MAGIC
# MAGIC モデルの詳細画面では以下が確認できます：
# MAGIC - **バージョン履歴**: 全バージョンの一覧
# MAGIC - **メトリクス**: RMSE、MAEなどの性能指標
# MAGIC - **パラメータ**: モデルの設定値
# MAGIC - **リネージ**: データソースとの関連
# MAGIC - **エイリアス**: Champion（本番用）、Challenger（検証用）など

# COMMAND ----------

# MAGIC %md
# MAGIC ### モデルのロードと使用例

# COMMAND ----------

# Unity Catalogからモデルをロード
loaded_model = mlflow.spark.load_model(f"models:/{UC_MODEL_NAME}@Champion")

print("✓ モデルをロードしました")
print(f"  モデル名: {UC_MODEL_NAME}")
print(f"  エイリアス: Champion")

# サンプルユーザーと製品のペアを作成
sample_users = training.select("userId").distinct().limit(3).collect()
sample_products = products_indexed.select("productId").limit(10).collect()

# ユーザーと製品のペアを作成
from itertools import product as itertools_product
user_product_pairs = [
    (user[0], product[0])
    for user, product in itertools_product(sample_users, sample_products)
]

# DataFrameに変換
from pyspark.sql.types import StructType, StructField, IntegerType
schema = StructType([
    StructField("userId", IntegerType(), False),
    StructField("productId", IntegerType(), False)
])
user_product_df = spark.createDataFrame(user_product_pairs, schema)

# 予測を実行
predictions_sample = loaded_model.transform(user_product_df)

print("\n=== サンプル推薦結果 ===")
display(
    predictions_sample
    .join(products_indexed, "productId")
    .select("userId", "product_name", "brand_name", "prediction")
    .withColumnRenamed("prediction", "predicted_rating")
    .orderBy("userId", desc("predicted_rating"))
    .limit(30)
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9. まとめ
# MAGIC
# MAGIC このノートブックでは、以下を実施しました:
# MAGIC
# MAGIC 1. **データ準備**: Unity Catalogテーブルからのデータ読み込み（110万レビュー、8,500製品）
# MAGIC 2. **探索的分析**: SQL・Pythonによる製品タイプ、ブランド、価格帯の分析
# MAGIC 3. **モデリング**: ALSアルゴリズムを使用したスキンケア製品レコメンダーの構築
# MAGIC 4. **評価**: RMSE・MAEによるモデル性能の評価と可視化
# MAGIC 5. **推薦生成**: ユーザーへのトップ10製品推薦と多様性分析
# MAGIC 6. **MLflow統合**: 実験管理、モデルの自動記録、データリネージ
# MAGIC 7. **Unity Catalogモデル登録**: モデルのバージョン管理とガバナンス
# MAGIC
# MAGIC ### 作成されたアセット
# MAGIC - **Unity Catalogテーブル**: `takaakiyayoi_catalog.sephora.*`
# MAGIC - **登録済みモデル**: `takaakiyayoi_catalog.sephora.sephora_als_recommender`
# MAGIC - **MLflow Experiment**: `/Users/takaaki.yayoi@databricks.com/20251104_sephora_als/sephora_recommender_experiment`
# MAGIC
# MAGIC ### 次のステップ
# MAGIC 1. **Databricks SQLダッシュボード**: 推薦結果とビジネスメトリクスの可視化
# MAGIC 2. **Genie**: 自然言語でのデータ分析とインサイト抽出
# MAGIC 3. **Model Serving**: リアルタイム推薦APIの構築とデプロイ
# MAGIC 4. **ハイパーパラメータチューニング**: グリッドサーチで精度向上
# MAGIC 5. **ユーザー属性活用**: 肌タイプなどを考慮したハイブリッド推薦
# MAGIC 6. **A/Bテスト**: 推薦アルゴリズムの効果測定

# COMMAND ----------
