# Databricks notebook source
# MAGIC %md
# MAGIC # Sephora製品レコメンダーシステム - ALSデモ
# MAGIC
# MAGIC このノートブックでは、Apache Spark MLlibのALS (Alternating Least Squares) アルゴリズムを使用して、
# MAGIC 化粧品・スキンケア製品のレコメンダーシステムを構築します。
# MAGIC
# MAGIC **データセット**: [Sephora Products and Skincare Reviews](https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews)
# MAGIC - 約110万件のレビュー
# MAGIC - 約8,500製品
# MAGIC - ブランド、カテゴリ、価格情報
# MAGIC - ユーザー属性（肌タイプ、髪色など）
# MAGIC
# MAGIC **実行時間: 約20-30分**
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
# MAGIC **具体例（化粧品版）**:
# MAGIC
# MAGIC 従来のCF:
# MAGIC ```
# MAGIC ユーザーA: リップA★5, マスカラB★5, ファンデC★2
# MAGIC ユーザーB: リップA★5, マスカラB★4, ファンデC★2
# MAGIC → 「AとBは似ている」→ BがアイシャドウDに★5 → Aにも推薦
# MAGIC ```
# MAGIC
# MAGIC ALS:
# MAGIC ```
# MAGIC レビューデータから学習:
# MAGIC   製品の特徴を発見 → リップA = [発色: 高, 保湿: 中, マット: 低, ...]
# MAGIC   ユーザーの嗜好   → ユーザーA = [発色好き: 高, 保湿好き: 中, マット好き: 低, ...]
# MAGIC
# MAGIC 推薦時:
# MAGIC   アイシャドウD = [発色: 高, マット: 中, ...]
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
# MAGIC 1. データセットの準備（Unity Catalog Volume）
# MAGIC 2. データの探索的分析
# MAGIC 3. ALSモデルのトレーニング
# MAGIC 4. モデルの評価
# MAGIC 5. レコメンデーションの生成
# MAGIC 6. MLflow統合
# MAGIC 7. 可視化（Plotly）

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. データセットの準備
# MAGIC
# MAGIC Unity Catalog VolumeからSephoraデータを読み込みます。

# COMMAND ----------

from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, IntegerType, StringType, DoubleType, LongType
from pyspark.sql.functions import col, count, avg, desc, row_number
from pyspark.sql.window import Window

# データパス（Unity Catalog Volume）
VOLUME_PATH = "/Volumes/takaakiyayoi_catalog/recommender/sephora"

print("Sephoraデータセットを読み込み中...")

# 製品情報の読み込み
products = spark.read.csv(
    f"{VOLUME_PATH}/product_info.csv",
    header=True,
    inferSchema=True,
    multiLine=True,
    escape='"',
    quote='"'
)

# レビューデータの読み込み（複数ファイルを統合）
reviews_files = [
    "reviews_0-250.csv",
    "reviews_250-500.csv",
    "reviews_500-750.csv",
    "reviews_750-1250.csv",
    "reviews_1250-end.csv"
]

# 全レビューファイルを読み込んで統合
# CSVオプション: レビューテキストに改行やカンマが含まれる可能性があるため
reviews = None
for file in reviews_files:
    df = spark.read.csv(
        f"{VOLUME_PATH}/{file}",
        header=True,
        inferSchema=True,
        multiLine=True,
        escape='"',
        quote='"'
    )
    if reviews is None:
        reviews = df
    else:
        reviews = reviews.union(df)

print("データ読み込み完了!")
print(f"製品データ件数: {products.count():,}")
print(f"レビューデータ件数: {reviews.count():,}")

# COMMAND ----------

# データの確認
print("=== レビューデータサンプル ===")
display(reviews.limit(10))

# COMMAND ----------

print("=== 製品データサンプル ===")
display(products.limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. データの前処理
# MAGIC
# MAGIC ALSモデルを適用するために、文字列のIDを数値IDに変換します。

# COMMAND ----------

from pyspark.sql.functions import col

# 必要なカラムのみ選択
# try_cast を使用して不正な値をNULLにする
reviews_clean = reviews.select(
    col("author_id").cast("string").alias("author_id"),
    col("product_id").cast("string").alias("product_id"),
    col("rating")
)

# ratingカラムのデータ型を確認してから変換
# 文字列の場合は数値に変換を試みる
from pyspark.sql.functions import expr

reviews_clean = reviews_clean.withColumn(
    "rating",
    expr("try_cast(rating as double)")
)

# NULL値や不正な値を除外
reviews_clean = reviews_clean.filter(
    (col("author_id").isNotNull()) &
    (col("product_id").isNotNull()) &
    (col("rating").isNotNull()) &
    (col("rating") >= 1.0) &
    (col("rating") <= 5.0)
)

# 文字列IDを数値IDにマッピング
# row_number() を使用してINT範囲内の連番を生成

# ユーザーID (author_id) のマッピング
user_window = Window.orderBy("author_id")
user_indexer = (
    reviews_clean.select("author_id")
    .distinct()
    .withColumn("userId", (row_number().over(user_window) - 1).cast("int"))
)

# 製品ID (product_id) のマッピング
product_window = Window.orderBy("product_id")
product_indexer = (
    reviews_clean.select("product_id")
    .distinct()
    .withColumn("productId", (row_number().over(product_window) - 1).cast("int"))
)

# マッピングを適用
ratings = (
    reviews_clean
    .join(user_indexer, "author_id")
    .join(product_indexer, "product_id")
    .select("userId", "productId", "rating")
)

print(f"評価データ件数: {ratings.count():,}")
print(f"ユニークユーザー数: {ratings.select('userId').distinct().count():,}")
print(f"ユニーク製品数: {ratings.select('productId').distinct().count():,}")

# COMMAND ----------

# 製品情報も数値IDでマッピング
products_indexed = products.join(
    product_indexer,
    products["product_id"] == product_indexer["product_id"],
    "inner"
).select(
    col("productId"),
    col("product_name"),
    col("brand_name"),
    col("price_usd"),
    col("rating").alias("product_avg_rating"),  # 製品情報の平均評価
    col("primary_category"),
    col("secondary_category")
)

print(f"製品情報件数: {products_indexed.count():,}")
display(products_indexed.limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. データの探索的分析

# COMMAND ----------

# 基本統計
print("=== 基本統計 ===")
print(f"ユニークユーザー数: {ratings.select('userId').distinct().count():,}")
print(f"ユニーク製品数: {ratings.select('productId').distinct().count():,}")
rating_stats = ratings.agg({'rating': 'min', 'rating': 'max', 'rating': 'avg'}).collect()[0]
print(f"評価の範囲: 1 - 5")
print(f"平均評価: {ratings.agg({'rating': 'avg'}).collect()[0][0]:.2f}")

# COMMAND ----------

# 最もレビューされた製品トップ10
review_stats = ratings.groupBy("productId").agg(
    count("rating").alias("num_reviews"),
    avg("rating").alias("avg_rating")  # レビューから計算した平均評価
)

top_reviewed_products = (
    review_stats
    .join(products_indexed, "productId")
    .orderBy(desc("num_reviews"))
    .select(
        col("product_name"),
        col("brand_name"),
        col("num_reviews"),
        col("avg_rating"),
        col("price_usd")
    )
    .limit(10)
)

print("=== 最もレビューされた製品トップ10 ===")
display(top_reviewed_products)

# COMMAND ----------

# カテゴリ別の製品数
category_stats = (
    products_indexed
    .groupBy("primary_category")
    .agg(count("*").alias("product_count"))
    .orderBy(desc("product_count"))
    .limit(10)
)

print("=== カテゴリ別製品数トップ10 ===")
display(category_stats)

# COMMAND ----------

# ブランド別の製品数とレビュー数
brand_stats = (
    ratings
    .join(products_indexed, "productId")
    .groupBy(col("brand_name"))
    .agg(
        count("*").alias("total_reviews"),
        avg(col("rating")).alias("avg_rating")
    )
    .orderBy(desc("total_reviews"))
    .limit(15)
)

print("=== 人気ブランドトップ15 ===")
display(brand_stats)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. データの分割
# MAGIC
# MAGIC トレーニングデータとテストデータに分割します（80:20）

# COMMAND ----------

# データをトレーニングとテストに分割
(training, test) = ratings.randomSplit([0.8, 0.2], seed=42)

print(f"トレーニングデータ: {training.count():,} 件")
print(f"テストデータ: {test.count():,} 件")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. ALSモデルのトレーニング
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

    # モデルをMLflowに保存
    mlflow.spark.log_model(
        model,
        "als-model",
        registered_model_name=None
    )

    print(f"テストデータのRMSE = {rmse:.3f}")
    print(f"テストデータのMAE = {mae:.3f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. モデルの評価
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
# MAGIC ### 6.1 モデル結果の可視化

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
# MAGIC ### 6.2 データ分析の可視化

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
# MAGIC ## 7. レコメンデーションの生成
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
# MAGIC ### 7.1 推薦結果の可視化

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
# MAGIC ### 7.2 推薦の多様性とカバレッジ分析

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
# MAGIC ### 7.3 カテゴリ別・ブランド別の推薦分析

# COMMAND ----------

# 推薦されている製品のカテゴリ分布
rec_category_dist = (
    user_recs
    .select(explode(col("recommendations")).alias("rec"))
    .select(col("rec.productId").alias("productId"))
    .join(products_indexed, "productId")
    .filter(col("primary_category").isNotNull())
    .filter(col("primary_category") != "")
    .groupBy("primary_category")
    .agg(count("*").alias("recommendation_count"))
    .orderBy(desc("recommendation_count"))
    .limit(10)
    .toPandas()
)

# カテゴリ情報を表示（デバッグ用）
print(f"\n=== カテゴリ分布 ===")
print(rec_category_dist)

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
        '推薦製品のカテゴリ分布トップ10',
        '推薦製品のブランド分布トップ10'
    ),
    specs=[[{"type": "bar"}, {"type": "bar"}]]
)

# 1. カテゴリ分布
fig.add_trace(
    go.Bar(
        y=rec_category_dist['primary_category'][::-1],
        x=rec_category_dist['recommendation_count'][::-1],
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
# MAGIC ## 8. 類似製品の検索
# MAGIC
# MAGIC 特定の製品に類似した製品を見つけます。

# COMMAND ----------

from pyspark.sql.functions import col, explode, lit, udf, desc
from pyspark.sql.types import DoubleType
import numpy as np

# ALSモデルから製品の潜在因子を取得
item_factors = model.itemFactors

# 人気製品のIDを1つ取得（例として最もレビュー数が多い製品）
popular_product = (
    ratings.groupBy("productId")
    .agg(count("*").alias("count"))
    .orderBy(desc("count"))
    .limit(1)
    .select("productId")
    .collect()[0][0]
)

# その製品の潜在因子を取得
target_factor = item_factors.filter(col("id") == popular_product).select("features").collect()[0][0]

# コサイン類似度を計算する関数
def cosine_similarity(features):
    if features is None:
        return 0.0
    dot_product = float(np.dot(target_factor, features))
    norm_a = float(np.linalg.norm(target_factor))
    norm_b = float(np.linalg.norm(features))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot_product / (norm_a * norm_b)

# UDFとして登録
cosine_similarity_udf = udf(cosine_similarity, DoubleType())

# 全製品に対して類似度を計算
similar_products = (
    item_factors
    .filter(col("id") != popular_product)
    .withColumn("similarity", cosine_similarity_udf(col("features")))
    .orderBy(desc("similarity"))
    .limit(10)
    .select(col("id").alias("productId"), "similarity")
    .join(products_indexed, "productId")
    .select("product_name", "brand_name", "price_usd", "similarity")
)

# ターゲット製品の情報を取得
target_info = products_indexed.filter(col("productId") == popular_product).select("product_name", "brand_name").collect()[0]

print(f"=== '{target_info['product_name']}' ({target_info['brand_name']}) に類似した製品 ===")
display(similar_products)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9. 特定のユーザーへの推薦（インタラクティブ）

# COMMAND ----------

def get_recommendations_for_user(user_id, num_recommendations=10):
    """
    指定したユーザーに対して、まだレビューしていない製品から推薦を生成
    """
    # ユーザーが既にレビューした製品を取得
    user_reviewed_products = ratings.filter(col("userId") == user_id).select("productId")

    # ユーザーがレビューしていない製品を取得
    unreviewed_products = products_indexed.join(user_reviewed_products, "productId", "left_anti")

    # ユーザーIDを追加
    from pyspark.sql.functions import lit
    user_unreviewed = unreviewed_products.select(
        lit(user_id).alias("userId"),
        col("productId")
    )

    # 予測
    recommendations = model.transform(user_unreviewed)

    # トップN件を取得（予測値を1-5にクリップ）
    top_recs = (
        recommendations
        .withColumn("prediction",
                    least(greatest(col("prediction"), lit(1.0)), lit(5.0)))
        .orderBy(desc("prediction"))
        .limit(num_recommendations)
        .join(products_indexed, "productId")
        .select("product_name", "brand_name", "price_usd", "primary_category", "prediction")
    )

    return top_recs

# 存在するユーザーへの推薦を生成
sample_user_for_demo = training.select("userId").distinct().collect()[2][0]  # 3番目のユーザー
print(f"=== ユーザー{sample_user_for_demo}への推薦製品 ===")
user_demo_recs = get_recommendations_for_user(sample_user_for_demo, 10)
display(user_demo_recs)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 10. MLflowでのモデル管理
# MAGIC
# MAGIC **モデルは既にMLflowに保存されています！**
# MAGIC
# MAGIC ### MLflowでの確認方法
# MAGIC
# MAGIC 1. 左サイドバーの「Experiments」をクリック
# MAGIC 2. 実験名: `/Users/takaaki.yayoi@databricks.com/20251104_simple_als/sephora_recommender_experiment`
# MAGIC 3. 各Runをクリックすると以下が確認できます：
# MAGIC    - **Parameters**: maxIter, regParam, rank など
# MAGIC    - **Metrics**: RMSE, MAE
# MAGIC    - **Artifacts**: 保存されたモデル

# COMMAND ----------

print("モデルはMLflowに保存されています。")
print("Experimentsページから確認・ロードできます。")

# COMMAND ----------

# MAGIC %md
# MAGIC ## まとめ
# MAGIC
# MAGIC このノートブックでは、以下を実施しました:
# MAGIC
# MAGIC 1. **データ準備**: Sephoraデータセット（110万レビュー、8,500製品）の読み込み
# MAGIC 2. **探索的分析**: カテゴリ、ブランド、価格帯の分析
# MAGIC 3. **モデリング**: ALSアルゴリズムを使用した製品レコメンダーの構築
# MAGIC 4. **評価**: RMSE・MAEによるモデル性能の評価
# MAGIC 5. **推薦生成**: ユーザーへの製品推薦と類似製品の検索
# MAGIC 6. **MLflow統合**: 実験管理とモデルの自動記録
# MAGIC 7. **可視化**: Plotlyによる多角的な分析
# MAGIC
# MAGIC ### 次のステップ
# MAGIC 1. **ハイパーパラメータチューニング**: グリッドサーチで精度向上
# MAGIC 2. **Unity Catalogモデル登録**: モデルのバージョン管理
# MAGIC 3. **コンテンツベースフィルタリング**: 製品属性を活用
# MAGIC 4. **ユーザー属性活用**: 肌タイプ、髪色などを考慮
# MAGIC 5. **Model Serving**: リアルタイム推薦APIの構築
# MAGIC 6. **A/Bテスト**: 推薦アルゴリズムの効果測定

# COMMAND ----------
