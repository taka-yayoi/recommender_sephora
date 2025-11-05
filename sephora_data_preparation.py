# Databricks notebook source
# MAGIC %md
# MAGIC # Sephora データ準備 & Unity Catalogテーブル作成
# MAGIC
# MAGIC このノートブックでは、SephoraデータセットをUnity Catalog Volumeから読み込み、
# MAGIC クリーニング処理を行った後、Unity Catalogテーブルとして保存します。
# MAGIC
# MAGIC **データソース**: [Sephora Products and Skincare Reviews](https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews)
# MAGIC
# MAGIC **実行時間**: 約5-10分
# MAGIC
# MAGIC ---
# MAGIC
# MAGIC ## 推奨クラスタースペック
# MAGIC
# MAGIC ### 最小構成（開発・検証用）
# MAGIC - **ランタイム**: Databricks Runtime 14.3 LTS以降
# MAGIC - **ドライバー**: 4コア、16GB RAM (例: m5.xlarge)
# MAGIC - **ワーカー**: 2ノード、各4コア、16GB RAM (例: m5.xlarge)
# MAGIC
# MAGIC ---
# MAGIC
# MAGIC ## 作成されるテーブル
# MAGIC
# MAGIC 1. **`sephora.products`**: 製品マスターテーブル（製品情報）
# MAGIC 2. **`sephora.reviews`**: レビューテーブル（ユーザーレビュー情報）
# MAGIC 3. **`sephora.products_indexed`**: 製品情報（数値ID付き）
# MAGIC 4. **`sephora.ratings`**: 評価データ（ユーザーID、製品ID、評価スコア）
# MAGIC 5. **`sephora.user_mapping`**: ユーザーIDマッピングテーブル
# MAGIC 6. **`sephora.product_mapping`**: 製品IDマッピングテーブル
# MAGIC
# MAGIC これらのテーブルは、レコメンダーシステム、ダッシュボード、Genieで利用されます。

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. 環境設定

# COMMAND ----------

from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, IntegerType, StringType, DoubleType, LongType
from pyspark.sql.functions import col, count, avg, desc, row_number, expr, lit
from pyspark.sql.window import Window

# Unity Catalogの設定
CATALOG_NAME = "takaakiyayoi_catalog"
SCHEMA_NAME = "sephora"
VOLUME_NAME = "sephora"
VOLUME_PATH = f"/Volumes/{CATALOG_NAME}/{SCHEMA_NAME}/{VOLUME_NAME}"

# スキーマが存在しない場合は作成
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG_NAME}.{SCHEMA_NAME}")
print(f"✓ Schema: {CATALOG_NAME}.{SCHEMA_NAME}")

# Volumeが存在しない場合は作成（Managed Volume）
try:
    spark.sql(f"""
        CREATE VOLUME IF NOT EXISTS {CATALOG_NAME}.{SCHEMA_NAME}.{VOLUME_NAME}
        COMMENT 'Sephora dataset volume for product and review data'
    """)
    print(f"✓ Volume: {CATALOG_NAME}.{SCHEMA_NAME}.{VOLUME_NAME}")
except Exception as e:
    # 既に存在する場合
    print(f"⚠ Volume may already exist: {e}")
    print(f"  Expected path: {VOLUME_PATH}")

print(f"\n=== 設定完了 ===")
print(f"Catalog: {CATALOG_NAME}")
print(f"Schema: {SCHEMA_NAME}")
print(f"Volume: {VOLUME_NAME}")
print(f"Full Path: {VOLUME_PATH}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. データファイルのアップロード
# MAGIC
# MAGIC **重要**: 以下のCSVファイルをUnity Catalog Volumeにアップロードしてください。
# MAGIC
# MAGIC ### 必要なファイル
# MAGIC
# MAGIC 1. **product_info.csv** - 製品情報
# MAGIC 2. **reviews_0-250.csv** - レビューデータ (Part 1)
# MAGIC 3. **reviews_250-500.csv** - レビューデータ (Part 2)
# MAGIC 4. **reviews_500-750.csv** - レビューデータ (Part 3)
# MAGIC 5. **reviews_750-1250.csv** - レビューデータ (Part 4)
# MAGIC 6. **reviews_1250-end.csv** - レビューデータ (Part 5)
# MAGIC
# MAGIC ### アップロード方法
# MAGIC
# MAGIC #### オプション1: Databricks UIを使用
# MAGIC 1. 左サイドバーの「Catalog」をクリック
# MAGIC 2. `takaakiyayoi_catalog` → `sephora` → `Volumes` → `sephora` に移動
# MAGIC 3. 「Upload to this volume」ボタンをクリック
# MAGIC 4. 上記6つのCSVファイルをアップロード
# MAGIC
# MAGIC #### オプション2: Databricks CLIを使用
# MAGIC ```bash
# MAGIC databricks fs cp product_info.csv dbfs:/Volumes/takaakiyayoi_catalog/sephora/sephora/product_info.csv
# MAGIC databricks fs cp reviews_0-250.csv dbfs:/Volumes/takaakiyayoi_catalog/sephora/sephora/reviews_0-250.csv
# MAGIC databricks fs cp reviews_250-500.csv dbfs:/Volumes/takaakiyayoi_catalog/sephora/sephora/reviews_250-500.csv
# MAGIC databricks fs cp reviews_500-750.csv dbfs:/Volumes/takaakiyayoi_catalog/sephora/sephora/reviews_500-750.csv
# MAGIC databricks fs cp reviews_750-1250.csv dbfs:/Volumes/takaakiyayoi_catalog/sephora/sephora/reviews_750-1250.csv
# MAGIC databricks fs cp reviews_1250-end.csv dbfs:/Volumes/takaakiyayoi_catalog/sephora/sephora/reviews_1250-end.csv
# MAGIC ```
# MAGIC
# MAGIC #### オプション3: ノートブック内でアップロード
# MAGIC ローカルファイルがある場合は、以下のコードを使用できます：
# MAGIC ```python
# MAGIC # ローカルファイルパスを指定
# MAGIC local_files = [
# MAGIC     "/path/to/product_info.csv",
# MAGIC     "/path/to/reviews_0-250.csv",
# MAGIC     "/path/to/reviews_250-500.csv",
# MAGIC     "/path/to/reviews_500-750.csv",
# MAGIC     "/path/to/reviews_750-1250.csv",
# MAGIC     "/path/to/reviews_1250-end.csv"
# MAGIC ]
# MAGIC
# MAGIC for local_file in local_files:
# MAGIC     dbutils.fs.cp(f"file:{local_file}", f"{VOLUME_PATH}/{os.path.basename(local_file)}")
# MAGIC ```
# MAGIC
# MAGIC ### データソース
# MAGIC データセットは以下からダウンロードできます：
# MAGIC - **Kaggle**: [Sephora Products and Skincare Reviews](https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews)
# MAGIC
# MAGIC ---
# MAGIC
# MAGIC **アップロードが完了したら、次のセルに進んでください。**

# COMMAND ----------

# アップロードされたファイルを確認
print("=== Volume内のファイル確認 ===")
try:
    files = dbutils.fs.ls(VOLUME_PATH)
    print(f"Volume Path: {VOLUME_PATH}\n")

    required_files = [
        "product_info.csv",
        "reviews_0-250.csv",
        "reviews_250-500.csv",
        "reviews_500-750.csv",
        "reviews_750-1250.csv",
        "reviews_1250-end.csv"
    ]

    found_files = [f.name for f in files]

    for required_file in required_files:
        if required_file in found_files:
            print(f"✓ {required_file}")
        else:
            print(f"✗ {required_file} (見つかりません)")

    if all(rf in found_files for rf in required_files):
        print("\n✓ すべての必要なファイルが揃っています！")
    else:
        print("\n⚠ 一部のファイルが見つかりません。上記の手順に従ってアップロードしてください。")

except Exception as e:
    print(f"⚠ Volumeへのアクセスエラー: {e}")
    print("Volumeが存在しない、またはファイルがアップロードされていない可能性があります。")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. 製品情報の読み込みとクリーニング

# COMMAND ----------

print("製品情報を読み込み中...")

# 製品情報の読み込み
products_raw = spark.read.csv(
    f"{VOLUME_PATH}/product_info.csv",
    header=True,
    inferSchema=True,
    multiLine=True,
    escape='"',
    quote='"'
)

print(f"製品データ件数（raw）: {products_raw.count():,}")

# 必要なカラムのみ選択とクリーニング
products = products_raw.select(
    col("product_id").cast("string").alias("product_id"),
    col("product_name").cast("string").alias("product_name"),
    col("brand_name").cast("string").alias("brand_name"),
    col("price_usd").cast("double").alias("price_usd"),
    col("rating").cast("double").alias("product_avg_rating"),
    col("primary_category").cast("string").alias("primary_category"),
    col("secondary_category").cast("string").alias("secondary_category")
).filter(
    col("product_id").isNotNull()
)

print(f"製品データ件数（cleaned）: {products.count():,}")
display(products.limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. レビューデータの読み込みとクリーニング

# COMMAND ----------

print("レビューデータを読み込み中...")

# レビューファイルのリスト
reviews_files = [
    "reviews_0-250.csv",
    "reviews_250-500.csv",
    "reviews_500-750.csv",
    "reviews_750-1250.csv",
    "reviews_1250-end.csv"
]

# 全レビューファイルを読み込んで統合
reviews_raw = None
for file in reviews_files:
    df = spark.read.csv(
        f"{VOLUME_PATH}/{file}",
        header=True,
        inferSchema=True,
        multiLine=True,
        escape='"',
        quote='"'
    )
    if reviews_raw is None:
        reviews_raw = df
    else:
        reviews_raw = reviews_raw.union(df)

print(f"レビューデータ件数（raw）: {reviews_raw.count():,}")

# 必要なカラムのみ選択
reviews = reviews_raw.select(
    col("author_id").cast("string").alias("author_id"),
    col("product_id").cast("string").alias("product_id"),
    col("rating"),
    col("is_recommended").cast("boolean").alias("is_recommended"),
    col("review_text").cast("string").alias("review_text"),
    col("review_title").cast("string").alias("review_title"),
    col("skin_tone").cast("string").alias("skin_tone"),
    col("eye_color").cast("string").alias("eye_color"),
    col("skin_type").cast("string").alias("skin_type"),
    col("hair_color").cast("string").alias("hair_color")
)

# ratingカラムのデータ型を確認してから変換
reviews = reviews.withColumn(
    "rating",
    expr("try_cast(rating as double)")
)

print(f"レビューデータ件数（cleaned）: {reviews.count():,}")
display(reviews.limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. 評価データ（ratings）の作成

# COMMAND ----------

print("評価データを作成中...")

# 評価データの作成（NULL値や不正な値を除外）
reviews_clean = reviews.select(
    col("author_id").cast("string").alias("author_id"),
    col("product_id").cast("string").alias("product_id"),
    col("rating")
).filter(
    (col("author_id").isNotNull()) &
    (col("product_id").isNotNull()) &
    (col("rating").isNotNull()) &
    (col("rating") >= 1.0) &
    (col("rating") <= 5.0)
)

print(f"評価データ件数（cleaned）: {reviews_clean.count():,}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. ユーザーIDと製品IDのマッピング作成

# COMMAND ----------

print("ユーザーIDマッピングを作成中...")

# ユーザーID (author_id) のマッピング
user_window = Window.orderBy("author_id")
user_mapping = (
    reviews_clean.select("author_id")
    .distinct()
    .withColumn("userId", (row_number().over(user_window) - 1).cast("int"))
)

user_count = user_mapping.count()
print(f"ユニークユーザー数: {user_count:,}")
display(user_mapping.limit(5))

# COMMAND ----------

print("製品IDマッピングを作成中...")

# 製品ID (product_id) のマッピング
product_window = Window.orderBy("product_id")
product_mapping = (
    reviews_clean.select("product_id")
    .distinct()
    .withColumn("productId", (row_number().over(product_window) - 1).cast("int"))
)

product_count = product_mapping.count()
print(f"ユニーク製品数: {product_count:,}")
display(product_mapping.limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. ratingsテーブルの作成

# COMMAND ----------

print("ratingsテーブルを作成中...")

# マッピングを適用してratingsテーブルを作成
ratings = (
    reviews_clean
    .join(user_mapping, "author_id")
    .join(product_mapping, "product_id")
    .select("userId", "productId", "rating")
)

ratings_count = ratings.count()
print(f"評価データ件数: {ratings_count:,}")
print(f"ユニークユーザー数: {ratings.select('userId').distinct().count():,}")
print(f"ユニーク製品数: {ratings.select('productId').distinct().count():,}")
display(ratings.limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. products_indexedテーブルの作成

# COMMAND ----------

print("products_indexedテーブルを作成中...")

# 製品情報も数値IDでマッピング
products_indexed = products.join(
    product_mapping,
    products["product_id"] == product_mapping["product_id"],
    "inner"
).select(
    product_mapping["productId"],
    products["product_id"].alias("product_id_original"),
    products["product_name"],
    products["brand_name"],
    products["price_usd"],
    products["product_avg_rating"],
    products["primary_category"],
    products["secondary_category"]
)

products_indexed_count = products_indexed.count()
print(f"製品情報件数: {products_indexed_count:,}")
display(products_indexed.limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9. Unity Catalogテーブルへの保存

# COMMAND ----------

print("Unity Catalogテーブルに保存中...")

# 1. 製品マスターテーブル
products.write.mode("overwrite").saveAsTable(f"{CATALOG_NAME}.{SCHEMA_NAME}.products")
print(f"✓ {CATALOG_NAME}.{SCHEMA_NAME}.products テーブルを作成しました")

# 2. レビューテーブル
reviews.write.mode("overwrite").saveAsTable(f"{CATALOG_NAME}.{SCHEMA_NAME}.reviews")
print(f"✓ {CATALOG_NAME}.{SCHEMA_NAME}.reviews テーブルを作成しました")

# 3. 製品情報（数値ID付き）
products_indexed.write.mode("overwrite").saveAsTable(f"{CATALOG_NAME}.{SCHEMA_NAME}.products_indexed")
print(f"✓ {CATALOG_NAME}.{SCHEMA_NAME}.products_indexed テーブルを作成しました")

# 4. 評価データ
ratings.write.mode("overwrite").saveAsTable(f"{CATALOG_NAME}.{SCHEMA_NAME}.ratings")
print(f"✓ {CATALOG_NAME}.{SCHEMA_NAME}.ratings テーブルを作成しました")

# 5. ユーザーIDマッピング
user_mapping.write.mode("overwrite").saveAsTable(f"{CATALOG_NAME}.{SCHEMA_NAME}.user_mapping")
print(f"✓ {CATALOG_NAME}.{SCHEMA_NAME}.user_mapping テーブルを作成しました")

# 6. 製品IDマッピング
product_mapping.write.mode("overwrite").saveAsTable(f"{CATALOG_NAME}.{SCHEMA_NAME}.product_mapping")
print(f"✓ {CATALOG_NAME}.{SCHEMA_NAME}.product_mapping テーブルを作成しました")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 10. テーブルの確認

# COMMAND ----------

# テーブル一覧を表示
print(f"=== {CATALOG_NAME}.{SCHEMA_NAME} スキーマのテーブル一覧 ===")
display(spark.sql(f"SHOW TABLES IN {CATALOG_NAME}.{SCHEMA_NAME}"))

# COMMAND ----------

# 各テーブルのレコード数を確認
print("=== 各テーブルのレコード数 ===")
tables = ["products", "reviews", "products_indexed", "ratings", "user_mapping", "product_mapping"]

for table in tables:
    count = spark.table(f"{CATALOG_NAME}.{SCHEMA_NAME}.{table}").count()
    print(f"{table}: {count:,} 件")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 11. データ品質チェック

# COMMAND ----------

print("=== データ品質チェック ===")

# ratings テーブルの統計
ratings_table = spark.table(f"{CATALOG_NAME}.{SCHEMA_NAME}.ratings")
print(f"\n1. ratingsテーブル")
print(f"   - 総レコード数: {ratings_table.count():,}")
print(f"   - ユニークユーザー数: {ratings_table.select('userId').distinct().count():,}")
print(f"   - ユニーク製品数: {ratings_table.select('productId').distinct().count():,}")
print(f"   - 評価の平均: {ratings_table.agg({'rating': 'avg'}).collect()[0][0]:.2f}")
print(f"   - 評価の最小値: {ratings_table.agg({'rating': 'min'}).collect()[0][0]:.1f}")
print(f"   - 評価の最大値: {ratings_table.agg({'rating': 'max'}).collect()[0][0]:.1f}")

# products_indexed テーブルの統計
products_table = spark.table(f"{CATALOG_NAME}.{SCHEMA_NAME}.products_indexed")
print(f"\n2. products_indexedテーブル")
print(f"   - 総製品数: {products_table.count():,}")
print(f"   - NULL製品名: {products_table.filter(col('product_name').isNull()).count()} 件")
print(f"   - NULLブランド名: {products_table.filter(col('brand_name').isNull()).count()} 件")
print(f"   - ユニークブランド数: {products_table.select('brand_name').distinct().count():,}")
print(f"   - ユニークカテゴリ数: {products_table.select('primary_category').distinct().count():,}")

# reviews テーブルの統計
reviews_table = spark.table(f"{CATALOG_NAME}.{SCHEMA_NAME}.reviews")
print(f"\n3. reviewsテーブル")
print(f"   - 総レビュー数: {reviews_table.count():,}")
print(f"   - レビューテキストあり: {reviews_table.filter(col('review_text').isNotNull()).count():,} 件")
print(f"   - 推薦あり: {reviews_table.filter(col('is_recommended') == True).count():,} 件")

print("\n✓ データ品質チェック完了")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 完了
# MAGIC
# MAGIC Unity Catalogテーブルの作成が完了しました！
# MAGIC
# MAGIC ### 次のステップ
# MAGIC 1. **レコメンダーシステムのノートブック**: ALSモデルのトレーニングと推薦生成
# MAGIC 2. **ダッシュボード作成**: Databricks SQLでの可視化
# MAGIC 3. **Genie**: 自然言語でのデータ分析
# MAGIC
# MAGIC ### 作成されたテーブル
# MAGIC - `takaakiyayoi_catalog.sephora.products`: 製品マスターテーブル
# MAGIC - `takaakiyayoi_catalog.sephora.reviews`: レビューテーブル
# MAGIC - `takaakiyayoi_catalog.sephora.products_indexed`: 製品情報（数値ID付き）
# MAGIC - `takaakiyayoi_catalog.sephora.ratings`: 評価データ
# MAGIC - `takaakiyayoi_catalog.sephora.user_mapping`: ユーザーIDマッピング
# MAGIC - `takaakiyayoi_catalog.sephora.product_mapping`: 製品IDマッピング

# COMMAND ----------
