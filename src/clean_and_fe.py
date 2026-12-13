"""
Phase 2 - Stage 2 & 3: Data Cleaning, Preprocessing, Outlier Detection & Feature Engineering
Reads raw CSV from HDFS, performs full PySpark DataFrame cleaning, logs a complete
before/after data quality audit, engineers temporal + RFM features using PySpark Joins,
and writes processed Parquet and CSV outputs back to HDFS.
"""

import json
import os
import time
from pyspark.sql import SparkSession, functions as F, types as T

HDFS_NAMENODE = os.environ.get("HDFS_NAMENODE_URL", "hdfs://namenode:9000")
HDFS_RAW_CSV = f"{HDFS_NAMENODE}/bigdata_project/raw/online_retail_II.csv"
HDFS_PROCESSED_BASE = f"{HDFS_NAMENODE}/bigdata_project/processed"
AUDIT_JSON_PATH = "/home/jovyan/work/reports/phase2_cleaning_audit.json"

NON_PRODUCT_CODES = [
    "POST", "D", "DOT", "M", "MANUAL", "BANK CHARGES", "PADS",
    "C2", "CRUK", "S", "B", "AMAZONFEE", "DCGSSBOY", "DCGSSGIRL",
    "SP1002", "M", "ADJUST", "ADJUST2", "TEST001", "TEST002",
]


def build_spark() -> SparkSession:
    spark = (
        SparkSession.builder
        .appName("Phase2_Cleaning_and_FeatureEngineering")
        .config("spark.hadoop.fs.defaultFS", HDFS_NAMENODE)
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.sql.parquet.compression.codec", "snappy")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def main():
    t0 = time.time()
    spark = build_spark()
    audit = {"pipeline": "Phase 2 - Cleaning & Feature Engineering", "steps": {}}

    try:
        # ------------------------------------------------------------------
        # 1. Load raw CSV from HDFS with explicit schema
        # ------------------------------------------------------------------
        schema = T.StructType([
            T.StructField("Invoice", T.StringType(), True),
            T.StructField("StockCode", T.StringType(), True),
            T.StructField("Description", T.StringType(), True),
            T.StructField("Quantity", T.IntegerType(), True),
            T.StructField("InvoiceDate", T.TimestampType(), True),
            T.StructField("Price", T.DoubleType(), True),
            T.StructField("Customer ID", T.StringType(), True),
            T.StructField("Country", T.StringType(), True),
        ])

        raw_df = (
            spark.read
            .option("header", "true")
            .option("quote", '"')
            .option("escape", '"')
            .option("timestampFormat", "yyyy-MM-dd HH:mm:ss")
            .schema(schema)
            .csv(HDFS_RAW_CSV)
            .withColumnRenamed("Customer ID", "CustomerID")
        )

        raw_count = raw_df.count()
        print(f"[1] Loaded raw dataset from HDFS: {raw_count:,} rows")

        # Null counts before cleaning
        null_counts_raw = {}
        null_exprs = [
            F.sum(F.when(F.col(c).isNull() | (F.trim(F.col(c).cast("string")) == ""), 1).otherwise(0)).alias(c)
            for c in raw_df.columns
        ]
        null_row = raw_df.agg(*null_exprs).collect()[0].asDict()
        null_counts_raw = {k: int(v) for k, v in null_row.items()}

        date_bounds = raw_df.agg(
            F.min("InvoiceDate").alias("min_date"),
            F.max("InvoiceDate").alias("max_date"),
        ).collect()[0]

        audit["raw"] = {
            "row_count": raw_count,
            "null_counts": null_counts_raw,
            "min_date": str(date_bounds["min_date"]),
            "max_date": str(date_bounds["max_date"]),
        }
        print(f"    Raw null counts: {null_counts_raw}")
        print(f"    Date range: {date_bounds['min_date']} -> {date_bounds['max_date']}")

        # ------------------------------------------------------------------
        # 2. String standardization & type cleanup
        # ------------------------------------------------------------------
        std_df = (
            raw_df
            .withColumn("Invoice", F.when(F.trim(F.col("Invoice")) == "", None).otherwise(F.trim(F.col("Invoice"))))
            .withColumn("StockCode", F.when(F.trim(F.col("StockCode")) == "", None).otherwise(F.upper(F.trim(F.col("StockCode")))))
            .withColumn(
                "Description",
                F.when(F.trim(F.col("Description")) == "", None)
                 .otherwise(F.regexp_replace(F.trim(F.col("Description")), r"\s+", " "))
            )
            .withColumn(
                "CustomerID",
                F.when(F.trim(F.col("CustomerID")) == "", None)
                 .otherwise(F.regexp_replace(F.trim(F.col("CustomerID")), r"\.0$", ""))
            )
            .withColumn("Country", F.when(F.trim(F.col("Country")) == "", None).otherwise(F.trim(F.col("Country"))))
            # Standardize known country abbreviations for consistency
            .withColumn(
                "Country",
                F.when(F.col("Country") == "EIRE", "Ireland")
                 .when(F.col("Country") == "RSA", "South Africa")
                 .when(F.col("Country") == "USA", "United States")
                 .otherwise(F.col("Country"))
            )
        )

        # ------------------------------------------------------------------
        # 3. Exact deduplication
        # ------------------------------------------------------------------
        dedup_df = std_df.dropDuplicates()
        dedup_count = dedup_df.count()
        duplicates_removed = raw_count - dedup_count
        audit["steps"]["deduplication"] = {
            "rows_before": raw_count,
            "duplicates_removed": duplicates_removed,
            "rows_after": dedup_count,
        }
        print(f"[2] Deduplication: removed {duplicates_removed:,} exact duplicates -> {dedup_count:,} rows")

        # ------------------------------------------------------------------
        # 4. Tag data quality flags on full deduplicated dataset
        #    (Preserved in transactions_all_tagged for Cancellation analysis Q6)
        # ------------------------------------------------------------------
        tagged_df = (
            dedup_df
            .withColumn("is_cancelled", F.upper(F.col("Invoice")).startswith("C"))
            .withColumn("is_guest_customer", F.col("CustomerID").isNull())
            .withColumn("is_missing_description", F.col("Description").isNull())
            .withColumn("is_invalid_price", F.col("Price").isNull() | (F.col("Price") <= 0))
            .withColumn("is_non_positive_qty", F.col("Quantity").isNull() | (F.col("Quantity") <= 0))
            .withColumn(
                "is_non_product_code",
                F.col("StockCode").isin(NON_PRODUCT_CODES)
                | F.col("StockCode").rlike(r"^(ADJUST|TEST|GIFT_)")
            )
            .withColumn("TotalAmount", F.round(F.col("Quantity") * F.col("Price"), 2))
            .withColumn("Year", F.year("InvoiceDate"))
            .withColumn("Month", F.month("InvoiceDate"))
            .withColumn("YearMonth", F.date_format("InvoiceDate", "yyyy-MM"))
        )

        flag_stats = tagged_df.agg(
            F.sum(F.col("is_cancelled").cast("int")).alias("cancelled_rows"),
            F.sum(F.col("is_guest_customer").cast("int")).alias("guest_customer_rows"),
            F.sum(F.col("is_missing_description").cast("int")).alias("missing_description_rows"),
            F.sum(F.col("is_invalid_price").cast("int")).alias("invalid_price_rows"),
            F.sum(F.col("is_non_positive_qty").cast("int")).alias("non_positive_qty_rows"),
            F.sum(F.col("is_non_product_code").cast("int")).alias("non_product_code_rows"),
            F.countDistinct("Invoice").alias("total_distinct_invoices"),
            F.countDistinct(F.when(F.col("is_cancelled"), F.col("Invoice"))).alias("cancelled_distinct_invoices"),
        ).collect()[0].asDict()
        flag_stats = {k: int(v) for k, v in flag_stats.items()}
        audit["steps"]["quality_flags"] = flag_stats
        print(f"[3] Quality flags on deduplicated data: {flag_stats}")

        # Write full tagged dataset to HDFS (for Q6 cancellation analysis)
        tagged_path = f"{HDFS_PROCESSED_BASE}/parquet/transactions_all_tagged"
        tagged_df.coalesce(4).write.mode("overwrite").parquet(tagged_path)
        print(f"    Saved tagged dataset -> {tagged_path}")

        # ------------------------------------------------------------------
        # 5. Filter to clean completed product sales
        # ------------------------------------------------------------------
        step_counts = {}
        df_c = tagged_df.filter(~F.col("is_cancelled"))
        step_counts["after_removing_cancelled"] = df_c.count()

        df_c = df_c.filter(~F.col("is_non_positive_qty"))
        step_counts["after_removing_non_positive_qty"] = df_c.count()

        df_c = df_c.filter(~F.col("is_invalid_price"))
        step_counts["after_removing_invalid_price"] = df_c.count()

        df_c = df_c.filter(~F.col("is_non_product_code"))
        step_counts["after_removing_non_product_codes"] = df_c.count()

        df_c = df_c.filter(~F.col("is_missing_description"))
        step_counts["after_removing_missing_description"] = df_c.count()

        clean_count = step_counts["after_removing_missing_description"]
        audit["steps"]["filtering"] = step_counts
        print(f"[4] Filtering steps -> {step_counts}")

        # ------------------------------------------------------------------
        # 6. Outlier detection (IQR + 99.9th percentile via approxQuantile)
        #    Flagged rather than blindly deleted (wholesale bulk orders exist)
        # ------------------------------------------------------------------
        df_c = df_c.cache()
        qty_q = df_c.approxQuantile("Quantity", [0.25, 0.5, 0.75, 0.99, 0.999], 0.0001)
        price_q = df_c.approxQuantile("Price", [0.25, 0.5, 0.75, 0.99, 0.999], 0.0001)
        amt_q = df_c.approxQuantile("TotalAmount", [0.25, 0.5, 0.75, 0.99, 0.999], 0.0001)

        p999_qty, p999_price, p999_amt = qty_q[4], price_q[4], amt_q[4]
        iqr_qty = round(qty_q[2] - qty_q[0], 2)
        iqr_price = round(price_q[2] - price_q[0], 2)
        iqr_amt = round(amt_q[2] - amt_q[0], 2)
        df_c = (
            df_c
            .withColumn("is_qty_outlier", F.col("Quantity") > F.lit(p999_qty))
            .withColumn("is_price_outlier", F.col("Price") > F.lit(p999_price))
            .withColumn("is_amount_outlier", F.col("TotalAmount") > F.lit(p999_amt))
            .withColumn(
                "is_outlier",
                F.col("is_qty_outlier") | F.col("is_price_outlier") | F.col("is_amount_outlier")
            )
        )

        outlier_counts = df_c.agg(
            F.sum(F.col("is_qty_outlier").cast("int")).alias("qty_outliers"),
            F.sum(F.col("is_price_outlier").cast("int")).alias("price_outliers"),
            F.sum(F.col("is_amount_outlier").cast("int")).alias("amount_outliers"),
            F.sum(F.col("is_outlier").cast("int")).alias("any_outlier"),
        ).collect()[0].asDict()
        outlier_counts = {k: int(v) for k, v in outlier_counts.items()}

        audit["steps"]["outliers"] = {
            "method": "99.9th percentile flagging (relativeError=0.0001, preserved for wholesale integrity)",
            "thresholds": {
                "Quantity_p999": p999_qty,
                "Price_p999": p999_price,
                "TotalAmount_p999": p999_amt,
                "Quantity_IQR": iqr_qty,
                "Price_IQR": iqr_price,
                "TotalAmount_IQR": iqr_amt,
            },
            "counts": outlier_counts,
        }
        print(f"[5] Outliers flagged (p99.9 > qty={p999_qty}, price={p999_price}, amt={p999_amt}): {outlier_counts}")

        # ------------------------------------------------------------------
        # 7. Feature Engineering (Temporal + Customer RFM + Country Summary Joins)
        # ------------------------------------------------------------------
        df_fe = (
            df_c
            .withColumn("Quarter", F.quarter("InvoiceDate"))
            .withColumn("DayOfWeek", F.dayofweek("InvoiceDate"))
            .withColumn("DayName", F.date_format("InvoiceDate", "EEE"))
            .withColumn("Hour", F.hour("InvoiceDate"))
            .withColumn("InvoiceDateOnly", F.to_date("InvoiceDate"))
            .withColumn(
                "OrderSizeBucket",
                F.when(F.col("Quantity") <= 5, "Small (1-5)")
                 .when(F.col("Quantity") <= 20, "Medium (6-20)")
                 .when(F.col("Quantity") <= 100, "Large (21-100)")
                 .otherwise("Bulk (100+)")
            )
        )

        # Build Customer RFM table (registered customers only)
        max_date = df_fe.agg(F.max("InvoiceDateOnly")).collect()[0][0]
        customer_rfm = (
            df_fe
            .filter(~F.col("is_guest_customer"))
            .groupBy("CustomerID")
            .agg(
                F.datediff(F.lit(max_date), F.max("InvoiceDateOnly")).alias("Recency"),
                F.countDistinct("Invoice").alias("Frequency"),
                F.round(F.sum("TotalAmount"), 2).alias("Monetary"),
                F.sum("Quantity").alias("TotalItems"),
                F.count("*").alias("LineItemCount"),
                F.first("Country").alias("PrimaryCountry"),
            )
            .withColumn("CustomerAOV", F.round(F.col("Monetary") / F.col("Frequency"), 2))
            .withColumn(
                "CustomerSegment",
                F.when((F.col("Recency") <= 30) & (F.col("Frequency") >= 10) & (F.col("Monetary") >= 2000), "VIP")
                 .when((F.col("Recency") <= 90) & (F.col("Frequency") >= 5), "Loyal")
                 .when(F.col("Recency") <= 180, "Regular")
                 .otherwise("At Risk / Dormant")
            )
        )

        rfm_count = customer_rfm.count()
        print(f"[6] Engineered Customer RFM table: {rfm_count:,} distinct registered customers")

        # Country summary table for DataFrame Join
        country_summary = (
            df_fe
            .groupBy("Country")
            .agg(
                F.round(F.sum("TotalAmount"), 2).alias("CountryTotalRevenue"),
                F.countDistinct("Invoice").alias("CountryOrderCount"),
            )
        )

        # Join RFM segment & country context onto transactions_clean
        df_final = (
            df_fe
            .join(
                customer_rfm.select("CustomerID", "CustomerSegment", F.col("Monetary").alias("CustomerLifetimeSpend")),
                on="CustomerID",
                how="left",
            )
            .withColumn("CustomerSegment", F.coalesce(F.col("CustomerSegment"), F.lit("Guest")))
            .join(country_summary, on="Country", how="left")
        )

        # ------------------------------------------------------------------
        # 8. Write processed outputs to HDFS (Parquet + CSV for Phase 3 MapReduce)
        # ------------------------------------------------------------------
        parquet_clean_path = f"{HDFS_PROCESSED_BASE}/parquet/transactions_clean"
        parquet_rfm_path = f"{HDFS_PROCESSED_BASE}/parquet/customer_rfm"
        csv_clean_path = f"{HDFS_PROCESSED_BASE}/csv/transactions_clean"

        df_final.coalesce(4).write.mode("overwrite").parquet(parquet_clean_path)
        customer_rfm.coalesce(1).write.mode("overwrite").parquet(parquet_rfm_path)

        # Flat CSV for Phase 3 Hadoop MapReduce Streaming (core columns, no commas in Description)
        csv_export_df = df_final.select(
            "Invoice",
            "StockCode",
            F.regexp_replace(F.col("Description"), ",", " ").alias("Description"),
            "Quantity",
            F.date_format("InvoiceDate", "yyyy-MM-dd HH:mm:ss").alias("InvoiceDate"),
            "Price",
            F.coalesce(F.col("CustomerID"), F.lit("GUEST")).alias("CustomerID"),
            "Country",
            "TotalAmount",
            "Year",
            "Month",
            "YearMonth",
        )
        csv_export_df.coalesce(1).write.mode("overwrite").option("header", "true").csv(csv_clean_path)

        # Final summary metrics
        final_summary = df_final.agg(
            F.count("*").alias("clean_rows"),
            F.countDistinct("Invoice").alias("clean_invoices"),
            F.countDistinct("StockCode").alias("clean_products"),
            F.countDistinct("Country").alias("clean_countries"),
            F.round(F.sum("TotalAmount"), 2).alias("total_revenue"),
            F.sum(F.col("is_guest_customer").cast("int")).alias("guest_rows_retained"),
        ).collect()[0].asDict()

        audit["final"] = {
            "clean_rows": int(final_summary["clean_rows"]),
            "clean_invoices": int(final_summary["clean_invoices"]),
            "clean_products": int(final_summary["clean_products"]),
            "clean_countries": int(final_summary["clean_countries"]),
            "registered_customers": rfm_count,
            "guest_rows_retained": int(final_summary["guest_rows_retained"]),
            "total_revenue": float(final_summary["total_revenue"]),
            "retention_rate_pct": round(100.0 * final_summary["clean_rows"] / raw_count, 2),
            "elapsed_seconds": round(time.time() - t0, 2),
        }

        os.makedirs(os.path.dirname(AUDIT_JSON_PATH), exist_ok=True)
        with open(AUDIT_JSON_PATH, "w", encoding="utf-8") as f:
            json.dump(audit, f, indent=2)

        print(f"[7] Saved Parquet -> {parquet_clean_path}")
        print(f"    Saved RFM     -> {parquet_rfm_path}")
        print(f"    Saved CSV     -> {csv_clean_path}")
        print(f"    Saved Audit   -> {AUDIT_JSON_PATH}")
        print(f"Final summary: {json.dumps(audit['final'], indent=2)}")

    finally:
        spark.stop()
        print("SparkSession stopped cleanly.")


if __name__ == "__main__":
    main()
