"""
Phase 2 - Dedicated Feature Engineering (PySpark DataFrames & Window Functions)
Reads cleaned Parquet datasets from HDFS and engineers:
  1. Enriched Transaction Features (temporal, basket-level, product-level joins, log transforms)
  2. Product-Level Feature Table (product_features)
  3. ML-Ready Customer Feature Table (customer_features: RFM quintiles via ntile(5),
     inter-purchase interval via lag() Window, tenure, Q4 share, cancellation rate join,
     and Phase 4 MLlib target labels).
Writes all feature tables to HDFS /bigdata_project/processed/parquet/, generates a feature
distribution chart, and saves reports/phase2_feature_engineering_audit.json.
"""

import json
import os
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from pyspark.sql import SparkSession, Window, functions as F

HDFS_NAMENODE = os.environ.get("HDFS_NAMENODE_URL", "hdfs://namenode:9000")
HDFS_PROCESSED = f"{HDFS_NAMENODE}/bigdata_project/processed/parquet"
HDFS_REPORTS_VIZ = f"{HDFS_NAMENODE}/bigdata_project/reports/visualizations"

AUDIT_JSON = "/home/jovyan/work/reports/phase2_feature_engineering_audit.json"
FIG_PATH = "/home/jovyan/work/reports/figures/10_feature_engineering_rfm_distributions.png"

sns.set_theme(style="whitegrid", context="notebook")


def build_spark() -> SparkSession:
    spark = (
        SparkSession.builder
        .appName("Phase2_Dedicated_FeatureEngineering")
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
    audit = {"pipeline": "Phase 2 - Dedicated Feature Engineering"}

    try:
        df_clean = spark.read.parquet(f"{HDFS_PROCESSED}/transactions_clean").cache()
        df_all = spark.read.parquet(f"{HDFS_PROCESSED}/transactions_all_tagged").cache()
        base_rows = df_clean.count()
        print(f"[1] Loaded transactions_clean: {base_rows:,} rows")

        # ------------------------------------------------------------------
        # A. Transaction-Level Temporal, Price-Tier & Log Features
        # ------------------------------------------------------------------
        df_tx = (
            df_clean
            .withColumn("IsWeekend", F.col("DayOfWeek").isin([1, 7]).cast("int"))
            .withColumn(
                "TimeOfDay",
                F.when(F.col("Hour") < 12, "Morning")
                 .when(F.col("Hour") < 17, "Afternoon")
                 .otherwise("Evening")
            )
            .withColumn(
                "Season",
                F.when(F.col("Month").isin([12, 1, 2]), "Winter")
                 .when(F.col("Month").isin([3, 4, 5]), "Spring")
                 .when(F.col("Month").isin([6, 7, 8]), "Summer")
                 .otherwise("Autumn")
            )
            .withColumn(
                "UnitPriceTier",
                F.when(F.col("Price") < 2.0, "Budget (<£2)")
                 .when(F.col("Price") < 5.0, "Standard (£2-£5)")
                 .when(F.col("Price") < 15.0, "Mid-Tier (£5-£15)")
                 .otherwise("Premium (£15+)")
            )
            .withColumn("LogTotalAmount", F.round(F.log1p(F.col("TotalAmount")), 4))
            .withColumn("LogQuantity", F.round(F.log1p(F.col("Quantity")), 4))
        )

        # ------------------------------------------------------------------
        # B. Basket (Invoice)-Level Features + Join onto Transactions
        # ------------------------------------------------------------------
        basket_df = (
            df_tx
            .groupBy("Invoice")
            .agg(
                F.countDistinct("StockCode").alias("BasketDistinctSKUs"),
                F.sum("Quantity").alias("BasketTotalUnits"),
                F.round(F.sum("TotalAmount"), 2).alias("BasketTotalValue"),
            )
        )

        # ------------------------------------------------------------------
        # C. Product-Level Feature Table + Join onto Transactions
        # ------------------------------------------------------------------
        product_features = (
            df_tx
            .groupBy("StockCode")
            .agg(
                F.first("Description").alias("Description"),
                F.sum("Quantity").alias("ProductTotalUnits"),
                F.round(F.sum("TotalAmount"), 2).alias("ProductTotalRevenue"),
                F.countDistinct("Invoice").alias("ProductOrderCount"),
                F.countDistinct("CustomerID").alias("ProductUniqueCustomers"),
                F.round(F.avg("Price"), 2).alias("ProductAvgPrice"),
                F.round(F.stddev("Price"), 2).alias("ProductPriceStdDev"),
                F.round(F.avg("Quantity"), 2).alias("ProductAvgQtyPerLine"),
            )
            .fillna({"ProductPriceStdDev": 0.0})
        )

        df_tx_featured = (
            df_tx
            .join(basket_df, on="Invoice", how="left")
            .withColumn(
                "ItemShareOfBasket",
                F.round(F.col("TotalAmount") / F.col("BasketTotalValue"), 4)
            )
            .join(
                product_features.select("StockCode", "ProductAvgPrice", "ProductOrderCount"),
                on="StockCode",
                how="left",
            )
            .withColumn(
                "PriceDeviationFromProductAvg",
                F.round(F.col("Price") - F.col("ProductAvgPrice"), 2)
            )
        )

        # ------------------------------------------------------------------
        # D. Customer-Level ML-Ready Feature Table (Window Functions + Joins)
        # ------------------------------------------------------------------
        max_date = df_tx.agg(F.max("InvoiceDateOnly")).collect()[0][0]
        reg_tx = df_tx_featured.filter(~F.col("is_guest_customer"))

        # D1. Inter-purchase interval per customer using PySpark Window + lag()
        cust_orders = (
            reg_tx
            .select("CustomerID", "Invoice", "InvoiceDateOnly", "BasketTotalValue", "BasketDistinctSKUs")
            .dropDuplicates(["CustomerID", "Invoice"])
        )
        w_cust_date = Window.partitionBy("CustomerID").orderBy("InvoiceDateOnly", "Invoice")
        cust_intervals = (
            cust_orders
            .withColumn("PrevOrderDate", F.lag("InvoiceDateOnly").over(w_cust_date))
            .withColumn("DaysSincePrevOrder", F.datediff("InvoiceDateOnly", "PrevOrderDate"))
            .groupBy("CustomerID")
            .agg(
                F.round(F.avg("DaysSincePrevOrder"), 2).alias("AvgDaysBetweenOrders"),
                F.round(F.avg("BasketDistinctSKUs"), 2).alias("AvgBasketSKUs"),
            )
            .fillna({"AvgDaysBetweenOrders": -1.0})
        )

        # D2. Customer cancellation history joined from transactions_all_tagged
        cust_cancels = (
            df_all
            .filter(F.col("CustomerID").isNotNull())
            .groupBy("CustomerID")
            .agg(
                F.countDistinct("Invoice").alias("AllDistinctInvoices"),
                F.countDistinct(F.when(F.col("is_cancelled"), F.col("Invoice"))).alias("CancelledInvoices"),
            )
            .withColumn(
                "CustomerCancelRate",
                F.round(F.col("CancelledInvoices") / F.col("AllDistinctInvoices"), 4)
            )
            .select("CustomerID", "CancelledInvoices", "CustomerCancelRate")
        )

        # D3. Core behavioral & RFM aggregations
        cust_base = (
            reg_tx
            .groupBy("CustomerID")
            .agg(
                F.datediff(F.lit(max_date), F.max("InvoiceDateOnly")).alias("Recency"),
                F.countDistinct("Invoice").alias("Frequency"),
                F.round(F.sum("TotalAmount"), 2).alias("Monetary"),
                F.sum("Quantity").alias("TotalItems"),
                F.countDistinct("StockCode").alias("UniqueProductsBought"),
                F.countDistinct("YearMonth").alias("ActiveMonthsCount"),
                F.datediff(F.max("InvoiceDateOnly"), F.min("InvoiceDateOnly")).alias("CustomerTenureDays"),
                F.round(F.avg("Hour"), 1).alias("AvgPurchaseHour"),
                F.round(
                    F.sum(F.when(F.col("Month").isin([10, 11, 12]), F.col("TotalAmount")).otherwise(0.0))
                    / F.sum("TotalAmount"),
                    4,
                ).alias("Q4RevenueShare"),
                F.first("Country").alias("PrimaryCountry"),
                F.max(F.when(F.col("Country") == "United Kingdom", 1).otherwise(0)).alias("IsUKCustomer"),
                F.sum(F.col("is_outlier").cast("int")).alias("BulkOutlierLines"),
            )
            .withColumn("CustomerAOV", F.round(F.col("Monetary") / F.col("Frequency"), 2))
            .withColumn("LogMonetary", F.round(F.log1p(F.col("Monetary")), 4))
            .withColumn("LogFrequency", F.round(F.log1p(F.col("Frequency")), 4))
        )

        # D4. RFM Quintile Scoring via ntile(5) Window Functions
        w_r = Window.orderBy(F.desc("Recency"))   # Lower recency (more recent) -> higher score 5
        w_f = Window.orderBy(F.asc("Frequency"))
        w_m = Window.orderBy(F.asc("Monetary"))

        cust_scored = (
            cust_base
            .join(cust_intervals, on="CustomerID", how="left")
            .join(cust_cancels, on="CustomerID", how="left")
            .fillna({"CancelledInvoices": 0, "CustomerCancelRate": 0.0, "AvgDaysBetweenOrders": -1.0})
            .withColumn("R_Score", F.ntile(5).over(w_r))
            .withColumn("F_Score", F.ntile(5).over(w_f))
            .withColumn("M_Score", F.ntile(5).over(w_m))
            .withColumn("RFM_TotalScore", F.col("R_Score") + F.col("F_Score") + F.col("M_Score"))
            .withColumn(
                "RFM_Segment",
                F.when((F.col("R_Score") >= 4) & (F.col("F_Score") >= 4) & (F.col("M_Score") >= 4), "Champions")
                 .when((F.col("F_Score") >= 4) & (F.col("M_Score") >= 3), "Loyal Customers")
                 .when((F.col("R_Score") >= 4) & (F.col("F_Score") <= 3), "Recent / Potential Loyalists")
                 .when((F.col("R_Score") <= 2) & (F.col("F_Score") >= 3), "At Risk")
                 .otherwise("Hibernating / Low Activity")
            )
        )

        # D5. Phase 4 MLlib Target Labels
        m_p75 = cust_scored.approxQuantile("Monetary", [0.75], 0.001)[0]
        customer_features = (
            cust_scored
            .withColumn("is_high_value", (F.col("Monetary") >= F.lit(m_p75)).cast("int"))
            .withColumn("is_churned_90d", (F.col("Recency") > 90).cast("int"))
        ).cache()

        # ------------------------------------------------------------------
        # E. Save Engineered Tables to HDFS
        # ------------------------------------------------------------------
        tx_out = f"{HDFS_PROCESSED}/transactions_featured"
        prod_out = f"{HDFS_PROCESSED}/product_features"
        cust_out = f"{HDFS_PROCESSED}/customer_features"

        df_tx_featured.coalesce(4).write.mode("overwrite").parquet(tx_out)
        product_features.coalesce(1).write.mode("overwrite").parquet(prod_out)
        customer_features.coalesce(1).write.mode("overwrite").parquet(cust_out)

        tx_cols = df_tx_featured.columns
        prod_count = product_features.count()
        cust_count = customer_features.count()
        print(f"[2] Saved transactions_featured ({len(tx_cols)} cols) -> {tx_out}")
        print(f"    Saved product_features ({prod_count:,} products, {len(product_features.columns)} cols) -> {prod_out}")
        print(f"    Saved customer_features ({cust_count:,} customers, {len(customer_features.columns)} cols) -> {cust_out}")

        # ------------------------------------------------------------------
        # F. Segment & Target Distribution Summary + Visualization
        # ------------------------------------------------------------------
        seg_pdf = (
            customer_features
            .groupBy("RFM_Segment")
            .agg(
                F.count("*").alias("customers"),
                F.round(F.sum("Monetary"), 2).alias("total_revenue"),
                F.round(F.avg("Recency"), 1).alias("avg_recency"),
                F.round(F.avg("Frequency"), 1).alias("avg_frequency"),
                F.round(F.avg("Monetary"), 2).alias("avg_monetary"),
                F.round(F.avg("CustomerCancelRate") * 100, 2).alias("avg_cancel_rate_pct"),
            )
            .orderBy(F.desc("total_revenue"))
            .toPandas()
        )

        target_stats = customer_features.agg(
            F.sum("is_high_value").alias("high_value_customers"),
            F.sum("is_churned_90d").alias("churned_90d_customers"),
            F.round(F.avg("is_churned_90d") * 100, 2).alias("churn_rate_90d_pct"),
            F.round(F.avg("CustomerTenureDays"), 1).alias("avg_tenure_days"),
            F.round(F.avg("Q4RevenueShare") * 100, 2).alias("avg_q4_share_pct"),
        ).collect()[0].asDict()

        # Plot 2x2 Feature Distribution Chart
        cf_pdf = customer_features.select("LogMonetary", "LogFrequency", "Recency", "RFM_TotalScore", "RFM_Segment").toPandas()
        fig, axes = plt.subplots(2, 2, figsize=(13, 9))
        sns.histplot(cf_pdf["LogMonetary"], bins=35, kde=True, color="#2b5c8f", ax=axes[0, 0])
        axes[0, 0].set_title("Distribution of Log(1 + Monetary Spend)")
        axes[0, 0].set_xlabel("Log(1 + £ Spend)")

        sns.histplot(cf_pdf["Recency"], bins=35, kde=True, color="#e67e22", ax=axes[0, 1])
        axes[0, 1].axvline(90, color="#c0392b", linestyle="--", linewidth=1.6, label="90-day Churn Threshold")
        axes[0, 1].set_title("Customer Recency Distribution (Days Since Last Order)")
        axes[0, 1].set_xlabel("Recency (Days)")
        axes[0, 1].legend()

        sns.histplot(cf_pdf["RFM_TotalScore"], bins=13, discrete=True, color="#16a085", ax=axes[1, 0])
        axes[1, 0].set_title("Composite RFM Score Distribution (Range: 3–15)")
        axes[1, 0].set_xlabel("RFM Total Score (R + F + M)")

        seg_plot = seg_pdf.sort_values("total_revenue", ascending=True)
        axes[1, 1].barh(seg_plot["RFM_Segment"], seg_plot["total_revenue"] / 1e6, color="#8e44ad")
        axes[1, 1].set_title("Revenue by Quintile-Based RFM Segment")
        axes[1, 1].set_xlabel("Total Revenue (£ Millions)")
        for idx, val in enumerate(seg_plot["total_revenue"]):
            axes[1, 1].text(val / 1e6 + 0.15, idx, f"£{val/1e6:.2f}M", va="center", fontsize=9)

        os.makedirs(os.path.dirname(FIG_PATH), exist_ok=True)
        fig.tight_layout()
        fig.savefig(FIG_PATH, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[3] Saved chart -> {FIG_PATH}")

        # Upload chart to HDFS
        jvm = spark._jvm
        fs = jvm.org.apache.hadoop.fs.FileSystem.get(spark._jsc.hadoopConfiguration())
        fs.copyFromLocalFile(
            False,
            True,
            jvm.org.apache.hadoop.fs.Path(FIG_PATH),
            jvm.org.apache.hadoop.fs.Path(f"{HDFS_REPORTS_VIZ}/10_feature_engineering_rfm_distributions.png"),
        )

        audit.update({
            "transactions_featured": {"rows": base_rows, "column_count": len(tx_cols), "columns": tx_cols},
            "product_features": {"rows": prod_count, "column_count": len(product_features.columns), "columns": product_features.columns},
            "customer_features": {"rows": cust_count, "column_count": len(customer_features.columns), "columns": customer_features.columns},
            "high_value_threshold_gbp_p75": round(float(m_p75), 2),
            "target_stats": {k: float(v) if isinstance(v, float) else int(v) for k, v in target_stats.items()},
            "rfm_segments": seg_pdf.to_dict(orient="records"),
            "elapsed_seconds": round(time.time() - t0, 2),
        })

        with open(AUDIT_JSON, "w", encoding="utf-8") as f:
            json.dump(audit, f, indent=2, default=float)
        print(f"[DONE] Saved audit -> {AUDIT_JSON} in {audit['elapsed_seconds']}s")
        print("RFM Segments:\n", seg_pdf.to_string(index=False))
        print("Target Stats:", audit["target_stats"])

    finally:
        spark.stop()
        print("SparkSession stopped cleanly.")


if __name__ == "__main__":
    main()
