"""
Phase 2 - Enriched EDA (PySpark DataFrames + Spark SQL) & Visualizations
Explores the newly engineered feature tables (transactions_featured, product_features,
customer_features) using both PySpark DataFrame API (pivot, join, corr, summary) and
Spark SQL Window functions (LAG MoM growth, ROW_NUMBER top products per country).
Saves aggregated tables to HDFS /bigdata_project/analytics/enriched_eda/,
generates 4 additional publication-ready charts (11..14) in reports/figures/ and HDFS,
and writes reports/phase2_eda_enriched_results.json.
"""

from decimal import Decimal
import json
import os
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from pyspark.sql import SparkSession, functions as F

HDFS_NAMENODE = os.environ.get("HDFS_NAMENODE_URL", "hdfs://namenode:9000")
HDFS_PROCESSED = f"{HDFS_NAMENODE}/bigdata_project/processed/parquet"
HDFS_ANALYTICS_ENRICHED = f"{HDFS_NAMENODE}/bigdata_project/analytics/enriched_eda"
HDFS_REPORTS_VIZ = f"{HDFS_NAMENODE}/bigdata_project/reports/visualizations"

FIG_DIR = "/home/jovyan/work/reports/figures"
RESULTS_JSON = "/home/jovyan/work/reports/phase2_eda_enriched_results.json"

sns.set_theme(style="whitegrid", context="notebook", palette="deep")
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
})


def build_spark() -> SparkSession:
    spark = (
        SparkSession.builder
        .appName("Phase2_Enriched_EDA_DataFrames_and_SparkSQL")
        .config("spark.hadoop.fs.defaultFS", HDFS_NAMENODE)
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def save_fig(fig, filename: str) -> str:
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, filename)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved figure -> {path}")
    return path


def upload_figures_to_hdfs(spark: SparkSession, filenames: list) -> None:
    jvm = spark._jvm
    fs = jvm.org.apache.hadoop.fs.FileSystem.get(spark._jsc.hadoopConfiguration())
    dst_dir = jvm.org.apache.hadoop.fs.Path(HDFS_REPORTS_VIZ)
    if not fs.exists(dst_dir):
        fs.mkdirs(dst_dir)
    for fname in filenames:
        src = jvm.org.apache.hadoop.fs.Path(os.path.join(FIG_DIR, fname))
        dst = jvm.org.apache.hadoop.fs.Path(f"{HDFS_REPORTS_VIZ}/{fname}")
        fs.copyFromLocalFile(False, True, src, dst)
    print(f"[HDFS] Uploaded {len(filenames)} new charts -> {HDFS_REPORTS_VIZ}")


def main():
    t0 = time.time()
    spark = build_spark()
    results = {}
    generated_figs = []

    try:
        df_tx = spark.read.parquet(f"{HDFS_PROCESSED}/transactions_featured").cache()
        df_cust = spark.read.parquet(f"{HDFS_PROCESSED}/customer_features").cache()
        df_prod = spark.read.parquet(f"{HDFS_PROCESSED}/product_features").cache()

        df_tx.createOrReplaceTempView("transactions_featured")
        df_cust.createOrReplaceTempView("customer_features")
        df_prod.createOrReplaceTempView("product_features")

        # ------------------------------------------------------------------
        # 1. PySpark DataFrame API: Customer Feature Correlation Matrix
        # ------------------------------------------------------------------
        corr_cols = [
            "Recency", "Frequency", "Monetary", "CustomerAOV",
            "CustomerTenureDays", "AvgBasketSKUs", "UniqueProductsBought",
            "Q4RevenueShare", "CustomerCancelRate",
        ]
        cust_corr_pdf = df_cust.select(corr_cols).toPandas().corr().round(3)
        results["customer_feature_correlations"] = cust_corr_pdf.to_dict()
        print("[1] Customer behavioral feature correlation matrix computed.")

        fig, ax = plt.subplots(figsize=(10.5, 8))
        mask = np.triu(np.ones_like(cust_corr_pdf, dtype=bool), k=1)
        sns.heatmap(
            cust_corr_pdf, mask=mask, annot=True, fmt=".2f",
            cmap="RdBu_r", center=0, vmin=-1, vmax=1,
            square=True, linewidths=0.5, ax=ax, cbar_kws={"shrink": 0.8}
        )
        ax.set_title("Customer Behavioral & RFM Feature Correlation Matrix (n = 5,852)")
        save_fig(fig, "11_feature_correlation_heatmap.png")
        generated_figs.append("11_feature_correlation_heatmap.png")

        # ------------------------------------------------------------------
        # 2. PySpark DataFrame API: Season x UnitPriceTier Pivot + TimeOfDay
        # ------------------------------------------------------------------
        season_order = ["Winter", "Spring", "Summer", "Autumn"]
        tier_order = ["Budget (<£2)", "Standard (£2-£5)", "Mid-Tier (£5-£15)", "Premium (£15+)"]

        pivot_df = (
            df_tx
            .groupBy("Season")
            .pivot("UnitPriceTier", tier_order)
            .agg(F.round(F.sum("TotalAmount"), 2))
        )
        pivot_df.coalesce(1).write.mode("overwrite").option("header", "true").csv(f"{HDFS_ANALYTICS_ENRICHED}/season_x_price_tier")
        pivot_pdf = pivot_df.toPandas().set_index("Season").reindex(season_order)
        results["season_x_price_tier_revenue"] = pivot_pdf.reset_index().to_dict(orient="records")

        tod_df = (
            df_tx
            .groupBy("TimeOfDay")
            .agg(
                F.countDistinct("Invoice").alias("order_count"),
                F.round(F.sum("TotalAmount"), 2).alias("total_revenue"),
                F.round(F.avg("TotalAmount"), 2).alias("avg_line_value"),
            )
        )
        tod_df.coalesce(1).write.mode("overwrite").option("header", "true").csv(f"{HDFS_ANALYTICS_ENRICHED}/time_of_day")
        tod_pdf = tod_df.toPandas().set_index("TimeOfDay").reindex(["Morning", "Afternoon", "Evening"]).reset_index()
        results["time_of_day_breakdown"] = tod_pdf.to_dict(orient="records")
        print("[2] Season x UnitPriceTier pivot and TimeOfDay aggregations complete.")

        fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
        sns.heatmap(pivot_pdf / 1e6, annot=True, fmt=".2f", cmap="YlGnBu", linewidths=0.5, ax=axes[0], cbar_kws={"label": "Revenue (£ Millions)"})
        axes[0].set_title("Revenue (£M) by Season × Unit Price Tier")
        axes[0].set_xlabel("Unit Price Tier")
        axes[0].set_ylabel("Season")

        colors_tod = ["#3498db", "#e67e22", "#34495e"]
        axes[1].bar(tod_pdf["TimeOfDay"], tod_pdf["total_revenue"] / 1e6, color=colors_tod)
        axes[1].set_title("Total Revenue by Time of Day")
        axes[1].set_ylabel("Total Revenue (£ Millions)")
        for idx, row in tod_pdf.iterrows():
            axes[1].text(idx, row["total_revenue"] / 1e6 + 0.25, f"£{row['total_revenue']/1e6:.2f}M\n({int(row['order_count']):,} orders)", ha="center", fontsize=9)
        save_fig(fig, "12_season_and_price_tier_analysis.png")
        generated_figs.append("12_season_and_price_tier_analysis.png")

        # ------------------------------------------------------------------
        # 3. Spark SQL Window Function: Month-over-Month Revenue Growth %
        #    + Guest vs Registered Customer Comparison
        # ------------------------------------------------------------------
        mom_df = spark.sql("""
            WITH monthly AS (
                SELECT YearMonth, ROUND(SUM(TotalAmount), 2) AS revenue, COUNT(DISTINCT Invoice) AS orders
                FROM transactions_featured
                GROUP BY YearMonth
            ),
            lagged AS (
                SELECT
                    YearMonth,
                    revenue,
                    orders,
                    LAG(revenue) OVER (ORDER BY YearMonth) AS prev_revenue
                FROM monthly
            )
            SELECT
                YearMonth,
                revenue,
                orders,
                ROUND(100.0 * (revenue - prev_revenue) / prev_revenue, 2) AS mom_growth_pct
            FROM lagged
            ORDER BY YearMonth
        """)
        mom_df.coalesce(1).write.mode("overwrite").option("header", "true").csv(f"{HDFS_ANALYTICS_ENRICHED}/mom_revenue_growth")
        mom_pdf = mom_df.toPandas()
        results["mom_revenue_growth"] = mom_pdf.to_dict(orient="records")

        guest_df = spark.sql("""
            SELECT
                CASE WHEN is_guest_customer THEN 'Guest (No CustomerID)' ELSE 'Registered Customer' END AS customer_type,
                COUNT(*) AS line_items,
                COUNT(DISTINCT Invoice) AS total_orders,
                ROUND(SUM(TotalAmount), 2) AS total_revenue,
                ROUND(100.0 * SUM(TotalAmount) / SUM(SUM(TotalAmount)) OVER (), 2) AS revenue_share_pct,
                ROUND(SUM(TotalAmount) / COUNT(DISTINCT Invoice), 2) AS avg_order_value
            FROM transactions_featured
            GROUP BY is_guest_customer
            ORDER BY total_revenue DESC
        """)
        guest_df.coalesce(1).write.mode("overwrite").option("header", "true").csv(f"{HDFS_ANALYTICS_ENRICHED}/guest_vs_registered")
        guest_pdf = guest_df.toPandas()
        results["guest_vs_registered"] = guest_pdf.to_dict(orient="records")
        print("[3] MoM growth (Spark SQL LAG) & Guest vs Registered analysis complete.")

        fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), gridspec_kw={"width_ratios": [1.7, 1]})
        mom_plot = mom_pdf.dropna(subset=["mom_growth_pct"]).copy()
        mom_plot = mom_plot[mom_plot["YearMonth"] != "2011-12"]  # exclude partial 9-day month
        bar_colors = ["#27ae60" if v >= 0 else "#c0392b" for v in mom_plot["mom_growth_pct"]]
        axes[0].bar(mom_plot["YearMonth"], mom_plot["mom_growth_pct"], color=bar_colors)
        axes[0].axhline(0, color="#2c3e50", linewidth=1)
        axes[0].set_title("Month-over-Month (MoM) Revenue Growth % (Full Months)")
        axes[0].set_ylabel("MoM Growth (%)")
        axes[0].tick_params(axis="x", rotation=45, labelsize=8.5)

        axes[1].bar(guest_pdf["customer_type"], guest_pdf["total_revenue"] / 1e6, color=["#2b5c8f", "#95a5a6"])
        axes[1].set_title("Revenue: Registered vs. Guest Checkout")
        axes[1].set_ylabel("Total Revenue (£ Millions)")
        for idx, row in guest_pdf.iterrows():
            axes[1].text(idx, row["total_revenue"] / 1e6 + 0.3, f"£{row['total_revenue']/1e6:.2f}M\n({row['revenue_share_pct']}%)\nAOV: £{row['avg_order_value']:.0f}", ha="center", fontsize=9)
        save_fig(fig, "13_mom_growth_and_guest_vs_registered.png")
        generated_figs.append("13_mom_growth_and_guest_vs_registered.png")

        # ------------------------------------------------------------------
        # 4. Spark SQL: Top-3 Products per Top-5 Countries (ROW_NUMBER Window)
        #    + Basket Size & Cancellation Rate by RFM Segment
        # ------------------------------------------------------------------
        top3_per_country_df = spark.sql("""
            WITH top_countries AS (
                SELECT Country FROM transactions_featured
                GROUP BY Country ORDER BY SUM(TotalAmount) DESC LIMIT 5
            ),
            prod_country AS (
                SELECT
                    t.Country,
                    t.StockCode,
                    FIRST(t.Description) AS Description,
                    ROUND(SUM(t.TotalAmount), 2) AS revenue,
                    SUM(t.Quantity) AS units
                FROM transactions_featured t
                INNER JOIN top_countries tc ON t.Country = tc.Country
                GROUP BY t.Country, t.StockCode
            ),
            ranked AS (
                SELECT *, ROW_NUMBER() OVER (PARTITION BY Country ORDER BY revenue DESC) AS rnk
                FROM prod_country
            )
            SELECT Country, rnk, StockCode, Description, revenue, units
            FROM ranked
            WHERE rnk <= 3
            ORDER BY Country, rnk
        """)
        top3_per_country_df.coalesce(1).write.mode("overwrite").option("header", "true").csv(f"{HDFS_ANALYTICS_ENRICHED}/top3_products_per_top5_countries")
        results["top3_products_per_top5_countries"] = top3_per_country_df.toPandas().to_dict(orient="records")

        basket_pdf = (
            df_tx.select("Invoice", "BasketDistinctSKUs", "BasketTotalValue")
            .dropDuplicates(["Invoice"])
            .filter(F.col("BasketDistinctSKUs") <= 100)
            .toPandas()
        )
        seg_metrics_pdf = spark.sql("""
            SELECT
                RFM_Segment,
                COUNT(*) AS customers,
                ROUND(AVG(CustomerAOV), 2) AS avg_aov,
                ROUND(AVG(AvgBasketSKUs), 1) AS avg_basket_skus,
                ROUND(AVG(CustomerCancelRate) * 100, 2) AS avg_cancel_rate_pct
            FROM customer_features
            GROUP BY RFM_Segment
            ORDER BY avg_aov DESC
        """).toPandas()
        results["rfm_segment_behavior"] = seg_metrics_pdf.to_dict(orient="records")
        print("[4] Top-3 products per country (ROW_NUMBER) & Basket/Segment behavior complete.")

        fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
        sns.histplot(basket_pdf["BasketDistinctSKUs"], bins=35, kde=True, color="#16a085", ax=axes[0])
        med_sku = basket_pdf["BasketDistinctSKUs"].median()
        axes[0].axvline(med_sku, color="#c0392b", linestyle="--", linewidth=1.6, label=f"Median = {med_sku:.0f} SKUs/Order")
        axes[0].set_title("Invoice Basket Variety Distribution (≤ 100 SKUs)")
        axes[0].set_xlabel("Distinct SKUs per Invoice")
        axes[0].set_ylabel("Number of Orders")
        axes[0].legend()

        seg_s = seg_metrics_pdf.sort_values("avg_cancel_rate_pct", ascending=True)
        axes[1].barh(seg_s["RFM_Segment"], seg_s["avg_cancel_rate_pct"], color="#e74c3c", alpha=0.8)
        axes[1].set_title("Average Invoice Cancellation Rate (%) by RFM Segment")
        axes[1].set_xlabel("Average Cancellation Rate (%)")
        for idx, row in enumerate(seg_s.itertuples()):
            axes[1].text(row.avg_cancel_rate_pct + 0.3, idx, f"{row.avg_cancel_rate_pct:.1f}% (AOV £{row.avg_aov:,.0f})", va="center", fontsize=9)
        save_fig(fig, "14_basket_size_and_cancel_rate_by_segment.png")
        generated_figs.append("14_basket_size_and_cancel_rate_by_segment.png")

        upload_figures_to_hdfs(spark, generated_figs)

        results["elapsed_seconds"] = round(time.time() - t0, 2)
        with open(RESULTS_JSON, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, default=float)
        print(f"[DONE] Saved enriched EDA results -> {RESULTS_JSON} in {results['elapsed_seconds']}s")

    finally:
        spark.stop()
        print("SparkSession stopped cleanly.")


if __name__ == "__main__":
    main()
