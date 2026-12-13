"""
Phase 2 - Stage 4 & 5: Exploratory Data Analysis (PySpark DataFrames + Spark SQL) & Visualizations
Reads cleaned Parquet datasets from HDFS, registers Spark SQL views, computes summary statistics
and answers all 8 Phase 1 analytical questions, writes aggregated outputs to HDFS analytics/,
generates publication-ready charts in reports/figures/, and saves a structured JSON results file.
"""

from decimal import Decimal
import json
import os
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns
from pyspark.sql import SparkSession, functions as F

HDFS_NAMENODE = os.environ.get("HDFS_NAMENODE_URL", "hdfs://namenode:9000")
HDFS_PROCESSED = f"{HDFS_NAMENODE}/bigdata_project/processed/parquet"
HDFS_ANALYTICS = f"{HDFS_NAMENODE}/bigdata_project/analytics"
HDFS_REPORTS_VIZ = f"{HDFS_NAMENODE}/bigdata_project/reports/visualizations"

FIG_DIR = "/home/jovyan/work/reports/figures"
RESULTS_JSON = "/home/jovyan/work/reports/phase2_eda_results.json"

sns.set_theme(style="whitegrid", context="notebook", palette="deep")
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
})


def build_spark() -> SparkSession:
    spark = (
        SparkSession.builder
        .appName("Phase2_SparkSQL_EDA_and_Visualizations")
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


def upload_figures_to_hdfs(spark: SparkSession, local_dir: str, hdfs_dir: str) -> None:
    jvm = spark._jvm
    conf = spark._jsc.hadoopConfiguration()
    fs = jvm.org.apache.hadoop.fs.FileSystem.get(conf)
    dst_dir = jvm.org.apache.hadoop.fs.Path(hdfs_dir)
    if not fs.exists(dst_dir):
        fs.mkdirs(dst_dir)
    for fname in sorted(os.listdir(local_dir)):
        if fname.endswith(".png"):
            src = jvm.org.apache.hadoop.fs.Path(os.path.join(local_dir, fname))
            dst = jvm.org.apache.hadoop.fs.Path(f"{hdfs_dir}/{fname}")
            fs.copyFromLocalFile(False, True, src, dst)
    print(f"[HDFS] Uploaded visualizations -> {hdfs_dir}")


def main():
    t0 = time.time()
    spark = build_spark()
    results = {}

    try:
        # ------------------------------------------------------------------
        # Load cleaned Parquet tables from HDFS and register Spark SQL views
        # ------------------------------------------------------------------
        df_clean = spark.read.parquet(f"{HDFS_PROCESSED}/transactions_clean").cache()
        df_all = spark.read.parquet(f"{HDFS_PROCESSED}/transactions_all_tagged").cache()
        df_rfm = spark.read.parquet(f"{HDFS_PROCESSED}/customer_rfm").cache()

        df_clean.createOrReplaceTempView("transactions_clean")
        df_all.createOrReplaceTempView("transactions_all")
        df_rfm.createOrReplaceTempView("customer_rfm")

        # ------------------------------------------------------------------
        # 0. Statistical Summary & Correlations (PySpark DataFrames)
        # ------------------------------------------------------------------
        stats_pdf = df_clean.select("Quantity", "Price", "TotalAmount").summary(
            "count", "mean", "stddev", "min", "25%", "50%", "75%", "max"
        ).toPandas()
        corr_qty_price = df_clean.stat.corr("Quantity", "Price")
        corr_qty_amt = df_clean.stat.corr("Quantity", "TotalAmount")
        results["summary_stats"] = stats_pdf.to_dict(orient="records")
        results["correlations"] = {
            "Quantity_vs_Price": round(corr_qty_price, 4),
            "Quantity_vs_TotalAmount": round(corr_qty_amt, 4),
        }
        print("[0] Summary statistics computed.")

        # ------------------------------------------------------------------
        # Q1: Sales by Country (Spark SQL)
        # ------------------------------------------------------------------
        q1_df = spark.sql("""
            SELECT
                Country,
                COUNT(DISTINCT Invoice) AS total_orders,
                SUM(Quantity) AS total_units,
                ROUND(SUM(TotalAmount), 2) AS total_revenue,
                ROUND(100.0 * SUM(TotalAmount) / SUM(SUM(TotalAmount)) OVER (), 2) AS revenue_share_pct
            FROM transactions_clean
            GROUP BY Country
            ORDER BY total_revenue DESC
        """)
        q1_df.coalesce(1).write.mode("overwrite").option("header", "true").csv(f"{HDFS_ANALYTICS}/sales_analysis/sales_by_country")
        q1_pdf = q1_df.toPandas()
        results["q1_top10_countries"] = q1_pdf.head(10).to_dict(orient="records")
        print(f"[Q1] Top country: {q1_pdf.iloc[0]['Country']} (£{q1_pdf.iloc[0]['total_revenue']:,.2f}, {q1_pdf.iloc[0]['revenue_share_pct']}%)")

        # Chart 1: Top 10 Countries (UK vs Top 10 International side-by-side)
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
        top10 = q1_pdf.head(10).sort_values("total_revenue", ascending=True)
        axes[0].barh(top10["Country"], top10["total_revenue"] / 1e6, color="#2b5c8f")
        axes[0].set_title("Top 10 Countries by Total Revenue (All)")
        axes[0].set_xlabel("Total Revenue (£ Millions)")
        for idx, val in enumerate(top10["total_revenue"]):
            axes[0].text(val / 1e6 + 0.15, idx, f"£{val/1e6:.2f}M", va="center", fontsize=9)

        top10_intl = q1_pdf[q1_pdf["Country"] != "United Kingdom"].head(10).sort_values("total_revenue", ascending=True)
        axes[1].barh(top10_intl["Country"], top10_intl["total_revenue"] / 1e3, color="#2ca02c")
        axes[1].set_title("Top 10 International Markets (Excluding UK)")
        axes[1].set_xlabel("Total Revenue (£ Thousands)")
        for idx, val in enumerate(top10_intl["total_revenue"]):
            axes[1].text(val / 1e3 + 8, idx, f"£{val/1e3:.0f}K", va="center", fontsize=9)
        save_fig(fig, "01_sales_by_country.png")

        # ------------------------------------------------------------------
        # Q2: Top 10 Most Frequently Purchased Products (by Quantity & Orders)
        # ------------------------------------------------------------------
        q2_df = spark.sql("""
            SELECT
                StockCode,
                FIRST(Description) AS Description,
                SUM(Quantity) AS total_quantity_sold,
                COUNT(DISTINCT Invoice) AS order_appearances,
                ROUND(SUM(TotalAmount), 2) AS total_revenue
            FROM transactions_clean
            GROUP BY StockCode
            ORDER BY total_quantity_sold DESC
            LIMIT 15
        """)
        q2_df.coalesce(1).write.mode("overwrite").option("header", "true").csv(f"{HDFS_ANALYTICS}/product_analysis/top_products_by_quantity")
        q2_pdf = q2_df.toPandas()
        results["q2_top10_products_qty"] = q2_pdf.head(10).to_dict(orient="records")
        print(f"[Q2] Top product by quantity: {q2_pdf.iloc[0]['Description']} ({int(q2_pdf.iloc[0]['total_quantity_sold']):,} units)")

        # Chart 2: Top 10 Products by Quantity Sold
        top10_qty = q2_pdf.head(10).sort_values("total_quantity_sold", ascending=True)
        fig, ax = plt.subplots(figsize=(11, 5.5))
        labels_q2 = [f"{d[:34]}..." if len(d) > 34 else d for d in top10_qty["Description"]]
        ax.barh(labels_q2, top10_qty["total_quantity_sold"] / 1e3, color="#e67e22")
        ax.set_title("Top 10 Best-Selling Products by Total Units Sold")
        ax.set_xlabel("Units Sold (Thousands)")
        for idx, val in enumerate(top10_qty["total_quantity_sold"]):
            ax.text(val / 1e3 + 1.2, idx, f"{int(val):,}", va="center", fontsize=9)
        save_fig(fig, "02_top10_products_by_quantity.png")

        # ------------------------------------------------------------------
        # Q3: Sales Trends Over Time (Monthly & Yearly)
        # ------------------------------------------------------------------
        q3_monthly_df = spark.sql("""
            SELECT
                YearMonth,
                Year,
                Month,
                COUNT(DISTINCT Invoice) AS order_count,
                SUM(Quantity) AS total_units,
                ROUND(SUM(TotalAmount), 2) AS total_revenue
            FROM transactions_clean
            GROUP BY YearMonth, Year, Month
            ORDER BY YearMonth
        """)
        q3_yearly_df = spark.sql("""
            SELECT
                Year,
                COUNT(DISTINCT Invoice) AS order_count,
                SUM(Quantity) AS total_units,
                ROUND(SUM(TotalAmount), 2) AS total_revenue
            FROM transactions_clean
            GROUP BY Year
            ORDER BY Year
        """)
        q3_monthly_df.coalesce(1).write.mode("overwrite").option("header", "true").csv(f"{HDFS_ANALYTICS}/sales_analysis/monthly_sales_trend")
        q3_yearly_df.coalesce(1).write.mode("overwrite").option("header", "true").csv(f"{HDFS_ANALYTICS}/sales_analysis/yearly_sales_trend")
        q3_m_pdf = q3_monthly_df.toPandas()
        q3_y_pdf = q3_yearly_df.toPandas()
        results["q3_monthly_trend"] = q3_m_pdf.to_dict(orient="records")
        results["q3_yearly_trend"] = q3_y_pdf.to_dict(orient="records")
        peak_m = q3_m_pdf.loc[q3_m_pdf["total_revenue"].idxmax()]
        print(f"[Q3] Peak month: {peak_m['YearMonth']} (£{peak_m['total_revenue']:,.2f}, {int(peak_m['order_count']):,} orders)")

        # Chart 3: Monthly Revenue & Order Volume Dual-Axis Trend
        fig, ax1 = plt.subplots(figsize=(13, 5.2))
        x = np.arange(len(q3_m_pdf))
        ax1.plot(x, q3_m_pdf["total_revenue"] / 1e6, marker="o", linewidth=2.3, color="#1f77b4", label="Revenue (£M)")
        ax1.fill_between(x, q3_m_pdf["total_revenue"] / 1e6, alpha=0.12, color="#1f77b4")
        ax1.set_ylabel("Monthly Revenue (£ Millions)", color="#1f77b4")
        ax1.set_xticks(x)
        ax1.set_xticklabels(q3_m_pdf["YearMonth"], rotation=45, ha="right", fontsize=9)
        ax1.set_title("Monthly Sales Revenue & Order Volume Trend (Dec 2009 – Dec 2011)")

        ax2 = ax1.twinx()
        ax2.bar(x, q3_m_pdf["order_count"], alpha=0.25, color="#ff7f0e", width=0.55, label="Distinct Orders")
        ax2.set_ylabel("Distinct Orders", color="#cc5500")
        ax2.grid(False)

        # Annotate Note on partial Dec 2011
        ax1.annotate(
            "Partial month\n(Dec 1–9, 2011)",
            xy=(len(x) - 1, q3_m_pdf["total_revenue"].iloc[-1] / 1e6),
            xytext=(len(x) - 5.2, q3_m_pdf["total_revenue"].iloc[-1] / 1e6 + 0.35),
            arrowprops=dict(arrowstyle="->", color="gray"),
            fontsize=9, color="#444"
        )
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
        save_fig(fig, "03_monthly_sales_trend.png")

        # ------------------------------------------------------------------
        # Q4: Customer Analysis (Top Revenue Customers + Pareto 80/20 + RFM Segments)
        # ------------------------------------------------------------------
        q4_top_df = spark.sql("""
            SELECT
                CustomerID,
                PrimaryCountry,
                Recency,
                Frequency,
                Monetary,
                CustomerAOV,
                CustomerSegment
            FROM customer_rfm
            ORDER BY Monetary DESC
            LIMIT 15
        """)
        q4_seg_df = spark.sql("""
            SELECT
                CustomerSegment,
                COUNT(*) AS customer_count,
                ROUND(SUM(Monetary), 2) AS segment_revenue,
                ROUND(AVG(Monetary), 2) AS avg_spend,
                ROUND(AVG(Frequency), 2) AS avg_orders
            FROM customer_rfm
            GROUP BY CustomerSegment
            ORDER BY segment_revenue DESC
        """)
        q4_top_df.coalesce(1).write.mode("overwrite").option("header", "true").csv(f"{HDFS_ANALYTICS}/customer_analysis/top_customers")
        q4_seg_df.coalesce(1).write.mode("overwrite").option("header", "true").csv(f"{HDFS_ANALYTICS}/customer_analysis/rfm_segments")

        q4_top_pdf = q4_top_df.toPandas()
        q4_seg_pdf = q4_seg_df.toPandas()
        rfm_sorted = df_rfm.select("Monetary").orderBy(F.desc("Monetary")).toPandas()
        rfm_sorted["cum_rev_pct"] = 100.0 * rfm_sorted["Monetary"].cumsum() / rfm_sorted["Monetary"].sum()
        rfm_sorted["cum_cust_pct"] = 100.0 * (np.arange(len(rfm_sorted)) + 1) / len(rfm_sorted)
        top20_rev_share = float(rfm_sorted.loc[rfm_sorted["cum_cust_pct"] <= 20.0, "cum_rev_pct"].iloc[-1])

        results["q4_top10_customers"] = q4_top_pdf.head(10).to_dict(orient="records")
        results["q4_rfm_segments"] = q4_seg_pdf.to_dict(orient="records")
        results["q4_pareto_top20_revenue_pct"] = round(top20_rev_share, 2)
        print(f"[Q4] Top customer: {q4_top_pdf.iloc[0]['CustomerID']} (£{q4_top_pdf.iloc[0]['Monetary']:,.2f}); Top 20% customers generate {top20_rev_share:.1f}% of registered revenue.")

        # Chart 4: Top 10 Customers & Pareto Concentration Curve
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
        top10_c = q4_top_pdf.head(10).sort_values("Monetary", ascending=True)
        axes[0].barh(top10_c["CustomerID"] + " (" + top10_c["PrimaryCountry"] + ")", top10_c["Monetary"] / 1e3, color="#8e44ad")
        axes[0].set_title("Top 10 Customers by Lifetime Revenue")
        axes[0].set_xlabel("Total Spend (£ Thousands)")
        for idx, val in enumerate(top10_c["Monetary"]):
            axes[0].text(val / 1e3 + 6, idx, f"£{val/1e3:.0f}K", va="center", fontsize=9)

        axes[1].plot(rfm_sorted["cum_cust_pct"], rfm_sorted["cum_rev_pct"], linewidth=2.5, color="#8e44ad", label="Actual Cumulative Revenue")
        axes[1].plot([0, 100], [0, 100], linestyle="--", color="gray", label="Equal Distribution")
        axes[1].axvline(20, color="#e74c3c", linestyle=":", linewidth=1.6)
        axes[1].axhline(top20_rev_share, color="#e74c3c", linestyle=":", linewidth=1.6)
        axes[1].scatter([20], [top20_rev_share], color="#e74c3c", zorder=5, s=60)
        axes[1].annotate(f"Top 20% customers =\n{top20_rev_share:.1f}% of revenue", xy=(20, top20_rev_share), xytext=(32, top20_rev_share - 18), arrowprops=dict(arrowstyle="->", color="#e74c3c"), fontsize=10, fontweight="bold", color="#c0392b")
        axes[1].set_title("Customer Revenue Concentration (Pareto Curve)")
        axes[1].set_xlabel("Cumulative % of Registered Customers")
        axes[1].set_ylabel("Cumulative % of Revenue")
        axes[1].legend(loc="lower right")
        save_fig(fig, "04_customer_pareto_and_top10.png")

        # ------------------------------------------------------------------
        # Q5: Purchasing Patterns (Seasonality by Month + Day-of-Week × Hour Heatmap)
        # ------------------------------------------------------------------
        q5_month_df = spark.sql("""
            SELECT
                Month,
                COUNT(DISTINCT Invoice) AS order_count,
                ROUND(SUM(TotalAmount), 2) AS total_revenue
            FROM transactions_clean
            GROUP BY Month
            ORDER BY Month
        """)
        q5_heatmap_df = spark.sql("""
            SELECT
                DayOfWeek,
                DayName,
                Hour,
                COUNT(DISTINCT Invoice) AS order_count,
                ROUND(SUM(TotalAmount), 2) AS total_revenue
            FROM transactions_clean
            GROUP BY DayOfWeek, DayName, Hour
            ORDER BY DayOfWeek, Hour
        """)
        q5_month_df.coalesce(1).write.mode("overwrite").option("header", "true").csv(f"{HDFS_ANALYTICS}/sales_analysis/purchasing_by_month")
        q5_heatmap_df.coalesce(1).write.mode("overwrite").option("header", "true").csv(f"{HDFS_ANALYTICS}/sales_analysis/purchasing_day_hour")

        q5_m_pdf = q5_month_df.toPandas()
        q5_h_pdf = q5_heatmap_df.toPandas()
        results["q5_by_calendar_month"] = q5_m_pdf.to_dict(orient="records")
        peak_day_hour = q5_h_pdf.loc[q5_h_pdf["order_count"].idxmax()]
        results["q5_peak_day_hour"] = {
            "DayName": peak_day_hour["DayName"],
            "Hour": int(peak_day_hour["Hour"]),
            "order_count": int(peak_day_hour["order_count"]),
            "total_revenue": float(peak_day_hour["total_revenue"]),
        }
        print(f"[Q5] Peak purchasing slot: {peak_day_hour['DayName']} at {int(peak_day_hour['Hour'])}:00 ({int(peak_day_hour['order_count']):,} orders)")

        # Chart 5: Day-of-Week x Hour Heatmap
        day_order = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        pivot_hm = q5_h_pdf.pivot_table(index="DayName", columns="Hour", values="order_count", aggfunc="sum").reindex(day_order).fillna(0)
        fig, ax = plt.subplots(figsize=(13, 4.8))
        sns.heatmap(pivot_hm, cmap="YlOrRd", linewidths=0.4, annot=False, ax=ax, cbar_kws={"label": "Distinct Orders"})
        ax.set_title("Purchasing Activity Heatmap: Orders by Day of Week & Hour of Day")
        ax.set_xlabel("Hour of Day (24h)")
        ax.set_ylabel("Day of Week")
        save_fig(fig, "05_purchasing_heatmap_day_hour.png")

        # ------------------------------------------------------------------
        # Q6: Cancelled Transactions (Rate & Revenue Impact)
        # ------------------------------------------------------------------
        q6_overall_df = spark.sql("""
            SELECT
                COUNT(DISTINCT Invoice) AS total_invoices,
                COUNT(DISTINCT CASE WHEN is_cancelled THEN Invoice END) AS cancelled_invoices,
                ROUND(100.0 * COUNT(DISTINCT CASE WHEN is_cancelled THEN Invoice END) / COUNT(DISTINCT Invoice), 2) AS cancelled_invoice_pct,
                COUNT(*) AS total_rows,
                SUM(CASE WHEN is_cancelled THEN 1 ELSE 0 END) AS cancelled_rows,
                ROUND(SUM(CASE WHEN NOT is_cancelled AND Quantity > 0 AND Price > 0 THEN TotalAmount ELSE 0 END), 2) AS gross_completed_revenue,
                ROUND(ABS(SUM(CASE WHEN is_cancelled THEN TotalAmount ELSE 0 END)), 2) AS cancelled_revenue_impact
            FROM transactions_all
        """)
        q6_monthly_df = spark.sql("""
            SELECT
                YearMonth,
                COUNT(DISTINCT Invoice) AS total_invoices,
                COUNT(DISTINCT CASE WHEN is_cancelled THEN Invoice END) AS cancelled_invoices,
                ROUND(100.0 * COUNT(DISTINCT CASE WHEN is_cancelled THEN Invoice END) / COUNT(DISTINCT Invoice), 2) AS cancel_rate_pct,
                ROUND(ABS(SUM(CASE WHEN is_cancelled THEN TotalAmount ELSE 0 END)), 2) AS cancelled_value
            FROM transactions_all
            GROUP BY YearMonth
            ORDER BY YearMonth
        """)
        q6_overall_df.coalesce(1).write.mode("overwrite").option("header", "true").csv(f"{HDFS_ANALYTICS}/sales_analysis/cancellations_overall")
        q6_monthly_df.coalesce(1).write.mode("overwrite").option("header", "true").csv(f"{HDFS_ANALYTICS}/sales_analysis/cancellations_monthly")

        q6_ov = q6_overall_df.collect()[0].asDict()
        q6_m_pdf = q6_monthly_df.toPandas()
        results["q6_cancellations_overall"] = {k: float(v) if isinstance(v, (float, Decimal)) else int(v) for k, v in q6_ov.items()}
        results["q6_cancellations_monthly"] = q6_m_pdf.to_dict(orient="records")
        print(f"[Q6] Cancelled invoices: {q6_ov['cancelled_invoices']:,} / {q6_ov['total_invoices']:,} ({q6_ov['cancelled_invoice_pct']}%); Cancelled value: £{q6_ov['cancelled_revenue_impact']:,.2f}")

        # Chart 6: Monthly Cancellation Rate & Cancelled Value
        fig, ax1 = plt.subplots(figsize=(13, 5.0))
        x = np.arange(len(q6_m_pdf))
        ax1.bar(x, q6_m_pdf["cancelled_value"] / 1e3, color="#e74c3c", alpha=0.65, label="Cancelled Value (£K)")
        ax1.set_ylabel("Cancelled Order Value (£ Thousands)", color="#c0392b")
        ax1.set_xticks(x)
        ax1.set_xticklabels(q6_m_pdf["YearMonth"], rotation=45, ha="right", fontsize=9)
        ax1.set_title("Monthly Cancelled Order Value & Invoice Cancellation Rate (%)")

        ax2 = ax1.twinx()
        ax2.plot(x, q6_m_pdf["cancel_rate_pct"], color="#2c3e50", marker="s", linewidth=2, label="Cancellation Rate (%)")
        ax2.set_ylabel("Cancelled Invoices (%)", color="#2c3e50")
        ax2.grid(False)
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
        save_fig(fig, "06_cancelled_transactions_impact.png")

        # ------------------------------------------------------------------
        # Q7: Product Performance (Top 10 Highest-Revenue Products)
        # ------------------------------------------------------------------
        q7_df = spark.sql("""
            SELECT
                StockCode,
                FIRST(Description) AS Description,
                ROUND(SUM(TotalAmount), 2) AS total_revenue,
                SUM(Quantity) AS total_quantity_sold,
                COUNT(DISTINCT Invoice) AS order_appearances,
                ROUND(AVG(Price), 2) AS avg_unit_price
            FROM transactions_clean
            GROUP BY StockCode
            ORDER BY total_revenue DESC
            LIMIT 15
        """)
        q7_df.coalesce(1).write.mode("overwrite").option("header", "true").csv(f"{HDFS_ANALYTICS}/product_analysis/top_products_by_revenue")
        q7_pdf = q7_df.toPandas()
        results["q7_top10_products_revenue"] = q7_pdf.head(10).to_dict(orient="records")
        print(f"[Q7] Top product by revenue: {q7_pdf.iloc[0]['Description']} (£{q7_pdf.iloc[0]['total_revenue']:,.2f})")

        # Chart 7: Top 10 Products by Total Revenue
        top10_rev = q7_pdf.head(10).sort_values("total_revenue", ascending=True)
        fig, ax = plt.subplots(figsize=(11, 5.5))
        labels_q7 = [f"{d[:34]}..." if len(d) > 34 else d for d in top10_rev["Description"]]
        ax.barh(labels_q7, top10_rev["total_revenue"] / 1e3, color="#16a085")
        ax.set_title("Top 10 Highest-Revenue Products")
        ax.set_xlabel("Total Revenue (£ Thousands)")
        for idx, val in enumerate(top10_rev["total_revenue"]):
            ax.text(val / 1e3 + 3, idx, f"£{val/1e3:.1f}K", va="center", fontsize=9)
        save_fig(fig, "07_top10_products_by_revenue.png")

        # ------------------------------------------------------------------
        # Q8: Average Order Value (Overall & Across Countries with >= 20 orders)
        # ------------------------------------------------------------------
        q8_overall_df = spark.sql("""
            WITH invoice_totals AS (
                SELECT Invoice, Country, SUM(TotalAmount) AS order_total, SUM(Quantity) AS order_units
                FROM transactions_clean
                GROUP BY Invoice, Country
            )
            SELECT
                COUNT(*) AS total_orders,
                ROUND(AVG(order_total), 2) AS overall_aov,
                ROUND(PERCENTILE_APPROX(order_total, 0.5), 2) AS median_order_value,
                ROUND(STDDEV(order_total), 2) AS stddev_order_value,
                ROUND(AVG(order_units), 2) AS avg_units_per_order
            FROM invoice_totals
        """)
        q8_country_df = spark.sql("""
            WITH invoice_totals AS (
                SELECT Invoice, Country, SUM(TotalAmount) AS order_total
                FROM transactions_clean
                GROUP BY Invoice, Country
            )
            SELECT
                Country,
                COUNT(*) AS order_count,
                ROUND(AVG(order_total), 2) AS avg_order_value,
                ROUND(PERCENTILE_APPROX(order_total, 0.5), 2) AS median_order_value,
                ROUND(SUM(order_total), 2) AS total_revenue
            FROM invoice_totals
            GROUP BY Country
            HAVING COUNT(*) >= 20
            ORDER BY avg_order_value DESC
        """)
        q8_overall_df.coalesce(1).write.mode("overwrite").option("header", "true").csv(f"{HDFS_ANALYTICS}/sales_analysis/aov_overall")
        q8_country_df.coalesce(1).write.mode("overwrite").option("header", "true").csv(f"{HDFS_ANALYTICS}/sales_analysis/aov_by_country")

        q8_ov = q8_overall_df.collect()[0].asDict()
        q8_c_pdf = q8_country_df.toPandas()
        results["q8_aov_overall"] = {k: float(v) if isinstance(v, (float, Decimal)) else int(v) for k, v in q8_ov.items()}
        results["q8_aov_by_country_min20orders"] = q8_c_pdf.to_dict(orient="records")
        print(f"[Q8] Overall AOV: £{q8_ov['overall_aov']:,.2f} (Median: £{q8_ov['median_order_value']:,.2f}); Highest AOV country (>=20 orders): {q8_c_pdf.iloc[0]['Country']} (£{q8_c_pdf.iloc[0]['avg_order_value']:,.2f})")

        # Chart 8: Average Order Value Across Countries (>= 20 orders)
        top12_aov = q8_c_pdf.head(12).sort_values("avg_order_value", ascending=True)
        fig, ax = plt.subplots(figsize=(11, 5.5))
        colors = ["#c0392b" if c == "United Kingdom" else "#2980b9" for c in top12_aov["Country"]]
        ax.barh(top12_aov["Country"], top12_aov["avg_order_value"], color=colors)
        ax.axvline(q8_ov["overall_aov"], color="#2c3e50", linestyle="--", linewidth=1.6, label=f"Overall AOV (£{q8_ov['overall_aov']:.2f})")
        ax.set_title("Average Order Value (AOV) by Country (Countries with ≥ 20 Orders)")
        ax.set_xlabel("Average Order Value (£)")
        for idx, val in enumerate(top12_aov["avg_order_value"]):
            ax.text(val + 35, idx, f"£{val:,.0f}", va="center", fontsize=9)
        ax.legend(loc="lower right")
        save_fig(fig, "08_aov_by_country.png")

        # Chart 9: RFM Customer Segments Breakdown (Bonus Executive Chart)
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
        seg_order = ["VIP", "Loyal", "Regular", "At Risk / Dormant"]
        seg_plot = q4_seg_pdf.set_index("CustomerSegment").reindex(seg_order).reset_index()
        palette_seg = ["#27ae60", "#2980b9", "#f39c12", "#c0392b"]
        axes[0].bar(seg_plot["CustomerSegment"], seg_plot["customer_count"], color=palette_seg)
        axes[0].set_title("Registered Customers by RFM Segment")
        axes[0].set_ylabel("Number of Customers")
        for idx, val in enumerate(seg_plot["customer_count"]):
            axes[0].text(idx, val + 40, f"{int(val):,}", ha="center", fontsize=9.5)

        axes[1].bar(seg_plot["CustomerSegment"], seg_plot["segment_revenue"] / 1e6, color=palette_seg)
        axes[1].set_title("Total Revenue by RFM Segment")
        axes[1].set_ylabel("Revenue (£ Millions)")
        for idx, val in enumerate(seg_plot["segment_revenue"]):
            axes[1].text(idx, val / 1e6 + 0.15, f"£{val/1e6:.2f}M", ha="center", fontsize=9.5)
        save_fig(fig, "09_rfm_customer_segments.png")

        # Upload all generated figures to HDFS /bigdata_project/reports/visualizations/
        upload_figures_to_hdfs(spark, FIG_DIR, HDFS_REPORTS_VIZ)

        results["elapsed_seconds"] = round(time.time() - t0, 2)
        with open(RESULTS_JSON, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, default=float)
        print(f"[DONE] Saved EDA results -> {RESULTS_JSON} in {results['elapsed_seconds']}s")

    finally:
        spark.stop()
        print("SparkSession stopped cleanly.")


if __name__ == "__main__":
    main()
