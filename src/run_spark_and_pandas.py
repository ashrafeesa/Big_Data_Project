"""
Phase 3 - Step 4: Benchmark Pandas, PySpark RDDs, and PySpark DataFrames / Spark SQL
Runs the exact same Country-Level Sales Revenue, Total Units & Line Count aggregation
across all 4 benchmark scales (10%, 50%, 100%, 300%) for:
  1. Pandas (single-node in-memory CSV)
  2. PySpark RDDs (HDFS CSV -> map -> reduceByKey)
  3. PySpark DataFrames (HDFS CSV -> Catalyst/Tungsten groupBy + agg)
Plus bonus 100%-scale runs for Spark SQL and PySpark DataFrame on Snappy Parquet.
Saves timings and exact 100%-scale outputs to reports/phase3_spark_pandas_results.json.
"""

import json
import os
import time
import pandas as pd
from pyspark.sql import SparkSession, functions as F, types as T

HDFS_NAMENODE = os.environ.get("HDFS_NAMENODE_URL", "hdfs://namenode:9000")
HDFS_PARQUET_CLEAN = f"{HDFS_NAMENODE}/bigdata_project/processed/parquet/transactions_clean"
META_JSON = "/home/jovyan/work/reports/phase3_datasets_meta.json"
OUT_JSON = "/home/jovyan/work/reports/phase3_spark_pandas_results.json"

SCALES = ["scale_10pct", "scale_50pct", "scale_100pct", "scale_300pct"]


def bench_pandas(local_csv: str) -> tuple:
    t0 = time.perf_counter()
    df = pd.read_csv(local_csv, usecols=["Country", "Quantity", "TotalAmount"], escapechar="\\")
    res = (
        df.groupby("Country", as_index=False)
        .agg(
            total_revenue=("TotalAmount", "sum"),
            total_units=("Quantity", "sum"),
            line_item_count=("Quantity", "count"),
        )
        .sort_values("total_revenue", ascending=False)
    )
    elapsed = round(time.perf_counter() - t0, 3)
    rows = [
        {
            "Country": str(r.Country),
            "total_revenue": round(float(r.total_revenue), 2),
            "total_units": int(r.total_units),
            "line_item_count": int(r.line_item_count),
        }
        for r in res.itertuples(index=False)
    ]
    return elapsed, rows


def parse_rdd_line(line: str):
    if not line or line.startswith("Invoice,"):
        return None
    parts = line.split(",")
    if len(parts) < 9:
        return None
    try:
        return (parts[7], (float(parts[8]), int(parts[3]), 1))
    except ValueError:
        return None


def bench_pyspark_rdd(spark: SparkSession, hdfs_csv: str) -> tuple:
    sc = spark.sparkContext
    t0 = time.perf_counter()
    collected = (
        sc.textFile(hdfs_csv)
        .map(parse_rdd_line)
        .filter(lambda x: x is not None and x[0] != "")
        .reduceByKey(lambda a, b: (a[0] + b[0], a[1] + b[1], a[2] + b[2]))
        .collect()
    )
    elapsed = round(time.perf_counter() - t0, 3)
    rows = [
        {
            "Country": str(k),
            "total_revenue": round(float(v[0]), 2),
            "total_units": int(v[1]),
            "line_item_count": int(v[2]),
        }
        for k, v in collected
    ]
    rows.sort(key=lambda r: r["total_revenue"], reverse=True)
    return elapsed, rows


def bench_pyspark_df(spark: SparkSession, hdfs_csv: str) -> tuple:
    schema = T.StructType([
        T.StructField("Invoice", T.StringType(), True),
        T.StructField("StockCode", T.StringType(), True),
        T.StructField("Description", T.StringType(), True),
        T.StructField("Quantity", T.IntegerType(), True),
        T.StructField("InvoiceDate", T.StringType(), True),
        T.StructField("Price", T.DoubleType(), True),
        T.StructField("CustomerID", T.StringType(), True),
        T.StructField("Country", T.StringType(), True),
        T.StructField("TotalAmount", T.DoubleType(), True),
        T.StructField("Year", T.IntegerType(), True),
        T.StructField("Month", T.IntegerType(), True),
        T.StructField("YearMonth", T.StringType(), True),
    ])
    t0 = time.perf_counter()
    df = spark.read.option("header", "true").schema(schema).csv(hdfs_csv)
    collected = (
        df.groupBy("Country")
        .agg(
            F.round(F.sum("TotalAmount"), 2).alias("total_revenue"),
            F.sum("Quantity").alias("total_units"),
            F.count("*").alias("line_item_count"),
        )
        .orderBy(F.desc("total_revenue"))
        .collect()
    )
    elapsed = round(time.perf_counter() - t0, 3)
    rows = [
        {
            "Country": str(r["Country"]),
            "total_revenue": round(float(r["total_revenue"]), 2),
            "total_units": int(r["total_units"]),
            "line_item_count": int(r["line_item_count"]),
        }
        for r in collected
    ]
    return elapsed, rows


def bench_pyspark_sql(spark: SparkSession, hdfs_csv: str) -> tuple:
    t0 = time.perf_counter()
    df = (
        spark.read.option("header", "true")
        .option("inferSchema", "false")
        .csv(hdfs_csv)
    )
    df.createOrReplaceTempView("bench_sales")
    collected = spark.sql("""
        SELECT
            Country,
            ROUND(SUM(CAST(TotalAmount AS DOUBLE)), 2) AS total_revenue,
            SUM(CAST(Quantity AS BIGINT)) AS total_units,
            COUNT(*) AS line_item_count
        FROM bench_sales
        GROUP BY Country
        ORDER BY total_revenue DESC
    """).collect()
    elapsed = round(time.perf_counter() - t0, 3)
    rows = [
        {
            "Country": str(r["Country"]),
            "total_revenue": round(float(r["total_revenue"]), 2),
            "total_units": int(r["total_units"]),
            "line_item_count": int(r["line_item_count"]),
        }
        for r in collected
    ]
    return elapsed, rows


def bench_pyspark_parquet(spark: SparkSession) -> tuple:
    t0 = time.perf_counter()
    df = spark.read.parquet(HDFS_PARQUET_CLEAN)
    collected = (
        df.groupBy("Country")
        .agg(
            F.round(F.sum("TotalAmount"), 2).alias("total_revenue"),
            F.sum("Quantity").alias("total_units"),
            F.count("*").alias("line_item_count"),
        )
        .orderBy(F.desc("total_revenue"))
        .collect()
    )
    elapsed = round(time.perf_counter() - t0, 3)
    return elapsed, len(collected)


def main():
    with open(META_JSON, "r", encoding="utf-8") as f:
        meta = json.load(f)

    spark = (
        SparkSession.builder
        .appName("Phase3_Spark_and_Pandas_Benchmarks")
        .config("spark.hadoop.fs.defaultFS", HDFS_NAMENODE)
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    results = {"runs": [], "outputs_100pct": {}, "bonus_100pct": {}}

    try:
        # JVM warm-up on smallest scale (not recorded) so JIT compilation doesn't skew scale_10pct
        _ = bench_pyspark_df(spark, meta["scale_10pct"]["hdfs_path"])
        _ = bench_pyspark_rdd(spark, meta["scale_10pct"]["hdfs_path"])
        print("[Warm-up] Spark JVM warmed up.\n")

        for scale in SCALES:
            info = meta[scale]
            local_csv = info["local_path"]
            hdfs_csv = info["hdfs_path"]
            print(f"=== Benchmarking {scale} ({info['rows']:,} rows, {info['size_mb']} MB) ===")

            # 2 timed trials averaged per engine for stability
            p_times = []
            for _ in range(2):
                t, p_rows = bench_pandas(local_csv)
                p_times.append(t)
            p_avg = round(sum(p_times) / len(p_times), 3)
            print(f"  Pandas:            {p_avg:.3f}s (trials: {p_times})")

            rdd_times = []
            for _ in range(2):
                t, rdd_rows = bench_pyspark_rdd(spark, hdfs_csv)
                rdd_times.append(t)
            rdd_avg = round(sum(rdd_times) / len(rdd_times), 3)
            print(f"  PySpark RDD:       {rdd_avg:.3f}s (trials: {rdd_times})")

            df_times = []
            for _ in range(2):
                t, df_rows = bench_pyspark_df(spark, hdfs_csv)
                df_times.append(t)
            df_avg = round(sum(df_times) / len(df_times), 3)
            print(f"  PySpark DataFrame: {df_avg:.3f}s (trials: {df_times})")

            results["runs"].append({
                "scale": scale,
                "rows": info["rows"],
                "size_mb": info["size_mb"],
                "pandas_sec": p_avg,
                "pandas_trials": p_times,
                "pyspark_rdd_sec": rdd_avg,
                "pyspark_rdd_trials": rdd_times,
                "pyspark_df_sec": df_avg,
                "pyspark_df_trials": df_times,
            })

            if scale == "scale_100pct":
                results["outputs_100pct"]["pandas"] = p_rows
                results["outputs_100pct"]["pyspark_rdd"] = rdd_rows
                results["outputs_100pct"]["pyspark_df"] = df_rows

                sql_t, sql_rows = bench_pyspark_sql(spark, hdfs_csv)
                pq_t, pq_cnt = bench_pyspark_parquet(spark)
                results["outputs_100pct"]["spark_sql"] = sql_rows
                results["bonus_100pct"] = {
                    "spark_sql_csv_sec": sql_t,
                    "pyspark_df_parquet_sec": pq_t,
                    "parquet_country_count": pq_cnt,
                }
                print(f"  Spark SQL (CSV):   {sql_t:.3f}s")
                print(f"  PySpark DF (Parq): {pq_t:.3f}s (columnar Parquet speedup!)")

        with open(OUT_JSON, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\n[DONE] Saved Spark & Pandas benchmark results -> {OUT_JSON}")

    finally:
        spark.stop()
        print("SparkSession stopped cleanly.")


if __name__ == "__main__":
    main()
