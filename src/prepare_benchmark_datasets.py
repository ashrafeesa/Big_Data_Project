"""
Phase 3 - Step 1: Prepare Benchmark Datasets at 4 Scales (10%, 50%, 100%, 300%)
Reads the cleaned CSV from HDFS (/bigdata_project/processed/csv/transactions_clean),
generates exact deterministic scale splits:
  - scale_10pct  (~100,329 rows, ~10.4 MB)
  - scale_50pct  (~501,647 rows, ~52.1 MB)
  - scale_100pct (1,003,294 rows, 104.1 MB — full cleaned dataset)
  - scale_300pct (3,009,882 rows, ~312.3 MB — 3x replicated for multi-block HDFS scaling)
Writes each scale to BOTH:
  - HDFS:  hdfs://namenode:9000/bigdata_project/benchmarks/<scale>/data.csv
  - Local: /home/jovyan/work/data/benchmarks/<scale>.csv (for Pandas single-node benchmark)
"""

import json
import os
import time
from pyspark.sql import SparkSession

HDFS_NAMENODE = os.environ.get("HDFS_NAMENODE_URL", "hdfs://namenode:9000")
HDFS_CLEAN_CSV_DIR = f"{HDFS_NAMENODE}/bigdata_project/processed/csv/transactions_clean"
HDFS_BENCH_BASE = f"{HDFS_NAMENODE}/bigdata_project/benchmarks"
LOCAL_BENCH_DIR = "/home/jovyan/work/data/benchmarks"
META_JSON = "/home/jovyan/work/reports/phase3_datasets_meta.json"


def main():
    t0 = time.time()
    os.makedirs(LOCAL_BENCH_DIR, exist_ok=True)

    spark = (
        SparkSession.builder
        .appName("Phase3_Prepare_Benchmark_Datasets")
        .config("spark.hadoop.fs.defaultFS", HDFS_NAMENODE)
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    try:
        jvm = spark._jvm
        conf = spark._jsc.hadoopConfiguration()
        fs = jvm.org.apache.hadoop.fs.FileSystem.get(conf)

        # Locate the single part-*.csv file from Phase 2 cleaned CSV export
        src_dir = jvm.org.apache.hadoop.fs.Path(HDFS_CLEAN_CSV_DIR)
        statuses = fs.listStatus(src_dir)
        part_file = None
        for st in statuses:
            name = st.getPath().getName()
            if name.startswith("part-") and name.endswith(".csv"):
                part_file = st.getPath()
                break
        if part_file is None:
            raise FileNotFoundError(f"No part-*.csv found in {HDFS_CLEAN_CSV_DIR}")

        # Download 100% CSV to local benchmark dir
        local_100 = os.path.join(LOCAL_BENCH_DIR, "scale_100pct.csv")
        fs.copyToLocalFile(False, part_file, jvm.org.apache.hadoop.fs.Path(local_100), True)
        print(f"[1] Downloaded 100% clean CSV -> {local_100}")

        with open(local_100, "r", encoding="utf-8") as f:
            header = f.readline()
            lines = f.readlines()

        total_rows = len(lines)
        print(f"    100% dataset: {total_rows:,} data rows")

        n10 = total_rows // 10
        n50 = total_rows // 2

        scales = {
            "scale_10pct": (n10, 1),
            "scale_50pct": (n50, 1),
            "scale_100pct": (total_rows, 1),
            "scale_300pct": (total_rows, 3),
        }

        meta = {}
        for name, (row_limit, repeats) in scales.items():
            local_path = os.path.join(LOCAL_BENCH_DIR, f"{name}.csv")
            if name != "scale_100pct":
                with open(local_path, "w", encoding="utf-8") as out:
                    out.write(header)
                    for _ in range(repeats):
                        out.writelines(lines[:row_limit])

            row_count = row_limit * repeats
            size_bytes = os.path.getsize(local_path)
            size_mb = round(size_bytes / (1024 * 1024), 2)

            hdfs_dir = f"{HDFS_BENCH_BASE}/{name}"
            hdfs_file = f"{hdfs_dir}/data.csv"
            hdfs_dir_path = jvm.org.apache.hadoop.fs.Path(hdfs_dir)
            if not fs.exists(hdfs_dir_path):
                fs.mkdirs(hdfs_dir_path)
            fs.copyFromLocalFile(
                False,
                True,
                jvm.org.apache.hadoop.fs.Path(local_path),
                jvm.org.apache.hadoop.fs.Path(hdfs_file),
            )
            meta[name] = {
                "rows": row_count,
                "size_bytes": size_bytes,
                "size_mb": size_mb,
                "local_path": local_path,
                "hdfs_path": hdfs_file,
            }
            print(f"  Prepared {name:12s}: {row_count:>10,} rows | {size_mb:>6.2f} MB -> {hdfs_file}")

        with open(META_JSON, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        print(f"[DONE] Saved benchmark dataset metadata -> {META_JSON} in {time.time() - t0:.1f}s")

    finally:
        spark.stop()
        print("SparkSession stopped cleanly.")


if __name__ == "__main__":
    main()
