"""
Phase 2 - Stage 1: Raw Excel to HDFS CSV Staging
Reads both sheets (Year 2009-2010 and Year 2010-2011) of online_retail_II.xlsx
using streaming openpyxl and uploads the unified raw CSV to HDFS:
    hdfs://namenode:9000/bigdata_project/raw/online_retail_II.csv
"""

import csv
import datetime
import os
import time
import openpyxl
from pyspark.sql import SparkSession

HDFS_NAMENODE = os.environ.get("HDFS_NAMENODE_URL", "hdfs://namenode:9000")
LOCAL_XLSX = "/home/jovyan/work/data/raw/online_retail_II.xlsx"
TMP_CSV = "/tmp/online_retail_II.csv"
HDFS_RAW_CSV = f"{HDFS_NAMENODE}/bigdata_project/raw/online_retail_II.csv"

EXPECTED_HEADER = [
    "Invoice",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "Price",
    "Customer ID",
    "Country",
]


def format_cell(val):
    if val is None:
        return ""
    if isinstance(val, datetime.datetime):
        return val.strftime("%Y-%m-%d %H:%M:%S")
    return str(val)


def convert_xlsx_to_csv(xlsx_path: str, csv_path: str) -> dict:
    t0 = time.time()
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    sheet_counts = {}
    total_rows = 0

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_MINIMAL)
        writer.writerow(EXPECTED_HEADER)

        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            count = 0
            for idx, row in enumerate(ws.iter_rows(values_only=True)):
                if idx == 0:
                    continue
                if all(v is None for v in row):
                    continue
                writer.writerow([format_cell(v) for v in row[:8]])
                count += 1
            sheet_counts[sheet_name] = count
            total_rows += count
            print(f"  Converted sheet '{sheet_name}': {count:,} rows")

    wb.close()
    elapsed = time.time() - t0
    size_mb = os.path.getsize(csv_path) / (1024 * 1024)
    print(f"Total rows written to {csv_path}: {total_rows:,} ({size_mb:.2f} MB) in {elapsed:.1f}s")
    return {"sheet_counts": sheet_counts, "total_rows": total_rows, "size_mb": round(size_mb, 2)}


def upload_to_hdfs(local_path: str, hdfs_path: str) -> None:
    spark = (
        SparkSession.builder
        .appName("Phase2_Stage1_IngestToHDFS")
        .config("spark.hadoop.fs.defaultFS", HDFS_NAMENODE)
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    try:
        jvm = spark._jvm
        conf = spark._jsc.hadoopConfiguration()
        fs = jvm.org.apache.hadoop.fs.FileSystem.get(conf)
        src = jvm.org.apache.hadoop.fs.Path(local_path)
        dst = jvm.org.apache.hadoop.fs.Path(hdfs_path)
        fs.copyFromLocalFile(False, True, src, dst)
        status = fs.getFileStatus(dst)
        print(f"Uploaded to HDFS: {hdfs_path} ({status.getLen():,} bytes)")
    finally:
        spark.stop()


def main():
    print(f"Reading {LOCAL_XLSX} ...")
    convert_xlsx_to_csv(LOCAL_XLSX, TMP_CSV)
    print(f"Uploading to {HDFS_RAW_CSV} ...")
    upload_to_hdfs(TMP_CSV, HDFS_RAW_CSV)
    if os.path.exists(TMP_CSV):
        os.remove(TMP_CSV)
    print("Stage 1 complete.")


if __name__ == "__main__":
    main()
