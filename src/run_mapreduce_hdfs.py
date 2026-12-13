#!/usr/bin/env python3
"""
Phase 3 - Step 3: Run Hadoop MapReduce Streaming Benchmarks on HDFS
Executes hadoop-streaming-3.5.0.jar inside the namenode container across:
  - scale_10pct, scale_50pct, scale_100pct, scale_300pct (WITH Combiner)
  - scale_100pct_no_combiner (WITHOUT Combiner, to quantify Combiner speedup & shuffle reduction)
Captures wall-clock execution time, Hadoop MapReduce counters, full terminal logs,
and the 100% scale output table for exact correctness verification against PySpark & Pandas.
"""

import json
import os
import re
import subprocess
import time

STREAMING_JAR = "/opt/hadoop/share/hadoop/tools/lib/hadoop-streaming-3.5.0.jar"
SCRIPT_DIR = "/tmp/phase3"
HDFS_BENCH_BASE = "/bigdata_project/benchmarks"
HDFS_OUT_BASE = "/bigdata_project/analytics/phase3_mapreduce"

COUNTER_PATTERNS = {
    "map_input_records": r"Map input records=(\d+)",
    "map_output_records": r"Map output records=(\d+)",
    "combine_input_records": r"Combine input records=(\d+)",
    "combine_output_records": r"Combine output records=(\d+)",
    "reduce_input_records": r"Reduce input records=(\d+)",
    "reduce_output_records": r"Reduce output records=(\d+)",
    "reduce_shuffle_bytes": r"Reduce shuffle bytes=(\d+)",
    "hdfs_bytes_read": r"HDFS: Number of bytes read=(\d+)",
}


def parse_counters(stderr_text: str) -> dict:
    counters = {}
    for key, pattern in COUNTER_PATTERNS.items():
        m = re.findall(pattern, stderr_text)
        if m:
            counters[key] = int(m[-1])
    return counters


def run_streaming_job(scale_name: str, use_combiner: bool = True, out_suffix: str = "") -> tuple:
    hdfs_in = f"{HDFS_BENCH_BASE}/{scale_name}/data.csv"
    out_name = f"{scale_name}{out_suffix}"
    hdfs_out = f"{HDFS_OUT_BASE}/{out_name}"

    # Remove previous HDFS output directory if it exists
    subprocess.run(["hdfs", "dfs", "-rm", "-r", "-f", hdfs_out], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    cmd = [
        "hadoop", "jar", STREAMING_JAR,
        "-D", f"mapreduce.job.name=Phase3_SalesByCountry_{out_name}",
        "-files", f"{SCRIPT_DIR}/mapper.py,{SCRIPT_DIR}/combiner.py,{SCRIPT_DIR}/reducer.py",
        "-mapper", "python3 mapper.py",
        "-reducer", "python3 reducer.py",
        "-input", hdfs_in,
        "-output", hdfs_out,
    ]
    if use_combiner:
        cmd.extend(["-combiner", "python3 combiner.py"])

    print(f"[MapReduce] Running {out_name} (combiner={use_combiner}) ...", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = round(time.perf_counter() - t0, 3)

    if proc.returncode != 0:
        print(f"ERROR in {out_name}:\n{proc.stderr[-1500:]}", flush=True)
        raise RuntimeError(f"Hadoop Streaming failed for {out_name}")

    counters = parse_counters(proc.stderr)
    print(f"  -> Finished {out_name} in {elapsed:.3f}s | counters={counters}", flush=True)
    result = {
        "scale": scale_name,
        "run_name": out_name,
        "use_combiner": use_combiner,
        "elapsed_seconds": elapsed,
        "hdfs_output": hdfs_out,
        "counters": counters,
    }
    log_block = f"=== HADOOP STREAMING RUN: {out_name} (combiner={use_combiner}, {elapsed}s) ===\n{proc.stderr}\n"
    return result, log_block


def fetch_hdfs_output(hdfs_out_dir: str) -> list:
    proc = subprocess.run(
        ["hdfs", "dfs", "-cat", f"{hdfs_out_dir}/part-*"],
        capture_output=True, text=True, check=True,
    )
    rows = []
    for line in proc.stdout.strip().splitlines():
        if not line:
            continue
        country, vals = line.split("\t", 1)
        rev_s, qty_s, cnt_s = vals.split(",")
        rows.append({
            "Country": country,
            "total_revenue": round(float(rev_s), 2),
            "total_units": int(qty_s),
            "line_item_count": int(cnt_s),
        })
    rows.sort(key=lambda r: r["total_revenue"], reverse=True)
    return rows


def main():
    runs = []
    logs = []

    for scale in ["scale_10pct", "scale_50pct", "scale_100pct", "scale_300pct"]:
        res, log = run_streaming_job(scale, use_combiner=True)
        runs.append(res)
        logs.append(log)

    # Extra comparison run at 100% WITHOUT Combiner
    res_nc, log_nc = run_streaming_job("scale_100pct", use_combiner=False, out_suffix="_no_combiner")
    runs.append(res_nc)
    logs.append(log_nc)

    # Fetch 100% output (with combiner) for exact correctness verification
    mr_100_rows = fetch_hdfs_output(f"{HDFS_OUT_BASE}/scale_100pct")

    out_payload = {
        "engine": "Hadoop MapReduce Streaming (Hadoop 3.5.0 + Python 3)",
        "runs": runs,
        "output_100pct": mr_100_rows,
    }
    with open(f"{SCRIPT_DIR}/phase3_mapreduce_results.json", "w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)
    with open(f"{SCRIPT_DIR}/phase3_mapreduce_log.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(logs))

    print(f"[DONE] Saved {len(runs)} MapReduce runs & {len(mr_100_rows)} country rows.", flush=True)


if __name__ == "__main__":
    main()
