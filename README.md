# Big Data Analytics Final Project

**Title:** Analyzing Customer Purchasing Behavior and Sales Performance in E-Commerce Using Big Data Technologies  
**Dataset:** Online Retail II — UCI Machine Learning Repository (`https://archive.ics.uci.edu/dataset/502/online+retail+ii`)  
**Stack:** Apache Hadoop HDFS 3.5.0 · Hadoop MapReduce Streaming (Python 3) · Apache Spark 3.5.3 (PySpark DataFrames, Spark SQL, MLlib) · Docker Compose

---

## Project Structure

```
Big_Data_Project/
├── data/raw/online_retail_II.xlsx              # Raw UCI dataset (1,067,371 rows)
├── docker/
│   ├── docker-compose.yml                      # namenode + datanode + spark-jupyter
│   ├── Dockerfile.spark                        # PySpark 3.5.3 + JupyterLab + dependencies
│   ├── restore_hdfs.bat / backup_hdfs.bat      # HDFS volume backup & restore helpers
│   └── hdfs_backup/                            # Phase 1 HDFS volume archives
├── src/                                        # All pipeline scripts (PySpark, MapReduce mapper/combiner/reducer, MLlib)
├── notebooks/
│   ├── phase2_eda_and_cleaning.ipynb           # Executed Phase 2 notebook (outputs & charts preserved)
│   ├── phase3_performance_evaluation.ipynb     # Executed Phase 3 notebook (outputs & charts preserved)
│   └── phase4_mllib_advanced_analytics.ipynb   # Executed Phase 4 notebook (outputs & charts preserved)
├── reports/
│   ├── figures/                                # 21 publication-ready charts (also in HDFS)
│   ├── PROJECT_WORKLOG.md                      # Step-by-step project documentation
│   └── *.json                                  # Minimal audit & benchmark outputs read by notebooks
├── requirements.txt                            # Python dependencies
└── README.md
```

---

## Quick Start & Reproducibility Instructions

### 1. Start Hadoop HDFS & Spark-Jupyter Cluster
Make sure **Docker Desktop** is running, then restore Phase 1 HDFS volumes and start all containers:
```bat
docker\restore_hdfs.bat
```
Verify services:
- **NameNode UI:** http://localhost:9870
- **JupyterLab:** http://localhost:8888 (repo mounted at `/home/jovyan/work`)
- **Spark UI:** http://localhost:4040 (while a Spark job is active)

### 2. Run Phase 2 — Cleaning, Feature Engineering & Spark SQL EDA
```bat
docker exec spark-jupyter python3 /home/jovyan/work/src/ingest_to_hdfs.py
docker exec spark-jupyter python3 /home/jovyan/work/src/clean_and_fe.py
docker exec spark-jupyter python3 /home/jovyan/work/src/feature_engineering.py
docker exec spark-jupyter python3 /home/jovyan/work/src/eda_spark_sql.py
docker exec spark-jupyter python3 /home/jovyan/work/src/eda_enriched.py
```

### 3. Run Phase 3 — Hadoop MapReduce Streaming vs. PySpark vs. Pandas
```bat
docker exec spark-jupyter python3 /home/jovyan/work/src/prepare_benchmark_datasets.py
docker exec namenode mkdir -p /tmp/phase3
docker cp src/mapper.py namenode:/tmp/phase3/
docker cp src/combiner.py namenode:/tmp/phase3/
docker cp src/reducer.py namenode:/tmp/phase3/
docker cp src/run_mapreduce_hdfs.py namenode:/tmp/phase3/
docker exec namenode bash -c "sed -i 's/\r$//' /tmp/phase3/*.py && chmod +x /tmp/phase3/*.py && python3 /tmp/phase3/run_mapreduce_hdfs.py"
docker cp namenode:/tmp/phase3/phase3_mapreduce_results.json reports/phase3_mapreduce_results.json
docker exec spark-jupyter python3 /home/jovyan/work/src/run_spark_and_pandas.py
docker exec spark-jupyter python3 /home/jovyan/work/src/analyze_benchmarks.py
```

### 4. Run Phase 4 — PySpark MLlib (Churn Prediction & K-Means Clustering)
```bat
docker exec spark-jupyter python3 /home/jovyan/work/src/mllib_churn_and_clustering.py
```

### 5. View Executed Notebooks
Open http://localhost:8888 and navigate to `notebooks/` to inspect all three executed notebooks with preserved cell outputs, charts, and clean `spark.stop()` shutdowns.
