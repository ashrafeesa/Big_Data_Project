# Big Data Analytics Final Project — Detailed Step-by-Step Worklog

This document records every technical step, decision, issue encountered, fix applied, and verification result across the entire project so the final report and submission are 100% reproducible and transparent.

---

## Step 0 — Repository Setup & Phase 1 Review
- **Action**: Cloned `https://github.com/ashrafeesa/Big_Data_Project` into `E:\FCDS\7th term\Big Data\project` (branch `main`).
- **Phase 1 Audit**: Reviewed Ashraf Khamis Ahmed Eesa's Phase 1 deliverables (`doc fot big data project .docx`, `README.md`, `docker/docker-compose.yml`, `docker/restore_hdfs.bat`, `docker/backup_hdfs.bat`, `data/raw/online_retail_II.xlsx`) against `BDA Final Project.pdf`.
- **Repository Cleanup**:
  - Removed duplicate draft document `New Microsoft Word Document (2).docx`.
  - Removed committed Word lock file `~$c fot big data project .docx`.
  - Added `~$*` and `graphify-out/` to `.gitignore` to keep temporary files out of version control.

---

## Step 1 — Dockerizing Spark + JupyterLab Alongside Hadoop HDFS
- **Environment Check**: Verified local Windows machine had Docker Desktop installed, while native Java, PySpark, and Jupyter were not installed. Chose a Dockerized Spark + Jupyter container on the same Docker network as `namenode` and `datanode` to avoid Windows `winutils.exe`/`HADOOP_HOME` issues and guarantee teammate reproducibility.
- **Files Created / Updated**:
  1. `requirements.txt` — pinned/listed analytics dependencies (`openpyxl`, `pyarrow`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `scipy`, `nbconvert`).
  2. `docker/Dockerfile.spark` — built on `quay.io/jupyter/pyspark-notebook:spark-3.5.3` (Java + Spark 3.5.3 + PySpark + JupyterLab) with `requirements.txt` installed.
  3. `docker/docker-compose.yml` — added `spark-jupyter` service (`ports: 8888, 4040`, `HADOOP_USER_NAME=hadoop`, `HDFS_NAMENODE_URL=hdfs://namenode:9000`, `SPARK_DRIVER_MEMORY=4g`, volume mount `../:/home/jovyan/work`) while preserving `namenode`, `datanode`, `namenode_data`, and `datanode_data` untouched.
- **HDFS Restore & Cluster Startup**:
  - Pulled `apache/hadoop:3.5.0` and built `docker-spark-jupyter`.
  - Restored `docker_namenode_data` and `docker_datanode_data` volumes from `docker/hdfs_backup/*.tar.gz`.
  - Started all 3 containers (`namenode`, `datanode`, `spark-jupyter`).
  - Verified `/bigdata_project/raw/online_retail_II.xlsx` (45,622,278 bytes) and `/bigdata_project/{processed, analytics, reports}` in HDFS.
- **Issue Faced & Fix (`PYTHONPATH` in `docker exec`)**:
  - *Issue*: Running `docker exec spark-jupyter python3 -c "import pyspark"` failed with `ModuleNotFoundError: No module named 'pyspark'` because `PYTHONPATH` is injected by Jupyter hooks rather than non-interactive shells.
  - *Fix*: Added `PYTHONPATH: /usr/local/spark/python:/usr/local/spark/python/lib/py4j-0.10.9.7-src.zip` to `spark-jupyter` in `docker/docker-compose.yml` and recreated the container.
- **Verification**: Ran a PySpark ↔ HDFS smoke test writing Parquet to `hdfs://namenode:9000/bigdata_project/processed/_smoke_test`, reading it back into Pandas, and deleting the test path. Passed (`SMOKE_TEST_PASSED`).

---

## Step 2 — Phase 2 Stage 1: Raw Excel to HDFS CSV Staging
- **Inspection**: Verified `data/raw/online_retail_II.xlsx` contains 2 sheets:
  - `Year 2009-2010`: 525,461 data rows
  - `Year 2010-2011`: 541,910 data rows
  - Total: **1,067,371 rows** across 8 columns (`Invoice`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `Price`, `Customer ID`, `Country`).
- **Implementation**: Created `src/phase2/ingest_to_hdfs.py` using streaming `openpyxl(..., read_only=True)` + `csv.writer` to merge both sheets into a properly quoted CSV and upload it via Hadoop `FileSystem.copyFromLocalFile` to HDFS.
- **Execution Result**:
  - Converted 1,067,371 rows into 89.88 MB CSV in 51.6s.
  - Uploaded to `hdfs://namenode:9000/bigdata_project/raw/online_retail_II.csv` (94,248,800 bytes).
  - Cleanly stopped `SparkSession`.

---

## Step 3 — Phase 2 Stage 2 & 3: PySpark Data Cleaning, Outlier Detection & Feature Engineering
- **Implementation**: Created `src/phase2/clean_and_fe.py` reading `hdfs://namenode:9000/bigdata_project/raw/online_retail_II.csv` with an explicit `StructType` schema.
- **Cleaning & Standardization Steps**:
  1. Trimmed whitespace on all string columns, collapsed multiple spaces in `Description`, uppercased `StockCode`, stripped trailing `.0` from `CustomerID`, and standardized country abbreviations (`EIRE` → `Ireland`, `RSA` → `South Africa`, `USA` → `United States`).
  2. Removed **34,335** exact duplicate rows (`1,067,371` → `1,033,036`).
  3. Tagged quality flags on the full deduplicated dataset and saved `transactions_all_tagged` to HDFS (preserving cancelled invoices for Question 6):
     - Cancelled invoices (`C*`): 19,104 rows across 8,292 distinct invoices (out of 53,628 total distinct invoices)
     - Guest customers (`CustomerID IS NULL`): 235,151 rows
     - Missing `Description`: 4,275 rows
     - Invalid `Price <= 0`: 6,019 rows
     - Non-positive `Quantity <= 0`: 22,496 rows
     - Non-product adjustment/fee codes (`POST`, `M`, `DOT`, `BANK CHARGES`, `ADJUST`, `TEST*`, `GIFT_*`, etc.): 5,869 rows
  4. Filtered to completed valid product sales (`1,003,294` clean rows, **94.0%** retention, **£19,643,299.89** total revenue, `39,516` invoices, `4,721` products, `43` countries). Retained `226,717` guest-customer rows with `is_guest_customer = True` so total revenue/product/country totals are not deflated; filtered guests out only for customer-level RFM.
- **Issue Faced & Fix (Outlier `approxQuantile` Precision)**:
  - *Issue*: Initial run used `approxQuantile(..., [..., 0.999], 0.001)`. Because `relativeError = 0.001` equaled `1 - 0.999`, Spark snapped the 99.9th percentile to the maximum value, reporting 0 outliers.
  - *Fix*: Tightened `relativeError` to `0.0001` and cached `df_c` before quantile computation.
  - *Result*: Correctly flagged **2,656** extreme wholesale outlier rows (`Quantity > 480`: 1,024; `Price > £34.95`: 966; `TotalAmount > £745.00`: 1,038). Outliers are flagged rather than dropped to preserve legitimate wholesale bulk orders.
- **Feature Engineering & PySpark Joins**:
  - Added `TotalAmount`, `Year`, `Month`, `YearMonth`, `Quarter`, `DayOfWeek`, `DayName`, `Hour`, `InvoiceDateOnly`, `OrderSizeBucket`.
  - Built `customer_rfm` (`5,852` registered customers: `Recency`, `Frequency`, `Monetary`, `TotalItems`, `CustomerAOV`, `CustomerSegment`).
  - Joined `customer_rfm` and `country_summary` back onto `transactions_clean` using PySpark DataFrame joins.
- **HDFS Outputs Verified** (`42.5s` total runtime, clean `spark.stop()`):
  - `/bigdata_project/processed/parquet/transactions_clean` (~13.6 MB Snappy Parquet — ~7.6× smaller than CSV)
  - `/bigdata_project/processed/parquet/transactions_all_tagged` (~12.8 MB Snappy Parquet)
  - `/bigdata_project/processed/parquet/customer_rfm` (130.6 KB Snappy Parquet)
  - `/bigdata_project/processed/csv/transactions_clean` (104.1 MB flat CSV for Phase 3 MapReduce)
  - Local audit JSON: `reports/phase2_cleaning_audit.json`

---

## Step 4 — Phase 2 Stage 4 & 5: Spark SQL EDA & Visualizations
- **Implementation**: Created `src/phase2/eda_spark_sql.py` reading the three cleaned Parquet tables from HDFS (`transactions_clean`, `transactions_all_tagged`, `customer_rfm`), registering Spark SQL temp views, computing descriptive statistics + correlations, answering all **8 Phase 1 analytical questions**, writing aggregated CSV tables to `/bigdata_project/analytics/{sales_analysis, customer_analysis, product_analysis}/`, and generating 9 high-resolution (150 DPI) visualizations in `reports/figures/` (also uploaded to HDFS `/bigdata_project/reports/visualizations/`).
- **Issue Faced & Fix (`Decimal` JSON Serialization)**:
  - *Issue*: First run truncated `reports/phase2_eda_results.json` mid-write at `cancel_rate_pct` because Spark SQL `ROUND(..., 2)` returned `decimal.Decimal`, which `json.dump()` does not serialize natively.
  - *Fix*: Added `isinstance(v, (float, Decimal))` handling for scalar dicts and `default=float` in `json.dump()`. Re-ran cleanly in **35.19s** with exit code 0.
- **Verified Outputs**:
  - 11 aggregated CSV folders in HDFS `/bigdata_project/analytics/` (`sales_by_country`, `monthly_sales_trend`, `yearly_sales_trend`, `purchasing_by_month`, `purchasing_day_hour`, `cancellations_overall`, `cancellations_monthly`, `aov_overall`, `aov_by_country`, `top_customers`, `rfm_segments`, `top_products_by_quantity`, `top_products_by_revenue`).
  - 9 PNG visualizations in `reports/figures/` and HDFS `/bigdata_project/reports/visualizations/`:
    1. `01_sales_by_country.png`
    2. `02_top10_products_by_quantity.png`
    3. `03_monthly_sales_trend.png`
    4. `04_customer_pareto_and_top10.png`
    5. `05_purchasing_heatmap_day_hour.png`
    6. `06_cancelled_transactions_impact.png`
    7. `07_top10_products_by_revenue.png`
    8. `08_aov_by_country.png`
    9. `09_rfm_customer_segments.png`
  - Structured results JSON: `reports/phase2_eda_results.json`.

---

## Step 5 — Phase 2 Executed Jupyter Notebook & Summary Report
- **Implementation**: Created `src/phase2/build_phase2_notebook.py` to generate `notebooks/phase2_eda_and_cleaning.ipynb` covering Spark setup, cleaning audit, schema inspection, descriptive stats, all 8 Spark SQL queries with embedded charts + interpretations, and `spark.stop()`.
- **Execution**: Ran `jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=300 /home/jovyan/work/notebooks/phase2_eda_and_cleaning.ipynb` inside `spark-jupyter`.
- **Verification**: Executed cleanly in **34s** with exit code 0 (`1,411,565` bytes with all cell outputs and inline charts preserved).
- **Documentation**: Created `reports/phase2_summary.md` summarizing the Phase 2 pipeline, data quality audit, and evidence-based answers to all 8 analytical questions for inclusion in the final PDF report.

---

## Step 6 — Phase 2 Dedicated Feature Engineering (PySpark DataFrames & Window Functions)
- **Implementation**: Created `src/phase2/feature_engineering.py` reading `transactions_clean` and `transactions_all_tagged` from HDFS.
- **Techniques Applied**:
  - Transaction-level temporal, seasonality, price-tier, and `log1p` skew-reduction transforms.
  - Basket-level (`Invoice`) and Product-level (`StockCode`) aggregations joined back onto transactions via PySpark `join()`.
  - Customer-level inter-purchase intervals (`AvgDaysBetweenOrders`) computed via `Window.partitionBy("CustomerID").orderBy("InvoiceDateOnly")` + `lag()`.
  - Customer cancellation history (`CancelledInvoices`, `CustomerCancelRate`) joined from `transactions_all_tagged`.
  - RFM quintile scoring (`R_Score`, `F_Score`, `M_Score`, `RFM_TotalScore`, `RFM_Segment`) computed via `ntile(5)` Window functions.
  - Phase 4 MLlib target labels added: `is_high_value` (top 25% spend: 1,468 customers) and `is_churned_90d` (`Recency > 90` days: 2,967 customers, 50.7% balanced class).
- **Execution & Verification** (`33.4s`, exit code 0, clean `spark.stop()`):
  - Wrote `/bigdata_project/processed/parquet/transactions_featured` (`1,003,294` rows, 45 cols).
  - Wrote `/bigdata_project/processed/parquet/product_features` (`4,721` rows, 9 cols).
  - Wrote `/bigdata_project/processed/parquet/customer_features` (`5,852` rows, 27 cols).
  - Generated `reports/figures/10_feature_engineering_rfm_distributions.png` (and uploaded to HDFS `/bigdata_project/reports/visualizations/`).
  - Saved audit JSON `reports/phase2_feature_engineering_audit.json` and full feature catalog `reports/phase2_feature_engineering.md`.

---

## Step 7 — Phase 2 Enriched EDA (PySpark DataFrames + Spark SQL) & Visualizations
- **Implementation**: Created `src/phase2/eda_enriched.py` operating directly on the engineered Parquet tables (`transactions_featured`, `product_features`, `customer_features`).
- **PySpark DataFrame & Spark SQL Analyses Added**:
  1. 9×9 Customer behavioral & RFM correlation matrix (`11_feature_correlation_heatmap.png`): `Frequency ↔ UniqueProductsBought` (`r = +0.69`), `Frequency ↔ Monetary` (`r = +0.62`), `Recency ↔ Tenure` (`r = -0.56`).
  2. `Season × UnitPriceTier` PySpark `pivot()` + `TimeOfDay` breakdown (`12_season_and_price_tier_analysis.png`): Autumn dominates every tier (£6.98M); Afternoon (12:00–16:59) drives £11.17M (56.9%).
  3. Spark SQL `LAG()` Window Month-over-Month revenue growth % + Guest vs. Registered comparison (`13_mom_growth_and_guest_vs_registered.png`): Guest checkouts contribute £2.57M (13.11%) with 1.89× higher AOV (£881.15 vs. £466.43).
  4. Spark SQL `ROW_NUMBER()` Window Top-3 products per Top-5 countries + Basket SKU variety & RFM segment cancellation rates (`14_basket_size_and_cancel_rate_by_segment.png`).
- **Execution & Verification** (`22.69s`, exit code 0, clean `spark.stop()`):
  - Wrote 5 enriched analytics folders to HDFS `/bigdata_project/analytics/enriched_eda/`.
  - Saved 4 new PNGs (`11_`–`14_`) locally in `reports/figures/` and uploaded to HDFS `/bigdata_project/reports/visualizations/` (14 total charts).
  - Saved `reports/phase2_eda_enriched_results.json` and full chart guide `reports/phase2_eda_visualizations.md`.
- **Notebook Update**: Extended `src/phase2/build_phase2_notebook.py` with Section 5 (Feature Engineering & Enriched EDA + all 14 embedded charts) and re-executed `notebooks/phase2_eda_and_cleaning.ipynb`.

---

## Step 8 — Phase 3: Distributed Processing & Performance Evaluation (MapReduce vs. PySpark vs. Pandas)
- **Environment Check**: Verified `/usr/bin/python3` and `/opt/hadoop/share/hadoop/tools/lib/hadoop-streaming-3.5.0.jar` are pre-installed inside `namenode` (`apache/hadoop:3.5.0`), enabling native HDFS Hadoop Streaming with no extra containers.
- **Benchmark Dataset Preparation (`src/phase3/prepare_benchmark_datasets.py`)**:
  - Generated 4 exact CSV scales in HDFS (`/bigdata_project/benchmarks/`) and locally (`data/benchmarks/`, added to `.gitignore`): `scale_10pct` (`100,329` rows, 10.40 MB), `scale_50pct` (`501,647` rows, 52.06 MB), `scale_100pct` (`1,003,294` rows, 104.12 MB), `scale_300pct` (`3,009,882` rows, 312.36 MB).
- **Hadoop MapReduce Streaming (`src/phase3/mapper.py`, `combiner.py`, `reducer.py`, `run_mapreduce_hdfs.py`)**:
  - Copied scripts into `namenode:/tmp/phase3/`, normalized CRLF → LF line endings, and executed 5 HDFS Streaming jobs:
    - `10%`: `3.197s` · `50%`: `3.996s` · `100%` (with Combiner): `5.129s` · `300%`: `9.043s`
    - `100%` (without Combiner): `6.048s` → Combiner cut runtime by **15.2%** and compressed shuffle records by **99.996%** (`1,003,294` → `43` keys per split).
- **Pandas, PySpark RDD & PySpark DataFrame Benchmarks (`src/phase3/run_spark_and_pandas.py`)**:
  - Performed JVM warm-up and averaged 2 timed trials per scale across all 4 scales (`100K` → `3.01M` rows).
  - *Issue Faced & Fix (CSV Quote Escaping)*: Strict 4-way correctness check caught a 5,078-row mismatch in Pandas because Spark CSV escapes quotes with `\"` while `pd.read_csv()` defaults to `escapechar=None`. Added `escapechar="\\"` to `pd.read_csv()` and re-ran.
- **Correctness Verification & Visualizations (`src/phase3/analyze_benchmarks.py`)**:
  - Verified **£0.00 / 0-unit / 0-row** exact agreement across all 43 countries between Hadoop MapReduce, PySpark RDDs, PySpark DataFrames, Spark SQL, and Pandas.
  - Observed textbook scalability crossover: Pandas leads at `10%` (`0.084s` vs `0.448s`), PySpark DataFrames overtake Pandas at `100%` (`0.560s` vs `0.659s`, **9.16× faster than MapReduce**), and at `300%` (`3.01M` rows) PySpark DataFrames (`1.208s`) beat Pandas (`1.886s`), PySpark RDDs (`2.534s`), and Hadoop MapReduce (`9.043s`).
  - Generated 3 charts (`15_phase3_engine_comparison_100pct.png`, `16_phase3_scalability_curves.png`, `17_phase3_combiner_impact.png`) locally and uploaded to HDFS `/bigdata_project/reports/visualizations/`.
- **Notebook & Documentation**: Built and executed `notebooks/phase3_performance_evaluation.ipynb` with preserved outputs & `spark.stop()`, and wrote `reports/phase3_summary.md`.

---

## Step 9 — Phase 4: Advanced Analytics (Machine Learning using PySpark MLlib)
- **Problem Design (`src/phase4/mllib_churn_and_clustering.py`)**:
  - **Supervised Track (Leak-Free Temporal 90-Day Churn Prediction)**: Split transactions at `2011-09-09`; computed 14 historical RFM, cadence (`lag()`), basket, seasonality, and cancellation features strictly on `2009-12-01 → 2011-09-09` for `5,256` customers, predicting whether each customer placed 0 orders in `2011-09-10 → 2011-12-09` (`2,967` churned = 56.45%, stratified 80/20 split: `4,217` train / `1,039` test).
  - **Unsupervised Bonus Track (K-Means Clustering)**: Evaluated `k = 2..7` via `ClusteringEvaluator` (Silhouette Score) on standardized `[Recency, LogFrequency, LogMonetary, UniqueProductsBought, CustomerCancelRate]`.
- **Execution & Results (`279.68s`, exit code 0, clean `spark.stop()`)**:
  - **Gradient-Boosted Trees (`GBTClassifier`, 3-fold CV)**: **ROC-AUC = 0.8055** (best), PR-AUC = 0.8230, Accuracy = 73.24%, F1 = 0.7307 (`146.1s`).
  - **Random Forest Classifier (3-fold CV)**: ROC-AUC = 0.8031, **PR-AUC = 0.8272** (best), **Accuracy = 73.53%** (best), **F1 = 0.7333** (best), **4.3× faster CV** (`33.9s`).
  - **Logistic Regression (3-fold CV)**: ROC-AUC = 0.7966, PR-AUC = 0.8143, Accuracy = 72.76%, F1 = 0.7261 (`71.6s`).
  - **K-Means (`k = 4`, Silhouette = 0.4583)**: Uncovered 4 actionable personas — Wholesale Champions (`1,338` customers, £12.88M), Active Low-Friction Core (`1,977`, 1.96% cancel rate), High-Cancellation / Friction (`1,116`, **37.80% cancel rate**), and Dormant One-Time Buyers (`1,421`).
- **Artifacts Saved**:
  - HDFS predictions & clusters: `/bigdata_project/analytics/phase4_mllib/{best_churn_predictions, kmeans_customer_clusters}`.
  - 4 charts (`18_`–`21_`) in `reports/figures/` and HDFS `/bigdata_project/reports/visualizations/` (21 total project charts).
  - Structured JSON `reports/phase4_mllib_results.json`, summary `reports/phase4_summary.md`, and executed notebook `notebooks/phase4_mllib_advanced_analytics.ipynb`.

---

## Step 10 — Codebase Cleanup & Submission Prep
- **Removed Unnecessary Files** (~505 MB freed):
  - Deleted temporary benchmark CSV folder `data/benchmarks/` (~502 MB, regenerable from HDFS via `prepare_benchmark_datasets.py`).
  - Deleted local tool cache `graphify-out/`.
  - Deleted 3 notebook generator helper scripts (`build_phase{2,3,4}_notebook.py`) since the executed `.ipynb` notebooks are the deliverables.
  - Deleted redundant intermediate JSON/MD files (`phase2_eda_results.json`, `phase2_eda_enriched_results.json`, `phase2_feature_engineering_audit.json`, `phase3_mapreduce_results.json`, `phase3_spark_pandas_results.json`, `phase3_mapreduce_log.txt`, and separate phase summary `.md` files), consolidating all step-by-step documentation into `reports/PROJECT_WORKLOG.md`.
- **Updated `README.md`**: Added full repository structure and step-by-step reproducibility commands for Phases 1–4 as required by `BDA Final Project.pdf`.
- **Flattened `src/`**: Moved all 13 Python scripts directly into `src/`, removed `src/phase{2,3,4}/`, and updated references in `README.md` and the Phase 2 & Phase 3 notebooks.

---

## Step 11 — Final Project Report (`Big_Data_Analytics_Final_Report.docx`)
- **Format**: Generated styled Microsoft Word report `Big_Data_Analytics_Final_Report.docx` (editable `.docx` ready to fill in team names/IDs and export to PDF for final submission).
- **Structure**:
  - **Page 1**: Dedicated Title Page & 8-row editable Team Members table (with Ashraf Khamis Ahmed Eesa `23011224` pre-filled).
  - **Pages 2–12+**: Abstract & KPI Summary; Phase 1 (Problem, 8 Questions, Online Retail II UCI URL & Schema, Five Vs, Dockerized HDFS + Spark Cluster & Verification); Phase 2 (Cleaning Audit, Descriptive Stats, Feature Engineering Catalog, 12 Embedded High-Res EDA Figures, Regional Top Products & Quintile RFM Table); Phase 3 (MapReduce Streaming vs. PySpark RDD/DF/SQL vs. Pandas, 4-Way Exact £0.00 Correctness Table, 4-Scale Scalability Table, Combiner Impact & 3 Charts); Phase 4 (Leak-Free Temporal Churn MLlib Comparison, ROC/Confusion/Feature Importance Charts & Unsupervised K-Means `k=4` Personas); Section 5 (Evidence-Based Answers to All 8 Questions, 6 Insights, 5 Practical Recommendations, Limitations & Conclusion).
