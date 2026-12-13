"""
Phase 4 - Advanced Analytics: Machine Learning using PySpark MLlib
Track A (Supervised): Leak-Free Temporal 90-Day Customer Churn Prediction
  - Historical feature window: 2009-12-01 -> 2011-09-09
  - Future outcome window:     2011-09-10 -> 2011-12-09 (90 days)
  - Label: will_churn = 1 if customer places 0 orders in the future 90-day window, else 0.
  - Compares 3 PySpark MLlib Classifiers via Pipeline (VectorAssembler + StandardScaler):
      1. Logistic Regression (3-fold CrossValidator)
      2. Random Forest Classifier (3-fold CrossValidator)
      3. Gradient-Boosted Trees (GBTClassifier, 3-fold CrossValidator)
  - Evaluates ROC-AUC, PR-AUC, Accuracy, F1, Precision, Recall, Confusion Matrix,
    ROC curves, and Feature Importances.

Track B (Unsupervised Bonus): PySpark MLlib K-Means Customer Segmentation
  - Tests k = 2..7 using ClusteringEvaluator (Silhouette Score) on standardized RFM + behavioral features.
  - Profiles discovered clusters and saves model artifacts & predictions to HDFS.

Generates 4 publication-ready charts (18..21) in reports/figures/ and HDFS,
saves reports/phase4_mllib_results.json, and calls spark.stop() cleanly.
"""

import json
import os
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier, GBTClassifier
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator, ClusteringEvaluator
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql import SparkSession, Window, functions as F

HDFS_NAMENODE = os.environ.get("HDFS_NAMENODE_URL", "hdfs://namenode:9000")
HDFS_PROCESSED = f"{HDFS_NAMENODE}/bigdata_project/processed/parquet"
HDFS_ML_OUT = f"{HDFS_NAMENODE}/bigdata_project/analytics/phase4_mllib"
HDFS_REPORTS_VIZ = f"{HDFS_NAMENODE}/bigdata_project/reports/visualizations"

FIG_DIR = "/home/jovyan/work/reports/figures"
RESULTS_JSON = "/home/jovyan/work/reports/phase4_mllib_results.json"

CUTOFF_DATE = "2011-09-09"

FEATURE_COLS = [
    "HistRecency",
    "HistFrequency",
    "HistLogMonetary",
    "HistAOV",
    "HistTotalItems",
    "HistUniqueProducts",
    "HistActiveMonths",
    "HistTenureDays",
    "HistAvgDaysBetweenOrders",
    "HistAvgBasketSKUs",
    "HistAvgPurchaseHour",
    "HistQ4Share",
    "IsUKCustomer",
    "HistCancelRate",
]

sns.set_theme(style="whitegrid", context="notebook")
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
        .appName("Phase4_PySpark_MLlib_Churn_and_Clustering")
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
    print(f"  Saved figure -> {path}")
    return path


def build_temporal_churn_dataset(spark: SparkSession):
    """Build strictly leak-free historical features (<= 2011-09-09) and future 90d churn label."""
    df_tx = spark.read.parquet(f"{HDFS_PROCESSED}/transactions_featured").filter(~F.col("is_guest_customer"))
    df_all = spark.read.parquet(f"{HDFS_PROCESSED}/transactions_all_tagged").filter(F.col("CustomerID").isNotNull())

    hist_tx = df_tx.filter(F.col("InvoiceDateOnly") <= F.lit(CUTOFF_DATE)).cache()
    future_tx = df_tx.filter(F.col("InvoiceDateOnly") > F.lit(CUTOFF_DATE))

    # Future active customers (label = 0 -> retained; missing -> label = 1 -> churned)
    future_active = future_tx.select("CustomerID").distinct().withColumn("retained_future", F.lit(1))

    # Historical inter-purchase interval via Window + lag()
    hist_orders = (
        hist_tx
        .select("CustomerID", "Invoice", "InvoiceDateOnly", "BasketDistinctSKUs")
        .dropDuplicates(["CustomerID", "Invoice"])
    )
    w_cust = Window.partitionBy("CustomerID").orderBy("InvoiceDateOnly", "Invoice")
    hist_intervals = (
        hist_orders
        .withColumn("PrevDate", F.lag("InvoiceDateOnly").over(w_cust))
        .withColumn("DaysDiff", F.datediff("InvoiceDateOnly", "PrevDate"))
        .groupBy("CustomerID")
        .agg(
            F.round(F.avg("DaysDiff"), 2).alias("HistAvgDaysBetweenOrders"),
            F.round(F.avg("BasketDistinctSKUs"), 2).alias("HistAvgBasketSKUs"),
        )
        .fillna({"HistAvgDaysBetweenOrders": 999.0})
    )

    # Historical cancellation rate (strictly <= CUTOFF_DATE)
    hist_cancels = (
        df_all
        .filter(F.to_date("InvoiceDate") <= F.lit(CUTOFF_DATE))
        .groupBy("CustomerID")
        .agg(
            F.countDistinct("Invoice").alias("AllInv"),
            F.countDistinct(F.when(F.col("is_cancelled"), F.col("Invoice"))).alias("CancelInv"),
        )
        .withColumn("HistCancelRate", F.round(F.col("CancelInv") / F.col("AllInv"), 4))
        .select("CustomerID", "HistCancelRate")
    )

    # Historical behavioral & RFM features
    hist_base = (
        hist_tx
        .groupBy("CustomerID")
        .agg(
            F.datediff(F.lit(CUTOFF_DATE), F.max("InvoiceDateOnly")).alias("HistRecency"),
            F.countDistinct("Invoice").alias("HistFrequency"),
            F.round(F.sum("TotalAmount"), 2).alias("HistMonetary"),
            F.sum("Quantity").alias("HistTotalItems"),
            F.countDistinct("StockCode").alias("HistUniqueProducts"),
            F.countDistinct("YearMonth").alias("HistActiveMonths"),
            F.datediff(F.max("InvoiceDateOnly"), F.min("InvoiceDateOnly")).alias("HistTenureDays"),
            F.round(F.avg("Hour"), 2).alias("HistAvgPurchaseHour"),
            F.round(
                F.sum(F.when(F.col("Month").isin([10, 11, 12]), F.col("TotalAmount")).otherwise(0.0))
                / F.sum("TotalAmount"),
                4,
            ).alias("HistQ4Share"),
            F.max(F.when(F.col("Country") == "United Kingdom", 1).otherwise(0)).alias("IsUKCustomer"),
        )
        .withColumn("HistAOV", F.round(F.col("HistMonetary") / F.col("HistFrequency"), 2))
        .withColumn("HistLogMonetary", F.round(F.log1p(F.col("HistMonetary")), 4))
    )

    ml_df = (
        hist_base
        .join(hist_intervals, on="CustomerID", how="left")
        .join(hist_cancels, on="CustomerID", how="left")
        .join(future_active, on="CustomerID", how="left")
        .fillna({"HistCancelRate": 0.0, "HistAvgDaysBetweenOrders": 999.0, "HistAvgBasketSKUs": 1.0, "retained_future": 0})
        .withColumn("label", (F.lit(1) - F.col("retained_future")).cast("double"))
        .drop("retained_future")
    )

    # Cast all feature columns to double cleanly
    for c in FEATURE_COLS:
        ml_df = ml_df.withColumn(c, F.col(c).cast("double"))

    return ml_df.cache()


def compute_roc_curve(y_true: np.ndarray, y_prob: np.ndarray, n_thresh: int = 120):
    thresholds = np.linspace(0.0, 1.0, n_thresh)
    tprs, fprs = [], []
    pos = np.sum(y_true == 1)
    neg = np.sum(y_true == 0)
    for t in thresholds:
        preds = (y_prob >= t).astype(int)
        tp = np.sum((preds == 1) & (y_true == 1))
        fp = np.sum((preds == 1) & (y_true == 0))
        tprs.append(tp / pos if pos else 0.0)
        fprs.append(fp / neg if neg else 0.0)
    return np.array(fprs), np.array(tprs)


def evaluate_predictions(preds_df, model_name: str, train_time: float) -> tuple:
    roc_eval = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC")
    pr_eval = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderPR")
    acc_eval = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="accuracy")
    f1_eval = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="f1")

    roc_auc = float(roc_eval.evaluate(preds_df))
    pr_auc = float(pr_eval.evaluate(preds_df))
    accuracy = float(acc_eval.evaluate(preds_df))
    f1 = float(f1_eval.evaluate(preds_df))

    # Extract confusion matrix + positive class probabilities for ROC plot
    pdf = preds_df.select("label", "prediction", "probability").toPandas()
    y_true = pdf["label"].astype(int).values
    y_pred = pdf["prediction"].astype(int).values
    y_prob = np.array([float(p[1]) for p in pdf["probability"]])

    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    metrics = {
        "model": model_name,
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "accuracy": round(accuracy, 4),
        "f1_score": round(f1, 4),
        "precision_churn": round(precision, 4),
        "recall_churn": round(recall, 4),
        "train_cv_seconds": round(train_time, 2),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }
    fpr, tpr = compute_roc_curve(y_true, y_prob)
    return metrics, (fpr, tpr)


def main():
    t_total = time.time()
    spark = build_spark()
    results = {"cutoff_date": CUTOFF_DATE, "feature_columns": FEATURE_COLS}
    generated_figs = []

    try:
        # ------------------------------------------------------------------
        # 1. Build Leak-Free Temporal Churn Dataset
        # ------------------------------------------------------------------
        ml_df = build_temporal_churn_dataset(spark)
        total_n = ml_df.count()
        churn_n = ml_df.filter(F.col("label") == 1.0).count()
        retained_n = total_n - churn_n
        churn_pct = round(100.0 * churn_n / total_n, 2)
        results["dataset"] = {
            "total_historical_customers": total_n,
            "churned_next_90d": churn_n,
            "retained_next_90d": retained_n,
            "churn_rate_pct": churn_pct,
        }
        print(f"[1] Temporal Churn Dataset built: {total_n:,} customers | Churned={churn_n:,} ({churn_pct}%) | Retained={retained_n:,}")

        # Stratified 80/20 Train/Test split (exact balance in both splits)
        train_0, test_0 = ml_df.filter(F.col("label") == 0.0).randomSplit([0.8, 0.2], seed=42)
        train_1, test_1 = ml_df.filter(F.col("label") == 1.0).randomSplit([0.8, 0.2], seed=42)
        train_df = train_0.unionByName(train_1).cache()
        test_df = test_0.unionByName(test_1).cache()
        results["dataset"]["train_rows"] = train_df.count()
        results["dataset"]["test_rows"] = test_df.count()
        print(f"    Stratified split -> Train: {results['dataset']['train_rows']:,} | Test: {results['dataset']['test_rows']:,}")

        # Shared preprocessing stages
        assembler = VectorAssembler(inputCols=FEATURE_COLS, outputCol="raw_features", handleInvalid="skip")
        scaler = StandardScaler(inputCol="raw_features", outputCol="features", withStd=True, withMean=True)
        roc_eval = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC")

        model_metrics = []
        roc_curves = {}
        feature_importances = {}

        # ------------------------------------------------------------------
        # 2A. Model 1: Logistic Regression (3-fold CrossValidator)
        # ------------------------------------------------------------------
        print("\n[2A] Training Logistic Regression (3-fold CV) ...")
        t0 = time.perf_counter()
        lr = LogisticRegression(featuresCol="features", labelCol="label", maxIter=50)
        lr_pipe = Pipeline(stages=[assembler, scaler, lr])
        lr_grid = (
            ParamGridBuilder()
            .addGrid(lr.regParam, [0.001, 0.01, 0.1])
            .addGrid(lr.elasticNetParam, [0.0, 0.5])
            .build()
        )
        lr_cv = CrossValidator(estimator=lr_pipe, estimatorParamMaps=lr_grid, evaluator=roc_eval, numFolds=3, seed=42)
        lr_cv_model = lr_cv.fit(train_df)
        lr_time = time.perf_counter() - t0
        lr_preds = lr_cv_model.transform(test_df)
        lr_m, lr_roc = evaluate_predictions(lr_preds, "Logistic Regression", lr_time)
        best_lr = lr_cv_model.bestModel.stages[-1]
        lr_m["best_params"] = {"regParam": best_lr.getRegParam(), "elasticNetParam": best_lr.getElasticNetParam()}
        model_metrics.append(lr_m)
        roc_curves["Logistic Regression"] = lr_roc
        feature_importances["Logistic Regression (|Coeff|)"] = {
            c: round(abs(float(v)), 4) for c, v in zip(FEATURE_COLS, best_lr.coefficients.toArray())
        }
        print(f"    LR -> ROC-AUC={lr_m['roc_auc']}, PR-AUC={lr_m['pr_auc']}, F1={lr_m['f1_score']}, Acc={lr_m['accuracy']} ({lr_time:.1f}s)")

        # ------------------------------------------------------------------
        # 2B. Model 2: Random Forest Classifier (3-fold CrossValidator)
        # ------------------------------------------------------------------
        print("[2B] Training Random Forest Classifier (3-fold CV) ...")
        t0 = time.perf_counter()
        rf = RandomForestClassifier(featuresCol="features", labelCol="label", seed=42)
        rf_pipe = Pipeline(stages=[assembler, scaler, rf])
        rf_grid = (
            ParamGridBuilder()
            .addGrid(rf.numTrees, [50, 100])
            .addGrid(rf.maxDepth, [5, 8])
            .build()
        )
        rf_cv = CrossValidator(estimator=rf_pipe, estimatorParamMaps=rf_grid, evaluator=roc_eval, numFolds=3, seed=42)
        rf_cv_model = rf_cv.fit(train_df)
        rf_time = time.perf_counter() - t0
        rf_preds = rf_cv_model.transform(test_df)
        rf_m, rf_roc = evaluate_predictions(rf_preds, "Random Forest", rf_time)
        best_rf = rf_cv_model.bestModel.stages[-1]
        rf_m["best_params"] = {"numTrees": best_rf.getNumTrees, "maxDepth": best_rf.getMaxDepth()}
        model_metrics.append(rf_m)
        roc_curves["Random Forest"] = rf_roc
        feature_importances["Random Forest"] = {
            c: round(float(v), 4) for c, v in zip(FEATURE_COLS, best_rf.featureImportances.toArray())
        }
        print(f"    RF -> ROC-AUC={rf_m['roc_auc']}, PR-AUC={rf_m['pr_auc']}, F1={rf_m['f1_score']}, Acc={rf_m['accuracy']} ({rf_time:.1f}s)")

        # ------------------------------------------------------------------
        # 2C. Model 3: Gradient-Boosted Trees (GBTClassifier, 3-fold CV)
        # ------------------------------------------------------------------
        print("[2C] Training Gradient-Boosted Trees (3-fold CV) ...")
        t0 = time.perf_counter()
        gbt = GBTClassifier(featuresCol="features", labelCol="label", seed=42)
        gbt_pipe = Pipeline(stages=[assembler, scaler, gbt])
        gbt_grid = (
            ParamGridBuilder()
            .addGrid(gbt.maxDepth, [3, 5])
            .addGrid(gbt.maxIter, [30, 60])
            .build()
        )
        gbt_cv = CrossValidator(estimator=gbt_pipe, estimatorParamMaps=gbt_grid, evaluator=roc_eval, numFolds=3, seed=42)
        gbt_cv_model = gbt_cv.fit(train_df)
        gbt_time = time.perf_counter() - t0
        gbt_preds = gbt_cv_model.transform(test_df)
        gbt_m, gbt_roc = evaluate_predictions(gbt_preds, "Gradient-Boosted Trees", gbt_time)
        best_gbt = gbt_cv_model.bestModel.stages[-1]
        gbt_m["best_params"] = {"maxDepth": best_gbt.getMaxDepth(), "maxIter": best_gbt.getMaxIter()}
        model_metrics.append(gbt_m)
        roc_curves["Gradient-Boosted Trees"] = gbt_roc
        feature_importances["Gradient-Boosted Trees"] = {
            c: round(float(v), 4) for c, v in zip(FEATURE_COLS, best_gbt.featureImportances.toArray())
        }
        print(f"    GBT -> ROC-AUC={gbt_m['roc_auc']}, PR-AUC={gbt_m['pr_auc']}, F1={gbt_m['f1_score']}, Acc={gbt_m['accuracy']} ({gbt_time:.1f}s)")

        # Save best model predictions to HDFS
        best_m = max(model_metrics, key=lambda x: x["roc_auc"])
        best_preds_map = {
            "Logistic Regression": lr_preds,
            "Random Forest": rf_preds,
            "Gradient-Boosted Trees": gbt_preds,
        }
        best_preds_df = best_preds_map[best_m["model"]]
        best_preds_df.select("CustomerID", "label", "prediction", "HistRecency", "HistFrequency", "HistMonetary").coalesce(1).write.mode("overwrite").option("header", "true").csv(f"{HDFS_ML_OUT}/best_churn_predictions")

        results["supervised_models"] = model_metrics
        results["best_model"] = best_m["model"]
        results["feature_importances"] = feature_importances

        # ------------------------------------------------------------------
        # 3. Unsupervised Bonus Track: PySpark MLlib K-Means Clustering
        # ------------------------------------------------------------------
        print("\n[3] Running PySpark MLlib K-Means Clustering (k = 2..7) ...")
        df_cust = spark.read.parquet(f"{HDFS_PROCESSED}/customer_features").cache()
        km_cols = ["Recency", "LogFrequency", "LogMonetary", "UniqueProductsBought", "CustomerCancelRate"]
        km_assembler = VectorAssembler(inputCols=km_cols, outputCol="km_raw")
        km_scaler = StandardScaler(inputCol="km_raw", outputCol="km_features", withStd=True, withMean=True)
        km_prep = Pipeline(stages=[km_assembler, km_scaler]).fit(df_cust).transform(df_cust).cache()

        clust_eval = ClusteringEvaluator(featuresCol="km_features", predictionCol="cluster", metricName="silhouette")
        k_scores = []
        km_models = {}
        for k in range(2, 8):
            km = KMeans(featuresCol="km_features", predictionCol="cluster", k=k, seed=42, maxIter=30)
            m = km.fit(km_prep)
            pred_k = m.transform(km_prep)
            sil = float(clust_eval.evaluate(pred_k))
            wssse = float(m.summary.trainingCost)
            k_scores.append({"k": k, "silhouette": round(sil, 4), "wssse": round(wssse, 2)})
            km_models[k] = (m, pred_k)
            print(f"    k={k}: Silhouette={sil:.4f}, WSSSE={wssse:,.1f}")

        # Pick best k >= 3 (or overall best) for actionable segmentation; report both!
        best_k_overall = max(k_scores, key=lambda x: x["silhouette"])["k"]
        chosen_k = 4 if best_k_overall == 2 else best_k_overall
        _, best_km_preds = km_models[chosen_k]

        cluster_profile_pdf = (
            best_km_preds
            .groupBy("cluster")
            .agg(
                F.count("*").alias("customers"),
                F.round(F.avg("Recency"), 1).alias("avg_recency"),
                F.round(F.avg("Frequency"), 1).alias("avg_frequency"),
                F.round(F.avg("Monetary"), 2).alias("avg_monetary"),
                F.round(F.sum("Monetary"), 2).alias("total_revenue"),
                F.round(F.avg("UniqueProductsBought"), 1).alias("avg_unique_skus"),
                F.round(F.avg("CustomerCancelRate") * 100, 2).alias("avg_cancel_rate_pct"),
            )
            .orderBy(F.desc("avg_monetary"))
            .toPandas()
        )
        best_km_preds.select("CustomerID", "cluster", "Recency", "Frequency", "Monetary", "RFM_Segment").coalesce(1).write.mode("overwrite").option("header", "true").csv(f"{HDFS_ML_OUT}/kmeans_customer_clusters")

        results["kmeans"] = {
            "features_used": km_cols,
            "k_evaluation": k_scores,
            "best_silhouette_k": best_k_overall,
            "profiled_k": chosen_k,
            "cluster_profiles": cluster_profile_pdf.to_dict(orient="records"),
        }
        print(f"    K-Means (k={chosen_k}) profiles:\n{cluster_profile_pdf.to_string(index=False)}")

        # ------------------------------------------------------------------
        # 4. Generate 4 Publication-Ready MLlib Charts (18..21)
        # ------------------------------------------------------------------
        # Chart 18: ROC Curves & Model Metric Comparison
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
        palette_m = {"Logistic Regression": "#2980b9", "Random Forest": "#27ae60", "Gradient-Boosted Trees": "#e67e22"}
        for m in model_metrics:
            name = m["model"]
            fpr, tpr = roc_curves[name]
            axes[0].plot(fpr, tpr, linewidth=2.3, color=palette_m[name], label=f"{name} (AUC = {m['roc_auc']:.4f})")
        axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Classifier (0.50)")
        axes[0].set_title("ROC Curves — 90-Day Customer Churn Prediction")
        axes[0].set_xlabel("False Positive Rate")
        axes[0].set_ylabel("True Positive Rate")
        axes[0].legend(loc="lower right")

        comp_m_df = pd.DataFrame(model_metrics)
        metric_cols = ["roc_auc", "pr_auc", "accuracy", "f1_score"]
        metric_labels = ["ROC-AUC", "PR-AUC", "Accuracy", "F1-Score"]
        x = np.arange(len(metric_cols))
        width = 0.25
        for idx, m in enumerate(model_metrics):
            vals = [m[c] for c in metric_cols]
            axes[1].bar(x + (idx - 1) * width, vals, width=width, color=palette_m[m["model"]], label=m["model"])
            for j, v in enumerate(vals):
                axes[1].text(x[j] + (idx - 1) * width, v + 0.012, f"{v:.3f}", ha="center", fontsize=8, rotation=0)
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(metric_labels)
        axes[1].set_ylim(0.5, 1.0)
        axes[1].set_ylabel("Score")
        axes[1].set_title("PySpark MLlib Classifier Evaluation Comparison (Test Set)")
        axes[1].legend(loc="lower right")
        save_fig(fig, "18_phase4_mllib_roc_and_metrics.png")
        generated_figs.append("18_phase4_mllib_roc_and_metrics.png")

        # Chart 19: Confusion Matrices for All 3 Models
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        for ax, m in zip(axes, model_metrics):
            cm = m["confusion_matrix"]
            mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
            sns.heatmap(mat, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                        xticklabels=["Pred Retained", "Pred Churned"],
                        yticklabels=["True Retained", "True Churned"])
            ax.set_title(f"{m['model']}\n(Acc={m['accuracy']:.3f}, F1={m['f1_score']:.3f})")
        save_fig(fig, "19_phase4_mllib_confusion_matrices.png")
        generated_figs.append("19_phase4_mllib_confusion_matrices.png")

        # Chart 20: Feature Importance Comparison (Random Forest vs GBT)
        rf_imp = pd.Series(feature_importances["Random Forest"]).sort_values(ascending=True)
        gbt_imp = pd.Series(feature_importances["Gradient-Boosted Trees"]).reindex(rf_imp.index)
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
        axes[0].barh(rf_imp.index, rf_imp.values, color="#27ae60")
        axes[0].set_title("Random Forest — Feature Importance")
        axes[0].set_xlabel("Importance Weight")
        for idx, val in enumerate(rf_imp.values):
            axes[0].text(val + 0.004, idx, f"{val:.3f}", va="center", fontsize=8.5)

        gbt_s = gbt_imp.sort_values(ascending=True)
        axes[1].barh(gbt_s.index, gbt_s.values, color="#e67e22")
        axes[1].set_title("Gradient-Boosted Trees — Feature Importance")
        axes[1].set_xlabel("Importance Weight")
        for idx, val in enumerate(gbt_s.values):
            axes[1].text(val + 0.004, idx, f"{val:.3f}", va="center", fontsize=8.5)
        save_fig(fig, "20_phase4_mllib_feature_importance.png")
        generated_figs.append("20_phase4_mllib_feature_importance.png")

        # Chart 21: K-Means Silhouette + Elbow + Cluster Revenue Profile
        ks_df = pd.DataFrame(k_scores)
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
        ax1 = axes[0]
        ax1.plot(ks_df["k"], ks_df["silhouette"], marker="o", linewidth=2.3, color="#2980b9", label="Silhouette Score")
        ax1.set_xlabel("Number of Clusters (k)")
        ax1.set_ylabel("Silhouette Score (Higher is Better)", color="#2980b9")
        ax1.set_title("PySpark MLlib K-Means Selection (Silhouette & WSSSE)")
        ax2 = ax1.twinx()
        ax2.plot(ks_df["k"], ks_df["wssse"], marker="s", linestyle="--", linewidth=2, color="#c0392b", label="WSSSE (Elbow)")
        ax2.set_ylabel("Within-Set Sum of Squared Errors (WSSSE)", color="#c0392b")
        ax2.grid(False)
        l1, lb1 = ax1.get_legend_handles_labels()
        l2, lb2 = ax2.get_legend_handles_labels()
        ax1.legend(l1 + l2, lb1 + lb2, loc="upper right")

        cp_s = cluster_profile_pdf.sort_values("total_revenue", ascending=True)
        c_labels = [f"Cluster {r.cluster}\n(n={r.customers:,}, F={r.avg_frequency:.1f})" for r in cp_s.itertuples()]
        axes[1].barh(c_labels, cp_s["total_revenue"] / 1e6, color="#8e44ad")
        axes[1].set_title(f"K-Means (k={chosen_k}) Customer Clusters by Total Revenue")
        axes[1].set_xlabel("Total Revenue (£ Millions)")
        for idx, val in enumerate(cp_s["total_revenue"]):
            axes[1].text(val / 1e6 + 0.15, idx, f"£{val/1e6:.2f}M", va="center", fontsize=9)
        save_fig(fig, "21_phase4_kmeans_clustering.png")
        generated_figs.append("21_phase4_kmeans_clustering.png")

        # Upload charts to HDFS
        jvm = spark._jvm
        fs = jvm.org.apache.hadoop.fs.FileSystem.get(spark._jsc.hadoopConfiguration())
        for fname in generated_figs:
            fs.copyFromLocalFile(
                False,
                True,
                jvm.org.apache.hadoop.fs.Path(os.path.join(FIG_DIR, fname)),
                jvm.org.apache.hadoop.fs.Path(f"{HDFS_REPORTS_VIZ}/{fname}"),
            )
        print(f"[HDFS] Uploaded {len(generated_figs)} Phase 4 charts -> {HDFS_REPORTS_VIZ}")

        results["elapsed_seconds"] = round(time.time() - t_total, 2)
        with open(RESULTS_JSON, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\n[DONE] Phase 4 MLlib complete in {results['elapsed_seconds']}s -> {RESULTS_JSON}")

    finally:
        spark.stop()
        print("SparkSession stopped cleanly.")


if __name__ == "__main__":
    main()
