"""
Offline training.

1. Read the AI4I 2020 CSV and clean the column names.
2. Stratified split: 70 % history for training, 30 % held out.
   The held-out part is saved as stream_part.csv; the producer replays it through Kafka.
3. Fit an MLlib pipeline (feature engineering + encoding + scaling + classifier)
   for three algorithms and compare them on the held-out set.
4. Save the best pipeline model and all metrics (metrics.json).
"""
import json
import os
import time

from pyspark.ml import Pipeline
from pyspark.ml.classification import (LogisticRegression, RandomForestClassifier,
                                       GBTClassifier)
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import (SQLTransformer, StringIndexer, OneHotEncoder,
                                VectorAssembler, StandardScaler)
from pyspark.sql import functions as F

from common import (RAW_CSV, STREAM_CSV, MODEL_DIR, OUTPUT_DIR, RENAME, LEAKY,
                    NUMERIC, spark_session)

SEED = 42
TRAIN_FRACTION = 0.7


def load(spark):
    df = spark.read.csv(RAW_CSV, header=True, inferSchema=True)
    for old, new in RENAME.items():
        df = df.withColumnRenamed(old, new)
    for c in NUMERIC:
        df = df.withColumn(c, F.col(c).cast("double"))
    # Human-readable failure type, used only for the dashboard (never as a feature)
    ftype = F.lit("No failure")
    for c in reversed(LEAKY):
        ftype = F.when(F.col(c) == 1, F.lit(c)).otherwise(ftype)
    return df.withColumn("failure_type", ftype)


def build_pipeline(classifier):
    # Derived physical features. They live INSIDE the pipeline, so streaming data
    # gets exactly the same transformation as the training data.
    engineer = SQLTransformer(statement="""
        SELECT *,
               process_temp_k - air_temp_k                AS temp_diff_k,
               torque_nm * rpm * 2 * 3.141592653589793 / 60 AS power_w,
               torque_nm * tool_wear_min                  AS wear_x_torque
        FROM __THIS__""")
    indexer = StringIndexer(inputCol="type", outputCol="type_idx", handleInvalid="keep",
                            stringOrderType="alphabetAsc")
    encoder = OneHotEncoder(inputCols=["type_idx"], outputCols=["type_ohe"])
    assembler = VectorAssembler(
        inputCols=NUMERIC + ["temp_diff_k", "power_w", "wear_x_torque", "type_ohe"],
        outputCol="raw_features", handleInvalid="skip")
    scaler = StandardScaler(inputCol="raw_features", outputCol="features",
                            withMean=True, withStd=True)
    return Pipeline(stages=[engineer, indexer, encoder, assembler, scaler, classifier])


def evaluate(pred):
    pred = pred.cache()
    auc = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderROC") \
        .evaluate(pred)
    pr_auc = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderPR") \
        .evaluate(pred)
    c = pred.groupBy("label", "prediction").count().collect()
    cm = {(int(r["label"]), int(r["prediction"])): r["count"] for r in c}
    tp, fp = cm.get((1, 1), 0), cm.get((0, 1), 0)
    fn, tn = cm.get((1, 0), 0), cm.get((0, 0), 0)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    pred.unpersist()
    return {
        "auc_roc": round(auc, 4), "auc_pr": round(pr_auc, 4),
        "accuracy": round((tp + tn) / max(tp + tn + fp + fn, 1), 4),
        "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def main():
    if not os.path.exists(RAW_CSV):
        raise SystemExit(f"Dataset not found: {RAW_CSV}\n"
                         "Download ai4i2020.csv (see README) and put it in the data folder.")
    already_trained = (os.path.exists(os.path.join(MODEL_DIR, "metadata"))
                       and os.path.exists(STREAM_CSV))
    if already_trained and os.getenv("RETRAIN", "false").lower() != "true":
        print("Model already trained - skipping (set RETRAIN=true to train again).")
        return

    spark = spark_session("pm-train")
    df = load(spark).cache()
    total = df.count()

    # Stratified split so both parts keep the same failure ratio
    train = df.sampleBy("label", {0: TRAIN_FRACTION, 1: TRAIN_FRACTION}, seed=SEED)
    test = df.join(train.select("udi"), on="udi", how="left_anti")
    train, test = train.cache(), test.cache()

    # Class weights: failures are rare, so give them more weight (balanced weighting)
    n_train = train.count()
    n_pos = train.filter("label = 1").count()
    w_pos = n_train / (2.0 * n_pos)
    w_neg = n_train / (2.0 * (n_train - n_pos))
    train_w = train.withColumn(
        "weight", F.when(F.col("label") == 1, w_pos).otherwise(w_neg))

    candidates = {
        "logistic_regression": LogisticRegression(
            labelCol="label", weightCol="weight", maxIter=100, regParam=0.01),
        "random_forest": RandomForestClassifier(
            labelCol="label", weightCol="weight", numTrees=150, maxDepth=10, seed=SEED),
        "gbt": GBTClassifier(
            labelCol="label", weightCol="weight", maxIter=80, maxDepth=5, seed=SEED),
    }

    results, models = {}, {}
    for name, clf in candidates.items():
        t0 = time.time()
        model = build_pipeline(clf).fit(train_w)
        metrics = evaluate(model.transform(test))
        metrics["train_seconds"] = round(time.time() - t0, 1)
        results[name], models[name] = metrics, model
        print(f"{name:20s} {metrics}")

    best = max(results, key=lambda k: (results[k]["f1"], results[k]["auc_pr"]))
    best_model = models[best]
    best_model.write().overwrite().save(MODEL_DIR)

    # Feature importances (tree models only)
    importances = {}
    clf_model = best_model.stages[-1]
    if hasattr(clf_model, "featureImportances"):
        attrs = best_model.transform(test.limit(1)).schema["raw_features"] \
            .metadata["ml_attr"]["attrs"]
        names = sorted([a for group in attrs.values() for a in group],
                       key=lambda a: a["idx"])
        imp = clf_model.featureImportances.toArray()
        importances = {a["name"]: round(float(imp[a["idx"]]), 4) for a in names}
        importances = dict(sorted(importances.items(), key=lambda kv: -kv[1]))

    # Held-out rows -> CSV that the producer will replay (shuffled, like random arrivals)
    stream_rows = test.orderBy(F.rand(seed=SEED)).drop(*LEAKY).toPandas()
    stream_rows.to_csv(STREAM_CSV, index=False)

    summary = {
        "dataset_rows": total,
        "train_rows": n_train, "test_rows": len(stream_rows),
        "train_failure_rate": round(n_pos / n_train, 4),
        "class_weights": {"failure": round(w_pos, 3), "normal": round(w_neg, 3)},
        "models": results,
        "best_model": best,
        "feature_importances": importances,
    }
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nBest model: {best} -> saved to {MODEL_DIR}")
    print(f"Held-out rows for streaming: {len(stream_rows)} -> {STREAM_CSV}")
    spark.stop()


if __name__ == "__main__":
    main()
