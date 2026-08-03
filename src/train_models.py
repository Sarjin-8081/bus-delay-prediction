"""
Step 4: Train and compare 3 regression models to predict delay_minutes.

Satisfies the brief's "Model requirement: compare a minimum of 3 models"
and demonstrates a documented PySpark MLlib pipeline (VectorAssembler,
stages, evaluation) as required.
"""
from pathlib import Path

from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StringIndexer
from pyspark.ml.regression import LinearRegression, RandomForestRegressor, GBTRegressor
from pyspark.ml.evaluation import RegressionEvaluator

from spark_utils import get_spark_session, show_partition_info

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(exist_ok=True)


def load_dataset(spark):
    df = spark.read.parquet(str(PROCESSED_DIR / "delay_dataset"))
    show_partition_info(df, "delay_dataset (for training)")
    return df


def build_feature_pipeline_stages():
    route_indexer = StringIndexer(inputCol="route_id", outputCol="route_index", handleInvalid="keep")
    assembler = VectorAssembler(
        inputCols=["route_index", "current_stop_sequence", "scheduled_seconds"],
        outputCol="features",
    )
    return [route_indexer, assembler]


def evaluate(predictions, model_name: str) -> dict:
    metrics = {}
    for metric in ["rmse", "mae", "r2"]:
        evaluator = RegressionEvaluator(labelCol="delay_minutes", predictionCol="prediction", metricName=metric)
        metrics[metric] = evaluator.evaluate(predictions)
    print(f"{model_name}: RMSE={metrics['rmse']:.3f}  MAE={metrics['mae']:.3f}  R2={metrics['r2']:.3f}")
    return metrics


def main():
    spark = get_spark_session()
    df = load_dataset(spark)

    train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)
    train_df.cache()

    prep_stages = build_feature_pipeline_stages()

    models = {
        "LinearRegression": LinearRegression(labelCol="delay_minutes", featuresCol="features"),
        "RandomForest": RandomForestRegressor(labelCol="delay_minutes", featuresCol="features", numTrees=50, maxBins=600),
        "GBTRegressor": GBTRegressor(labelCol="delay_minutes", featuresCol="features", maxIter=50, maxBins=600),
    }

    results = {}
    for name, estimator in models.items():
        pipeline = Pipeline(stages=prep_stages + [estimator])
        fitted = pipeline.fit(train_df)
        predictions = fitted.transform(test_df)
        results[name] = evaluate(predictions, name)
        fitted.write().overwrite().save(str(MODELS_DIR / name))

    print("\n=== Model comparison summary ===")
    for name, m in results.items():
        print(f"{name:20s} RMSE={m['rmse']:.3f}  MAE={m['mae']:.3f}  R2={m['r2']:.3f}")

    # Use this table directly in the report's "Results and Evaluation" section.
    return results


if __name__ == "__main__":
    main()
