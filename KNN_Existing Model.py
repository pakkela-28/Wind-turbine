
from flask import Flask, render_template, request
import os
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import RandomForestRegressor
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.sql.functions import substring
from pyspark.sql.types import IntegerType

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    spark = SparkSession.builder.master("local").appName("wind_turbine_project").config("spark.ui.port", "4041").getOrCreate()
    spark_df = spark.read.csv('T1.csv', header=True, inferSchema=True)
    spark_df = spark_df.withColumn("month", substring("date/time", 4, 2).cast(IntegerType()))
    spark_df = spark_df.withColumn("hour", substring("date/time", 12, 2).cast(IntegerType()))
    spark_df = spark_df.withColumn("day", substring("date/time", 12, 2).cast(IntegerType()))
    spark_df = spark_df.withColumn('activepower', spark_df['lv activepower (kw)'])
    variables = ['month', 'hour', 'Wind Speed (m/s)', 'Wind Direction (°)']
    vectorAssembler = VectorAssembler(inputCols=variables, outputCol='features')
    va_df = vectorAssembler.transform(spark_df)
    splits = va_df.randomSplit([0.8, 0.2])
    train_df = splits[0]
    test_df = splits[1]
    knn_model = RandomForestRegressor(featuresCol='features', labelCol='activepower', numTrees=10)
    knn_model = knn_model.fit(train_df)
    predictions = knn_model.transform(test_df)
    train_count = train_df.count()
    test_count = test_df.count()
    predictions_df = predictions.select('activepower', 'prediction').toPandas()
    evaluator_r2 = RegressionEvaluator(labelCol='activepower', predictionCol='prediction', metricName='r2')
    r2 = evaluator_r2.evaluate(predictions)
    if request.method == "POST":
        n = int(request.form.get("n"))
        predictions_df = predictions_df.sample(n, random_state=42)
    else:
        predictions_df = predictions_df.sample(10)
    return render_template("output.html", train_count=train_count, test_count=test_count, predictions_df=predictions_df, r2=r2)


if __name__ == "__main__":
    os.system("start chrome.exe --guest --start-maximized http://127.0.0.1:5000")
    app.run()