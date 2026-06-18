from flask import Flask, render_template, request
from pyspark.sql import SparkSession
from pyspark.sql.functions import substring
from pyspark.sql.types import IntegerType
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import GBTRegressor
from pyspark.ml.evaluation import RegressionEvaluator

app = Flask(__name__)

# -----------------------------
# Spark Session
# -----------------------------
spark = SparkSession.builder \
    .appName("WindTurbinePrediction") \
    .getOrCreate()

# -----------------------------
# Load Dataset
# -----------------------------
df = spark.read.csv("T1.csv", header=True, inferSchema=True)
df = df.dropna()

# -----------------------------
# Rename columns
# -----------------------------
df = df.withColumnRenamed("LV ActivePower (kW)", "activepower")
df = df.withColumnRenamed("Wind Speed (m/s)", "windspeed")
df = df.withColumnRenamed("Wind Direction (°)", "winddirection")

# -----------------------------
# Feature Engineering
# -----------------------------
df = df.withColumn("month", substring("Date/Time", 4, 2).cast(IntegerType()))
df = df.withColumn("hour", substring("Date/Time", 12, 2).cast(IntegerType()))

# -----------------------------
# Feature Vector
# -----------------------------
features = ["month", "hour", "windspeed", "winddirection"]
assembler = VectorAssembler(inputCols=features, outputCol="features", handleInvalid="skip")
df = assembler.transform(df)

# -----------------------------
# Train Test Split
# -----------------------------
train, test = df.randomSplit([0.8, 0.2], seed=42)
train_count = train.count()
test_count = test.count()

# -----------------------------
# Train Model
# -----------------------------
gbt = GBTRegressor(featuresCol="features", labelCol="activepower", maxIter=10)
model = gbt.fit(train)

# -----------------------------
# Predictions
# -----------------------------
predictions = model.transform(test)

# -----------------------------
# Accuracy
# -----------------------------
evaluator = RegressionEvaluator(labelCol="activepower", predictionCol="prediction", metricName="r2")
r2 = evaluator.evaluate(predictions)

# -----------------------------
# Convert to pandas
# -----------------------------
predictions_pd = predictions.select("activepower", "prediction").toPandas()

# -----------------------------
# Condition Logic
# -----------------------------
def condition(row):
    error = abs(row["activepower"] - row["prediction"])
    error_percent = (error / row["activepower"]) * 100
    if error_percent < 10:
        cond = "Healthy"
    elif error_percent < 25:
        cond = "Warning"
    else:
        cond = "Critical"
    return error_percent, cond

predictions_pd["error_percent"], predictions_pd["Condition"] = zip(*predictions_pd.apply(condition, axis=1))

# -----------------------------
# ROUTES
# -----------------------------
@app.route("/")
def dashboard():
    return render_template("dashboard.html")

@app.route("/output")
def output():
    return render_template("output.html", train_count=train_count, test_count=test_count, r2=r2)

# ⭐ RESULTS PAGE
@app.route("/results", methods=["POST"])
def results():
    # Get input from user
    n_str = request.form.get("n", "").strip()

    if not n_str:
        return "⚠ Please enter the number of samples.", 400

    try:
        n = int(n_str)
    except ValueError:
        return "⚠ Invalid number entered.", 400

    if n <= 0:
        return "⚠ Number must be greater than 0.", 400

    n = min(n, len(predictions_pd))
    table_data = predictions_pd.iloc[:n]

    return render_template("results.html", predictions_df=table_data, n=n)

# -----------------------------
# RUN SERVER
# -----------------------------
if __name__ == "__main__":
    app.run(debug=True)