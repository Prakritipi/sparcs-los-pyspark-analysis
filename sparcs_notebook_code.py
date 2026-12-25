# ---- code cell 1 ----
import getpass
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
import urllib.request

IN_COLAB = "google.colab" in sys.modules

if IN_COLAB:
    JAVA_HOME = "/usr/lib/jvm/java-17-openjdk-amd64"
    if not os.path.exists(os.path.join(JAVA_HOME, "bin", "java")):
        subprocess.run(["apt-get", "update", "-qq"], check=True)
        subprocess.run(["apt-get", "install", "-y", "-qq", "openjdk-17-jdk-headless"], check=True)
    os.environ["JAVA_HOME"] = JAVA_HOME
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyspark==4.3.0"], check=True)

# ---- code cell 2 ----
from pyspark.ml import Pipeline
from pyspark.ml.classification import GBTClassifier, LogisticRegression, RandomForestClassifier
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import BinaryClassificationEvaluator, ClusteringEvaluator, RegressionEvaluator
from pyspark.ml.feature import OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.ml.regression import GBTRegressor, LinearRegression
from pyspark.sql import SparkSession, functions as F

spark = (
    SparkSession.builder
    .appName("sparcs-los-20k")
    .master("local[*]")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.shuffle.partitions", "8")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("ERROR")

print("User:", getpass.getuser())
print("Machine:", platform.node(), "|", platform.system(), platform.release())
print("Python:", sys.version.split()[0])
print("Spark:", spark.version)
print("Cores:", spark.sparkContext.defaultParallelism)
print("Spark UI:", spark.sparkContext.uiWebUrl)

# ---- code cell 3 ----
BASE = "/content" if IN_COLAB else os.getcwd()
DATA_DIR = os.path.join(BASE, "data")
OUT_DIR = os.path.join(BASE, "output")
TABLEAU_DIR = os.path.join(OUT_DIR, "tableau")
FULL_CSV = os.path.join(DATA_DIR, "sparcs_2023_full.csv")
SAMPLE_CSV = os.path.join(DATA_DIR, "sparcs_2023_sample.csv")
CLEAN_DIR = os.path.join(DATA_DIR, "sparcs_2023_clean.parquet")
SOURCE_URL = "https://health.data.ny.gov/api/v3/views/46xm-urtu/export.csv"

SAMPLE_ROWS = 20000
SEED = 42
LONG_STAY = 7
MIN_HOSPITAL_DISCHARGES = 50

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(TABLEAU_DIR, exist_ok=True)

# ---- code cell 4 ----
import os
import urllib.request
import shutil
from pyspark.sql import functions as F

def fetch(url, path):
    with urllib.request.urlopen(url) as response, open(path + ".part", "wb") as out:
        shutil.copyfileobj(response, out, length=1 << 20)
    os.replace(path + ".part", path)

if not os.path.exists(SAMPLE_CSV):
    if not os.path.exists(FULL_CSV):
        print("Downloading the 2023 file. It is large, so this takes a few minutes.")
        try:
            fetch(SOURCE_URL, FULL_CSV)
        except OSError as err:
            raise RuntimeError(f"Download failed: {err}. Upload the CSV to {FULL_CSV} and run this cell again.") from err

    full = spark.read.csv(FULL_CSV, header=True, inferSchema=False, escape='"')
    sample = full.orderBy(F.rand(SEED)).limit(SAMPLE_ROWS)

    tmp = os.path.join(DATA_DIR, "_sample_tmp")
    (sample.coalesce(1).write.mode("overwrite")
     .option("header", True).option("escape", '"').csv(tmp))
    part = next(f for f in os.listdir(tmp) if f.startswith("part-") and f.endswith(".csv"))
    shutil.move(os.path.join(tmp, part), SAMPLE_CSV)
    shutil.rmtree(tmp)

print(SAMPLE_CSV, f"{os.path.getsize(SAMPLE_CSV) / 1e6:.1f} MB")

# ---- code cell 5 ----
import re
from pyspark.sql import functions as F

def to_snake(name):
    return re.sub(r"[^0-9a-zA-Z]+", "_", name.strip().lower()).strip("_")

raw = spark.read.csv(SAMPLE_CSV, header=True, inferSchema=False, escape='"')
raw = raw.toDF(*[to_snake(c) for c in raw.columns]).cache()

REQUIRED = [
    "hospital_service_area", "hospital_county", "permanent_facility_id", "facility_name",
    "age_group", "gender", "race", "ethnicity", "length_of_stay", "type_of_admission",
    "discharge_year", "apr_mdc_description", "payment_typology_1",
    "emergency_department_indicator", "total_charges", "total_costs",
 ]
absent = [c for c in REQUIRED if c not in raw.columns]
if absent:
    raise ValueError(f"Columns not found in the file: {absent}")

n_raw = raw.count()
print(f"{n_raw:,} rows, {len(raw.columns)} columns")
raw.printSchema()

missing_counts = raw.select([
    F.sum(F.when(F.col(c).isNull() | (F.trim(F.col(c)) == ""), 1).otherwise(0)).alias(c)
    for c in raw.columns
]).first().asDict()

missing = spark.createDataFrame(
    [(c, int(v), round(100 * v / n_raw, 2)) for c, v in missing_counts.items() if v],
    "column string, missing long, pct double",
).orderBy(F.desc("missing"))
missing.show(40, truncate=False)

print("Exact duplicate rows:", n_raw - raw.dropDuplicates().count())
print("Stays recorded as 120 days or more:", raw.filter(F.trim("length_of_stay").startswith("120")).count())

for c in ["age_group", "type_of_admission", "payment_typology_1"]:
    raw.groupBy(c).count().orderBy(F.desc("count")).show(truncate=False)

# ---- code cell 6 ----
import time
from pyspark.sql import functions as F

REQUIRED_TEXT = ["age_group", "type_of_admission", "permanent_facility_id", "facility_name"]
CATEGORY_COLS = ["gender", "race", "ethnicity", "hospital_service_area", "hospital_county",
                 "emergency_department_indicator", "payment_typology_1", "apr_mdc_description"]

def text_or_null(name):
    value = F.trim(F.col(name))
    return F.when(value == "", F.lit(None)).otherwise(value)

def whole_number(name):
    digits = F.regexp_replace(F.trim(F.col(name)), r"[^0-9]", "")
    return F.when(digits.rlike(r"^[0-9]+$"), digits).cast("int")

def amount(name):
    value = F.regexp_replace(F.trim(F.col(name)), r"[$,]", "")
    return F.when(value.rlike(r"^[0-9]+(\.[0-9]+)?$"), value).cast("double")

def clean(df):
    capped = F.trim(F.col("length_of_stay")).startswith("120")
    df = (df
          .withColumn("los_capped", capped.cast("int"))
          .withColumn("length_of_stay", whole_number("length_of_stay"))
          .withColumn("discharge_year", whole_number("discharge_year"))
          .withColumn("total_charges", amount("total_charges"))
          .withColumn("total_costs", amount("total_costs")))
    for c in REQUIRED_TEXT:
        df = df.withColumn(c, text_or_null(c))
    df = df.dropna(subset=["length_of_stay"] + REQUIRED_TEXT).filter(F.col("length_of_stay") >= 1)
    for c in CATEGORY_COLS:
        df = df.withColumn(c, F.coalesce(text_or_null(c), F.lit("Unknown")))
    return (df
            .withColumn("long_stay", (F.col("length_of_stay") >= LONG_STAY).cast("int"))
            .withColumn("log_los", F.log1p("length_of_stay"))
            .dropDuplicates())

started = time.perf_counter()
clean(raw).write.mode("overwrite").parquet(CLEAN_DIR)
print(f"Cleaned data saved as Parquet in {time.perf_counter() - started:.1f} s")

stays = spark.read.parquet(CLEAN_DIR).cache()
n_clean = stays.count()
print(f"Kept {n_clean:,} of {n_raw:,} rows ({n_clean / n_raw:.2%}), {len(stays.columns)} columns")

def folder_mb(path):
    return sum(os.path.getsize(os.path.join(root, f)) for root, _, files in os.walk(path) for f in files) / 1e6

print(f"CSV sample  {os.path.getsize(SAMPLE_CSV) / 1e6:8.1f} MB")
print(f"Parquet     {folder_mb(CLEAN_DIR):8.1f} MB")

stays.select("length_of_stay", "total_charges", "total_costs").summary(
    "count", "mean", "stddev", "min", "25%", "50%", "75%", "max").show()
stays.groupBy("long_stay").count().withColumn(
    "pct", F.round(100 * F.col("count") / n_clean, 2)).show()

# ---- code cell 7 ----
def to_tableau(df, name):
    tmp = os.path.join(TABLEAU_DIR, "_tmp_" + name)
    (df.coalesce(1).write.mode("overwrite")
     .option("header", True).option("escape", '"').csv(tmp))
    part = next(f for f in os.listdir(tmp) if f.startswith("part-") and f.endswith(".csv"))
    shutil.move(os.path.join(tmp, part), os.path.join(TABLEAU_DIR, name + ".csv"))
    shutil.rmtree(tmp)

stays.createOrReplaceTempView("stays")

MEASURES = """
    COUNT(*) AS discharges,
    ROUND(AVG(length_of_stay), 2) AS avg_los,
    PERCENTILE_APPROX(length_of_stay, 0.5) AS median_los,
    SUM(length_of_stay) AS inpatient_days,
    ROUND(AVG(long_stay) * 100, 2) AS pct_long_stay,
    ROUND(AVG(total_costs), 0) AS avg_cost,
    ROUND(SUM(total_costs), 0) AS total_cost
"""

def summary(cols, min_n=0, order="inpatient_days DESC"):
    keys = ", ".join(cols)
    return spark.sql(f"""
        SELECT {keys}, {MEASURES}
        FROM stays
        GROUP BY {keys}
        HAVING COUNT(*) >= {min_n}
        ORDER BY {order}
    """)

spark.sql(f"SELECT {MEASURES} FROM stays").show(truncate=False)

groupings = {
    "by_age_group": (["age_group"], 0, "age_group"),
    "by_admission_type": (["type_of_admission"], 0, "inpatient_days DESC"),
    "by_age_and_admission": (["age_group", "type_of_admission"], 0, "age_group, type_of_admission"),
    "by_hospital": (["permanent_facility_id", "facility_name", "hospital_service_area", "hospital_county"],
                    MIN_HOSPITAL_DISCHARGES, "inpatient_days DESC"),
    "by_service_area": (["hospital_service_area"], 0, "inpatient_days DESC"),
    "by_payer": (["payment_typology_1"], 0, "inpatient_days DESC"),
    "by_diagnosis_category": (["apr_mdc_description"], 0, "inpatient_days DESC"),
}

for name, (cols, min_n, order) in groupings.items():
    result = summary(cols, min_n, order)
    print("==", name)
    result.show(12, truncate=35)
    to_tableau(result, name)

to_tableau(spark.sql("""
    SELECT LEAST(length_of_stay, 30) AS los_days, COUNT(*) AS discharges
    FROM stays
    GROUP BY 1
    ORDER BY 1
"""), "los_distribution")

spark.sql("""
    WITH hospital_days AS (
        SELECT facility_name, SUM(length_of_stay) AS days
        FROM stays
        GROUP BY facility_name
    ),
    ranked AS (
        SELECT days, NTILE(10) OVER (ORDER BY days DESC) AS decile
        FROM hospital_days
    )
    SELECT COUNT(*) AS hospitals,
           ROUND(SUM(CASE WHEN decile = 1 THEN days END) / SUM(days) * 100, 1) AS top10pct_share_of_days
    FROM ranked
""").show()

# ---- code cell 8 ----
from pyspark.sql import functions as F

BASE_FEATURES = ["age_group", "type_of_admission", "permanent_facility_id"]
EXTENDED_FEATURES = BASE_FEATURES + ["emergency_department_indicator", "gender", "payment_typology_1"]

model_df = (stays.select(*EXTENDED_FEATURES, "long_stay", "length_of_stay", "log_los")
            .dropna()
            .withColumn("row_id", F.monotonically_increasing_id())
            .cache())
model_df.count()

train = model_df.sampleBy("long_stay", {0: 0.70, 1: 0.70}, seed=SEED)
rest = model_df.join(train.select("row_id"), "row_id", "left_anti")
valid = rest.sampleBy("long_stay", {0: 0.50, 1: 0.50}, seed=SEED)
test = rest.join(valid.select("row_id"), "row_id", "left_anti")

positive_rate = train.agg(F.avg("long_stay")).first()[0]
# Fallback weighting if the sample happens to yield 0 or 1 positive rate
positive_rate = max(0.01, min(0.99, positive_rate if positive_rate is not None else 0.5))
train = train.withColumn("weight", F.when(F.col("long_stay") == 1, 0.5 / positive_rate)
                                   .otherwise(0.5 / (1 - positive_rate)))
train, valid, test = train.cache(), valid.cache(), test.cache()

for name, part in [("train", train), ("valid", valid), ("test", test)]:
    row = part.agg(F.count("*").alias("n"), F.avg("long_stay").alias("p")).first()
    print(f"{name:6s} {row['n']:>8,} rows, long-stay share {row['p']:.3f}")

# ---- code cell 9 ----
import time
from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier, GBTClassifier
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

def make_pipeline(features, estimator):
    indexers = [StringIndexer(inputCol=c, outputCol=c + "_idx", handleInvalid="keep") for c in features]
    encoder = OneHotEncoder(inputCols=[c + "_idx" for c in features],
                            outputCols=[c + "_vec" for c in features], handleInvalid="keep")
    assembler = VectorAssembler(inputCols=[c + "_vec" for c in features], outputCol="features")
    return Pipeline(stages=indexers + [encoder, assembler, estimator])

def score_bins(pred):
    rows = (pred.withColumn("p", vector_to_array("probability")[1])
            .withColumn("bin", F.least(F.floor(F.col("p") * 100), F.lit(99)).cast("int"))
            .groupBy("bin")
            .agg(F.sum("long_stay").alias("pos"),
                 F.sum(1 - F.col("long_stay")).alias("neg"),
                 F.sum("p").alias("p_sum"))
            .collect())
    bins = {b: (0, 0, 0.0) for b in range(100)}
    for r in rows:
        bins[r["bin"]] = (r["pos"], r["neg"], r["p_sum"])
    return bins

def metrics_at(bins, threshold):
    cut = int(round(threshold * 100))
    tp = sum(bins[b][0] for b in range(cut, 100))
    fn = sum(bins[b][0] for b in range(cut))
    fp = sum(bins[b][1] for b in range(cut, 100))
    tn = sum(bins[b][1] for b in range(cut))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return dict(threshold=round(threshold, 2), accuracy=(tp + tn) / (tp + tn + fp + fn),
                precision=precision, recall=recall, f1=f1, tp=tp, fp=fp, fn=fn, tn=tn)

def best_threshold(bins):
    grid = [t / 100 for t in range(5, 96)]
    return max(grid, key=lambda t: metrics_at(bins, t)["f1"])

roc_eval = BinaryClassificationEvaluator(labelCol="long_stay", rawPredictionCol="probability",
                                         metricName="areaUnderROC")
pr_eval = BinaryClassificationEvaluator(labelCol="long_stay", rawPredictionCol="probability",
                                        metricName="areaUnderPR")

classifiers = {
    "Logistic Regression": LogisticRegression(labelCol="long_stay", weightCol="weight",
                                              maxIter=50, regParam=0.01),
    "Random Forest": RandomForestClassifier(labelCol="long_stay", weightCol="weight",
                                            numTrees=100, maxDepth=10, subsamplingRate=0.8, seed=SEED),
    "Gradient-Boosted Trees": GBTClassifier(labelCol="long_stay", weightCol="weight",
                                            maxIter=60, maxDepth=6, stepSize=0.1, seed=SEED),
}

test_n = test.count()
test_pos = test.agg(F.sum("long_stay")).first()[0]
test_pos = test_pos if test_pos is not None else 0
results = [dict(features="-", model="Baseline (majority class)", threshold=None,
                accuracy=(test_n - test_pos) / test_n if test_n else 1.0, precision=0.0, recall=0.0, f1=0.0,
                roc_auc=0.5, pr_auc=test_pos / test_n if test_n else 0.0, tp=0, fp=0, fn=test_pos,
                tn=test_n - test_pos, train_s=0.0, valid_pr_auc=None)]
fitted, test_bins = {}, {}

for fset_name, fset in [("base", BASE_FEATURES), ("extended", EXTENDED_FEATURES)]:
    for name, est in classifiers.items():
        started = time.perf_counter()
        model = make_pipeline(fset, est.copy()).fit(train)
        train_s = time.perf_counter() - started

        valid_pred = model.transform(valid)
        threshold = best_threshold(score_bins(valid_pred))
        pred = model.transform(test)
        bins = score_bins(pred)

        row = metrics_at(bins, threshold)
        row.update(features=fset_name, model=name, train_s=round(train_s, 1),
                   valid_pr_auc=pr_eval.evaluate(valid_pred),
                   roc_auc=roc_eval.evaluate(pred), pr_auc=pr_eval.evaluate(pred))
        results.append(row)
        fitted[(fset_name, name)] = model
        test_bins[(fset_name, name)] = bins
        print(f"{fset_name:9s} {name:24s} ROC-AUC {row['roc_auc']:.3f}  PR-AUC {row['pr_auc']:.3f}  "
              f"recall {row['recall']:.3f}  precision {row['precision']:.3f}  ({train_s:.0f} s)")

# ---- code cell 10 ----
cols = ["features", "model", "threshold", "accuracy", "precision", "recall", "f1",
        "roc_auc", "pr_auc", "valid_pr_auc", "tp", "fp", "fn", "tn", "train_s"]
TEXT_COLS = ("features", "model")

class_results = spark.createDataFrame(
    [tuple(None if r[c] is None else (r[c] if c in TEXT_COLS else round(float(r[c]), 4)) for c in cols)
     for r in results],
    "features string, model string, threshold double, accuracy double, precision double, recall double, "
    "f1 double, roc_auc double, pr_auc double, valid_pr_auc double, tp double, fp double, fn double, tn double, train_s double")
class_results.show(truncate=False)
to_tableau(class_results, "model_results")

curve_rows = []
for (fset_name, name), bins in test_bins.items():
    positives = sum(v[0] for v in bins.values())
    negatives = sum(v[1] for v in bins.values())
    for cut in range(100):
        tp = sum(bins[b][0] for b in range(cut, 100))
        fp = sum(bins[b][1] for b in range(cut, 100))
        curve_rows.append((fset_name, name, cut / 100, fp / negatives, tp / positives,
                           tp / (tp + fp) if tp + fp else None))
curves = spark.createDataFrame(curve_rows, "features string, model string, threshold double, "
                                           "fpr double, tpr double, precision double")
to_tableau(curves, "roc_pr_curves")

best = class_results.filter("model != 'Baseline (majority class)'").orderBy(F.desc("valid_pr_auc")).first()
best_key = (best["features"], best["model"])
print(f"Best by validation PR-AUC: {best['model']} ({best['features']} features), threshold {best['threshold']}")
print(f"{'':14s}{'predicted short':>18s}{'predicted long':>18s}")
print(f"{'actual short':14s}{int(best['tn']):>18,}{int(best['fp']):>18,}")
print(f"{'actual long':14s}{int(best['fn']):>18,}{int(best['tp']):>18,}")

bins = test_bins[best_key]
cal_rows = []
for band in range(10):
    span = range(band * 10, band * 10 + 10)
    pos = sum(bins[b][0] for b in span)
    neg = sum(bins[b][1] for b in span)
    p_sum = sum(bins[b][2] for b in span)
    if pos + neg:
        cal_rows.append((band / 10, pos + neg, round(p_sum / (pos + neg), 3), round(pos / (pos + neg), 3)))
calibration = spark.createDataFrame(cal_rows,
    "band_start double, n long, mean_predicted double, observed_rate double")
calibration.show()
to_tableau(calibration, "calibration")

pred = (fitted[best_key].transform(test)
        .withColumn("p", vector_to_array("probability")[1])
        .withColumn("flag", (F.col("p") >= float(best["threshold"])).cast("int")))

def by_group(col):
    flagged_long = F.sum(F.col("flag") * F.col("long_stay"))
    return (pred.groupBy(F.col(col).alias("group"))
            .agg(F.count("*").alias("n"),
                 F.round(F.avg("long_stay"), 3).alias("long_stay_rate"),
                 F.round(F.when(F.sum("long_stay") > 0, flagged_long / F.sum("long_stay")), 3).alias("recall"),
                 F.round(F.when(F.sum("flag") > 0, flagged_long / F.sum("flag")), 3).alias("precision"))
            .withColumn("variable", F.lit(col))
            .orderBy(F.desc("n")))

subgroups = (by_group("age_group")
             .unionByName(by_group("payment_typology_1"))
             .unionByName(by_group("gender")))
subgroups.show(40, truncate=False)
to_tableau(subgroups, "subgroups")

# ---- code cell 11 ----
import math
from pyspark.sql import functions as F

rf_model = fitted.get(("extended", "Random Forest"))
if rf_model:
    rf_sizes = rf_model.stages[len(EXTENDED_FEATURES)].categorySizes
    rf_importance = rf_model.stages[-1].featureImportances.toArray()
    assert len(rf_importance) == sum(rf_sizes)

    start, importance_rows = 0, []
    for col, size in zip(EXTENDED_FEATURES, rf_sizes):
        importance_rows.append((col, round(float(sum(rf_importance[start:start + size])), 4)))
        start += size

    importance = (spark.createDataFrame(importance_rows, "feature string, importance double")
                  .orderBy(F.desc("importance")))
    importance.show()
    to_tableau(importance, "feature_importance")
else:
    print("Random Forest model not found in the fitted models dictionary.")

lr_model = fitted.get(("extended", "Logistic Regression"))
if lr_model:
    lr_sizes = lr_model.stages[len(EXTENDED_FEATURES)].categorySizes
    lr_coef = lr_model.stages[-1].coefficients.toArray()
    assert len(lr_coef) == sum(lr_sizes)

    odds_rows, offset = [], 0
    for i, col in enumerate(EXTENDED_FEATURES):
        if col in ("age_group", "type_of_admission"):
            labels = lr_model.stages[i].labels
            for j in range(1, len(labels)):
                odds_rows.append((col, labels[j], labels[0],
                                  round(math.exp(lr_coef[offset + j] - lr_coef[offset]), 3)))
        offset += lr_sizes[i]

    odds = spark.createDataFrame(odds_rows,
        "feature string, level string, reference string, odds_ratio double")
    odds.orderBy("feature", F.desc("odds_ratio")).show(truncate=False)
    to_tableau(odds, "odds_ratios")
else:
    print("Logistic Regression model not found in the fitted models dictionary.")

# ---- code cell 12 ----
import time
from pyspark.ml.regression import LinearRegression, GBTRegressor
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.sql import functions as F

regressors = {
    "Linear Regression": LinearRegression(labelCol="log_los", maxIter=50, regParam=0.01),
    "GBT Regressor": GBTRegressor(labelCol="log_los", maxIter=60, maxDepth=6, stepSize=0.1, seed=SEED),
}

def regression_scores(pred, name):
    pred = pred.withColumn("pred_days", F.greatest(F.lit(0.0), F.expm1("prediction")))
    rmse = RegressionEvaluator(labelCol="length_of_stay", predictionCol="pred_days",
                               metricName="rmse").evaluate(pred)
    mae = RegressionEvaluator(labelCol="length_of_stay", predictionCol="pred_days",
                              metricName="mae").evaluate(pred)
    r2_log = RegressionEvaluator(labelCol="log_los", predictionCol="prediction",
                                 metricName="r2").evaluate(pred)
    return (name, round(rmse, 3), round(mae, 3), round(r2_log, 4))

mean_log = train.agg(F.avg("log_los")).first()[0]
mean_log = mean_log if mean_log is not None else 0.0
reg_rows = [regression_scores(test.withColumn("prediction", F.lit(mean_log)), "Baseline (mean log LOS)")]

for name, est in regressors.items():
    started = time.perf_counter()
    model = make_pipeline(EXTENDED_FEATURES, est.copy()).fit(train)
    reg_rows.append(regression_scores(model.transform(test), name))
    print(f"{name}: trained in {time.perf_counter() - started:.0f} s")

regression_results = spark.createDataFrame(reg_rows,
    "model string, rmse_days double, mae_days double, r2_log double")
regression_results.show(truncate=False)
to_tableau(regression_results, "regression_results")

# ---- code cell 13 ----
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml import Pipeline
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.sql import functions as F

hospitals = (stays.groupBy("permanent_facility_id", "facility_name", "hospital_service_area")
             .agg(F.count("*").alias("discharges"),
                  F.avg("length_of_stay").alias("avg_los"),
                  F.avg("long_stay").alias("share_long"),
                  F.avg((F.col("type_of_admission") == "Emergency").cast("int")).alias("share_emergency"),
                  F.avg((F.col("age_group") == "70 or Older").cast("int")).alias("share_70plus"),
                  F.avg((F.col("payment_typology_1") == "Medicare").cast("int")).alias("share_medicare"),
                  F.avg("total_costs").alias("avg_cost"))
             .filter(F.col("discharges") >= MIN_HOSPITAL_DISCHARGES)
             .dropna()
             .withColumn("log_discharges", F.log("discharges"))
             .cache())
print(f"Hospitals with at least {MIN_HOSPITAL_DISCHARGES} discharges: {hospitals.count()}")

CLUSTER_FEATURES = ["log_discharges", "avg_los", "share_long", "share_emergency",
                    "share_70plus", "share_medicare", "avg_cost"]
prepared = (Pipeline(stages=[
                VectorAssembler(inputCols=CLUSTER_FEATURES, outputCol="raw_features"),
                StandardScaler(inputCol="raw_features", outputCol="features", withMean=True, withStd=True)])
            .fit(hospitals).transform(hospitals).cache())

silhouette = ClusteringEvaluator(featuresCol="features", metricName="silhouette")
k_rows = []
for k in range(2, 9):
    km = KMeans(k=k, seed=SEED, featuresCol="features").fit(prepared)
    k_rows.append((k, round(silhouette.evaluate(km.transform(prepared)), 4),
                   round(km.summary.trainingCost, 1)))
k_scores = spark.createDataFrame(k_rows, "k int, silhouette double, within_ss double")
k_scores.show()
to_tableau(k_scores, "cluster_k_scores")

best_k = k_scores.orderBy(F.desc("silhouette")).first()["k"]
print("k with the highest silhouette:", best_k)

clustered = (KMeans(k=best_k, seed=SEED, featuresCol="features").fit(prepared)
             .transform(prepared)
             .withColumnRenamed("prediction", "cluster"))

profiles = (clustered.groupBy("cluster")
            .agg(F.count("*").alias("hospitals"),
                 *[F.round(F.avg(c), 3).alias(c) for c in CLUSTER_FEATURES + ["discharges"]])
            .orderBy("cluster"))
profiles.show(truncate=False)
to_tableau(profiles, "cluster_profiles")
to_tableau(clustered.select("permanent_facility_id", "facility_name", "hospital_service_area",
                            "cluster", *CLUSTER_FEATURES, "discharges"), "hospital_clusters")

# ---- code cell 14 ----
import statistics
import time
from pyspark.sql import functions as F

def workload(df):
    cleaned = clean(df)
    cleaned.groupBy("age_group").agg(F.avg("length_of_stay"), F.sum("length_of_stay")).collect()
    cleaned.groupBy("type_of_admission").agg(F.avg("long_stay"), F.avg("total_costs")).collect()
    cleaned.groupBy("facility_name").agg(F.sum("length_of_stay")).collect()

sizes = [n for n in (2500, 5000, 10000) if n < n_raw] + [n_raw]
timing_rows = []
for n in sizes:
    subset = raw.limit(n).cache()
    subset.count()
    runs = []
    for _ in range(3):
        started = time.perf_counter()
        workload(subset)
        runs.append(time.perf_counter() - started)
    subset.unpersist()
    median = statistics.median(runs)
    timing_rows.append((n, round(median, 2), round(min(runs), 2), round(max(runs), 2), round(n / median)))
    print(f"{n:>8,} rows   median {median:6.2f} s")

scalability = spark.createDataFrame(timing_rows,
    "records long, median_s double, min_s double, max_s double, records_per_s long")
scalability.show()
to_tableau(scalability, "scalability")

# ---- code cell 15 ----
hospitals = (stays.groupBy("permanent_facility_id", "facility_name", "hospital_service_area")
    .agg(F.count("*").alias("discharges"),
         F.avg("length_of_stay").alias("avg_los"),
         F.avg("long_stay").alias("share_long"),
         F.avg((F.col("type_of_admission") == "Emergency").cast("int")).alias("share_emergency"),
         F.avg((F.col("age_group") == "70 or Older").cast("int")).alias("share_70plus"),
         F.avg((F.col("payment_typology_1") == "Medicare").cast("int")).alias("share_medicare"),
         F.avg("total_costs").alias("avg_cost"))
    .filter(F.col("discharges") >= MIN_HOSPITAL_DISCHARGES)
    .withColumn("log_discharges", F.log("discharges"))
    .cache())

CLUSTER_FEATURES = ["log_discharges", "avg_los", "share_long", "share_emergency",
                    "share_70plus", "share_medicare", "avg_cost"]
assembler = VectorAssembler(inputCols=CLUSTER_FEATURES, outputCol="raw_features")
scaler = StandardScaler(inputCol="raw_features", outputCol="features", withMean=True, withStd=True)
prepared = Pipeline(stages=[assembler, scaler]).fit(hospitals).transform(hospitals).cache()
print("Hospitals:", prepared.count())

silhouette = ClusteringEvaluator(featuresCol="features", metricName="silhouette")
k_rows = []
for k in range(2, 9):
    km = KMeans(k=k, seed=SEED, featuresCol="features").fit(prepared)
    k_rows.append((k, round(silhouette.evaluate(km.transform(prepared)), 4), round(km.summary.trainingCost, 1)))
k_scores = spark.createDataFrame(k_rows, "k int, silhouette double, within_ss double")
k_scores.show()
to_tableau(k_scores, "cluster_k_scores")

# ---- code cell 16 ----
best_k = k_scores.orderBy(F.desc("silhouette")).first()["k"]
# if the best silhouette is k = 2, a slightly larger k is often more useful to planners;
# set best_k by hand here and explain the choice in the report
print("k chosen:", best_k)

kmeans = KMeans(k=best_k, seed=SEED, featuresCol="features").fit(prepared)
clustered = kmeans.transform(prepared).withColumnRenamed("prediction", "cluster")

profiles = (clustered.groupBy("cluster")
            .agg(F.count("*").alias("hospitals"),
                 *[F.round(F.avg(c), 3).alias(c) for c in CLUSTER_FEATURES + ["discharges"]])
            .orderBy("cluster"))
profiles.show(truncate=False)
to_tableau(profiles, "cluster_profiles")
to_tableau(clustered.select("permanent_facility_id", "facility_name", "hospital_service_area",
                            "cluster", *CLUSTER_FEATURES, "discharges"), "hospital_clusters")

# ---- code cell 17 ----
def workload(df):
    c = clean(df)
    c.groupBy("age_group").agg(F.avg("length_of_stay"), F.sum("length_of_stay")).collect()
    c.groupBy("type_of_admission").agg(F.avg("long_stay"), F.avg("total_costs")).collect()
    c.groupBy("facility_name").agg(F.sum("length_of_stay")).collect()

sizes = [s for s in [100_000, 500_000, 1_000_000] if s < n_raw] + [n_raw]
timing_rows = []
for n in sizes:
    subset = raw.limit(n).cache()
    subset.count()
    runs = []
    for _ in range(3):
        t0 = time.perf_counter()
        workload(subset)
        runs.append(time.perf_counter() - t0)
    subset.unpersist()
    med = statistics.median(runs)
    timing_rows.append((n, round(med, 2), round(min(runs), 2), round(max(runs), 2), round(n / med)))
    print(f"{n:>10,} rows   median {med:6.2f}s")

scalability = spark.createDataFrame(timing_rows, "records long, median_s double, min_s double, "
                                                 "max_s double, records_per_s long")
scalability.show()
to_tableau(scalability, "scalability")

# ---- code cell 18 ----
for f in sorted(os.listdir(TABLEAU_DIR)):
    print(f"{f:32s} {os.path.getsize(os.path.join(TABLEAU_DIR, f)) / 1e3:8.1f} KB")

# ---- code cell 19 ----
archive = shutil.make_archive(os.path.join(OUT_DIR, "tableau_csv"), "zip", TABLEAU_DIR)
for f in sorted(os.listdir(TABLEAU_DIR)):
    print(f"{f:32s} {os.path.getsize(os.path.join(TABLEAU_DIR, f)) / 1e3:8.1f} KB")
print("Archive:", archive)

if IN_COLAB:
    from google.colab import files
    files.download(archive)
    files.download(SAMPLE_CSV)

spark.stop()

spark.stop()

