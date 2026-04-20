------------------------------------------------------------
 Script Name:        task_prediction.py
 Description:
     This script builds a machine learning pipeline using Apache Spark
     to predict customer churn based on the Telco dataset. It performs
     data preprocessing (handling missing values, encoding categorical
     variables, and feature assembly), trains two classification models
     (Logistic Regression and Decision Tree), and evaluates them using
     multiple metrics such as AUC, accuracy, precision, and recall.
     The best-performing model is selected based on AUC and saved for
     future use.

 Author:             Razmik Bazeyan
 Created On:         10.04.2026
 Last Modified:      20.04.2026

 Version:            1.0
 Python Version:     3.x

 Usage:
     python task_prediction.py

 Dependencies:
     - pyspark
     - os
     - javajdk(version 17)
 Notes:
     - The CSV file (telco_sample.csv) must be located in the same folder
       as the Python script.

------------------------------------------------------------


from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.classification import LogisticRegression, DecisionTreeClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.ml import Pipeline
from pyspark.ml.pipeline import PipelineModel
import os
import shutil


os.environ["SPARK_LOCAL_DIRS"] = "/tmp/spark_tmp"
spark = SparkSession.builder \
    .appName("CustomerChurnPrediction") \
    .master("local[*]") \
    .config("spark.driver.bindAddress", "127.0.0.1") \
    .config("spark.sql.warehouse.dir", "file:///tmp/spark_tmp/warehouse") \
    .config("spark.hadoop.io.nativeio.enabled", "false") \
    .getOrCreate()
spark.sparkContext.setCheckpointDir("/tmp/spark_tmp/checkpoints")


df = spark.read.csv("telco_sample.csv", header=True, inferSchema=True)
df = df.drop("customerID")
df = df.withColumn("label", when(col("Churn") == "Yes", 1).otherwise(0))
df = df.drop("Churn")
df = df.na.drop()


categorical_cols = [el for el, t in df.dtypes if t == "string"]
numeric_cols = [el for el, t in df.dtypes if t != "string" and el != "label"]

indexers = [
    StringIndexer(inputCol=el, outputCol=el + "_idx", handleInvalid="keep")
    for el in categorical_cols]

encoder = OneHotEncoder(
    inputCols=[el + "_idx" for el in categorical_cols],
    outputCols=[el + "_vec" for el in categorical_cols])

assembler = VectorAssembler(
    inputCols=[el + "_vec" for el in categorical_cols] + numeric_cols,
    outputCol="features")


train, test = df.randomSplit([0.8, 0.2], seed=42)


lr = LogisticRegression(featuresCol="features", labelCol="label", maxIter=20)
dt = DecisionTreeClassifier(featuresCol="features", labelCol="label")

pipeline_lr = Pipeline(stages=indexers + [encoder, assembler, lr])
pipeline_dt = Pipeline(stages=indexers + [encoder, assembler, dt])

###
# Metrics 
###
auc_eval = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderROC")
acc_eval = MulticlassClassificationEvaluator(labelCol="label", metricName="accuracy")
prec_eval = MulticlassClassificationEvaluator(labelCol="label", metricName="weightedPrecision")
rec_eval = MulticlassClassificationEvaluator(labelCol="label", metricName="weightedRecall")

def evaluate(name, pred):
    print("\n====================")
    print(name)
    print("====================")
    print("AUC:", auc_eval.evaluate(pred))
    print("Accuracy:", acc_eval.evaluate(pred))
    print("Precision:", prec_eval.evaluate(pred))
    print("Recall:", rec_eval.evaluate(pred))


print("Training Logistic Regression...")
model_lr = pipeline_lr.fit(train)

print("Training Decision Tree...")
model_dt = pipeline_dt.fit(train)


pred_lr = model_lr.transform(test)
pred_dt = model_dt.transform(test)

evaluate("LOGISTIC REGRESSION", pred_lr)
evaluate("DECISION TREE", pred_dt)


lr_auc = auc_eval.evaluate(pred_lr)
dt_auc = auc_eval.evaluate(pred_dt)

best_model = model_lr if lr_auc > dt_auc else model_dt
best_name = "Logistic Regression" if lr_auc > dt_auc else "Decision Tree"

print("\nBest Model:", best_name)


save_path = os.path.abspath("spark_models_best_model")

if os.path.exists(save_path):
    shutil.rmtree(save_path)

best_model.write().overwrite().save(save_path)

print("\nModel saved at:", save_path)

loaded_model = PipelineModel.load(save_path)

predictions = loaded_model.transform(test)
predictions.select("prediction", "probability", "label").show(10) 