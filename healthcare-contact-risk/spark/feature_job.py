# PySpark feature aggregation example (runs locally with pyspark)
from pyspark.sql import SparkSession, functions as F

def main():
    spark = SparkSession.builder.appName("contact-risk-features").getOrCreate()

    # Example input: customer_id, timestamp, transcript, intent, sentiment
    df = spark.read.json("data/sample_events.jsonl")

    feats = (
        df.groupBy("customer_id")
          .agg(
              F.sum(F.when(F.col("intent")=="appeal_escalation", 1).otherwise(0)).alias("cnt_appeal"),
              F.sum(F.when(F.col("intent")=="billing", 1).otherwise(0)).alias("cnt_billing"),
              F.sum(F.when(F.col("intent")=="claim_status", 1).otherwise(0)).alias("cnt_claim"),
              F.avg("sentiment").alias("sentiment_avg"),
              F.count("*").alias("num_msgs"),
          )
    )

    feats.coalesce(1).write.mode("overwrite").json("data/generated/features")

if __name__ == "__main__":
    main()
