from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, rand, when, pmod, desc, sum as spark_sum
)

spark = SparkSession.builder.master("local[*]").config("spark.ui.port", "4040").getOrCreate()

df_order = spark.range(0, 100000).select(
    col("id").alias("order_id"),
    pmod(col("id"), 1000).cast("int").alias("customer_id"),
    when(pmod(col("id"), 4) == 0, "EMEA")
    .when(pmod(col("id"), 4) == 1, "NA")
    .when(pmod(col("id"), 4) == 2, "LATAM")
    .otherwise("APAC").alias("region"),
    (rand(seed=42) * 100).alias("amount")
)

df_order.printSchema()
df_order.show(5)

print("Total rows:", df_order.count())
print("Distinct customers:", df_order.select("customer_id").distinct().count())
print("Distinct regions:", df_order.select("region").distinct().count())

# Narrow transformation
filtered_order_df = df_order.filter(col("amount") > 50)

# Narrow transformation
selected_order_df = filtered_order_df.select("customer_id", "region", "amount")

# Narrow transformation
updated_order_df = selected_order_df.withColumn(
    "amount_usd",
    col("amount") * 1.1
)

# Wide transformation
grouped_order_df = updated_order_df.groupBy("customer_id").agg(
    spark_sum("amount_usd").alias("total_amount")
)

# Wide transformation
sorted_order_df = grouped_order_df.orderBy(desc("total_amount"))

# Prediction: Spark has not executed the filter-to-orderBy pipeline yet,
# because transformations are lazy and only build a plan.
# It runs when an action such as count() or show() is called.

# Action
total_customers = sorted_order_df.count()
print("Total customers:", total_customers)

# Action
sorted_order_df.show(5)

"""
1. filter() - NARROW
   It Filters customer's order records independently within each partition.
   No shuffle is required.

2. select() - NARROW
   It selects columns without redistributing records.
   No shuffle is required.

3. withColumn() - NARROW
   It calculates a new column using existing row values.
   No shuffle is required.

4. groupBy().agg() - WIDE
   Records with the same customer_id must be brought
   together across partitions, which requires shuffling and hence it is wide transformation.

5. orderBy() - WIDE
   Global sorting requires range partitioning and
   redistribution of records, which requires shuffling and hence it is wide transformation.

STAGE BOUNDARIES:
- groupBy().agg() introduces the first shuffle boundary.
- orderBy() introduces another shuffle boundary.
"""

# Spark UI
print(spark.sparkContext.uiWebUrl)
!curl -sI {spark.sparkContext.uiWebUrl}/jobs/

from google.colab import output
port = int(spark.sparkContext.uiWebUrl.split(":")[-1])
output.serve_kernel_port_as_iframe(port, path="/jobs/index.html", height=800)
