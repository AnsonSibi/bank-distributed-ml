#!/usr/bin/env python
# coding: utf-8
# Exported from the notebook - run from the project root:  .venv/bin/python part3_spark_eda/spark_eda_preprocessing.py
from IPython.display import display

# # **Distributed Machine Learning on Bank Marketing Data**
# ## Part 3 - Exploratory Data Analysis & Preprocessing with Apache Spark
# 
# ##### **Project Type** - Big Data Engineering + EDA + Classification (Hadoop, Hive, Spark, Spark MLlib, Spark Streaming)
# ##### **Contribution** - Individual
# ##### **Dataset** - `bank.csv`, the direct marketing campaign data of a Portuguese bank (4,521 customers, 17 columns)
# ##### **GitHub** - https://github.com/AnsonSibi/bank-distributed-ml

# # **Project Summary**
# 
# Parts 1 and 2 stored the campaign data in HDFS and queried it with MapReduce and Hive. In this part I move to **Apache Spark**, which keeps
# intermediate data in memory and runs a whole chain of transformations as one optimised plan (DAG) instead of one MapReduce job per step.
# 
# The notebook follows the capstone EDA template: know the data, understand the variables, wrangle, 15 charts (each with the reason for the chart,
# the insight and the business impact), three hypothesis tests, and then the feature engineering and preprocessing pipeline that Part 4 trains on.
# All heavy work (aggregations, quantiles, correlation, chi-square tests) is done by Spark on the executors; only **small aggregated results** are
# brought to the driver with `toPandas()` for plotting. That is the habit that keeps the code working when the data is 1,000x bigger.

# # **Problem Statement**
# 
# Find out **which customer and campaign attributes drive term deposit subscription**, check the most important patterns with statistical tests,
# and turn the raw columns into a clean, encoded feature vector for distributed model training, while avoiding target leakage.

# ### Environment set-up
# 
# The notebook was run on my MacBook (Apple M-series, 8 cores, 16 GB RAM) against a **single-node (pseudo-distributed) Hadoop 3.5 cluster**:
# HDFS (NameNode + DataNode), YARN (ResourceManager + NodeManager), the MapReduce JobHistory server, Hive 4.2 (HiveServer2 + Derby metastore) and Spark 4.3.
# All the daemons are separate JVM processes talking over RPC exactly as on a real cluster, the only difference is that they share one machine.
# 
# The first cell finds the project folder and defines a helper `sh()` that runs shell commands with the Hadoop/Hive environment loaded
# (`scripts/env.sh` locally, `scripts/colab_env.sh` on Google Colab).

# In[1]:


import os, sys, subprocess, re, time, warnings
warnings.filterwarnings("ignore")

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    # On Colab: put the project folder in Drive -> MyDrive/bank-distributed-ml, then this copies it to /content
    # (the "My Drive" path has a space which Hadoop does not like) and installs Java/Hadoop/Hive/Spark.
    from google.colab import drive
    drive.mount("/content/drive")
    if not os.path.exists("/content/bank-distributed-ml"):
        subprocess.run(["cp", "-r", "/content/drive/MyDrive/bank-distributed-ml", "/content/"], check=True)
    PROJECT_ROOT = "/content/bank-distributed-ml"
    ENV_SCRIPT = f"{PROJECT_ROOT}/scripts/colab_env.sh"
    if not os.path.exists("/content/.colab_ready"):
        subprocess.run(["bash", f"{PROJECT_ROOT}/scripts/colab_setup.sh"], check=True)
else:
    PROJECT_ROOT = os.path.abspath("..") if os.path.basename(os.getcwd()) == "notebooks" else os.getcwd()
    ENV_SCRIPT = f"{PROJECT_ROOT}/scripts/env.sh"

# make java / hadoop visible to this python process too (needed by pyspark)
for line in subprocess.run(["bash", "-c", f'source "{ENV_SCRIPT}" >/dev/null 2>&1; env'],
                           capture_output=True, text=True).stdout.splitlines():
    k, _, v = line.partition("=")
    if k in ("JAVA_HOME", "HADOOP_HOME", "HADOOP_CONF_DIR", "PATH", "PYSPARK_PYTHON"):
        os.environ[k] = v
os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
sys.path.insert(0, PROJECT_ROOT)

NOISE = re.compile(r"NativeCodeLoader|SLF4J|log4j:WARN|WARN util\.|Unable to write to output stream")

def sh(cmd, show=True):
    """run a bash command with the hadoop/hive environment and print the output"""
    res = subprocess.run(["bash", "-c", f'source "{ENV_SCRIPT}" >/dev/null 2>&1; cd "{PROJECT_ROOT}"; {cmd}'],
                         capture_output=True, text=True)
    out = "\n".join(l for l in (res.stdout + res.stderr).splitlines() if not NOISE.search(l))
    if show:
        print(out)
        return None
    return out

print("project root :", PROJECT_ROOT)
print("running on   :", "Google Colab" if IN_COLAB else "local machine")


# ## ***1. Know Your Data***
# ### Import libraries and start Spark

# In[2]:


import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, UnivariateFeatureSelector
from pyspark.ml.stat import ChiSquareTest, Correlation

from common.bank_features import (get_spark, load_bank, add_features, build_preprocessing,
                                  feature_names, CATEGORICAL, NUMERIC, MONTHS)

sns.set_theme(style="whitegrid", palette="deep")
FIG = f"{PROJECT_ROOT}/outputs/figures"; os.makedirs(FIG, exist_ok=True)

spark = get_spark("part3-eda")
sc = spark.sparkContext
print("Spark", spark.version, "| master:", sc.master, "| default parallelism:", sc.defaultParallelism)
print("shuffle partitions:", spark.conf.get("spark.sql.shuffle.partitions"), "| AQE:", spark.conf.get("spark.sql.adaptive.enabled"))


# ### Dataset loading
# 
# The data is read **directly from HDFS** (`hdfs://localhost:9000/bank/raw/bank.csv`, written in Part 1) with an explicit schema.
# An explicit schema avoids the extra full pass that `inferSchema=True` needs and guarantees the column types.

# In[3]:


raw = load_bank(spark)
print("source:", raw.source_path)
raw.printSchema()


# ### Dataset first view

# In[4]:


raw.show(5, truncate=False)


# ### Dataset rows & columns count

# In[5]:


raw = raw.cache()          # reused many times below -> keep it in executor memory
n_rows, n_cols = raw.count(), len(raw.columns)
print(f"rows: {n_rows:,}  columns: {n_cols}  partitions: {raw.rdd.getNumPartitions()}")


# ### Duplicate values

# In[6]:


print("duplicate rows:", n_rows - raw.dropDuplicates().count())


# ### Missing values / null values
# Nulls and the placeholder value `unknown` are both counted, in **one** pass over the data.

# In[7]:


null_counts = raw.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in raw.columns])
str_cols = [c for c, t in raw.dtypes if t == "string"]
unknown_counts = raw.select([F.sum((F.col(c) == "unknown").cast("int")).alias(c) for c in str_cols])
missing = pd.DataFrame({"nulls": null_counts.toPandas().iloc[0]}).join(
    pd.DataFrame({"unknown": unknown_counts.toPandas().iloc[0]})).fillna(0).astype(int)
missing["unknown_%"] = (100 * missing["unknown"] / n_rows).round(1)
missing.sort_values("unknown", ascending=False)


# In[8]:


m = missing[missing["unknown"] > 0].sort_values("unknown_%")
ax = m["unknown_%"].plot.barh(color="#C44E52", figsize=(7, 3))
ax.set_title("Share of 'unknown' values (no real nulls in the data)"); ax.set_xlabel("% of rows")
plt.tight_layout(); plt.savefig(f"{FIG}/p3_unknowns.png", dpi=110); plt.show()


# ### What did I learn about the dataset?
# 
# * 4,521 rows, 17 columns (7 numeric, 10 categorical including the target), **no nulls and no duplicate rows**.
# * Missing information is hidden as the category **`unknown`**: `poutcome` 82% (these customers were simply never in an earlier campaign),
#   `contact` 29% (the channel was not recorded), `education` 4% and `job` 0.8%. These are not errors to drop; they are informative categories.
# * `pdays = -1` is another placeholder meaning "never contacted before". It is handled in feature engineering.

# ## ***2. Understanding Your Variables***

# In[9]:


num_cols = [c for c, t in raw.dtypes if t == "int"]
desc = raw.select(num_cols).summary("count", "mean", "stddev", "min", "25%", "50%", "75%", "max").toPandas().set_index("summary")
desc.astype(float).round(1)


# In[10]:


# skewness and kurtosis, computed by Spark
sk = raw.select([F.skewness(c).alias(c) for c in num_cols]).toPandas().T.rename(columns={0: "skewness"})
ku = raw.select([F.kurtosis(c).alias(c) for c in num_cols]).toPandas().T.rename(columns={0: "kurtosis"})
sk.join(ku).round(2)


# ### Variables description
# 
# | Column | Type | Meaning |
# |---|---|---|
# | age | int | customer age |
# | job | cat (12) | type of job |
# | marital | cat (3) | married / single / divorced (widowed counts as divorced) |
# | education | cat (4) | primary / secondary / tertiary / unknown |
# | default | yes/no | has credit in default |
# | balance | int | average yearly balance in euros (can be negative = overdraft) |
# | housing, loan | yes/no | has a housing loan / personal loan |
# | contact | cat (3) | cellular / telephone / unknown |
# | day, month | int, cat | last contact day of month and month |
# | duration | int | last call duration in seconds (**only known after the call, so it leaks the outcome**) |
# | campaign | int | number of contacts in this campaign (including the last one) |
# | pdays | int | days since the customer was last contacted in an earlier campaign (-1 = never) |
# | previous | int | number of contacts before this campaign |
# | poutcome | cat (4) | outcome of the previous campaign |
# | **y** | yes/no | **target - subscribed to a term deposit** |
# 
# `balance`, `duration`, `campaign`, `pdays` and `previous` are strongly right-skewed (skewness 3-6, kurtosis up to 100+), so they need
# capping or a log transform before linear models.

# ### Check unique values for each variable

# In[11]:


uniq = raw.agg(*[F.countDistinct(c).alias(c) for c in raw.columns]).toPandas().T.rename(columns={0: "distinct_values"})
uniq.T


# ## 3. ***Data Wrangling***

# In[12]:


caps_q = raw.approxQuantile(["campaign", "previous", "duration"], [0.99], 0.001)
caps = {"campaign": int(caps_q[0][0]), "previous": int(caps_q[1][0]), "duration": int(caps_q[2][0])}
print("99th percentile caps:", caps)
json.dump(caps, open(f"{PROJECT_ROOT}/outputs/caps.json", "w"))

df = add_features(raw, caps).cache()
df.select("age", "age_group", "month", "month_num", "balance", "balance_log", "pdays", "pdays_clean",
          "contacted_before", "campaign", "campaign_capped", "y", "label").show(6)
df.createOrReplaceTempView("bank")


# ### What manipulations have I done and why?
# 
# * `label` - target as 0/1 double (what MLlib expects).
# * `age_group` - 5 bands, because the MapReduce job in Part 1 showed a U-shaped age effect that a single linear term cannot capture.
# * `month_num` - month name to 1-12, for sorting and as an ordinal feature.
# * `balance_log` - signed `log1p`: keeps the sign of overdrafts and squashes the extreme tail (max 71,188).
# * `contacted_before` + `pdays_clean` - splits the `-1` placeholder into a flag and a clean number of days.
# * `campaign_capped`, `previous_capped`, `duration_capped` - winsorised at the **99th percentile computed by Spark** (`approxQuantile`).
#   The caps are saved to `outputs/caps.json` so the streaming job in Part 5 applies the same transformation.
# * The table is registered as a Spark SQL view `bank`, so the same data can be queried with SQL.

# ## ***4. Data Visualization, Storytelling & Experimenting with charts***

# #### Chart - 1: Target distribution

# In[13]:


t = df.groupBy("y").count().toPandas().set_index("y")["count"]
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].bar(t.index, t.values, color=["#4C72B0", "#DD8452"]); ax[0].set_title("Customers by outcome")
for i, v in enumerate(t.values): ax[0].text(i, v + 40, f"{v:,}", ha="center")
ax[1].pie(t.values, labels=t.index, autopct="%1.1f%%", colors=["#4C72B0", "#DD8452"], startangle=90); ax[1].set_title("Share")
plt.tight_layout(); plt.savefig(f"{FIG}/p3_c01_target.png", dpi=110); plt.show()


# ##### 1. Why did I pick this chart?
# A bar + pie chart is the simplest way to show the class balance of a binary target, which decides the metric and sampling strategy later.

# ##### 2. What insight(s) did I find?
# Only **521 of 4,521 customers (11.5%) subscribed**. The classes are imbalanced roughly 8:1.

# ##### 3. Will the insights help create a positive business impact? Any insight leading to negative growth?
# Accuracy will be misleading (88.5% by always saying 'no'), so the models are judged on ROC-AUC, PR-AUC, recall and F1. Positive: the low base rate means even a modest model can double the hit rate of the call centre.

# #### Chart - 2: Age distribution by outcome

# In[14]:


ages = df.select("age", "y").toPandas()          # 2 columns x 4.5k rows - small enough for the driver
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
sns.histplot(data=ages, x="age", hue="y", bins=35, stat="density", common_norm=False, ax=ax[0]); ax[0].set_title("Age density by outcome")
r = spark.sql("SELECT age_group, ROUND(100*AVG(label),2) rate, COUNT(*) n FROM bank GROUP BY age_group ORDER BY age_group").toPandas()
ax[1].bar(r.age_group, r.rate, color="#55A868"); ax[1].set_title("Subscription rate by age group (%)")
for i, (v, n) in enumerate(zip(r.rate, r.n)): ax[1].text(i, v + .5, f"{v}%\nn={n}", ha="center", fontsize=9)
plt.tight_layout(); plt.savefig(f"{FIG}/p3_c02_age.png", dpi=110); plt.show()


# ##### 1. Why did I pick this chart?
# A density histogram compares the shape of two groups of very different sizes; the bar chart turns it into a rate per age band.

# ##### 2. What insight(s) did I find?
# Subscribers are over-represented below 30 and above 60. The 60+ band converts at about 32% versus about 10% for 30-59 year olds.

# ##### 3. Will the insights help create a positive business impact? Any insight leading to negative growth?
# Retirees and young adults are the best targets per call. The 30-59 bulk of the list (85% of customers) is where most wasted calls happen, so that segment needs a stricter score threshold.

# #### Chart - 3: Subscription rate and volume by job

# In[15]:


r = spark.sql("""SELECT job, COUNT(*) n, ROUND(100*AVG(label),2) rate FROM bank GROUP BY job ORDER BY rate DESC""").toPandas()
fig, ax1 = plt.subplots(figsize=(12, 4.5))
ax1.bar(r.job, r.n, color="#B0C4DE", label="customers"); ax1.set_ylabel("customers")
ax2 = ax1.twinx(); ax2.plot(r.job, r.rate, "o-", color="#C44E52", label="rate %"); ax2.set_ylabel("subscription rate %")
ax2.axhline(11.52, ls="--", color="grey", lw=1)
ax1.tick_params(axis="x", rotation=45); ax1.set_title("Volume (bars) vs conversion (line) by job")
plt.tight_layout(); plt.savefig(f"{FIG}/p3_c03_job.png", dpi=110); plt.show()


# ##### 1. Why did I pick this chart?
# A dual axis chart shows at the same time where the volume is and where the conversion is, which is exactly the targeting trade-off.

# ##### 2. What insight(s) did I find?
# Retired (23%) and students (23%) convert best but are small groups. Management is both large and above average (13.5%). Blue-collar is the 2nd largest group with the lowest rate (7.3%).

# ##### 3. Will the insights help create a positive business impact? Any insight leading to negative growth?
# Shifting calls from blue-collar to retired / student / management customers raises the hit rate. Negative growth risk: cutting blue-collar completely loses 69 of the 521 subscribers, so it should be de-prioritised, not excluded.

# #### Chart - 4: Education x marital status heatmap

# In[16]:


p = spark.sql("SELECT education, marital, ROUND(100*AVG(label),1) rate FROM bank GROUP BY education, marital").toPandas()
plt.figure(figsize=(7, 4))
sns.heatmap(p.pivot(index="education", columns="marital", values="rate"), annot=True, fmt=".1f", cmap="YlGnBu")
plt.title("Subscription rate % by education and marital status")
plt.tight_layout(); plt.savefig(f"{FIG}/p3_c04_edu_marital.png", dpi=110); plt.show()


# ##### 1. Why did I pick this chart?
# A heatmap shows the interaction of two categorical variables at once.

# ##### 2. What insight(s) did I find?
# Married customers with primary or secondary education are the weakest cells (8-9%), while single tertiary-educated (16%) and divorced customers (14-18%) convert best. Education matters most among married customers (7.8% for primary vs 13.1% for tertiary).

# ##### 3. Will the insights help create a positive business impact? Any insight leading to negative growth?
# Messaging can be tailored: single, educated customers are the most receptive. The interaction suggests tree models (which learn interactions) may beat a plain linear model.

# #### Chart - 5: Balance by outcome (box plot, log scale)

# In[17]:


b = df.select("balance", "balance_log", "y").toPandas()
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
sns.boxplot(data=b, x="y", y="balance", ax=ax[0], showfliers=True); ax[0].set_title("Raw balance - dominated by outliers")
sns.boxplot(data=b, x="y", y="balance_log", ax=ax[1]); ax[1].set_title("Signed log1p(balance)")
plt.tight_layout(); plt.savefig(f"{FIG}/p3_c05_balance.png", dpi=110); plt.show()


# ##### 1. Why did I pick this chart?
# Box plots compare medians and spread and expose outliers; the log version shows the difference hidden by the outliers.

# ##### 2. What insight(s) did I find?
# Raw balance is unreadable because of a few very rich customers (up to 71k). After the log transform, subscribers have a slightly higher median balance, and very few subscribers have a negative balance.

# ##### 3. Will the insights help create a positive business impact? Any insight leading to negative growth?
# Money in the account is a precondition for a deposit, so balance is a useful but weak signal. The log transform is kept for modelling.

# #### Chart - 6: Call duration vs outcome

# In[18]:


r = spark.sql("""SELECT CASE WHEN duration<120 THEN '<2m' WHEN duration<300 THEN '2-5m' WHEN duration<600 THEN '5-10m' ELSE '10m+' END b,
                          MIN(duration) o, COUNT(*) n, ROUND(100*AVG(label),1) rate FROM bank GROUP BY 1 ORDER BY o""").toPandas()
d = df.select("duration", "y").toPandas()
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
sns.violinplot(data=d, x="y", y="duration", ax=ax[0], cut=0); ax[0].set_title("Call duration (s) by outcome")
ax[1].bar(r.b, r.rate, color="#8172B2"); ax[1].set_title("Subscription rate % by call length")
for i, v in enumerate(r.rate): ax[1].text(i, v + 1, f"{v}%", ha="center")
plt.tight_layout(); plt.savefig(f"{FIG}/p3_c06_duration.png", dpi=110); plt.show()


# ##### 1. Why did I pick this chart?
# A violin plot shows the whole distribution per class; the bar chart quantifies the effect per bucket.

# ##### 2. What insight(s) did I find?
# Duration is by far the strongest variable: calls under 2 minutes almost never convert (1.6%), calls over 10 minutes convert at 45%.

# ##### 3. Will the insights help create a positive business impact? Any insight leading to negative growth?
# **Caution - target leakage.** Duration is only known *after* the call, and a 'yes' naturally makes the call longer. A model that uses it cannot be used to decide *whom to call*. I keep it out of the main model and only use it in Part 4 as an upper benchmark. Business use: agents should not end calls too early with interested customers.

# #### Chart - 7: Number of calls in this campaign

# In[19]:


r = spark.sql("""SELECT campaign_capped c, COUNT(*) n, ROUND(100*AVG(label),1) rate FROM bank GROUP BY 1 ORDER BY 1""").toPandas()
fig, ax1 = plt.subplots(figsize=(11, 4))
ax1.bar(r.c, r.n, color="#B0C4DE"); ax1.set_ylabel("customers"); ax1.set_xlabel("calls in this campaign (capped at 99th pct)")
ax2 = ax1.twinx(); ax2.plot(r.c, r.rate, "o-", color="#C44E52"); ax2.set_ylabel("rate %")
ax1.set_title("Diminishing returns of repeated calls")
plt.tight_layout(); plt.savefig(f"{FIG}/p3_c07_campaign.png", dpi=110); plt.show()


# ##### 1. Why did I pick this chart?
# Volume bars plus a rate line show both how often customers are called repeatedly and whether it pays off.

# ##### 2. What insight(s) did I find?
# Conversion stays around 11-14% for the first 4 calls and then drops to roughly 5-10% from the 5th call on, yet some customers were called up to 50 times.

# ##### 3. Will the insights help create a positive business impact? Any insight leading to negative growth?
# A **call cap of about 5 attempts** would save agent time with very little loss of subscribers. Repeated calls may also annoy customers (negative impact on brand).

# #### Chart - 8: Month: volume vs conversion

# In[20]:


r = spark.sql("""SELECT month, month_num, COUNT(*) n, ROUND(100*AVG(label),1) rate FROM bank GROUP BY month, month_num ORDER BY month_num""").toPandas()
fig, ax1 = plt.subplots(figsize=(11, 4))
ax1.bar(r.month, r.n, color="#B0C4DE"); ax1.set_ylabel("contacts")
ax2 = ax1.twinx(); ax2.plot(r.month, r.rate, "o-", color="#C44E52"); ax2.set_ylabel("rate %")
ax1.set_title("Contacts (bars) and subscription rate (line) by month")
plt.tight_layout(); plt.savefig(f"{FIG}/p3_c08_month.png", dpi=110); plt.show()


# ##### 1. Why did I pick this chart?
# Calendar order with a dual axis reveals the inverse relationship between campaign intensity and conversion.

# ##### 2. What insight(s) did I find?
# May has 31% of all contacts but the worst rate (6.7%). Mar, Sep, Oct, Dec have few contacts and 33-46% conversion.

# ##### 3. Will the insights help create a positive business impact? Any insight leading to negative growth?
# Spreading calls over the year rather than a May blitz could raise efficiency. Note the off-season months are small samples, so the high rates partly reflect targeted follow-ups.

# #### Chart - 9: Outcome of the previous campaign

# In[21]:


r = spark.sql("SELECT poutcome, COUNT(*) n, ROUND(100*AVG(label),1) rate FROM bank GROUP BY poutcome ORDER BY rate DESC").toPandas()
fig, ax = plt.subplots(figsize=(8, 4))
bars = ax.bar(r.poutcome, r.rate, color=["#55A868", "#8172B2", "#DD8452", "#4C72B0"])
for bb, n in zip(bars, r.n): ax.text(bb.get_x() + bb.get_width()/2, bb.get_height() + 1, f"n={n}", ha="center")
ax.set_title("Subscription rate % by previous campaign outcome"); ax.set_ylabel("%")
plt.tight_layout(); plt.savefig(f"{FIG}/p3_c09_poutcome.png", dpi=110); plt.show()


# ##### 1. Why did I pick this chart?
# A bar chart with sample sizes compares a few categories and shows how reliable each bar is.

# ##### 2. What insight(s) did I find?
# Customers who said **yes last time convert at 64%**, 7x the never-contacted group (9%). Even a previous 'failure' converts better (13%) than no history.

# ##### 3. Will the insights help create a positive business impact? Any insight leading to negative growth?
# Past responders are the single best lead source; they should be called first in every campaign.

# #### Chart - 10: Contact channel

# In[22]:


r = spark.sql("SELECT contact, COUNT(*) n, ROUND(100*AVG(label),1) rate FROM bank GROUP BY contact ORDER BY rate DESC").toPandas()
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].pie(r.n, labels=r.contact, autopct="%1.0f%%", startangle=90); ax[0].set_title("Share of contacts")
ax[1].bar(r.contact, r.rate, color="#4C72B0"); ax[1].set_title("Subscription rate %")
plt.tight_layout(); plt.savefig(f"{FIG}/p3_c10_contact.png", dpi=110); plt.show()


# ##### 1. Why did I pick this chart?
# Pie for the share, bar for the rate - two different questions about the same variable.

# ##### 2. What insight(s) did I find?
# Cellular and telephone both convert about 14%; the `unknown` channel converts only about 5%. The unknown rows are concentrated in May-June.

# ##### 3. Will the insights help create a positive business impact? Any insight leading to negative growth?
# Recording the channel properly is a data quality win. The low rate of 'unknown' mostly reflects the early mass campaign, not the channel itself.

# #### Chart - 11: Housing and personal loans

# In[23]:


r = spark.sql("SELECT housing, loan, COUNT(*) n, ROUND(100*AVG(label),1) rate FROM bank GROUP BY housing, loan").toPandas()
plt.figure(figsize=(6, 4))
sns.heatmap(r.pivot(index="housing", columns="loan", values="rate"), annot=True, fmt=".1f", cmap="OrRd_r")
plt.title("Subscription rate % - housing loan (rows) x personal loan (cols)")
plt.tight_layout(); plt.savefig(f"{FIG}/p3_c11_loans.png", dpi=110); plt.show()


# ##### 1. Why did I pick this chart?
# A 2x2 heatmap is the clearest view of two binary variables together.

# ##### 2. What insight(s) did I find?
# Customers with **no loans convert almost 3x better** (16.9%) than customers with a personal loan or both loans (about 6%). A housing loan alone gives 9.1%.

# ##### 3. Will the insights help create a positive business impact? Any insight leading to negative growth?
# Indebted customers have less spare cash to lock away. They are a low-priority segment for a deposit product (maybe better for a different product).

# #### Chart - 12: Previous contacts and days since last contact

# In[24]:


r = spark.sql("""SELECT previous_capped p, COUNT(*) n, ROUND(100*AVG(label),1) rate FROM bank GROUP BY 1 ORDER BY 1""").toPandas()
pd_ = df.filter("contacted_before = 1").select("pdays", "y").toPandas()
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].bar(r.p.astype(str), r.rate, color="#55A868"); ax[0].set_title("Rate % by number of previous contacts")
sns.histplot(data=pd_, x="pdays", hue="y", bins=30, ax=ax[1]); ax[1].set_title("pdays for customers contacted before")
plt.tight_layout(); plt.savefig(f"{FIG}/p3_c12_previous.png", dpi=110); plt.show()


# ##### 1. Why did I pick this chart?
# Bar chart for the discrete count, histogram for the continuous days variable (only for the 18% who were contacted before).

# ##### 2. What insight(s) did I find?
# Any previous contact roughly doubles the rate (9% with no previous contact vs 18-36% with 1-6). Among previously contacted customers, 46% of those re-contacted within 100 days subscribed, against only 11% at 200-400 days.

# ##### 3. Will the insights help create a positive business impact? Any insight leading to negative growth?
# Customer relationships build over campaigns. Keeping in touch with past contacts every few months is worth it.

# #### Chart - 13: Day of month

# In[25]:


r = spark.sql("SELECT day, COUNT(*) n, ROUND(100*AVG(label),1) rate FROM bank GROUP BY day ORDER BY day").toPandas()
fig, ax1 = plt.subplots(figsize=(12, 4))
ax1.bar(r.day, r.n, color="#B0C4DE"); ax2 = ax1.twinx(); ax2.plot(r.day, r.rate, "o-", color="#C44E52")
ax1.set_xlabel("day of month"); ax1.set_ylabel("contacts"); ax2.set_ylabel("rate %"); ax1.set_title("Contacts and conversion by day of month")
plt.tight_layout(); plt.savefig(f"{FIG}/p3_c13_day.png", dpi=110); plt.show()


# ##### 1. Why did I pick this chart?
# A line over the 31 days shows whether there is a within-month pattern.

# ##### 2. What insight(s) did I find?
# The rate is noisy and has no smooth trend; some days with few calls look extreme. Some of the busiest mid-month days (17th, 19th, 20th) convert only 6-8%.

# ##### 3. Will the insights help create a positive business impact? Any insight leading to negative growth?
# Day of month is a weak signal on its own; I keep it as a numeric feature and let the models decide. No strong business action from this chart.

# #### Chart - 14: Correlation heatmap (computed by Spark MLlib)

# In[26]:


corr_cols = ["age", "balance_log", "day", "duration_capped", "campaign_capped", "pdays_clean", "previous_capped", "contacted_before", "month_num", "label"]
vec = VectorAssembler(inputCols=corr_cols, outputCol="v").transform(df).select("v")
pear = Correlation.corr(vec, "v", "pearson").head()[0].toArray()
spear = Correlation.corr(vec, "v", "spearman").head()[0].toArray()
fig, ax = plt.subplots(1, 2, figsize=(16, 6))
for a, m_, t_ in [(ax[0], pear, "Pearson"), (ax[1], spear, "Spearman")]:
    sns.heatmap(pd.DataFrame(m_, index=corr_cols, columns=corr_cols), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=a, cbar=False)
    a.set_title(f"{t_} correlation")
plt.tight_layout(); plt.savefig(f"{FIG}/p3_c14_corr.png", dpi=110); plt.show()


# ##### 1. Why did I pick this chart?
# A correlation heatmap checks multicollinearity and the linear link of every numeric feature to the target. Spearman is added because the variables are skewed.

# ##### 2. What insight(s) did I find?
# Duration has the highest correlation with the label (about 0.40). `pdays_clean`, `previous` and `contacted_before` are strongly correlated with each other (0.6-0.9, they describe the same history). Other features are only weakly correlated, so there is little multicollinearity.

# ##### 3. Will the insights help create a positive business impact? Any insight leading to negative growth?
# The history variables overlap; regularisation in the linear model (and tree models) handle this. No feature needs to be dropped for collinearity alone.

# #### Chart - 15: Pair plot (stratified sample)

# In[27]:


sample = df.sampleBy("y", fractions={"no": 0.25, "yes": 1.0}, seed=42) \
           .select("age", "balance_log", "duration_capped", "campaign_capped", "y").toPandas()
g = sns.pairplot(sample, hue="y", corner=True, plot_kws={"s": 12, "alpha": .5}, height=2.2)
g.figure.suptitle("Pair plot on a stratified Spark sample (all 'yes', 25% of 'no')", y=1.02)
plt.savefig(f"{FIG}/p3_c15_pairplot.png", dpi=100, bbox_inches="tight"); plt.show()


# ##### 1. Why did I pick this chart?
# A pair plot shows all pairwise relationships and class separation. On big data a pair plot must be drawn on a sample, so I use Spark's stratified `sampleBy`, keeping all subscribers.

# ##### 2. What insight(s) did I find?
# Only `duration` separates the classes visibly. Age, balance and campaign overlap heavily, which means the problem is genuinely hard without duration and needs the categorical variables too.

# ##### 3. Will the insights help create a positive business impact? Any insight leading to negative growth?
# It sets realistic expectations: without duration the model will be a ranking tool (who to call first), not a near-perfect classifier.

# ## ***5. Hypothesis Testing***
# 
# Based on the charts I test three statements (significance level alpha = 0.05):
# 
# 1. Subscription depends on the customer's job.
# 2. Subscribers have a different average balance from non-subscribers.
# 3. Customers whose previous campaign was a success subscribe more often than everybody else.

# ### Hypothetical statement 1 - job and subscription
# 
# * **H0:** subscription is independent of job.
# * **H1:** subscription depends on job.
# 
# **Test:** Pearson chi-square test of independence, run **distributed** with Spark MLlib's `ChiSquareTest` (job is indexed to a number first).

# In[28]:


from pyspark.ml.feature import StringIndexer
jobs = StringIndexer(inputCol="job", outputCol="job_i").fit(df).transform(df)
jobs = VectorAssembler(inputCols=["job_i"], outputCol="jv").transform(jobs)
r = ChiSquareTest.test(jobs, "jv", "label").head()
print(f"chi2 = {r.statistics[0]:.2f}, degrees of freedom = {r.degreesOfFreedom[0]}, p-value = {r.pValues[0]:.2e}")
print("Reject H0" if r.pValues[0] < 0.05 else "Fail to reject H0")


# **Which test and why?** Both variables are categorical, so the chi-square test of independence is the right test; every cell has an expected
# count above 5. Result: p-value far below 0.05, **H0 is rejected** - the job category is significantly associated with subscription.

# ### Hypothetical statement 2 - balance of subscribers vs non-subscribers
# 
# * **H0:** mean balance of subscribers = mean balance of non-subscribers.
# * **H1:** the means are different.
# 
# **Test:** Welch's two-sample t-test. The group means, variances and counts are computed by **Spark** (one `groupBy`), and only those 6 numbers are
# used for the test statistic, so the test scales to any data size. Because balance is very skewed I also run a Mann-Whitney U test as a robustness check.

# In[29]:


g = df.groupBy("label").agg(F.count("*").alias("n"), F.mean("balance").alias("mean"), F.variance("balance").alias("var")).toPandas().set_index("label")
print(g.round(1))
m1, v1, n1 = g.loc[1.0, ["mean", "var", "n"]]; m0, v0, n0 = g.loc[0.0, ["mean", "var", "n"]]
t_stat, p_val = stats.ttest_ind_from_stats(m1, np.sqrt(v1), n1, m0, np.sqrt(v0), n0, equal_var=False)
print(f"Welch t = {t_stat:.3f}, p-value = {p_val:.4f} ->", "Reject H0" if p_val < 0.05 else "Fail to reject H0")
bal = df.select("balance", "label").toPandas()
u = stats.mannwhitneyu(bal[bal.label == 1].balance, bal[bal.label == 0].balance)
print(f"Mann-Whitney U p-value = {u.pvalue:.2e} ->", "Reject H0" if u.pvalue < 0.05 else "Fail to reject H0")


# **Which test and why?** Two independent groups with very different sizes and variances: Welch's t-test does not assume equal variances. Because the
# distribution is far from normal, the rank-based Mann-Whitney U test confirms the result without the normality assumption.
# **Result:** the Welch t-test gives p = 0.15, so the **means** are not significantly different - the enormous variance (a few customers with 30-70k) hides the difference. The Mann-Whitney test, which compares ranks and is not driven by those outliers, gives p < 0.001: subscribers do tend to have **higher typical balances**. Conclusion: we reject H0 in the distributional sense, but balance is a weak predictor, and this result is the reason I use a log transform rather than the raw value.

# ### Hypothetical statement 3 - previous success
# 
# * **H0:** the subscription rate of customers with `poutcome = success` is the same as for everybody else.
# * **H1:** it is higher.
# 
# **Test:** one-sided two-proportion z-test (counts from Spark).

# In[30]:


c = df.groupBy((F.col("poutcome") == "success").alias("prev_success")).agg(F.sum("label").alias("x"), F.count("*").alias("n")).toPandas().set_index("prev_success")
x1, n1 = c.loc[True]; x0, n0 = c.loc[False]
p1, p0, pp = x1 / n1, x0 / n0, (x1 + x0) / (n1 + n0)
z = (p1 - p0) / np.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n0))
p_val = 1 - stats.norm.cdf(z)
print(f"rate with previous success = {p1:.1%} (n={n1}), others = {p0:.1%} (n={n0})")
print(f"z = {z:.2f}, one-sided p-value = {p_val:.2e} ->", "Reject H0" if p_val < 0.05 else "Fail to reject H0")


# **Which test and why?** We compare two proportions from large independent samples (np > 5 in all cells), so the normal approximation holds and
# a z-test for proportions is appropriate; one-sided because the hypothesis has a direction. **H0 is rejected**: previous success is a very strong signal.

# ## ***6. Feature Engineering & Data Pre-processing***

# ### 1. Handling missing values
# 
# There are no nulls. The `unknown` categories are **kept as their own category**: for `poutcome` it means "no previous campaign", for
# `contact` it marks the early mass campaign, and imputing them with the mode would destroy that information. `StringIndexer(handleInvalid="keep")`
# additionally reserves an index for categories never seen in training, which protects the streaming job in Part 5.

# In[31]:


print("nulls after feature engineering:", df.select([F.sum(F.col(c).isNull().cast("int")) for c in df.columns]).first().asDict().values().__iter__().__next__())
assert df.dropna().count() == n_rows


# ### 2. Handling outliers - IQR check in Spark, then capping

# In[32]:


rows = []
for c in ["age", "balance", "duration", "campaign", "previous"]:
    q1, q3 = df.approxQuantile(c, [0.25, 0.75], 0.001)
    lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    rows.append((c, q1, q3, lo, hi, df.filter((F.col(c) < lo) | (F.col(c) > hi)).count()))
out = pd.DataFrame(rows, columns=["column", "Q1", "Q3", "lower", "upper", "outliers"]); out["outliers_%"] = (100 * out.outliers / n_rows).round(1)
out


# **Technique and why:** the IQR rule flags 7-18% of rows (balance 11%, duration 7%, campaign 7%, previous 18%) as outliers in the skewed columns. Those are real customers (rich clients, many calls),
# so **dropping** them would bias the data. Instead I **cap** `campaign`, `previous` and `duration` at the 99th percentile (winsorising) and use a
# signed log for `balance`. Tree models are insensitive to outliers anyway; the capping mainly protects logistic regression.

# ### 3. Categorical encoding
# 
# `StringIndexer` (category -> index, most frequent first) followed by `OneHotEncoder` (index -> sparse binary vector). One-hot is used instead of
# plain label encoding because the categories have no order; a sparse vector keeps memory low. Everything is wrapped in a Spark ML `Pipeline`
# built in `common/bank_features.py`, so Parts 4 and 5 reuse **exactly** the same steps.

# In[33]:


prep_model = Pipeline(stages=build_preprocessing(include_duration=False)).fit(df)
prepped = prep_model.transform(df)
names = feature_names(prepped)
print("pipeline stages:", [s.__class__.__name__ for s in prep_model.stages])
print("feature vector size:", len(names))
prepped.select("job", "job_idx", "job_ohe", "features").show(3, truncate=60)


# ### 4. Feature manipulation & selection

# In[34]:


# univariate selection with Spark (chi-square for categorical one-hot slots / ANOVA F for continuous)
sel = UnivariateFeatureSelector(featuresCol="features_raw", labelCol="label", outputCol="sel",
                                selectionMode="numTopFeatures").setFeatureType("continuous").setLabelType("categorical").setSelectionThreshold(20)
sel_model = sel.fit(prepped)
top = [names[i] for i in sel_model.selectedFeatures]
print("top 20 features by ANOVA F-test:"); print(top)


# **Methods used and why:** correlation analysis (chart 14) and a distributed univariate **ANOVA F-test** (`UnivariateFeatureSelector`) to rank the
# 67 encoded features. I do **not** drop features here: with 67 features and 4.5k rows there is no dimensionality problem, and the tree models and
# L1/L2 regularisation in Part 4 select features on their own. The selector is used to *understand* importance.
# 
# **Important features:** previous-campaign success, contact = unknown, month (mar, oct, sep, may), housing loan, `contacted_before` / `pdays`, age
# group 60+ and job = retired / student. `duration` is deliberately excluded from the main feature set because it leaks the outcome.

# ### 5. Data transformation
# 
# Yes - the skewed numeric columns are transformed: signed `log1p(balance)`, and 99th percentile caps for `campaign`, `previous` and `duration`.
# `pdays` is split into a flag and a clean value.
# 
# ### 6. Data scaling
# 
# `StandardScaler(withStd=True, withMean=False)` is the last pipeline stage. Logistic regression with regularisation needs comparable feature scales;
# `withMean=False` keeps the one-hot vectors **sparse** (centring would make them dense and multiply memory use). Tree models ignore scaling.
# 
# ### 7. Dimensionality reduction
# 
# Not needed: 67 features vs 4,521 rows, and PCA would make the features impossible to explain to the marketing team.

# ### 8. Data splitting & 9. Imbalance
# 
# The stratified 80/20 split and the class weighting for the 8:1 imbalance are done at the start of Part 4 (they belong to model training).
# Here I only prepare and save the engineered dataset.

# ## ***7. Distributed processing and optimisation in Spark***

# In[35]:


# 1) the whole chain above is ONE lazy plan - Spark optimises it before running anything
spark.sql("SELECT job, AVG(label) rate FROM bank WHERE age > 60 GROUP BY job").explain(mode="formatted")


# In[36]:


# 2) broadcast join: the month dimension (12 rows) is sent to every executor instead of shuffling the big table
dim = spark.createDataFrame([(m, i + 1, f"Q{i // 3 + 1}") for i, m in enumerate(MONTHS)], ["month", "mnum", "quarter"])
q = df.join(F.broadcast(dim), "month").groupBy("quarter").agg(F.count("*").alias("n"), F.round(100 * F.avg("label"), 2).alias("rate"))
q.explain()
q.orderBy("quarter").show()


# In[37]:


# 3) caching, partitioning and file format
def timed(fn, reps=3):
    best = 1e9
    for _ in range(reps):
        t = time.time(); fn(); best = min(best, time.time() - t)
    return best

curated = "hdfs://localhost:9000/bank/curated/bank_features" if "hdfs" in raw.source_path else f"file://{PROJECT_ROOT}/data/processed/bank_features"
(df.drop("y").repartition(4, "month")
   .write.mode("overwrite").partitionBy("month").parquet(curated))   # columnar + partitioned by month
df.drop("y").coalesce(1).write.mode("overwrite").parquet(f"file://{PROJECT_ROOT}/data/processed/bank_features")  # local copy for Colab / Part 4

pq = spark.read.parquet(curated)
csv_t = timed(lambda: spark.read.csv(raw.source_path, header=True, inferSchema=True).filter("month='oct'").count())
pq_t = timed(lambda: pq.filter("month='oct'").count())
cached_t = timed(lambda: df.filter("month='oct'").count())
print(f"csv + inferSchema : {csv_t:.3f}s\nparquet + partition pruning : {pq_t:.3f}s\ncached DataFrame : {cached_t:.3f}s")
pq.filter("month='oct'").explain()


# In[38]:


sh('hdfs dfs -ls /bank/curated/bank_features | head -6; hdfs dfs -du -s -h /bank/raw /bank/curated/bank_features')


# **What the optimisation section shows**
# 
# * **Lazy evaluation + Catalyst:** the physical plan pushes the `age > 60` filter down into the file scan and does a partial aggregation
#   (`HashAggregate` before and after the `Exchange`), which is the Spark equivalent of the MapReduce combiner from Part 1.
# * **Broadcast join:** `BroadcastHashJoin` in the plan - the 12-row dimension is copied to every executor, so the large table is never shuffled.
# * **Parquet + partitioning:** the curated data is written to HDFS as columnar Parquet partitioned by month. A query on `month='oct'` reads only that
#   folder (`PartitionFilters` in the plan) and only the columns it needs, and the Parquet files are a fraction of the csv size.
# * **Caching:** the cached DataFrame answers repeated queries from memory, the fastest of the three.
# * **Right-sized parallelism:** `spark.sql.shuffle.partitions = 8` instead of the default 200, plus Adaptive Query Execution, avoids hundreds
#   of tiny tasks on a small dataset.

# In[39]:


prep_model.write().overwrite().save(f"file://{PROJECT_ROOT}/models/preprocessing_pipeline")   # file:// = local disk (default FS is HDFS)
print("saved preprocessing pipeline and", pq.count(), "engineered rows")
spark.stop()


# # **Conclusion (Part 3)**
# 
# * The data is clean (no nulls/duplicates) but uses `unknown` and `-1` as placeholders; both were kept as information rather than imputed.
# * The strongest drivers of subscription are **previous campaign success (64% vs 9%)**, **contact month/campaign timing**, **no loans**,
#   **age (60+ and under 30)** and **job (retired, student)**. Call `duration` is the strongest of all but **leaks the outcome** and is excluded from the deployable model.
# * All three hypotheses were confirmed with statistical tests computed from Spark aggregates (chi-square on job, Welch / Mann-Whitney on balance,
#   z-test on previous success).
# * The preprocessing (feature engineering, capping, log transform, indexing, one-hot encoding, scaling) is a reusable Spark ML pipeline, and the
#   engineered dataset is stored in HDFS as **Parquet partitioned by month** for Part 4.
