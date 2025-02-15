"""
spark_dataprep.py
PySpark pipeline that reads raw interaction data, does a MapReduce-style aggregation,
generates negative samples for BPR training, and saves train-ready numpy arrays.
Tushar Singh — SJSU MS Software Engineering
"""

import time
import numpy as np
import os

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# ============ CONFIG ============
INPUT_PATH = "./data/raw_interactions.csv"
OUTPUT_DIR = "./data/processed/"
NEG_RATIO = 4     # for every positive pair, sample 4 negatives
NUM_JOBS = 20_000  # must match generate_dummy_data.py
SEED = 42
# ================================

def main():
    start = time.time()

    # --- Spark setup ---
    # Using local[*] so it grabs all cores on my machine — this is the whole point,
    # showing that PySpark can parallelize even on a single node.
    spark = (
        SparkSession.builder
        .appName("JobRecDataPrep")
        .master("local[*]")
        .config("spark.driver.memory", "4g")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    print("[INFO] Reading raw interactions CSV...")
    df = spark.read.csv(INPUT_PATH, header=True, inferSchema=True)
    total_rows = df.count()
    print(f"[INFO] Loaded {total_rows:,} rows")

    # ---------------------------------------------------------------
    # MapReduce step: group interactions by user_id
    # This is basically what Hadoop MapReduce does under the hood —
    # map each row to (user_id, job_id), then reduce by key to get
    # the set of jobs each user interacted with.
    # Using RDD API here to make the paradigm explicit.
    # ---------------------------------------------------------------
    user_jobs_rdd = (
        df.select("user_id", "job_id")
        .rdd
        .map(lambda row: (row["user_id"], row["job_id"]))        # MAP phase
        .groupByKey()                                              # REDUCE phase (group)
        .mapValues(lambda jobs: list(set(jobs)))                   # deduplicate per user
    )

    # collect to driver — dataset fits in memory for this MVP
    user_to_jobs = dict(user_jobs_rdd.collect())
    num_users = len(user_to_jobs)
    print(f"[INFO] {num_users:,} unique users after MapReduce grouping")

    # ---------------------------------------------------------------
    # Negative sampling
    # For BPR we need triples: (user, pos_job, neg_job)
    # Neg job = a job the user has NOT clicked on
    # ---------------------------------------------------------------
    print(f"[INFO] Generating negative samples (ratio={NEG_RATIO})...")
    rng = np.random.default_rng(SEED)

    users_out, pos_out, neg_out = [], [], []

    all_jobs = set(range(NUM_JOBS))

    for uid, pos_jobs in user_to_jobs.items():
        pos_set = set(pos_jobs)
        neg_pool = list(all_jobs - pos_set)

        # if the user clicked almost everything, just skip (edge case)
        if len(neg_pool) < NEG_RATIO:
            continue

        for pj in pos_jobs:
            negs = rng.choice(neg_pool, size=NEG_RATIO, replace=False)
            for nj in negs:
                users_out.append(uid)
                pos_out.append(pj)
                neg_out.append(nj)

    users_arr = np.array(users_out, dtype=np.int32)
    pos_arr = np.array(pos_out, dtype=np.int32)
    neg_arr = np.array(neg_out, dtype=np.int32)

    print(f"[INFO] Generated {len(users_arr):,} training triples")

    # Save as .npy for fast loading in PyTorch
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    np.save(os.path.join(OUTPUT_DIR, "users.npy"), users_arr)
    np.save(os.path.join(OUTPUT_DIR, "pos_jobs.npy"), pos_arr)
    np.save(os.path.join(OUTPUT_DIR, "neg_jobs.npy"), neg_arr)

    # also save the user->jobs mapping so the API can use it later
    np.save(os.path.join(OUTPUT_DIR, "user_to_jobs.npy"), user_to_jobs, allow_pickle=True)

    spark.stop()

    elapsed = time.time() - start
    print(f"[DONE] Data prep finished in {elapsed:.1f}s — saved to {OUTPUT_DIR}")
    if elapsed < 180:
        print(f"[PERF] ✓ Under 3 minutes ({elapsed:.0f}s)")
    else:
        print(f"[PERF] ✗ Took over 3 minutes — might need to tune partitions or memory")


if __name__ == "__main__":
    main()
