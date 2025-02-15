"""
generate_dummy_data.py
Quick script to generate synthetic implicit-feedback data for testing the recommendation pipeline.
Tushar Singh — SJSU MS Software Engineering
"""

import numpy as np
import pandas as pd
import time
import os

# ============ CONFIG ============
NUM_ROWS = 1_500_000
NUM_USERS = 50_000
NUM_JOBS = 20_000
OUTPUT_PATH = "./data/raw_interactions.csv"
SEED = 42
# ================================

# Generating 1.5M rows to prove the PySpark pipeline can actually handle volume.
# In production you'd pull this from a Kafka stream or warehouse — this is just a stand-in.

np.random.seed(SEED)

print(f"[INFO] Generating {NUM_ROWS:,} synthetic interactions...")
start = time.time()

user_ids = np.random.randint(0, NUM_USERS, size=NUM_ROWS)
job_ids = np.random.randint(0, NUM_JOBS, size=NUM_ROWS)

# simulate timestamps spread over ~6 months (roughly 180 days in seconds)
base_ts = 1_700_000_000  # approx Nov 2023
timestamps = base_ts + np.random.randint(0, 180 * 86400, size=NUM_ROWS)

# all rows are positive clicks (implicit feedback = 1)
clicked = np.ones(NUM_ROWS, dtype=np.int8)

df = pd.DataFrame({
    "user_id": user_ids,
    "job_id": job_ids,
    "timestamp": timestamps,
    "clicked": clicked
})

# drop exact duplicates — a user clicking the same job twice is fine,
# but identical rows with same timestamp are just noise from the random gen
df.drop_duplicates(inplace=True)
print(f"[INFO] After dedup: {len(df):,} rows")

os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
df.to_csv(OUTPUT_PATH, index=False)

elapsed = time.time() - start
print(f"[DONE] Saved to {OUTPUT_PATH} in {elapsed:.1f}s")
