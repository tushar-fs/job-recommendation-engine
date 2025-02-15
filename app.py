"""
app.py
FastAPI endpoint that serves top-K job recommendations from the trained NCF model.
Tushar Singh — SJSU MS Software Engineering
"""

import torch
import numpy as np
from fastapi import FastAPI, HTTPException

from train_ncf import NCF  # reuse the model class

# ============ CONFIG ============
MODEL_PATH = "./ncf_model.pth"
TOP_K = 5
# ================================

app = FastAPI(title="Job Recommendation Engine", version="0.1.0")

# --- Load model + data at startup ---
# Doing this globally so we don't reload on every request.
# In production you'd probably use a model server (Triton, TorchServe, etc.)
# but for this MVP a global load is totally fine.

print("[INFO] Loading model...")
checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
model = NCF(
    checkpoint["num_users"],
    checkpoint["num_jobs"],
    checkpoint["emb_dim"],
    checkpoint["hidden_layers"],
)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

NUM_JOBS = checkpoint["num_jobs"]

# load the user->jobs mapping so we can exclude already-clicked jobs
user_to_jobs = np.load("./data/processed/user_to_jobs.npy", allow_pickle=True).item()

print(f"[INFO] Model loaded — {checkpoint['num_users']:,} users, {NUM_JOBS:,} jobs")


@app.get("/recommend/{user_id}")
def recommend(user_id: int):
    """
    Returns top-K job recommendations for the given user.
    We score ALL jobs and pick the highest — brute force,
    but fast enough for 20K jobs on CPU.
    """
    if user_id < 0 or user_id >= checkpoint["num_users"]:
        raise HTTPException(status_code=404, detail=f"user_id {user_id} not found")

    # jobs the user already clicked — we'll filter these out
    seen = set(user_to_jobs.get(user_id, []))

    with torch.no_grad():
        user_tensor = torch.LongTensor([user_id] * NUM_JOBS)
        job_tensor = torch.arange(NUM_JOBS)
        scores = model(user_tensor, job_tensor).numpy()

    # mask out already-clicked jobs so we don't recommend stuff they've seen
    for j in seen:
        scores[j] = -float("inf")

    top_indices = np.argsort(scores)[::-1][:TOP_K].tolist()
    top_scores = [float(scores[i]) for i in top_indices]

    return {
        "user_id": user_id,
        "recommendations": [
            {"job_id": jid, "score": round(s, 4)}
            for jid, s in zip(top_indices, top_scores)
        ]
    }


@app.get("/health")
def health():
    return {"status": "ok"}
