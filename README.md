# 🚀 Large-Scale Job Recommendation Engine

A portfolio project demonstrating an end-to-end ML pipeline for job recommendations — from data generation all the way to a serving API. Built to show fluency with **PySpark, PyTorch, and FastAPI** at meaningful scale.

## What This Is

An implicit-feedback recommendation system that learns from user clicks on job postings. The pipeline:

1. **Generates** 1.5 million synthetic user-job interactions
2. **Processes** them through a PySpark pipeline using the MapReduce paradigm (RDD `groupByKey`)
3. **Trains** a Neural Collaborative Filtering (NCF) model with BPR loss in PyTorch
4. **Serves** top-5 recommendations via a FastAPI endpoint

This isn't a toy — the data volume is large enough that naive pandas would choke, and the model architecture (NCF + BPR) is the same family used in production rec-sys at places like LinkedIn and Netflix.

## Tech Stack

| Layer | Tool |
|-------|------|
| Data Generation | NumPy + Pandas |
| Distributed Data Processing | PySpark (local mode, `local[*]`) |
| ML Model | PyTorch — NCF with BPR loss |
| Serving | FastAPI + Uvicorn |

## How to Run It Locally

**Prerequisites:** Python 3.9+, Java 8 or 11 (for Spark)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate the synthetic dataset (1.5M rows)
python generate_dummy_data.py

# 3. Run the PySpark data prep pipeline
python spark_dataprep.py

# 4. Train the NCF model
python train_ncf.py

# 5. Start the API server
uvicorn app:app --reload --port 8000

# 6. Test it
curl http://localhost:8000/recommend/42
```

## Performance Notes

- **PySpark pipeline:** Tested on my local machine. PySpark crunched the 1.5M simulated samples in under 3 minutes using local cores. The MapReduce grouping + negative sampling is the bottleneck, not the I/O.
- **Training:** 5 epochs on CPU takes a few minutes. GPU speeds it up significantly but isn't required for this scale.
- **Inference:** Scoring 20K jobs for a single user takes ~5ms on CPU — fast enough for a synchronous API.

### Why BPR Loss Instead of MSE?

For recommendation ranking, we don't care about predicting an exact rating — we care about the **ordering**. BPR (Bayesian Personalized Ranking) directly optimizes pairwise ranking: it pushes the model to score clicked jobs higher than non-clicked ones.

MSE would treat a score of 0.8 vs 0.9 as a big error, but from a ranking perspective they're both fine as long as the positive item is above the negative. BPR captures this intuition mathematically:

```
L = -log(σ(score_pos - score_neg))
```

This makes BPR the standard choice for implicit feedback systems where you only have positive signals (clicks, views) and no explicit ratings.

---

*Built by Tushar Singh • SJSU MS Software Engineering*
