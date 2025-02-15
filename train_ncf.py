"""
train_ncf.py
Neural Collaborative Filtering model (NCF) trained with BPR loss
for implicit-feedback job recommendations.
Tushar Singh — SJSU MS Software Engineering
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import time

# ============ HYPERPARAMETERS ============
EMBEDDING_DIM = 64
HIDDEN_LAYERS = [128, 64, 32]
NUM_USERS = 50_000
NUM_JOBS = 20_000
BATCH_SIZE = 2048
EPOCHS = 5
LR = 1e-3
DATA_DIR = "./data/processed/"
MODEL_PATH = "./ncf_model.pth"
# =========================================


class NCF(nn.Module):
    """
    Neural Collaborative Filtering — basically two embedding tables
    (one for users, one for jobs) whose outputs get concatenated
    and passed through an MLP to produce a relevance score.
    
    Kept it simple: no GMF branch, just the MLP side.
    Could add the full NeuMF later if needed.
    """
    def __init__(self, num_users, num_jobs, emb_dim, hidden_layers):
        super().__init__()
        self.user_emb = nn.Embedding(num_users, emb_dim)
        self.job_emb = nn.Embedding(num_jobs, emb_dim)

        # build the MLP dynamically from the hidden_layers list
        layers = []
        input_dim = emb_dim * 2  # concat of user + job embeddings
        for h in hidden_layers:
            layers.append(nn.Linear(input_dim, h))
            layers.append(nn.ReLU())
            layers.append(nn.BatchNorm1d(h))
            input_dim = h
        layers.append(nn.Linear(input_dim, 1))  # final score
        self.mlp = nn.Sequential(*layers)

        # init weights — Xavier seems to work fine here
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.01)

    def forward(self, user_ids, job_ids):
        u = self.user_emb(user_ids)
        j = self.job_emb(job_ids)
        x = torch.cat([u, j], dim=-1)
        return self.mlp(x).squeeze(-1)


class BPRDataset(Dataset):
    """Each sample is a (user, positive_job, negative_job) triple."""
    def __init__(self, users, pos_jobs, neg_jobs):
        self.users = torch.LongTensor(users)
        self.pos = torch.LongTensor(pos_jobs)
        self.neg = torch.LongTensor(neg_jobs)

    def __len__(self):
        return len(self.users)

    def __getitem__(self, idx):
        return self.users[idx], self.pos[idx], self.neg[idx]


def bpr_loss(pos_scores, neg_scores):
    """
    BPR Loss: We want the score of the positive job to be higher than the negative job.
    
    Mathematically: L = -log(sigmoid(pos_score - neg_score))
    
    Intuition: if the model already ranks the positive item higher, the loss is low.
    If the negative item scores higher (bad), the loss spikes. This is way better
    than MSE for ranking because we only care about the *ordering*, not the exact score.
    """
    return -torch.mean(torch.log(torch.sigmoid(pos_scores - neg_scores) + 1e-8))


def train():
    # --- Load preprocessed data ---
    print("[INFO] Loading preprocessed triples...")
    users = np.load(f"{DATA_DIR}/users.npy")
    pos_jobs = np.load(f"{DATA_DIR}/pos_jobs.npy")
    neg_jobs = np.load(f"{DATA_DIR}/neg_jobs.npy")
    print(f"[INFO] {len(users):,} training triples loaded")

    dataset = BPRDataset(users, pos_jobs, neg_jobs)
    # Note: num_workers=4 helps a lot with data loading throughput on my 8-core machine
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)

    # --- Model setup ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Training on: {device}")

    model = NCF(NUM_USERS, NUM_JOBS, EMBEDDING_DIM, HIDDEN_LAYERS).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    # --- Training loop ---
    print(f"[INFO] Starting training — {EPOCHS} epochs, batch_size={BATCH_SIZE}")
    start = time.time()

    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0.0
        num_batches = 0

        for batch_users, batch_pos, batch_neg in loader:
            batch_users = batch_users.to(device)
            batch_pos = batch_pos.to(device)
            batch_neg = batch_neg.to(device)

            pos_scores = model(batch_users, batch_pos)
            neg_scores = model(batch_users, batch_neg)
            loss = bpr_loss(pos_scores, neg_scores)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1

        avg_loss = epoch_loss / num_batches
        elapsed = time.time() - start
        print(f"  Epoch {epoch+1}/{EPOCHS} — loss: {avg_loss:.4f} — elapsed: {elapsed:.0f}s")

    # --- Save ---
    torch.save({
        "model_state_dict": model.state_dict(),
        "num_users": NUM_USERS,
        "num_jobs": NUM_JOBS,
        "emb_dim": EMBEDDING_DIM,
        "hidden_layers": HIDDEN_LAYERS,
    }, MODEL_PATH)
    print(f"[DONE] Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    train()
