"""Learn a small vector ("embedding") for each account from who pays whom.

Accounts that pay, or are paid by, the same partners end up with similar
vectors. Training uses only payments from the training period and never the
labels. For a payment, the model can then use the sender's and receiver's
vectors, and their dot product: high means "this pair looks like pairs that
really happen", low means an unusual pairing.
"""

import numpy as np
import pandas as pd
import torch
from torch import nn


class AccountEmbeddings(nn.Module):
    def __init__(self, accounts: int, dim: int):
        super().__init__()
        self.vectors = nn.Embedding(accounts, dim)
        nn.init.normal_(self.vectors.weight, std=0.1)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return (self.vectors(a) * self.vectors(b)).sum(dim=1)   # dot product


def train_embeddings(
    senders: pd.Series, receivers: pd.Series, dim: int = 8,
    epochs: int = 3, batch: int = 8192, seed: int = 0,
) -> dict[str, np.ndarray]:
    """Return {account: vector} trained on these (sender, receiver) pairs.

    Real pairs are pushed toward a high dot product; each is paired with a
    random fake receiver ("negative sample") pushed toward a low one.
    """
    # PyTorch and XGBoost each bring their own OpenMP threading library. On a
    # Mac, using both in one process with many threads hangs. This job is
    # small, so one thread avoids the clash at little cost.
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    pairs = pd.DataFrame({"s": senders, "r": receivers}).drop_duplicates()
    accounts = pd.Index(pd.unique(pd.concat([pairs.s, pairs.r])))
    s = torch.tensor(accounts.get_indexer(pairs.s))
    r = torch.tensor(accounts.get_indexer(pairs.r))

    model = AccountEmbeddings(len(accounts), dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        order = torch.tensor(rng.permutation(len(s)))
        for start in range(0, len(s), batch):
            i = order[start:start + batch]
            fake = torch.tensor(rng.integers(len(accounts), size=len(i)))
            logits = torch.cat([model(s[i], r[i]), model(s[i], fake)])
            target = torch.cat([torch.ones(len(i)), torch.zeros(len(i))])
            optimizer.zero_grad()
            loss_fn(logits, target).backward()
            optimizer.step()
    vectors = model.vectors.weight.detach().numpy()
    return dict(zip(accounts, vectors))


def embedding_features(df: pd.DataFrame, vectors: dict[str, np.ndarray]) -> pd.DataFrame:
    """Sender vector, receiver vector and their dot product. NaN for unseen accounts."""
    dim = len(next(iter(vectors.values())))
    missing = np.full(dim, np.nan)
    s = np.stack([vectors.get(a, missing) for a in df["sender"]])
    r = np.stack([vectors.get(a, missing) for a in df["receiver"]])
    out = pd.DataFrame(
        np.hstack([s, r]),
        columns=[f"sender_emb_{i}" for i in range(dim)] + [f"receiver_emb_{i}" for i in range(dim)],
        index=df.index,
    )
    out["pair_score"] = (s * r).sum(axis=1)
    return out
