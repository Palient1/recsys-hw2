"""LightGCN на двудольном графе положительных взаимодействий."""

import numpy as np
import torch
from scipy import sparse
from sklearn.preprocessing import normalize


def normalized_graph(pos):
    degree_u = np.asarray(pos.sum(axis=1)).ravel().clip(1)
    degree_i = np.asarray(pos.sum(axis=0)).ravel().clip(1)
    block = sparse.diags(degree_u**-0.5) @ pos @ sparse.diags(degree_i**-0.5)
    return sparse.bmat([[None, block], [block.T, None]], format="csr", dtype=np.float32)


class Propagate(torch.autograd.Function):
    """Фиксированная симметричная матрица. На CPU умножаем в CSR через SciPy."""

    @staticmethod
    def forward(ctx, embeddings, graph):
        ctx.graph = graph
        return torch.from_numpy(graph @ embeddings.detach().numpy())

    @staticmethod
    def backward(ctx, grad):
        return torch.from_numpy(ctx.graph @ grad.contiguous().numpy()), None


def lightgcn(history, seed, dim=48, epochs=30, layers=2, lr=0.04, reg=1e-4):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    pos, neg = (history > 0).astype("f"), (history < 0).tocsr()
    graph = normalized_graph(pos)
    n = history.shape[0]
    active = np.flatnonzero((np.diff(pos.indptr) > 0) & (np.diff(neg.indptr) > 0))
    users = np.repeat(active, 4)
    base = torch.nn.Parameter(torch.randn(graph.shape[0], dim) * 0.1)
    optimizer = torch.optim.Adam([base], lr=lr)

    def sample(mat):
        idx = rng.integers(mat.indptr[users], mat.indptr[users + 1])
        return mat.indices[idx].astype("int64") + n

    def encode():
        state = total = base
        for _ in range(layers):
            state = Propagate.apply(state, graph)
            total = total + state
        return total / (layers + 1)

    losses = []
    for _ in range(epochs):
        optimizer.zero_grad()
        z = encode()
        i, j = sample(pos), sample(neg)
        margin = (z[users] * (z[i] - z[j])).sum(dim=1)
        loss = torch.nn.functional.softplus(-margin).mean()
        penalty = sum(base[k].square().sum(dim=1).mean() for k in (users, i, j))
        (loss + reg * penalty).backward()
        optimizer.step()
        losses.append(loss.item())
    with torch.no_grad():
        return normalize(encode()[n:].numpy()), losses
