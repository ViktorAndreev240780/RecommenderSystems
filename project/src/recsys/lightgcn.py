"""LightGCN (He et al., SIGIR 2020), in numpy.

The model is linear, so all K propagation layers collapse into one fixed matrix
M = (I + Â + ... + Â^K) / (K + 1) and the final embeddings are M @ E0 (Eqs. 6-8).
Training is BPR with L2 on the layer-0 embeddings (Eq. 15), Adam, Xavier initialisation.
"""
import numpy as np


def propagation_matrix(catalog, history, K):
    NU, NI = catalog.n_users, catalog.n_videos
    pos = history[history.positive]
    R = np.zeros((NU, NI))
    R[pos.user_id.map(catalog.user_index), pos.video_id.map(catalog.video_index)] = 1
    A = np.zeros((NU + NI, NU + NI))
    A[:NU, NU:], A[NU:, :NU] = R, R.T
    deg = A.sum(axis=1)
    d = np.zeros_like(deg)
    d[deg > 0] = deg[deg > 0] ** -0.5
    A_hat = d[:, None] * A * d[None, :]
    M, P = np.eye(NU + NI), np.eye(NU + NI)
    for _ in range(K):
        P = P @ A_hat
        M = M + P
    return M / (K + 1), R


def train_lightgcn(catalog, history, K=2, dim=64, epochs=250, lr=1e-3, reg=1e-4, batch=1024, seed=0):
    """Returns the final embeddings: rows 0..n_users-1 are users, the rest are videos."""
    NU, NI = catalog.n_users, catalog.n_videos
    rng = np.random.default_rng(seed)
    M, R = propagation_matrix(catalog, history, K)
    limit = np.sqrt(6 / (NU + NI + dim))
    E0 = rng.uniform(-limit, limit, (NU + NI, dim))
    m, v, step = np.zeros_like(E0), np.zeros_like(E0), 0
    users_pos, videos_pos = np.nonzero(R)
    for _ in range(epochs):
        order = rng.permutation(len(users_pos))
        for start in range(0, len(order), batch):
            b = order[start:start + batch]
            u, i = users_pos[b], videos_pos[b]
            j = rng.integers(0, NI, len(b))
            clash = R[u, j] > 0
            while clash.any():
                j[clash] = rng.integers(0, NI, clash.sum())
                clash = R[u, j] > 0
            E = M @ E0
            eu, ei, ej = E[u], E[NU + i], E[NU + j]
            x = (eu * (ei - ej)).sum(axis=1)
            g = (-1 / (1 + np.exp(x)))[:, None] / len(b)
            dE = np.zeros_like(E0)
            np.add.at(dE, u, g * (ei - ej))
            np.add.at(dE, NU + i, g * eu)
            np.add.at(dE, NU + j, -g * eu)
            grad = M.T @ dE
            nodes = np.unique(np.concatenate([u, NU + i, NU + j]))
            grad[nodes] += 2 * reg * E0[nodes] / len(b)
            step += 1
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * grad ** 2
            E0 -= lr * (m / (1 - 0.9 ** step)) / (np.sqrt(v / (1 - 0.999 ** step)) + 1e-8)
    return M @ E0
