"""
models.py — Multi-task spatio-temporal GNN (MT-STGNN) and baselines.

MT-STGNN (proposed):
    input (B, 12, N, 5) -> linear embed ->
    L x [ gated dilated temporal conv  ->  graph conv with
          {distance adjacency A_d (fwd/bwd), adaptive adjacency A_adp = softmax(relu(E1 E2^T))}
          -> residual + skip ]  ->
    two heads:  flow (12 horizons, regression)  |  risk (12 horizons, logits)
Ablations via flags: use_graph, use_adaptive, use_risk_head.

Baselines implemented here (same data/protocol):
    HistoricalAverage (time-of-week mean), LinearAR (shared ridge on 12 lags),
    LSTMNet (temporal only, shared across nodes, no graph).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def norm_adj(A):
    A = A + np.eye(A.shape[0], dtype=np.float32)
    d = A.sum(1)
    return (A / d[:, None]).astype(np.float32)          # random-walk normalisation


class GraphConv(nn.Module):
    """Diffusion-style graph convolution: concat_k S^k X, then linear.
    supports: list of (S, order); sparse S (road graph) uses sparse matmul."""
    def __init__(self, c, n_terms):
        super().__init__()
        self.lin = nn.Linear(c * (1 + n_terms), c)

    @staticmethod
    def _prop(S, h):                                    # h: (B, N, C)
        B, N, C = h.shape
        if S.is_sparse:
            z = torch.sparse.mm(S, h.permute(1, 0, 2).reshape(N, B * C))
            return z.view(N, B, C).permute(1, 0, 2)
        return torch.einsum("nm,bmc->bnc", S, h)

    def forward(self, x, supports):
        out = [x]
        for S, order in supports:
            h = x
            for _ in range(order):
                h = self._prop(S, h)
                out.append(h)
        return self.lin(torch.cat(out, -1))


class TemporalEncoder(nn.Module):
    """Per-node gated dilated causal TCN over the 12 input steps -> (B, N, C)."""
    def __init__(self, n_in, c):
        super().__init__()
        self.inp = nn.Conv1d(n_in, c, 1)
        self.dil = [1, 2, 4]
        self.f = nn.ModuleList(nn.Conv1d(c, c, 2, dilation=d) for d in self.dil)
        self.g = nn.ModuleList(nn.Conv1d(c, c, 2, dilation=d) for d in self.dil)
        self.ln = nn.LayerNorm(c)

    def forward(self, x):                               # (B, T, N, F)
        B, T, N, Fd = x.shape
        h = self.inp(x.permute(0, 2, 3, 1).reshape(B * N, Fd, T))
        for f, g in zip(self.f, self.g):
            z = torch.tanh(f(h)) * torch.sigmoid(g(h))
            h = z + h[..., -z.shape[-1]:]
        h = h[..., -1]
        return self.ln(h.view(B, N, -1))


class MTSTGNN(nn.Module):
    """
    Multi-task spatio-temporal GNN:
      TemporalEncoder (per node)  ->  L x [GraphConv over {A_fwd, A_bwd, A_adaptive}
      + residual + LayerNorm]  ->  heads: flow (12 horizons) | risk logits (12 horizons)
    """
    def __init__(self, A, n_in=5, c=64, layers=2, emb=10, use_graph=True,
                 use_adaptive=True, use_risk_head=True, t_out=12):
        super().__init__()
        N = A.shape[0]
        self.use_graph, self.use_adaptive, self.use_risk = use_graph, use_adaptive, use_risk_head
        self.register_buffer("Af", torch.tensor(norm_adj(A)))
        self.register_buffer("Ab", torch.tensor(norm_adj(A.T)))
        if use_adaptive:
            self.E1 = nn.Parameter(torch.randn(N, emb) * 0.1)
            self.E2 = nn.Parameter(torch.randn(N, emb) * 0.1)
        n_sup = (2 * 2 if use_graph else 0) + (1 if use_adaptive else 0)   # terms
        self.temporal = TemporalEncoder(n_in, c)
        self.gconv = nn.ModuleList(GraphConv(c, n_sup) for _ in range(layers)) if n_sup else None
        self.mix = nn.ModuleList(nn.Sequential(nn.Linear(c, c), nn.ReLU()) for _ in range(layers))
        self.ln = nn.ModuleList(nn.LayerNorm(c) for _ in range(layers))
        self.flow_head = nn.Sequential(nn.Linear(2 * c, 128), nn.ReLU(), nn.Linear(128, t_out))
        if use_risk_head:
            self.risk_head = nn.Sequential(nn.Linear(2 * c, 64), nn.ReLU(), nn.Linear(64, t_out))

    def supports(self):
        S = []
        if self.use_graph:     # road-distance graph, forward + backward diffusion, K=2
            S += [(self.Af.to_sparse(), 2), (self.Ab.to_sparse(), 2)]
        if self.use_adaptive:  # learned dense graph, K=1
            S.append((F.softmax(F.relu(self.E1 @ self.E2.T), dim=1), 1))
        return S

    def adaptive_adjacency(self):
        return F.softmax(F.relu(self.E1 @ self.E2.T), dim=1) if self.use_adaptive else None

    def forward(self, x):                               # (B, T, N, F)
        h0 = self.temporal(x)                           # (B, N, C)
        h, S = h0, self.supports()
        for i in range(len(self.mix)):
            z = self.gconv[i](h, S) if self.gconv is not None else h
            h = self.ln[i](h + self.mix[i](z))
        z = torch.cat([h, h0], -1)
        flow = self.flow_head(z).permute(0, 2, 1)       # (B, 12, N)
        risk = self.risk_head(z).permute(0, 2, 1) if self.use_risk else None
        return flow, risk


class LSTMNet(nn.Module):
    """Temporal-only deep baseline: one LSTM shared by all nodes (no graph)."""
    def __init__(self, n_in=5, hidden=64, t_out=12):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, num_layers=2, batch_first=True)
        self.out = nn.Linear(hidden, t_out)
        self.risk = nn.Linear(hidden, t_out)

    def forward(self, x):                               # (B, T, N, F)
        B, T, N, Fd = x.shape
        h, _ = self.lstm(x.permute(0, 2, 1, 3).reshape(B * N, T, Fd))
        h = h[:, -1]
        return (self.out(h).view(B, N, -1).permute(0, 2, 1),
                self.risk(h).view(B, N, -1).permute(0, 2, 1))
