
import math

import torch
import torch.nn as nn

KINDS = ('gru', 'lstm', 'tanh', 'linear', 'mingru', 'rg_lru')


class GRUCore(nn.GRU):
    # the state is one tensor (1, B, state_size) for every kind, so callers zero it with h * keep and carry it alone
    @property
    def state_size(self):
        return self.hidden_size


class TanhCore(nn.RNN):
    # the classic Elman cell h = tanh(W x + U h + b), U starts orthogonal
    def __init__(self, input_size, hidden_size):
        super().__init__(input_size, hidden_size, nonlinearity='tanh', batch_first=True)
        nn.init.orthogonal_(self.weight_hh_l0)

    @property
    def state_size(self):
        return self.hidden_size


class LSTMCore(nn.LSTM):
    # the state is [h; c] stacked on the last axis: (1, B, 2 * hidden)
    def __init__(self, input_size, hidden_size):
        super().__init__(input_size, hidden_size, batch_first=True)

    @property
    def state_size(self):
        return 2 * self.hidden_size

    def forward(self, x, s=None):
        H = self.hidden_size
        hc = None if s is None else (s[..., :H].contiguous(), s[..., H:].contiguous())
        out, (h, c) = super().forward(x, hc)
        return out, torch.cat([h, c], -1)


class LinearCore(nn.Module):
    # a linear recurrence h_t = a * h_{t-1} + sqrt(1 - a^2) * (W x_t), a per unit in (0, 1) (time constants
    # 1..200 steps at the start); the state is the raw h, the output is silu(h) so the heads stay nonlinear
    def __init__(self, input_size, hidden_size, tau=(1.0, 200.0)):
        super().__init__()
        self.hidden_size = hidden_size
        self.inp = nn.Linear(input_size, hidden_size)
        t = torch.exp(torch.empty(hidden_size).uniform_(math.log(tau[0]), math.log(tau[1])))
        a = torch.exp(-1.0 / t).clamp(1e-4, 1 - 1e-4)
        self.lam = nn.Parameter(torch.log(a / (1 - a)))

    @property
    def state_size(self):
        return self.hidden_size

    def forward(self, x, s=None):
        B, T, _ = x.shape
        h = x.new_zeros(B, self.hidden_size) if s is None else s[0]
        a = torch.sigmoid(self.lam)
        u = self.inp(x) * torch.sqrt(1 - a * a)
        outs = []
        for t in range(T):
            h = a * h + u[:, t]
            outs.append(h)
        out = torch.stack(outs, 1)
        return nn.functional.silu(out), h[None]


class MinGRUCore(nn.Module):
    # minGRU (Feng et al. 2024): the gate reads the input only, h_t = (1 - z_t) h_{t-1} + z_t (W x_t), so h is a convex
    # mix of the past state and the input and its scale does not depend on how long the episode is; b_z starts in
    # [-5, -1] (1 - z in [0.73, 0.993], a slow memory); the state and the output are the raw h; a plain loop over the
    # window (the parallel scan of the paper needs a positive W x)
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.wz = nn.Linear(input_size, hidden_size)
        self.wh = nn.Linear(input_size, hidden_size, bias=False)
        with torch.no_grad():
            self.wz.bias.uniform_(-5.0, -1.0)

    @property
    def state_size(self):
        return self.hidden_size

    def forward(self, x, s=None):
        B, T, _ = x.shape
        h = x.new_zeros(B, self.hidden_size) if s is None else s[0]
        z = torch.sigmoid(self.wz(x))
        u = z * self.wh(x)
        outs = []
        for t in range(T):
            h = (1 - z[:, t]) * h + u[:, t]
            outs.append(h)
        return torch.stack(outs, 1), h[None]


class RGLRUCore(nn.Module):
    # the real-gated linear recurrent unit of Griffin (De et al. 2024): a = sigmoid(lam), a_t = a^(c r_t) with the
    # recurrence gate r_t, h_t = a_t h_{t-1} + sqrt(1 - a_t^2) (i_t * W x_t) with the input gate i_t, output silu(h);
    # lam starts as in the linear core (time constants 1..200 steps); the state is the raw h
    C = 8.0

    def __init__(self, input_size, hidden_size, tau=(1.0, 200.0)):
        super().__init__()
        self.hidden_size = hidden_size
        self.wr, self.wi = nn.Linear(input_size, hidden_size), nn.Linear(input_size, hidden_size)
        self.wx = nn.Linear(input_size, hidden_size, bias=False)
        t = torch.exp(torch.empty(hidden_size).uniform_(math.log(tau[0]), math.log(tau[1])))
        a = torch.exp(-1.0 / t).clamp(1e-4, 1 - 1e-4)
        self.lam = nn.Parameter(torch.log(a / (1 - a)))

    @property
    def state_size(self):
        return self.hidden_size

    def forward(self, x, s=None):
        B, T, _ = x.shape
        h = x.new_zeros(B, self.hidden_size) if s is None else s[0]
        a_t = torch.exp(-self.C * torch.sigmoid(self.wr(x)) * nn.functional.softplus(-self.lam))
        u = torch.sqrt((1 - a_t * a_t).clamp_min(1e-6)) * torch.sigmoid(self.wi(x)) * self.wx(x)
        outs = []
        for t in range(T):
            h = a_t[:, t] * h + u[:, t]
            outs.append(h)
        return nn.functional.silu(torch.stack(outs, 1)), h[None]


def make_rnn(kind, input_size, hidden_size):
    # every core: forward(x (B, T, I), s (1, B, state_size) or None) -> (out (B, T, H), s (1, B, state_size))
    if kind == 'gru':
        return GRUCore(input_size, hidden_size, batch_first=True)
    if kind == 'lstm':
        return LSTMCore(input_size, hidden_size)
    if kind == 'tanh':
        return TanhCore(input_size, hidden_size)
    if kind == 'linear':
        return LinearCore(input_size, hidden_size)
    if kind == 'mingru':
        return MinGRUCore(input_size, hidden_size)
    if kind == 'rg_lru':
        return RGLRUCore(input_size, hidden_size)
    raise ValueError(f'rnn kind {kind!r}, expected one of {KINDS}')


def rnn_from_state(state, prefix='gru.'):
    # (kind, hidden) of the core whose weights sit under prefix in a state dict
    if prefix + 'wr.weight' in state:
        return 'rg_lru', state[prefix + 'wr.weight'].shape[0]
    if prefix + 'wz.weight' in state:
        return 'mingru', state[prefix + 'wz.weight'].shape[0]
    if prefix + 'lam' in state:
        return 'linear', state[prefix + 'lam'].shape[0]
    rows, hidden = state[prefix + 'weight_ih_l0'].shape[0], state[prefix + 'weight_hh_l0'].shape[1]
    return {3: 'gru', 4: 'lstm', 1: 'tanh'}[rows // hidden], hidden
