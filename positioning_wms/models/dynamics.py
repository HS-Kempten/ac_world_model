"""Latent dynamics: predict ``z_{t+1}`` from a look-back window of ``(z, a)``.

Every dynamics here operates on latents, never on observations: for a
state-based env the latent is the state vector (``IdentityEmbedding``), for an
image env the encoder's output. Nothing in this module knows which.
"""

import torch
import torch.nn as nn


class MLPDynamics(nn.Module):
    """Flat MLP over the whole flattened ``(z, a)`` look-back window.

    Cheap and a strong default, but the input grows linearly with ``look_back``.
    """

    def __init__(
        self,
        look_back,
        z_dim,
        n_actions,
        hidden_dim1=64,
        hidden_dim2=32,
        predict_delta=False,
    ):
        super().__init__()
        self.look_back = look_back
        self.z_dim = z_dim
        self.n_actions = n_actions
        # When True predict the residual z_{t+1} = z_t + delta (copy-last baked in)
        # instead of the absolute next state, so learning focuses on the
        # action-induced change.
        self.predict_delta = predict_delta
        self.fc = nn.Sequential(
            nn.Linear(look_back * (z_dim + n_actions), hidden_dim1),
            nn.ReLU(),
            nn.Linear(hidden_dim1, hidden_dim2),
            nn.LayerNorm(hidden_dim2),
            nn.ReLU(),
            nn.Linear(hidden_dim2, z_dim),
        )

    def predict(self, z, a):
        batch = z.shape[0]
        x = torch.cat([z.reshape(batch, -1), a.reshape(batch, -1)], dim=1)
        out = self.fc(x)
        return z[:, -1, :] + out if self.predict_delta else out


class GRUDynamics(nn.Module):
    """GRU over the ``(z, a)`` look-back window.

    Integrates the history recurrently, so with a long ``look_back`` it can identify
    an episode-constant hidden state (e.g. an unobserved incoming beam) from the
    action/response history without the input growing the way the MLP's does.
    """

    def __init__(self, look_back, z_dim, n_actions, hidden_dim=64, predict_delta=False):
        super().__init__()
        self.look_back = look_back
        self.z_dim = z_dim
        self.n_actions = n_actions
        self.predict_delta = predict_delta
        self.gru = nn.GRU(z_dim + n_actions, hidden_dim, batch_first=True)
        self.head = nn.Linear(hidden_dim, z_dim)

    def predict(self, z, a):
        out, _ = self.gru(torch.cat([z, a], dim=-1))
        delta = self.head(out[:, -1, :])
        return z[:, -1, :] + delta if self.predict_delta else delta
