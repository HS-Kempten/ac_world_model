"""Reward prediction from the latent.

A state-based env lets the planner read its objective off known dimensions of
the state. A learned image latent has no such dimensions, so the map from latent
to reward is learned and the planner optimises that (``maximize_reward``).

* :class:`LatentRewardPredictor` -- reward from the (predicted) latent; composes
  with the dynamics, so action -> next latent -> reward stays differentiable.
* :class:`ImageRewardPredictor` -- reward straight from the image, for labelling
  or diagnostics; unusable inside a rollout, since the dynamics never renders.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LatentRewardPredictor(nn.Module):
    """MLP from latent to scalar reward.

    ``LazyLinear`` on the input, so the latent width is fixed by the embedding rather
    than the constructor. Run one forward pass before handing the parameters to an
    optimizer, or the optimizer holds an empty parameter list.
    """

    def __init__(self, hidden_dim=128, dropout=0.1):
        super().__init__()
        self.model = nn.Sequential(
            nn.LazyLinear(hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        # Rewards are standardized before fitting. Necessary, not cosmetic: the
        # cheetah reward is -ln(distance), so as the planner converges the target
        # drifts from ~9 to ~18 with no upper bound. Regressing that raw gives an
        # MSE in the tens even though the reward is a closed-form function of four
        # observation dimensions.
        self.register_buffer("r_mean", torch.zeros(()))
        self.register_buffer("r_std", torch.ones(()))

    @torch.no_grad()
    def fit_normalizer(self, r):
        self.r_mean.copy_(r.mean())
        self.r_std.copy_(r.std().clamp_min(1e-6))

    def normalize(self, r):
        return (r - self.r_mean) / self.r_std

    def forward(self, z):
        """Predicted reward in *standardized* units.

        Standardizing is an affine map with positive scale, so the planner's arg-max is
        unchanged, and the loss is directly interpretable: 1.0 is the error of
        predicting the mean.
        """
        return self.model(z.float()).squeeze(-1)

    def loss(self, r_pred, r):
        return F.mse_loss(r_pred, self.normalize(r))


class ImageRewardPredictor(nn.Module):
    """Conv net from image to scalar reward, independent of the embedding.

    Diagnostic: the gap between its validation error and that of a
    :class:`LatentRewardPredictor` trained on the same episodes measures how much
    reward-relevant information the encoder discards.
    """

    def __init__(self, in_channels, input_shape, dropout=0.1):
        super().__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )
        with torch.no_grad():
            flat = self.conv_layers(torch.zeros(1, in_channels, *input_shape)).view(1, -1).size(1)
        self.fc_layers = nn.Sequential(
            nn.Linear(flat, 256),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        x = self.conv_layers(x.float())
        return self.fc_layers(x.view(x.size(0), -1)).squeeze(-1)

    def loss(self, r_pred, r):
        return F.mse_loss(r_pred, r)
