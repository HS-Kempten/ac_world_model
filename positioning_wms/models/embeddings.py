"""Observation -> latent embeddings for ``WorldModel``.

* ``IdentityEmbedding`` -- the latent is the (flattened) observation; used by
  every state-based env. Parameter-free.
* ``AEEmbedding`` -- a conv autoencoder for image observations. The learned
  latent has no interpretable dimensions, so image envs also need a learned
  reward head (:mod:`positioning_wms.models.reward`) for the planner to optimise.
* ``KeypointEmbedding``, ``SpectralEmbedding``, ``PhaseStepEmbedding`` -- fixed
  or structured front ends (keypoints, radial power spectra, phase-stepping
  demodulation) with a learned MLP on top; no decoder.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Embedding(nn.Module):
    """Interface: encode, optionally decode, and report a reconstruction loss.

    ``o_dim`` is the observation shape *without* batch, e.g. ``(1, 64, 64)`` for
    a single-channel image or ``(9,)`` for a state vector.
    """

    def __init__(self, o_dim, with_decoder=False):
        super().__init__()
        self.o_dim = tuple(int(d) for d in o_dim)
        self.with_decoder = bool(with_decoder)

    @property
    def z_dim(self):
        raise NotImplementedError

    def encode(self, o):
        raise NotImplementedError

    def decode(self, z):
        raise NotImplementedError

    def loss(self, o, z):
        raise NotImplementedError


class IdentityEmbedding(Embedding):
    """No-op encoder for vector observations: the latent is the flattened observation.

    Parameter-free; ``loss`` returns a gradient-free zero so a trainer can add it
    unconditionally.
    """

    def __init__(self, o_dim, with_decoder=True):
        super().__init__(o_dim=o_dim, with_decoder=with_decoder)
        flat = 1
        for d in self.o_dim:
            flat *= d
        self.flat_dim = flat

    @property
    def z_dim(self):
        return self.flat_dim

    def encode(self, o):
        return o.reshape(-1, self.flat_dim).float()

    def decode(self, z):
        return z.reshape(-1, *self.o_dim)

    def loss(self, o, z):
        return torch.zeros((), device=z.device, dtype=torch.float32)


class ConvEncoder(nn.Module):
    """Three conv/pool blocks, adaptive-pooled to a fixed ``seed x seed`` grid, then an MLP to z.

    The adaptive pool makes the encoder independent of the input resolution, which
    differs between the image envs.
    """

    def __init__(self, in_ch, z_dim, base=64, seed=5, normalize_z=False):
        super().__init__()
        c1, c2, c3 = base, base * 2, base * 4
        self.normalize_z = bool(normalize_z)
        self.features = nn.Sequential(
            nn.Conv2d(in_ch, c1, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(c1, c2, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(c2, c3, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.to_seed = nn.AdaptiveAvgPool2d((seed, seed))
        self.to_z = nn.Sequential(
            nn.Linear(c3 * seed * seed, 512),
            nn.LayerNorm(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, z_dim),
        )
        if self.normalize_z:
            self.norm_z = nn.LayerNorm(z_dim)

    def forward(self, x):
        x = self.to_seed(self.features(x))
        z = self.to_z(torch.flatten(x, 1))
        if self.normalize_z:
            # tanh after LayerNorm bounds the latent, which keeps the dynamics'
            # input scale stable across training -- the encoder is moving under
            # it, unlike in the identity case.
            z = torch.tanh(self.norm_z(z))
        return z


class _UpBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class ConvDecoder(nn.Module):
    """Mirror of ``ConvEncoder``; used only for the reconstruction loss."""

    def __init__(self, z_dim, output_shape, base=64, seed=5):
        super().__init__()
        out_ch, self.out_h, self.out_w = output_shape
        self.seed = seed
        c1, c2, c3 = base, base * 2, base * 4
        self.fc = nn.Linear(z_dim, c3 * seed * seed)
        self.up = nn.Sequential(
            _UpBlock(c3, c2),
            _UpBlock(c2, c1),
            _UpBlock(c1, c1),
            nn.Conv2d(c1, c1, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c1, out_ch, 3, padding=1),
        )

    def forward(self, z):
        x = self.up(self.fc(z).view(z.size(0), -1, self.seed, self.seed))
        if x.shape[-2:] != (self.out_h, self.out_w):
            # The three doublings rarely land exactly on the target resolution;
            # resizing here is cheaper than constraining seed/base per env.
            x = F.interpolate(
                x, size=(self.out_h, self.out_w), mode="bilinear", align_corners=False
            )
        return x


class SpectralEmbedding(Embedding):
    """Image embedding on the fixed radial-spectrum front end of ``SpectralEncoder``.

    A reconstruction-trained autoencoder need not keep the local sharpness that
    ``lens_alignment``'s reward is made of; this embedding hands the dynamics that
    statistic directly, a per-block radial power spectrum with only an MLP on top.
    No decoder (a power spectrum discards phase); ``loss`` keeps only the variance
    floor against latent collapse.
    """

    def __init__(self, o_dim, z_dim, blocks=8, bands=8, hidden=256, variance_loss=True):
        super().__init__(o_dim=o_dim, with_decoder=False)
        if len(self.o_dim) != 3:
            raise ValueError(
                f"SpectralEmbedding expects an image observation (C, H, W), got {self.o_dim}"
            )
        from positioning_wms.world_model import SpectralEncoder

        self._z_dim = int(z_dim)
        self.variance_loss = bool(variance_loss)
        self.encoder = SpectralEncoder(
            self.o_dim, self._z_dim, blocks=blocks, bands=bands, hidden=hidden
        )
        self._calibrated = False

    @property
    def z_dim(self):
        return self._z_dim

    def calibrate(self, o):
        """Freeze the log-power normalization from a training sample; see SpectralEncoder."""
        self.encoder.calibrate(o.reshape(-1, *self.o_dim).float())
        self._calibrated = True
        return self

    def encode(self, o):
        # accepts (B, C, H, W) or a look-back window (B, L, C, H, W)
        return self.encoder(o.reshape(-1, *self.o_dim).float())

    def decode(self, z):
        raise RuntimeError("SpectralEmbedding has no decoder: the spectrum drops phase")

    def loss(self, o, z):
        # same contract as AEEmbedding.loss: one scalar. There is no reconstruction term
        # (no decoder), so only the collapse guard remains.
        if z.dim() != 2:
            z = z.reshape(-1, z.shape[-1])
        loss = z.new_zeros(())
        if self.variance_loss:
            std_z = torch.sqrt(z.var(dim=0) + 1e-4)
            loss = loss + torch.mean(torch.relu(1.0 - std_z))
        return loss


class PhaseStepEmbedding(Embedding):
    """Interferobot image embedding on temporal phase-stepping demodulation
    (``PhaseStepEncoder``): per-pixel DFT of the forward scan, giving a fringe-contrast
    map plus local phase-gradient fields, instead of treating the ``(n_frames, H, W)``
    scan as a multi-channel snapshot. A reconstruction-trained autoencoder need not
    keep the fringe phase and orientation that carry the control signal. No decoder;
    ``loss`` keeps only the collapse guard, like :class:`SpectralEmbedding`.
    """

    def __init__(self, o_dim, z_dim, blocks=8, hidden=256, backward_frames=4, variance_loss=True):
        super().__init__(o_dim=o_dim, with_decoder=False)
        if len(self.o_dim) != 3:
            raise ValueError(
                f"PhaseStepEmbedding expects a (n_frames, H, W) observation, got {self.o_dim}"
            )
        from positioning_wms.world_model import PhaseStepEncoder

        self._z_dim = int(z_dim)
        self.variance_loss = bool(variance_loss)
        self.encoder = PhaseStepEncoder(
            self.o_dim, self._z_dim, blocks=blocks, hidden=hidden, backward_frames=backward_frames
        )

    @property
    def z_dim(self):
        return self._z_dim

    def calibrate(self, o):
        """Freeze the demodulated-map normalization from a training sample; see PhaseStepEncoder."""
        self.encoder.calibrate(o.reshape(-1, *self.o_dim).float())
        return self

    def encode(self, o):
        # accepts (B, n_frames, H, W) or a look-back window (B, L, n_frames, H, W)
        return self.encoder(o.reshape(-1, *self.o_dim).float())

    def decode(self, z):
        raise RuntimeError("PhaseStepEmbedding has no decoder: demodulated maps do not reconstruct a frame")

    def loss(self, o, z):
        # same contract as AEEmbedding.loss: one scalar. There is no reconstruction term
        # (no decoder), so only the collapse guard remains.
        if z.dim() != 2:
            z = z.reshape(-1, z.shape[-1])
        loss = z.new_zeros(())
        if self.variance_loss:
            std_z = torch.sqrt(z.var(dim=0) + 1e-4)
            loss = loss + torch.mean(torch.relu(1.0 - std_z))
        return loss


class PhaseStepContrastEmbedding(Embedding):
    """:class:`PhaseStepEmbedding` plus one explicit latent dimension: the mean fringe
    contrast ``|F|`` over the frame, appended raw (normalized by the encoder's own
    calibration, not passed through the learned head).

    A searched planner against a learned reward head has no proportional-control
    structure and can commit to a full-magnitude action once its input has
    degenerated into noise, which on interferobot happens within a few steps of
    losing alignment. Near-zero contrast means the frame carries no usable
    information; handing that scalar to the dynamics and reward head lets training
    discount such frames from data. It addresses miscalibrated confidence, not the
    missing self-damping control law: it roughly halves the median final shortfall
    of the gradient and one-step CEM planners without closing the gap to AC-WM.
    """

    def __init__(self, o_dim, learned_dim, blocks=8, hidden=256, backward_frames=4, variance_loss=True):
        super().__init__(o_dim=o_dim, with_decoder=False)
        if len(self.o_dim) != 3:
            raise ValueError(
                f"PhaseStepContrastEmbedding expects a (n_frames, H, W) observation, got {self.o_dim}"
            )
        from positioning_wms.world_model import PhaseStepEncoder

        self.learned_dim = int(learned_dim)
        self.variance_loss = bool(variance_loss)
        self.encoder = PhaseStepEncoder(
            self.o_dim, self.learned_dim, blocks=blocks, hidden=hidden, backward_frames=backward_frames
        )

    @property
    def z_dim(self):
        return self.learned_dim + 1

    def calibrate(self, o):
        """Freeze the demodulated-map normalization from a training sample; see PhaseStepEncoder."""
        self.encoder.calibrate(o.reshape(-1, *self.o_dim).float())
        return self

    def encode(self, o):
        # accepts (B, n_frames, H, W) or a look-back window (B, L, n_frames, H, W)
        lead = o.shape[: -len(self.o_dim)]
        o_flat = o.reshape(-1, *self.o_dim).float()
        raw = self.encoder.features(o_flat)
        normed = (raw - self.encoder.mu) / self.encoder.sigma
        z_learned = self.encoder.head(normed)
        # feature layout is (blocks, blocks, n_maps) flattened; map 0 is |F|, the contrast
        # map -- see PhaseStepEncoder.features
        blocks2, n_maps = self.encoder.blocks**2, self.encoder.n_maps
        contrast = normed.reshape(-1, blocks2, n_maps)[:, :, 0].mean(dim=1, keepdim=True)
        z = torch.cat([z_learned, contrast], dim=-1)
        return z.reshape(*lead, self.z_dim)

    def decode(self, z):
        raise RuntimeError(
            "PhaseStepContrastEmbedding has no decoder: demodulated maps do not reconstruct a frame"
        )

    def loss(self, o, z):
        # variance floor on the learned dims only -- the contrast dim is a fixed, direct
        # readout, not a free latent that could collapse
        zl = z[..., : self.learned_dim]
        if zl.dim() != 2:
            zl = zl.reshape(-1, zl.shape[-1])
        loss = zl.new_zeros(())
        if self.variance_loss:
            std_z = torch.sqrt(zl.var(dim=0) + 1e-4)
            loss = loss + torch.mean(torch.relu(1.0 - std_z))
        return loss


class KeypointEmbedding(Embedding):
    """Image embedding on soft-argmax keypoints (``SpatialSoftmaxEncoder``, AC-WM's trunk).

    On ``sphero`` a reconstruction-trained autoencoder's latent does not carry the
    ball position (a readout of the ball from it errs by several step lengths, no
    better than the mean), because reconstruction is dominated by everything that
    is not the ball; a keypoint trunk puts *positions* into the latent by
    construction. No decoder; ``loss`` keeps the variance floor, like
    :class:`SpectralEmbedding`.
    """

    def __init__(self, o_dim, z_dim, variance_loss=True):
        super().__init__(o_dim=o_dim, with_decoder=False)
        if len(self.o_dim) != 3:
            raise ValueError(f"KeypointEmbedding expects an image observation, got {self.o_dim}")
        from positioning_wms.world_model import SpatialSoftmaxEncoder

        self._z_dim = int(z_dim)
        self.variance_loss = bool(variance_loss)
        self.encoder = SpatialSoftmaxEncoder(self.o_dim, self._z_dim)

    @property
    def z_dim(self):
        return self._z_dim

    def encode(self, o):
        # accepts (B, C, H, W) or a look-back window (B, L, C, H, W); the trunk
        # range-normalizes 0..255 frames itself
        return self.encoder(o.reshape(-1, *self.o_dim).float())

    def decode(self, z):
        raise RuntimeError("KeypointEmbedding has no decoder: keypoints do not reconstruct a frame")

    def loss(self, o, z):
        if z.dim() != 2:
            z = z.reshape(-1, z.shape[-1])
        loss = z.new_zeros(())
        if self.variance_loss:
            std_z = torch.sqrt(z.var(dim=0) + 1e-4)
            loss = loss + torch.mean(torch.relu(1.0 - std_z))
        return loss


class AEEmbedding(Embedding):
    """Conv autoencoder embedding for image observations.

    ``variance_loss`` penalises latent dimensions whose across-batch standard
    deviation falls below 1: without it the encoder can collapse to a constant
    latent, which reconstructs a near-constant image set almost as well and leaves
    the dynamics nothing to predict.
    """

    def __init__(
        self,
        o_dim,
        z_dim,
        base=64,
        seed=5,
        with_decoder=True,
        normalize_z=False,
        variance_loss=True,
    ):
        super().__init__(o_dim=o_dim, with_decoder=with_decoder)
        if len(self.o_dim) != 3:
            raise ValueError(
                f"AEEmbedding expects an image observation (C, H, W), got {self.o_dim}. "
                "Use IdentityEmbedding for vector observations."
            )
        self._z_dim = int(z_dim)
        self.variance_loss = bool(variance_loss)
        self.encoder = ConvEncoder(self.o_dim[0], self._z_dim, base, seed, normalize_z)
        if self.with_decoder:
            self.decoder = ConvDecoder(self._z_dim, self.o_dim, base, seed)

    @property
    def z_dim(self):
        return self._z_dim

    def encode(self, o):
        # Accepts (B, C, H, W) or a look-back window (B, L, C, H, W); the leading
        # dims are flattened so the caller can encode a whole window at once.
        return self.encoder(self._scaled(o))

    @staticmethod
    def _scale(x):
        # Frames arrive either as 0..255 (cheetah image mode, uint8 or already
        # cast to float by a buffer) or as [0, 1] (bolt's wrapper rescales).
        # Range-based rather than dtype-based, exactly like
        # SpatialSoftmaxEncoder -- callers routinely cast to float before
        # encoding, which a dtype check cannot see.
        return x.div(255.0) if x.max() > 1.5 else x

    def _scaled(self, o):
        return self._scale(o.reshape(-1, *self.o_dim).float())

    def decode(self, z):
        if not self.with_decoder:
            raise RuntimeError("this AEEmbedding was built with with_decoder=False")
        return self.decoder(z)

    def loss(self, o, z):
        if z.dim() != 2:
            z = z.reshape(-1, z.shape[-1])
        if self.with_decoder:
            # the reconstruction target gets the same range scaling as encode,
            # so the decoder is trained against what the encoder actually saw
            o = self._scaled(o)
            loss = (self.decode(z) - o).pow(2).mean()
        else:
            # decoder-free variant: the latent is shaped by dynamics + reward
            # alone; only the collapse guard below remains
            loss = z.new_zeros(())
        if self.variance_loss:
            std_z = torch.sqrt(z.var(dim=0) + 1e-4)
            loss = loss + torch.mean(torch.relu(1.0 - std_z))
        return loss
