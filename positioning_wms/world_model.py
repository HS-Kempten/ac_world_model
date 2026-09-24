"""World-model modules: what a model *is*, not how it is fitted or used.

``WorldModel`` is a container for the three modules every method shares -- an
embedding (observation -> latent), a dynamics and a reward head on those latents
-- plus checkpointing. Losses and planners live with the methods: the joint loss
and the gradient/CEM planners in ``train_vanilla_wm.py``, the constraint losses
of the action-coordinate world model in ``ActionCoordinateWorldModel`` below.

Envs are plain gym -- observation, action, reward, ``info["metric"]`` -- with no
model- or planner-facing API.
"""

import numpy as np
import torch
import torch.nn as nn


def get_device(prefer_cuda=True):
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


# Re-exported so conf/dynamics/*.yaml keeps resolving
# `positioning_wms.world_model.MLPDynamics`; the definitions now live in
# positioning_wms/models/dynamics.py alongside the encoder and reward head.
from positioning_wms.models import (  # noqa: E402
    GRUDynamics,
    IdentityEmbedding,
    MLPDynamics,
)

__all__ = [
    "GRUDynamics",
    "HistoryEncoder",
    "ActionCoordinateWorldModel",
    "MLPDynamics",
    "PhaseStepEncoder",
    "SharpnessEncoder",
    "SpatialSoftmaxEncoder",
    "SpectralEncoder",
    "StateEncoder",
    "WorldModel",
    "get_device",
]


class WorldModel(nn.Module):
    """Embedding + latent dynamics + reward head; a module container.

    No loss, no planner: fitting and querying are method-specific and live in
    ``train_vanilla_wm.py`` (see the module docstring).
    """

    def __init__(self, dynamics, look_back, z_dim, n_actions, device=None, embedding=None, reward=None):
        super().__init__()
        self.dynamics = dynamics
        self.embedding = embedding or IdentityEmbedding((int(z_dim),))
        self.reward = reward
        self.look_back = int(look_back)
        self.z_dim = int(z_dim)
        self.n_actions = int(n_actions)
        self.device = device or get_device()
        self.to(self.device)

    def predict(self, z, a):
        return self.dynamics.predict(z, a)

    def encode_obs(self, o):
        return self.embedding.encode(o)

    def predict_reward(self, z):
        if self.reward is None:
            raise RuntimeError("this WorldModel has no reward head; build it with reward=...")
        return self.reward(z)

    def encode_window(self, states):
        """Stack ``look_back`` observations into a latent window ``(1, look_back, z_dim)``."""
        o = torch.as_tensor(np.stack(states), dtype=torch.float32, device=self.device)
        z = self.embedding.encode(o)
        return z.reshape(1, len(states), -1)

    def save(self, path):
        """Checkpoint all three parts -- the planner's objective lives in the
        reward head, so a dynamics-only checkpoint cannot plan."""
        torch.save(
            {
                "model": self.state_dict(),  # dynamics + embedding + reward head
                "look_back": self.look_back,
                "z_dim": self.z_dim,
                "n_actions": self.n_actions,
            },
            path,
        )

    def load(self, path, device=None):
        ckpt = torch.load(path, map_location=device or self.device)
        if "model" not in ckpt:
            # Pre-refactor checkpoints hold only the dynamics. Loading one would
            # leave the reward head -- now the planner's objective -- at random
            # initialization and produce garbage plans with no error, so refuse.
            raise ValueError(
                f"{path} is a pre-reward-head checkpoint (dynamics only); it cannot "
                "plan under objective='maximize_reward'. Re-train, or evaluate it "
                "with the code state that produced it."
            )
        self.load_state_dict(ckpt["model"])
        return self


class StateEncoder(nn.Module):
    """Vector observation -> ``d``-dim latent; the state-env counterpart of
    :class:`SpatialSoftmaxEncoder`.

    ``d`` may be smaller than the observation: on ``beam_alignment`` the latent has
    to hold the *offset* of the magnets from the setting that puts the beam on
    target, which depends on the unobserved incoming beam and is recoverable only
    by inverting the optics from the beam block.
    """

    def __init__(self, o_dim, d, hidden=(128, 128)):
        super().__init__()
        self.o_dim = int(np.prod(np.asarray(o_dim)))
        self.d = int(d)
        layers, prev = [], self.o_dim
        for h in hidden:
            layers += [nn.Linear(prev, int(h)), nn.SiLU()]
            prev = int(h)
        layers += [nn.Linear(prev, self.d)]
        self.net = nn.Sequential(*layers)

    def forward(self, o):
        lead = o.shape[:-1]
        return self.net(o.reshape(-1, self.o_dim).float()).reshape(*lead, self.d)


class SpatialSoftmaxEncoder(nn.Module):
    """Image -> ``d``-dim latent via soft-argmax keypoints.

    ``obs_shape`` is taken from the env's observation space and may be ``(H, W, C)``
    or ``(C, H, W)``; the layout is inferred from which end holds a plausible channel
    count, or stated explicitly with ``channels_last``. A wrong guess is silent (the
    net convolves over transposed axes), hence it is made once, here.
    """

    def __init__(self, obs_shape, d, base=16, n_kp=32, temperature=1.0, channels_last=None):
        super().__init__()
        obs_shape = tuple(int(s) for s in obs_shape)
        if channels_last is None:
            channels_last = obs_shape[-1] <= 4 < obs_shape[0]
        self.channels_last = bool(channels_last)
        h, w, c = obs_shape if self.channels_last else (obs_shape[1], obs_shape[2], obs_shape[0])
        self.obs_shape, self.d = obs_shape, int(d)
        self.temperature = float(temperature)
        self.features = nn.Sequential(
            nn.Conv2d(c, base, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base, base * 2, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base * 2, n_kp, 3, padding=1),
        )
        self.head = nn.Linear(2 * n_kp, self.d)

    def forward(self, o):
        lead = o.shape[:-3]
        x = o.reshape(-1, *self.obs_shape).float()
        # Frames arrive either as 0..255 (cheetah image mode, uint8 or already
        # cast to float by a buffer) or as [0, 1] (bolt's wrapper rescales).
        # Range-based rather than dtype-based: callers routinely cast to float
        # before encoding, which a dtype check cannot see.
        if x.max() > 1.5:
            x = x.div(255.0)
        if self.channels_last:
            x = x.permute(0, 3, 1, 2)
        x = self.features(x)
        n, k, hh, ww = x.shape
        attn = torch.softmax(x.reshape(n, k, hh * ww) / self.temperature, dim=-1)
        attn = attn.reshape(n, k, hh, ww)
        ys = torch.linspace(-1, 1, hh, device=x.device, dtype=x.dtype)
        xs = torch.linspace(-1, 1, ww, device=x.device, dtype=x.dtype)
        px = (attn.sum(dim=2) * xs).sum(dim=-1)
        py = (attn.sum(dim=3) * ys).sum(dim=-1)
        return self.head(torch.cat([px, py], dim=-1)).reshape(*lead, self.d)


class SharpnessEncoder(nn.Module):
    """Image -> ``d``-dim latent through strided convolutions on a coarse grid.

    For ``lens_alignment`` the sensor pose is encoded as *blur*: the pattern is
    fixed in the field of view and only its local sharpness changes, asymmetrically
    across the field. Nothing moves, so soft-argmax keypoints are the wrong
    instrument; this encoder pools strided 3x3 convolutions to a ``grid x grid``
    map and flattens it (a global average would discard the field position that
    carries the tilt). ``obs_shape`` may be ``(H, W)``, ``(H, W, C)`` or ``(C, H, W)``.
    """

    def __init__(self, obs_shape, d, base=16, depth=4, grid=5, hidden=256, channels_last=None):
        super().__init__()
        obs_shape = tuple(int(s) for s in obs_shape)
        if len(obs_shape) == 2:
            channels_last, obs_shape_c = True, obs_shape + (1,)
        else:
            if channels_last is None:
                channels_last = obs_shape[-1] <= 4 < obs_shape[0]
            obs_shape_c = obs_shape
        self.obs_shape, self.d = obs_shape, int(d)
        self.channels_last = bool(channels_last)
        c = obs_shape_c[-1] if self.channels_last else obs_shape_c[0]
        layers, prev = [], c
        for i in range(int(depth)):
            out = int(base) * 2**i
            layers += [nn.Conv2d(prev, out, 3, stride=2, padding=1), nn.SiLU()]
            prev = out
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d((int(grid), int(grid)))
        self.head = nn.Sequential(
            nn.Linear(prev * int(grid) ** 2, int(hidden)),
            nn.SiLU(),
            nn.Linear(int(hidden), self.d),
        )

    def forward(self, o):
        lead = o.shape[: -len(self.obs_shape)]
        x = o.reshape(-1, *self.obs_shape).float().div(255.0)
        if len(self.obs_shape) == 2:
            x = x.unsqueeze(1)
        elif self.channels_last:
            x = x.permute(0, 3, 1, 2)
        x = self.pool(self.features(x))
        return self.head(torch.flatten(x, 1)).reshape(*lead, self.d)


class SpectralEncoder(nn.Module):
    """Image -> ``d``-dim latent through a per-block radial power spectrum.

    Blur is a loss of high-frequency contrast, so the local power spectrum -- a
    spatially resolved MTF estimate, which is what ``lens_alignment``'s reward is
    made of -- measures it directly. The front end (block, window, ``rfft2``, pool
    into ``bands`` radial bins, log) is fixed and parameter-free; only the MLP on
    top is learned. ``forward`` accepts raw images or the output of
    :meth:`features` (decided by trailing shape); :meth:`calibrate` freezes a
    per-feature mean/std from a training sample. ``obs_shape`` may be ``(H, W)``,
    ``(H, W, C)`` or ``(C, H, W)``; channels are averaged, ``H``/``W`` cropped to a
    multiple of ``blocks``.
    """

    def __init__(self, obs_shape, d, blocks=8, bands=8, hidden=256, channels_last=None):
        super().__init__()
        obs_shape = tuple(int(s) for s in obs_shape)
        if len(obs_shape) == 2:
            h, w, channels_last = obs_shape[0], obs_shape[1], True
        else:
            if channels_last is None:
                channels_last = obs_shape[-1] <= 4 < obs_shape[0]
            h, w = obs_shape[:2] if channels_last else obs_shape[1:]
        self.obs_shape, self.d = obs_shape, int(d)
        self.channels_last = bool(channels_last)
        self.blocks, self.bands = int(blocks), int(bands)
        self.block_h, self.block_w = h // self.blocks, w // self.blocks
        self.n_feat = self.blocks**2 * self.bands
        # Radial band membership of every rfft2 bin, precomputed once. Frequencies are in
        # cycles/pixel, so band k covers [k, k+1) / (2 * bands) -- band `bands - 1` is the
        # highest one the observation can represent at all, which is where defocus shows.
        fy = torch.fft.fftfreq(self.block_h).abs()[:, None]
        fx = torch.fft.rfftfreq(self.block_w)[None, :]
        r = (fy**2 + fx**2).sqrt()
        edges = torch.linspace(0, 0.5, self.bands + 1)
        mask = torch.stack([(r >= lo) & (r < hi) for lo, hi in zip(edges[:-1], edges[1:])])
        self.register_buffer("band_mask", mask.to(torch.float32))
        self.register_buffer("band_size", mask.flatten(1).sum(1).clamp(min=1).to(torch.float32))
        self.register_buffer("mu", torch.zeros(self.n_feat))
        self.register_buffer("sigma", torch.ones(self.n_feat))
        self.head = nn.Sequential(
            nn.Linear(self.n_feat, int(hidden)),
            nn.SiLU(),
            nn.Linear(int(hidden), int(hidden)),
            nn.SiLU(),
            nn.Linear(int(hidden), self.d),
        )

    def features(self, o):
        """Raw image(s) -> ``(..., n_feat)`` log band powers. No parameters, no gradient path."""
        lead = o.shape[: -len(self.obs_shape)]
        x = o.reshape(-1, *self.obs_shape).float().div(255.0)
        if len(self.obs_shape) == 3:
            x = x.mean(-1) if self.channels_last else x.mean(-3)
        x = x[:, : self.blocks * self.block_h, : self.blocks * self.block_w]
        # (n, blocks, blocks, block_h, block_w)
        x = x.unfold(1, self.block_h, self.block_h).unfold(2, self.block_w, self.block_w)
        x = x - x.mean((-2, -1), keepdim=True)  # drop each block's DC: it is illumination
        power = torch.fft.rfft2(x).abs().pow(2)
        # (n, blocks, blocks, bands): mean power per radial band
        binned = torch.einsum("nijhw,bhw->nijb", power, self.band_mask) / self.band_size
        return torch.log(binned + 1e-12).reshape(*lead, self.n_feat)

    @torch.no_grad()
    def calibrate(self, x):
        """Freeze the per-feature mean/std used to normalize the log powers.

        Pass either raw images or precomputed features, from the *training* split only.
        """
        f = x if x.shape[-1] == self.n_feat else self.features(x)
        f = f.reshape(-1, self.n_feat)
        self.mu.copy_(f.mean(0))
        self.sigma.copy_(f.std(0).clamp_min(1e-6))
        return self

    def forward(self, o):
        raw = o.shape[-len(self.obs_shape) :] == self.obs_shape
        f = self.features(o) if raw else o
        return self.head((f - self.mu) / self.sigma)


class PhaseStepEncoder(nn.Module):
    r"""Interferobot ``(n_frames, H, W)`` piezo scan -> ``d``-dim latent via temporal
    phase-stepping demodulation.

    The leading axis is *time*, not channels; a conv or spectral front end would
    discard the frame-to-frame phase structure the signal lives in. Per pixel the
    env renders ``I(x, t_f) = i1 + i2 + c(x) cos(dphi(x) - omega t_f)`` up to one
    unknown per-episode phase ``phi0``; the forward half of the scan
    (``n_frames - backward_frames`` frames over one period) gives the DFT coefficient

    .. math::
        F(x) = \sum_f I(x, t_f)\, e^{i \omega t_f} = \tfrac{N}{2} c(x)\, e^{i\, dphi(x)}\, e^{-i\, phi0},

    so ``|F(x)|`` is the fringe contrast and ``F(x+e) \overline{F(x)}`` the local
    phase gradient (the transverse wavevector with its sign); both cancel ``phi0``.
    These five maps, pooled into ``blocks x blocks`` cells, are the parameter-free
    features; only the ``head`` MLP is learned. ``forward`` accepts raw frame stacks
    or the output of :meth:`features`; :meth:`calibrate` freezes a per-feature mean/std.
    """

    def __init__(self, obs_shape, d, blocks=8, hidden=256, backward_frames=4):
        super().__init__()
        obs_shape = tuple(int(s) for s in obs_shape)
        if len(obs_shape) != 3:
            raise ValueError(
                f"PhaseStepEncoder expects a (n_frames, H, W) observation, got {obs_shape}"
            )
        n_frames, h, w = obs_shape
        if not 0 <= int(backward_frames) < n_frames:
            raise ValueError(
                f"backward_frames must be in [0, n_frames={n_frames}), got {backward_frames}"
            )
        self.obs_shape, self.d = obs_shape, int(d)
        self.n_frames = int(n_frames)
        self.backward_frames = int(backward_frames)
        # Only the forward sweep is used for demodulation: it alone spans one full period
        # at even spacing (the env's `frame_times`), and the backward frames retrace it at
        # the opposite sign of dt, which would cancel rather than reinforce the same
        # frequency bin.
        self.n_fwd = self.n_frames - self.backward_frames
        self.blocks = int(blocks)
        self.block_h, self.block_w = h // self.blocks, w // self.blocks
        self.n_maps = 5  # |F|, Re/Im of the x phase-gradient, Re/Im of the y phase-gradient
        self.n_feat = self.blocks**2 * self.n_maps
        phase = 2 * torch.pi * torch.arange(self.n_fwd) / self.n_fwd
        self.register_buffer("cos_w", phase.cos())
        self.register_buffer("sin_w", phase.sin())
        self.register_buffer("mu", torch.zeros(self.n_feat))
        self.register_buffer("sigma", torch.ones(self.n_feat))
        self.head = nn.Sequential(
            nn.Linear(self.n_feat, int(hidden)),
            nn.SiLU(),
            nn.Linear(int(hidden), int(hidden)),
            nn.SiLU(),
            nn.Linear(int(hidden), self.d),
        )

    def _pool(self, x):
        """``(n, H, W) -> (n, blocks, blocks)``, mean over each cell."""
        x = x[:, : self.blocks * self.block_h, : self.blocks * self.block_w]
        x = x.unfold(1, self.block_h, self.block_h).unfold(2, self.block_w, self.block_w)
        return x.mean((-2, -1))

    def features(self, o):
        """Raw frame stack(s) -> ``(..., n_feat)`` demodulated, block-pooled maps.

        No parameters, no calibration -- just the fixed front end.
        """
        lead = o.shape[: -len(self.obs_shape)]
        x = o.reshape(-1, *self.obs_shape).float().div(255.0)
        xf = x[:, : self.n_fwd]  # forward sweep only, see __init__
        f_re = torch.einsum("nfhw,f->nhw", xf, self.cos_w)
        f_im = torch.einsum("nfhw,f->nhw", xf, self.sin_w)
        mag = torch.sqrt(f_re**2 + f_im**2 + 1e-12)
        # F(x+e) * conj(F(x)), one pixel apart in each direction; zero-padded at the far edge.
        gx_re = f_re[:, :, 1:] * f_re[:, :, :-1] + f_im[:, :, 1:] * f_im[:, :, :-1]
        gx_im = f_im[:, :, 1:] * f_re[:, :, :-1] - f_re[:, :, 1:] * f_im[:, :, :-1]
        gy_re = f_re[:, 1:, :] * f_re[:, :-1, :] + f_im[:, 1:, :] * f_im[:, :-1, :]
        gy_im = f_im[:, 1:, :] * f_re[:, :-1, :] - f_re[:, 1:, :] * f_im[:, :-1, :]
        gx_re = torch.nn.functional.pad(gx_re, (0, 1))
        gx_im = torch.nn.functional.pad(gx_im, (0, 1))
        gy_re = torch.nn.functional.pad(gy_re, (0, 0, 0, 1))
        gy_im = torch.nn.functional.pad(gy_im, (0, 0, 0, 1))
        maps = torch.stack([self._pool(m) for m in (mag, gx_re, gx_im, gy_re, gy_im)], dim=-1)
        return maps.reshape(*lead, self.n_feat)

    @torch.no_grad()
    def calibrate(self, x):
        """Freeze the per-feature mean/std used to normalize the demodulated maps.

        Pass either raw frame stacks or precomputed features, from the *training* split only.
        """
        f = x if x.shape[-1] == self.n_feat else self.features(x)
        f = f.reshape(-1, self.n_feat)
        self.mu.copy_(f.mean(0))
        self.sigma.copy_(f.std(0).clamp_min(1e-6))
        return self

    def forward(self, o):
        raw = o.shape[-len(self.obs_shape) :] == self.obs_shape
        f = self.features(o) if raw else o
        return self.head((f - self.mu) / self.sigma)


_ANCHOR_WARNED = False


class HistoryEncoder(nn.Module):
    r"""``e_theta(h_t)`` with ``h_t = (o_{t-k+1}, a_{t-k+1}, ..., a_{t-1}, o_t)``.

    The paper's history encoder: ``history`` = :math:`k` observations and the
    :math:`k-1` actions *between* them; the current action is deliberately absent.
    With :math:`k = 1` and an observation that is even in the position no encoder
    can satisfy the additive latent dynamics; the sign is carried by the action
    already played and the observation change it produced.

    Latents exist only for :math:`t \geq k-1` -- hence ``warmup``, which the model
    uses to slice actions/rewards/flags to match rather than pad. ``frame_encoder``
    is any per-frame trunk (run once per frame); its ``d`` is the per-frame feature
    width, this module's ``d`` the latent width.
    """

    takes_actions = True

    def __init__(self, frame_encoder, n_actions, history, d, hidden=256):
        super().__init__()
        if int(history) < 2:
            raise ValueError(
                f"history={history} needs no action window; use the frame encoder directly "
                f"(that is the memoryless k=1 case)"
            )
        self.frame = frame_encoder
        self.history = int(history)
        self.n_actions = int(n_actions)
        self.d = int(d)
        self.head = nn.Sequential(
            nn.Linear(self.history * frame_encoder.d + (self.history - 1) * self.n_actions, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, self.d),
        )

    @property
    def warmup(self):
        """Frames at the start of an episode that carry no latent: ``history - 1``."""
        return self.history - 1

    def forward(self, o, a):
        """``(b, T+1, *obs) x (b, T, n_actions) -> (b, T+1-warmup, d)``."""
        k = self.history
        if a.shape[1] + 1 != o.shape[1]:
            raise ValueError(
                f"expected one action per transition: got {o.shape[1]} observations and {a.shape[1]} actions"
            )
        if o.shape[1] < k:
            raise ValueError(f"history={k} needs at least {k} observations, got {o.shape[1]}")
        f = self.frame(o)  # (b, T+1, f) -- one trunk pass per frame
        # windows over frames t-k+1..t and over the actions strictly between them
        fw = f.unfold(1, k, 1).flatten(-2)  # (b, T+2-k, k*f)
        n = fw.shape[1]
        aw = a.unfold(1, k - 1, 1)[:, :n].flatten(-2)  # (b, T+2-k, (k-1)*n_actions)
        return self.head(torch.cat([fw, aw], dim=-1))



def box_min_action(B, z):
    r"""The sup-norm-smallest action that cancels a latent, by linear program.

    Solves $\min_{a,t}\{t : Ba = -z,\ -t\mathbf{1} \le a \le t\mathbf{1}\}$ for one
    gain $B\in\R^{\ell\times d}$ and latent $z\in\R^\ell$ and returns $(t, a)$: $t$
    is $\|z\|_B$ for the box action set, i.e. the number of steps an optimal policy
    needs, and $a$ attains it. ``None`` if the program does not solve (never for a
    full-rank $B$). For a wide $B$ the minimiser is not unique; a small $\ell_1$
    term on $|a|$ selects the sparsest optimal action without changing $t$.
    """
    from scipy.optimize import linprog

    B = np.asarray(B, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64).reshape(-1)
    ell, n_a = B.shape
    # variables (a, u, t) with |a_i| <= u_i <= t; minimise t, then the sum of the u_i
    zero, eye = np.zeros((n_a, n_a)), np.eye(n_a)
    col, ones = np.zeros((n_a, 1)), np.ones((n_a, 1))
    result = linprog(
        np.concatenate([np.zeros(n_a), np.full(n_a, 1e-6), [1.0]]),
        A_ub=np.block([
            [eye, -eye, col],   # a_i - u_i <= 0
            [-eye, -eye, col],  # -a_i - u_i <= 0
            [zero, eye, -ones],  # u_i - t <= 0
        ]),
        b_ub=np.zeros(3 * n_a),
        A_eq=np.hstack([B, np.zeros((ell, n_a + 1))]),
        b_eq=-z,
        bounds=[(None, None)] * n_a + [(0, None)] * (n_a + 1),
    )
    return (float(result.x[-1]), result.x[:n_a]) if result.success else None


class ActionCoordinateWorldModel(nn.Module):
    def __init__(self, encoder, n_actions, reward, ridge=1e-2, fit_b=True, shared_b=False):
        super().__init__()
        self.encoder, self.reward = encoder, reward
        self.d, self.n_actions = encoder.d, int(n_actions)
        self.ridge = float(ridge)
        self.fit_b = bool(fit_b)
        # Fit ONE B across the batch instead of one per episode. This is a statement about
        # the env, and it closes a gauge hole in the objective: with a per-episode fit, an
        # encoder that returns L_W z for any context-dependent invertible L_W leaves
        # L_dyn unchanged (B_W absorbs L_W), and L_tgt (translations only), L_var, L_con
        # (det-invariant) and L_rank (norm-based) are invariant to it as well -- so the
        # latent is identified only up to a per-context linear map. Sharing B forbids that
        # and forces a context-independent representation. Only correct when B really is
        # context-independent, which for optiland it provably is (the sensor moves by
        # pose_step * a whatever the lens defect) and for cheetah is approximately.
        self.shared_b = bool(shared_b)
        if self.d > self.n_actions:
            # B is d x n_actions; with more latent than action dimensions it cannot have
            # full row rank, so eq. (4) has unreachable latent directions and the unit-volume
            # constraint is unsatisfiable. The other way round (d < n_actions) is the
            # over-actuated case constraint_loss and plan_action are written for.
            raise ValueError(
                f"the latent cannot have more dimensions than the action ({self.d} > "
                f"{self.n_actions}): B would be rank-deficient by construction"
            )

    @property
    def warmup(self):
        """Leading frames of an episode that carry no latent (0 unless the encoder
        consumes a history; see :class:`HistoryEncoder`)."""
        return int(getattr(self.encoder, "warmup", 0))

    @property
    def min_probes(self):
        """Random steps the controller must take before its first planned action: the
        encoder's ``warmup`` (``k-1`` frames) plus, when ``B`` is fitted per episode,
        ``n_actions`` transitions so that the ridge regression is determined. Zero for
        ``k=1`` with a fixed ``B``. ``shared_b`` only pools the training batch; a test
        episode is fitted alone. The evaluation uses exactly this many probes.
        """
        return self.warmup + (self.n_actions if self.fit_b else 0)

    def encode(self, o, a=None):
        """Observations (and, for a history encoder, the actions between them) -> latents.

        Returns ``(b, T+1-warmup, d)``: a history encoder has no latent for the first
        ``warmup`` frames, which is why every consumer pairs ``encode`` with
        :meth:`aligned_actions` rather than slicing by hand.
        """
        if getattr(self.encoder, "takes_actions", False):
            if a is None:
                raise ValueError(
                    f"{type(self.encoder).__name__} consumes a history, so encode() needs the "
                    "actions between the observations"
                )
            return self.encoder(o, a)
        return self.encoder(o)

    def aligned_actions(self, a):
        """The action slice whose increments match the latents ``encode`` returns."""
        return a[:, self.warmup :]

    def fixed_B(self, batch=1, device=None, dtype=None):
        r"""The gain used when ``fit_b=False``: no identification phase, $B$ is given.

        Square ($d = n_a$): the identity, so the encoder must produce a latent in
        action units. Wide ($d < n_a$): $[\,I_d \mid 0\,]$, the first $d$ actuators are
        the coordinate frame and the rest redundant; its singular values are all $1$,
        so it satisfies :meth:`constraint_loss` exactly and :meth:`plan_action` never
        touches the trailing actuators. For wide $B$ this is an assumption about the
        environment, not a gauge choice: additivity makes the encoder affine in the
        state, so a fixed $B$ is realizable only if $\ker B = \ker B_W$, i.e. only if
        the task's redundant direction is the last actuator -- which on
        ``beam_alignment`` it is not.
        """
        eye = torch.eye(self.d, device=device, dtype=dtype)
        if self.d < self.n_actions:
            pad = torch.zeros(self.d, self.n_actions - self.d, device=device, dtype=dtype)
            eye = torch.cat([eye, pad], dim=-1)
        return eye.expand(int(batch), self.d, self.n_actions)

    def fit_B(self, z, a, lo=0, hi=None):
        """Ridge regression of latent increments on actions over steps ``[lo, hi)`` (the
        paper's identification of ``B``), or :meth:`fixed_B` when ``fit_b=False``.

        Defaults to the full trajectory. Returns ``(b, d, n_actions)``; ``B`` need not
        be square -- with ``d < n_actions`` the extra action directions land in its null
        space. ``shared_b`` pools every episode in the batch into one ``B``.
        """
        if not self.fit_b:
            return self.fixed_B(z.shape[0], device=z.device, dtype=z.dtype)
        hi = a.shape[1] if hi is None else int(hi)
        D = z[:, lo + 1 : hi + 1] - z[:, lo:hi]
        A = a[:, lo:hi]
        if self.shared_b:
            # Pool every transition in the batch into one regression, then hand the same B
            # back for each episode, so downstream code is unchanged.
            D = D.reshape(1, -1, D.shape[-1])
            A = A.reshape(1, -1, A.shape[-1])
        eye = torch.eye(self.n_actions, device=A.device, dtype=A.dtype)
        B = torch.linalg.solve(A.mT @ A + self.ridge * eye, (D.mT @ A).mT).mT
        return B.expand(z.shape[0], self.d, self.n_actions) if self.shared_b else B

    def rollout(self, z0, a, B):
        """Multi-step prediction: additivity turns it into a cumulative sum."""
        return z0.unsqueeze(1) + a.cumsum(dim=1) @ B.mT

    def dyn_loss(self, z, a, B):
        """All-pairs residual of the additive latent dynamics over the whole trajectory."""
        c = torch.zeros(a.shape[0], a.shape[1] + 1, self.n_actions, device=a.device, dtype=a.dtype)
        c[:, 1:] = a.cumsum(dim=1)
        u = z - c @ B.mT
        resid = u[:, None, :, :] - u[:, :, None, :]  # [b, i, j] = u_j - u_i
        return resid.pow(2).sum(-1).sum(dim=(1, 2)).mean()

    def target_loss(self, z, at_goal):
        if at_goal.sum() == 0:
            return torch.zeros((), device=z.device, dtype=z.dtype)
        return z.pow(2).sum(-1)[at_goal].mean()

    def rank_loss(self, z, R, margin=0.0, weight_by_gap=True):
        n2 = z.pow(2).sum(-1)  # ||z||^2, monotone in ||z||
        dn = n2[:, :, None] - n2[:, None, :]  # [b,i,j] = ||z_i||^2 - ||z_j||^2
        dR = R[:, :, None] - R[:, None, :]
        # R_i > R_j  =>  want ||z_i|| < ||z_j||  =>  want dn < 0
        viol = torch.relu(dn * torch.sign(dR) + margin)
        w = dR.abs() if weight_by_gap else (dR != 0).to(z.dtype)
        return (w * viol).sum() / w.sum().clamp(min=1e-8)

    def reward_loss(self, z, r):
        return (self.reward(z.reshape(-1, self.d)) - r.reshape(-1)).pow(2).mean()

    def constraint_loss(self, B, tau=4.0):
        r"""Unit volume + bounded conditioning on $\hat B \in \R^{d\times n_a}$, $d \le n_a$.

        Written on the $d$ singular values $\sigma_i$ of $B$ via the Gram determinant
        $\det(BB^\top)^{1/2} = \prod_i \sigma_i$ ($|\det B|$ for square $B$), so that it
        also covers a wide $B$:

        * $(\log \prod_i \sigma_i)^2$ forces unit volume, so the encoder cannot buy a
          lower dynamics residual by shrinking.
        * $\|B\|_F^2 / (d\,\det(BB^\top)^{1/d}) - \tau$: by AM--GM at least $1$, with
          equality iff all singular values coincide, invariant under $B \mapsto cB$;
          a wide $B$ is not penalized for its null space.

        The floor on the volume only guards against $\log 0$; a larger floor flattens
        the gradient where it has to push back and lets the latent collapse.
        """
        d = B.shape[-2]
        # Volume = prod of the d singular values = |det R| for B^T = Q R (reduced QR, R is
        # d x d); for square B this is |det B|. QR rather than det(B B^T): forming the Gram
        # matrix squares the condition number, and on the near-singular per-episode fits
        # (kappa up to 1e3-1e4) float32 then loses the gradient. Floor as before (1e-30).
        R = torch.linalg.qr(B.mT).R
        log_vol = torch.log(R.diagonal(dim1=-2, dim2=-1).abs().clamp(min=1e-30)).sum(-1)
        cond = B.pow(2).sum(dim=(-2, -1)) / (d * torch.exp(2.0 * log_vol / d))
        return log_vol.pow(2).mean() + torch.relu(cond - tau).mean()

    def var_loss(self, z, gamma=1.0):
        """Pooled variance floor + decorrelation of the latent dimensions."""
        zf = z.reshape(-1, self.d)
        std = torch.sqrt(zf.var(dim=0) + 1e-4)
        zc = zf - zf.mean(dim=0)
        cov = (zc.T @ zc) / max(zf.shape[0] - 1, 1)
        off = cov - torch.diag_embed(torch.diagonal(cov))
        return torch.relu(gamma - std).mean() + off.pow(2).sum() / self.d

    def loss(self, obs, a, r, at_goal, w_dyn=1.0, w_tgt=2.0, w_rew=0.1, w_var=10.0, w_con=1.0, w_rank=1.0):
        # With a history encoder the first `warmup` frames carry no latent, so the
        # targets are sliced to match rather than padded -- padding would demand
        # additivity of windows that cannot resolve the sign (see HistoryEncoder).
        z = self.encode(obs, a)
        had_anchor = bool(at_goal.any())
        a, r, at_goal = self.aligned_actions(a), r[:, self.warmup :], at_goal[:, self.warmup :]
        if had_anchor and self.warmup and not at_goal.any():
            # Every at-goal frame fell inside the warmup, so L_tgt now pins nothing and the
            # latent origin floats -- a silent 5x in final error when it happened on cheetah,
            # whose episodes are stored anchor-first. There is no window ending at frame 0,
            # so the anchor has to sit at t >= warmup: store episodes goal-ward (reversed,
            # actions negated), which is what OfflineDataset(anchor_start=True) does.
            global _ANCHOR_WARNED
            if not _ANCHOR_WARNED:
                _ANCHOR_WARNED = True
                print(
                    f"ActionCoordinateWorldModel: all at-goal frames lie within the encoder's warmup "
                    f"({self.warmup} frames), so L_tgt is inactive. Store episodes goal-ward "
                    f"so the anchor is the LAST frame."
                )
        B = self.fit_B(z, a)
        parts = {
            "dyn": self.dyn_loss(z, a, B),
            "tgt": self.target_loss(z, at_goal),
            "rew": self.reward_loss(z[:, 1:], r),
            "rank": self.rank_loss(z[:, 1:], r),
            "var": self.var_loss(z),
            "con": self.constraint_loss(B),
        }
        total = (
            w_dyn * parts["dyn"]
            + w_tgt * parts["tgt"]
            + w_rew * parts["rew"]
            + w_var * parts["var"]
            + w_con * parts["con"]
            + w_rank * parts["rank"]
        )
        return total, {k: float(v.detach()) for k, v in parts.items()}, z, B

    @torch.no_grad()
    def plan_action(self, z, B, action_clip=1.0, reg=1e-6):
        r"""One-step planner: the target is $z = 0$, so the additive dynamics inverts directly.

        Damped least squares, $a = -(B^\top B + \varepsilon I)^{-1} B^\top z$: $-B^{-1} z$
        for square $B$, the minimum-norm solution of $Ba = -z$ for wide $B$. Computed
        from the stacked system $[B; \sqrt{\varepsilon} I]\, a = [-z; 0]$ rather than the
        normal equations, which square the condition number and leak float32 rounding
        noise into the weak directions of a near-singular per-episode fit. Only the
        direction of the result is used when it leaves the action box.
        """
        n_a = B.shape[-1]
        eye = torch.eye(n_a, device=B.device, dtype=B.dtype).expand(*B.shape[:-2], n_a, n_a)
        A = torch.cat([B, reg**0.5 * eye], dim=-2)
        rhs = torch.cat([-z, torch.zeros(*z.shape[:-1], n_a, device=z.device, dtype=z.dtype)], -1)
        a = torch.linalg.lstsq(A, rhs.unsqueeze(-1)).solution.squeeze(-1)
        return a / (a.abs().amax(dim=-1, keepdim=True) / action_clip).clamp(min=1.0)

    @torch.no_grad()
    def plan_action_lp(self, z, B, action_clip=1.0):
        r"""The step-optimal action for a box action set, by linear program.

        For $\mathcal{A} = [-1,1]^d$ the gauge is the sup-norm, so the smallest action
        cancelling the latent solves $\min_{a, t}\{t : Ba = -z,\ -t\mathbf{1} \le a \le
        t\mathbf{1}\}$, with value $\|z\|_B$; scaled to the box it is the exact
        $\pi^\ast_B$, where :meth:`plan_action` takes the *Euclidean*-smallest solution
        and disagrees exactly when $B$ is not invertible ($B = (1\ \ 3)$ at $z = 4$: one
        step against two). Solved per row on the CPU with ``scipy`` -- for the policy
        ablation, never for training -- with :meth:`plan_action` as fallback on rows
        whose program does not solve.
        """
        zc, Bc = z.detach().cpu().double().numpy(), B.detach().cpu().double().numpy()
        zc, Bc = zc.reshape(-1, zc.shape[-1]), Bc.reshape(-1, *Bc.shape[-2:])
        ell, n_a = Bc.shape[-2:]
        out = np.empty((len(zc), n_a))
        fallback = []
        for i, (zi, Bi) in enumerate(zip(zc, Bc)):
            step = box_min_action(Bi, zi)
            if step is None:  # pragma: no cover - only a rank-deficient fit gets here
                fallback.append(i)
                out[i] = 0.0
            else:
                out[i] = step[1]
        flat = torch.as_tensor(out, dtype=z.dtype, device=z.device)
        flat = flat / (flat.abs().amax(dim=-1, keepdim=True) / action_clip).clamp(min=1.0)
        if fallback:
            idx = torch.as_tensor(fallback, device=z.device)
            z_flat, B_flat = z.reshape(-1, ell), B.reshape(-1, ell, n_a)
            flat[idx] = self.plan_action(z_flat[idx], B_flat[idx], action_clip)
        return flat.reshape(z.shape[:-1] + (n_a,))
