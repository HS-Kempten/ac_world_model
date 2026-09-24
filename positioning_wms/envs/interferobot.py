# Parts of this file are ported from gym_interf (https://github.com/dmitrySorokin/gym_interf, commit
# 28934dec431b09ff875228c19237caff510bb848), which is distributed as a submodule of the official
# Interferobot repository https://github.com/dmitrySorokin/interferobotProject (commit 13e6cc0) under
# the following licence. It applies to the ported parts.
#
# MIT License
#
# Copyright (c) 2020 dmitrySorokin
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Interferometer alignment environment.

Self-contained numpy re-implementation of ``gym_interf``'s ``InterfEnv`` (the
Mach-Zehnder-style interferometer alignment task by D. Sorokin et al.):

    https://github.com/dmitrySorokin/gym_interf
    (commit 28934dec431b09ff875228c19237caff510bb848)

The agent controls two steering mirrors (4 screws) and one telescope lens
mount (1 distance) to overlap a reference beam and a second beam on a camera.
The observation is a stack of ``n_frames`` 64x64 interference images recorded
while a piezo scans the relative phase over 2*pi; the reward is the fringe
*visibility* (contrast) of that scan, which is 1 iff the beams are perfectly
aligned. The C++ ``calc_image`` kernel is ported to vectorized numpy; the
bundled domain-randomization masks and experimental-state replay are dropped.

The four mirror screws are optimal at exactly 0, but the telescope is not
mode-matched at the home lens separation, so ``r_optimal`` solves for the
lens distance numerically. A 4-scalar calibration ``W`` (``calibration_names``:
scale factors on the shared lens focal length, the input beam radius, and the
mirror and lens actuator gains) is sampled every ``reset()`` when
``randomize_calibration=True`` (off by default) and hidden from the
observation; every factor multiplies through zero, so only the lens dim of
``r_optimal`` depends on it.
"""

from itertools import product
from math import pi, cos, sin

import gymnasium as gym
import numpy as np
from scipy.optimize import minimize


# --------------------------------------------------------------------------- #
# geometry helpers (ported from gym_interf/envs/utils.py)
# --------------------------------------------------------------------------- #
def _unit(vector):
    vector = np.asarray(vector, dtype=np.float64)
    return vector / np.linalg.norm(vector)


def _rotation_matrix(axis, theta):
    """Counterclockwise rotation about ``axis`` by ``theta`` radians."""
    x, y, z = _unit(axis)
    c = cos(theta)
    s = sin(theta)
    C = 1.0 - c
    return np.array(
        [
            [c + C * x * x, C * x * y - s * z, C * x * z + s * y],
            [C * y * x + s * z, c + C * y * y, C * y * z - s * x],
            [C * z * x - s * y, C * z * y + s * x, c + C * z * z],
        ]
    )


def _rotate(vector, axis, angle):
    return np.dot(np.asarray(vector, dtype=np.float64), _rotation_matrix(axis, angle))


def _rotate_x(vector, angle):
    return _rotate(vector, [1.0, 0.0, 0.0], angle)


def _angle_between(v1, v2):
    return np.arccos(np.clip(np.dot(_unit(v1), _unit(v2)), -1.0, 1.0))


def _reflect(vector, normal):
    """Mirror reflection of ``vector`` about a plane with the given ``normal``."""
    rotation_axis = np.cross(normal, vector)
    alpha = pi - _angle_between(vector, normal)
    assert 0 < alpha < pi / 2, alpha / pi * 180
    return _rotate(vector, rotation_axis, pi - 2 * alpha)


def _project(source, source_normal, target_normal, target_center):
    """Propagate ``source`` along ``source_normal`` onto the target plane."""
    normal_distance = np.dot(np.subtract(source, target_center), target_normal)
    scale = normal_distance / np.dot(-np.asarray(source_normal), target_normal)
    return source + source_normal * scale


def _dist(a, b):
    return np.linalg.norm(np.asarray(a) - np.asarray(b))


# --------------------------------------------------------------------------- #
# image formation (vectorized port of gym_interf/envs/cpp/src/interflib.cpp)
# --------------------------------------------------------------------------- #
def _beam_field(points, k_hat, center, radius, sigma_x, sigma_y, rotation, ampl_scale, ampl_noise):
    """Gaussian beam amplitude, propagation distance and transverse r^2 at each
    camera pixel, back-tracking the ray to the beam waist plane."""
    diff = points - center
    proj = diff @ k_hat  # signed distance along k_hat
    source = points - proj[..., None] * k_hat  # back-tracked source point
    z = np.abs(proj)

    sx = source[..., 0]
    sy = source[..., 1]
    cos_r, sin_r = cos(rotation), sin(rotation)
    x_prime = sx * cos_r - sy * sin_r
    y_prime = sx * sin_r + sy * cos_r
    xc_prime = center[0] * cos_r - center[1] * sin_r
    yc_prime = center[0] * sin_r + center[1] * cos_r
    r2 = sigma_x * (x_prime - xc_prime) ** 2 + sigma_y * (y_prime - yc_prime) ** 2

    amplitude = np.exp(-r2 / radius**2) * ampl_noise * ampl_scale
    return amplitude, z, r2


def _calc_image(
    x_min,
    y_min,
    n_points,
    pixel_size,
    k1,
    center1,
    radius1,
    sigma1x,
    sigma1y,
    ampl1,
    rotation1,
    k2,
    center2,
    radius2,
    sigma2x,
    sigma2y,
    ampl2,
    rotation2,
    r_curvature,
    n_forward_frames,
    n_backward_frames,
    lamb,
    omega,
    noise_coef,
    ampl_std,
    phase_std,
    np_random,
    has_interf=True,
):
    """Render the interference frame stack and per-frame total intensity.

    Returns ``(state, tot_intens)`` with ``state`` a ``uint8`` array of shape
    ``(n_forward + n_backward, n_points, n_points)`` and ``tot_intens`` the raw
    (unrescaled) intensity summed over each frame.
    """
    max_intens = 4.0
    k = 2 * pi / lamb

    idx = np.arange(n_points)
    xs = x_min + idx * pixel_size
    ys = y_min + idx * pixel_size
    grid_x, grid_y = np.meshgrid(xs, ys, indexing="ij")  # axis0=x (i), axis1=y (j)
    points = np.stack([grid_x, grid_y, np.zeros_like(grid_x)], axis=-1)

    shape = (n_points, n_points)
    noise1 = 1.0 - np_random.uniform(0.0, ampl_std, size=shape)
    noise2 = 1.0 - np_random.uniform(0.0, ampl_std, size=shape)

    ampl_a, z1, _ = _beam_field(
        points, k1, center1, radius1, sigma1x, sigma1y, rotation1, ampl1, noise1
    )
    ampl_b, z2, r2_b = _beam_field(
        points, k2, center2, radius2, sigma2x, sigma2y, rotation2, ampl2, noise2
    )

    phase1 = z1 * k
    phase2 = z2 * k + 0.5 * k * r2_b / r_curvature
    delta_phase = phase1 - phase2

    i1 = ampl_a**2
    i2 = ampl_b**2
    cross = 2.0 * np.sqrt(i1 * i2)

    def frame_times(n, forward):
        start = np_random.uniform(0.0, 2 * pi)
        piezo = np_random.normal(0.0, phase_std, size=n) if phase_std > 0 else 0.0
        steps = np.arange(n)
        base = steps / n if forward else (1.0 - steps / n)
        return start + 2 * pi * base + piezo

    times = np.concatenate(
        [
            frame_times(n_forward_frames, forward=True),
            frame_times(n_backward_frames, forward=False),
        ]
    )

    n_frames = n_forward_frames + n_backward_frames
    state = np.empty((n_frames, n_points, n_points), dtype=np.uint8)
    tot_intens = np.empty(n_frames, dtype=np.float64)

    for f, t in enumerate(times):
        if has_interf:
            intens = i1 + i2 + cross * np.cos(delta_phase - omega * t)
        else:
            intens = i1 + i2
        tot_intens[f] = intens.sum()

        rescaled = np.minimum(intens / max_intens, 1.0)
        if noise_coef > 0:
            add = np_random.uniform(0.0, noise_coef, size=shape)
            rescaled = (rescaled + add) / (1.0 + noise_coef)
        state[f] = (255.0 * rescaled).astype(np.uint8)

    return state, tot_intens


class InterferobotEnv(gym.Env):
    """Interferometer beam-alignment environment.

    Actions are continuous per-step increments (in [-1, 1]) to the handles
    ``[mirror1_x, mirror1_y, mirror2_x, mirror2_y, lens_dist]``, each clipped
    to [-1, 1]. The observation is the ``(n_frames, n_points, n_points)``
    image stack or the ``(n_actions + 7)``-d ``state_vector``, selected by
    ``observation_mode``. The reward (``reward=``) is visibility minus one
    (``visib_minus_1``, default), the change in visibility (``delta_visib``),
    or ``V - log(1-V)`` (``visib_log``, Eq. 4 of Makarenko et al. 2021,
    arXiv:2107.04457, whose action/state space this env follows). Terminates
    when the visibility exceeds ``done_visibility``, truncates at ``max_steps``.
    """

    metadata = {"render_modes": ["rgb_array"]}

    n_handles = 5

    # Mirror deflection ranges (rad), per axis -- Table 1 of Makarenko et al. 2021
    # (arXiv:2107.04457). ``mirror1`` here is the first reflector the lower beam
    # hits after the telescope (the paper's "mirror 2"); ``mirror2`` is the second,
    # right before the recombining beam splitter (the paper's "BS 2"). The naming
    # mismatch is inherited from gym_interf/Sorokin et al. 2020 and is left as-is
    # (renaming would touch every call site for no functional gain) -- only the
    # numeric ranges are taken from Makarenko's table.
    mirror1_x_max_screw_value = 2.6e-3
    mirror1_y_max_screw_value = 1.8e-3
    mirror2_x_max_screw_value = 1.3e-3
    mirror2_y_max_screw_value = 0.9e-3

    # lens mount screw range (mm)
    one_lens_step = 0.7e-3
    lens_mount_max_screw_value = 6000 * one_lens_step
    # Fixed BS1->lens1 distance (mm), Table 5 of Makarenko et al. 2021. Lens 1 sits
    # here and never moves; only lens 2's position (lens_mount_max_screw_value,
    # above) is a handle -- one telescope, one adjustable gap, not two.
    dist_bs1_to_lens1 = 50

    lamb = 6.35e-4  # wavelength (mm)
    omega = 1
    camera_size = 3.57  # camera matrix size (mm)

    mirror1_x_rotation_angle = 3 * pi / 4
    mirror2_x_rotation_angle = -pi / 4

    done_visibility = 0.9999

    # Largest transverse tilt of beam 2 the screws can produce, per axis. Each
    # mirror reflection doubles the normal's tilt, so the two contributions bound
    # |k2_x| by 2 * (mirror1_x_max + mirror2_x_max) and |k2_y| likewise for y --
    # no longer equal now that the per-axis ranges above are anisotropic. This is
    # a calibration = all-ones bound: under randomize_calibration, mirror_gain can
    # loosen it up to ~1.2x, so the tilt block of state_vector is no longer
    # tightly normalized to [-1, 1] in that mode. Measured over 4000 samples of
    # the full handle box: max |k2_x|=5.40e-3 against the 7.80e-3 x-bound (loose
    # -- the mirrors' 135/-45 degree rotation about the x-axis mixes y and z, so
    # the per-axis independence this bound assumes is no longer exact once the
    # per-screw x/y maxima differ), max |k2_y|=5.33e-3 against the 5.40e-3
    # y-bound (still tight). Neither bound was violated.
    max_beam_tilt = np.array(
        [
            2 * (mirror1_x_max_screw_value + mirror2_x_max_screw_value),
            2 * (mirror1_y_max_screw_value + mirror2_y_max_screw_value),
        ]
    )

    # r_optimal solver budget. Only the lens distance is searched (the mirrors
    # are optimal at 0 by symmetry, see r_optimal, which holds for any
    # mirror_gain since scaling multiplies through zero), and the landscape
    # has a single basin -- a 401-point scan over [-1, 1] found one monotonic
    # basin (rising then falling, peak at lens=+0.0350) -- so a coarse grid to
    # pick the start plus bounded Powell is ample. One exact-visibility
    # evaluation is ~1 ms, cheap enough to solve lazily rather than hardcoding a
    # calibrated constant the way lens_alignment has to. The single-basin claim
    # was validated at calibration = all-ones and spot-checked per calibration.
    optimum_scan_points = 5
    optimum_max_evals = 200

    # Calibration W: per-episode scale factors, sampled i.i.d. U(lo, hi) when
    # randomize_calibration=True. f_scale scales BOTH telescope lenses' focal
    # lengths together (lens 1 fixed, lens 2 on the handle) -- deliberately shared,
    # not independent: with only one adjustable lens gap, a single actuator can
    # identify and correct a uniform stretch of both focal lengths (it just
    # rescales the same optical system) but not an independent per-lens deviation,
    # which changes the telescope's prescription in a way one gap cannot correct.
    # f_scale and beam_scale shift the physical mode-matching target (so
    # r_optimal's lens dim moves with them); mirror_gain/lens_gain rescale the
    # action-to-physical-displacement map, a direct instance of the paper's
    # canonical f(s, a, W) = s + W . a. All four multiply through zero unchanged,
    # so the mirror screws' optimum at exactly 0 (see r_optimal) does not depend
    # on calibration.
    calibration_names = ("f_scale", "beam_scale", "mirror_gain", "lens_gain")
    calibration_ranges = ((0.85, 1.15), (0.85, 1.15), (0.80, 1.20), (0.80, 1.20))

    def __init__(
        self,
        a=200,
        b=300,
        c=100,
        f1=50,
        f2=50,
        beam_radius=0.714,
        n_actions=5,
        max_steps=100,
        n_points=64,
        n_frames=16,
        backward_frames=4,
        reward="visib_minus_1",
        noise_coef=0.0,
        ampl_std=0.2,
        phase_std=0.0,
        observation_mode="image",
        randomize_start=True,
        start_spread=0.1,
        randomize_calibration=False,
    ):
        super().__init__()

        # interferometer geometry (mm)
        self.a = a
        self.b = b
        self.c = c
        self.f1 = f1
        self.f2 = f2
        self.radius = beam_radius

        if not 1 <= n_actions <= self.n_handles:
            raise ValueError(f"n_actions must be in [1, {self.n_handles}]")
        self.n_actions = n_actions
        self.max_steps = max_steps

        # Camera resolution and piezo scan length. Formerly class constants;
        # they are kwargs so a config can trade observation size against how
        # well the scan resolves the fringe, but the defaults are unchanged.
        # Measured at the optimum, noise-free: 16 frames give 0.99234 and
        # 12 forward / 0 backward give 0.99203, so the backward sweep is pure
        # redundancy for the reward and 12 frames is a free 25% off every
        # observation -- but 8 frames give 0.973 and 4 give 0.910, i.e. below
        # about 12 the scan undersamples the fringe and biases the reward
        # itself. For scale, (16, 64, 64) uint8 is 64 KiB per observation,
        # already cheaper than lens_alignment's (400, 400) at 156 KiB.
        self.n_points = n_points
        self.n_frames = n_frames
        if not 0 <= backward_frames < n_frames:
            raise ValueError(
                f"backward_frames must be in [0, n_frames), got {backward_frames} "
                f"with n_frames={n_frames}"
            )
        self.backward_frames = backward_frames
        self.noise_coef = noise_coef
        self.ampl_std = ampl_std
        self.phase_std = phase_std

        self.reward_kind = str(reward)
        if reward == "visib_minus_1":
            self._reward = self._reward_visib_minus_1
        elif reward == "delta_visib":
            self._reward = self._reward_delta_visib
        elif reward == "visib_log":
            self._reward = self._reward_visib_log
        else:
            raise ValueError(f"unknown reward '{reward}'")

        # "image"    -- the (n_frames, n_points, n_points) interference stack (the
        #               historical default, and what Sorokin et al. (arXiv:2006.02252)
        #               observe: "the observation is the set of 16 consecutive 64x64
        #               images taken in one back and forth run of the piezo")
        # "contrast"  -- ONE (1, n_points, n_points) image: the per-pixel fringe amplitude
        #               max-min over that scan, phase-invariant
        # "frame"     -- ONE (1, n_points, n_points) image: a single raw frame, at whatever
        #               piezo phase the scan started on
        # "state"     -- the (n_actions + 7)-d vector state, see state_vector
        # The scan is always rendered -- the reward is its visibility; the mode only
        # decides how much of it the agent gets to see (see _compute_obs).
        self.observation_mode = str(observation_mode)
        if self.observation_mode not in ("image", "contrast", "frame", "state"):
            raise ValueError(
                f"observation_mode must be 'image', 'contrast', 'frame' or 'state', "
                f"got {observation_mode!r}"
            )

        # Where an episode starts. randomize_start=False starts at home, the
        # "already factory-aligned" protocol. start_spread is the half-width of
        # the random start around r_optimal, as a fraction of the handle range;
        # None restores the original full-box U(-1, 1) start.
        #
        # The default is NOT the full box, because the full box is almost
        # entirely dead: measured over 300 resets, the median starting
        # visibility is 0.0012 and 91.3% of episodes start below 0.01, i.e. in
        # a flat region with no reward gradient at all to learn from. The
        # signal lives in a narrow shell around the optimum -- median starting
        # visibility 0.79 at spread 0.05, 0.42 at 0.10, 0.04 at 0.20 (where
        # 30% of starts are already dead). 0.10 keeps the task hard while
        # leaving only 0.5% of episodes with nothing to see.
        self.randomize_start = randomize_start
        self.start_spread = None if start_spread is None else float(start_spread)
        self.randomize_calibration = randomize_calibration

        # camera window (mm)
        self.x_min = -self.camera_size / 2
        self.x_max = self.camera_size / 2
        self.y_min = -self.camera_size / 2
        self.y_max = self.camera_size / 2

        # beam shape (isotropic, no rotation by default)
        self.beam1_rotation = 0.0
        self.beam2_rotation = 0.0
        self.beam1_sigmax = 1.0
        self.beam1_sigmay = 1.0
        self.beam2_sigmax = 1.0
        self.beam2_sigmay = 1.0

        # handles
        self.mirror1_screw_x = 0.0
        self.mirror1_screw_y = 0.0
        self.mirror2_screw_x = 0.0
        self.mirror2_screw_y = 0.0
        self.reduced_lens_dist = 0.0

        self.n_steps = 0
        self.visibility = 0.0
        self.dist = None
        self.angle = None
        # Signed counterparts of dist/angle plus the two beam-propagation
        # quantities, all refreshed by _render and read by state_vector.
        self.offset = np.zeros(2)
        self.tilt = np.zeros(2)
        self.beam2_radius = self.radius
        self.beam2_curvature = np.inf
        self.info = {}
        self.frames = None
        self._r_optimal = None
        self._grid_points = None  # pixel grid, cached for _visibility_exact
        self.calibration = None
        self._apply_calibration(np.ones(len(self.calibration_names)))

        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(self.n_actions,), dtype=np.float32
        )
        if self.observation_mode == "state":
            self.observation_space = gym.spaces.Box(
                low=-np.inf, high=np.inf, shape=(self.n_actions + 7,), dtype=np.float32
            )
        else:
            channels = self.n_frames if self.observation_mode == "image" else 1
            self.observation_space = gym.spaces.Box(
                low=0,
                high=255,
                shape=(channels, self.n_points, self.n_points),
                dtype=np.uint8,
            )

    @property
    def name(self):
        return "interferobot"

    @property
    def state(self):
        """Alias of ``frames``, the rendered interference stack."""
        return self.frames

    # ------------------------------------------------------------------ #
    # sibling-env introspection interface (cf. light_tunnel, sphero)
    # ------------------------------------------------------------------ #
    @property
    def r(self):
        """Current handle configuration (the controllable degrees of freedom)."""
        handles = np.array(
            [
                self.mirror1_screw_x,
                self.mirror1_screw_y,
                self.mirror2_screw_x,
                self.mirror2_screw_y,
                self.reduced_lens_dist,
            ]
        )
        return handles[: self.n_actions]

    @property
    def r_optimal(self):
        """Visibility-maximizing handle configuration.

        The four mirror screws are exactly 0 for any calibration ``W``: at home
        the beams co-propagate, every screw perturbation lowers the visibility
        symmetrically in +-, and the gains multiply through zero. The lens
        distance is solved numerically (``_solve_optimal_handles``), since the
        telescope is not mode-matched at the home separation (exact visibility
        0.99687 at home against 0.99992 at the optimum for ``W`` = all-ones).
        Solved on first access and cached; ``reset`` invalidates the cache only
        when the calibration can change.
        """
        if self._r_optimal is None:
            self._r_optimal = self._solve_optimal_handles()
        return self._r_optimal.copy()

    def get_position_diff_to_optimum(self):
        return self.r_optimal - self.r

    def compute_distance(self):
        """Distance to the optimal handle configuration.

        A plain L2 with no normalizer, unlike ``OptilandEnv``'s: the handles are all
        already expressed as a fraction of their own travel range.
        """
        return float(np.linalg.norm(self.get_position_diff_to_optimum()))

    def move_to_optimum(self):
        """Teleport directly to this episode's ``r_optimal``; return the fresh obs.
        For the offline collector's anchored episodes; unlike
        ``reset(options={"at_optimum": True})`` it touches neither ``n_steps``,
        the calibration nor the RNG."""
        return self._teleport(self.r_optimal)

    # ------------------------------------------------------------------ #
    # calibration W
    # ------------------------------------------------------------------ #
    def _sample_calibration(self):
        """Draw a fresh calibration W, one U(lo, hi) draw per ``calibration_names`` entry."""
        return np.array([self.np_random.uniform(lo, hi) for lo, hi in self.calibration_ranges])

    def _apply_calibration(self, calibration):
        """Install ``calibration`` as the active W, deriving the effective geometry.

        ``ones(4)`` (the default) leaves every ``_eff`` attribute exactly equal
        to its base attribute.
        """
        self.calibration = np.asarray(calibration, dtype=np.float64)
        f_scale, beam_scale, mirror_gain, lens_gain = self.calibration
        self._f1_eff = self.f1 * f_scale
        self._f2_eff = self.f2 * f_scale
        self._radius_eff = self.radius * beam_scale
        self._mirror1_x_max_screw_value_eff = self.mirror1_x_max_screw_value * mirror_gain
        self._mirror1_y_max_screw_value_eff = self.mirror1_y_max_screw_value * mirror_gain
        self._mirror2_x_max_screw_value_eff = self.mirror2_x_max_screw_value * mirror_gain
        self._mirror2_y_max_screw_value_eff = self.mirror2_y_max_screw_value * mirror_gain
        self._lens_mount_max_screw_value_eff = self.lens_mount_max_screw_value * lens_gain

    # ------------------------------------------------------------------ #
    # gymnasium API
    # ------------------------------------------------------------------ #
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.n_steps = 0
        self.info = {}
        options = options or {}

        # Calibration W, mirroring lens_alignment's options={"defects": ...} pinning:
        #   env.reset(options={"calibration": [...]})   pin this episode's W
        # resampled fresh (randomize_calibration=True) or held at the identity
        # (all-ones, the default) otherwise. Must happen before r_optimal is
        # touched below, since the at_optimum/start_spread starts are placed
        # relative to it. A pinned calibration also invalidates the r_optimal
        # cache even with the flag off, so a caller pinning a non-default W
        # never sees a stale optimum solved under a different calibration.
        pinned_calibration = options.get("calibration")
        if pinned_calibration is not None:
            calibration = np.asarray(pinned_calibration, dtype=np.float64)
        elif self.randomize_calibration:
            calibration = self._sample_calibration()
        else:
            calibration = np.ones(len(self.calibration_names))
        self._apply_calibration(calibration)
        self.info["calibration"] = self.calibration.copy()
        if self.randomize_calibration or pinned_calibration is not None:
            self._r_optimal = None

        # options can also pin the start position, for reproducible testing and
        # for dataset collection:
        #   env.reset(options={"handles": [...]})    start exactly there
        #   env.reset(options={"at_optimum": True})  start exactly at r_optimal
        # "actions" is the older name for "handles" and still works. Placing an
        # episode at the optimum is what anchors the latent origin for
        # ActionCoordinateWorldModel (the collector's ``anchor_start``). Unlike
        # lens_alignment's per-episode defect, the optimum is not solved eagerly here
        # -- r_optimal below resolves it lazily for whatever calibration was just
        # installed above, then caches it for the rest of the episode.
        handles = options.get("handles", options.get("actions"))
        if handles is not None:
            handles = np.asarray(handles, dtype=np.float64).ravel()
            if handles.shape[0] > self.n_handles:
                raise ValueError(
                    f"handles must have length <= {self.n_handles}, got {handles.shape[0]}"
                )
        if handles is None:
            if options.get("at_optimum"):
                handles = self.r_optimal
            elif not self.randomize_start:
                handles = np.zeros(self.n_actions)
            elif self.start_spread is None:
                handles = self.np_random.uniform(-1.0, 1.0, size=self.n_actions)
            else:
                handles = self.r_optimal + self.np_random.uniform(
                    -self.start_spread, self.start_spread, size=self.n_actions
                )
        obs = self._teleport(handles)
        # info["metric"], the channel every consumer reads (policy_eval, the offline-RL
        # trainers' curves); it was only a property here, so evaluate_policy raised KeyError
        self.info["metric"] = self.metric
        return obs, dict(self.info)

    def step(self, action):
        # Clipped to the action space and truncated to the actuated handles.
        # The loop used to run over whatever length it was handed, so an
        # over-long action silently drove handles that are not part of `r`, and
        # anything longer than n_handles raised "unknown action id".
        action = np.clip(np.asarray(action, dtype=np.float64).ravel(), -1.0, 1.0)
        action = action[: self.n_actions]
        self.n_steps += 1
        for action_id, value in enumerate(action):
            self._take_action(action_id, value)

        self.frames, tot_intens = self._render()
        reward = self._reward(tot_intens)

        terminated = bool(self.visibility > self.done_visibility)
        truncated = bool(self.n_steps >= self.max_steps)
        self.info["metric"] = self.metric
        return self._compute_obs(), reward, terminated, truncated, dict(self.info)

    def render(self):
        return self.frames

    # ------------------------------------------------------------------ #
    # observations
    # ------------------------------------------------------------------ #
    def state_vector(self):
        """The ``(n_actions + 7)``-d vector state.

        ``[handles, offset_xy / (camera_size / 2), tilt_xy / max_beam_tilt,
        radius / beam2_radius, 0.5 * k * radius^2 / beam2_curvature,
        visibility]``.

        The handles alone are Markov; the six measured entries are what an
        instrument can read, and the visibility among them makes ``reward_fn``
        exact. Offsets and tilts are the signed counterparts of the norms
        ``dist`` and ``angle``; each block is normalized to O(1), the curvature
        as the peak wavefront phase in radians. Both ``observation_mode='state'``
        and the world model use this one definition.
        """
        k = 2 * pi / self.lamb
        return np.concatenate(
            [
                self.r,
                self.offset / (self.camera_size / 2),
                self.tilt / self.max_beam_tilt,
                [self._radius_eff / self.beam2_radius],
                [0.5 * k * self._radius_eff**2 / self.beam2_curvature],
                [self.visibility],
            ]
        ).astype(np.float32)

    def _compute_obs(self):
        """The observation, whatever mode this is in.

        The reward always comes from the visibility of the rendered scan; the
        mode only decides how much of that scan the agent gets to see.
        """
        if self.observation_mode == "state":
            return self.state_vector()
        if self.observation_mode == "image":
            return self.frames
        if self.observation_mode == "frame":
            # One raw frame at the piezo phase the scan happened to start at. Cheapest
            # single image, and ambiguous by construction: an aligned interferometer
            # caught at destructive phase is dark, like a misaligned one. Sorokin et al.
            # (arXiv:2006.02252) give the reason for not doing this -- "an important part
            # of the observation is the temporal dynamics of the fringes exhibited when
            # the relative phase between the two beams varied".
            return self.frames[:1]
        # "contrast": per-pixel fringe amplitude max-min over the scan, one image, and
        # invariant to the piezo phase -- spatially resolved, it is the numerator of the
        # visibility the reward is made of, so unlike a frame average (which cancels the
        # fringes) it loses no alignment information.
        f = self.frames.astype(np.int16)
        return (f.max(axis=0) - f.min(axis=0)).astype(np.uint8)[None]

    # ------------------------------------------------------------------ #
    # dynamics
    # ------------------------------------------------------------------ #
    def _set_handles(self, handles):
        """Write the handle vector directly, without accumulation or clipping;
        handles beyond ``n_actions`` are set to 0."""
        handles = np.asarray(handles, dtype=np.float64).ravel()
        full = np.zeros(self.n_handles)
        full[: len(handles)] = handles
        (
            self.mirror1_screw_x,
            self.mirror1_screw_y,
            self.mirror2_screw_x,
            self.mirror2_screw_y,
            self.reduced_lens_dist,
        ) = full

    def _teleport(self, handles):
        """Set ``handles`` directly and re-render, returning the fresh obs (the
        shared tail of ``reset`` and ``move_to_optimum``)."""
        self._set_handles(np.clip(np.asarray(handles, dtype=np.float64), -1.0, 1.0))
        self.frames, tot_intens = self._render()
        self.visibility = self._visib(tot_intens)
        self.info["visib"] = self.visibility
        return self._compute_obs()

    def _take_action(self, action_id, normalized_step_length):
        if action_id == 0:
            self.mirror1_screw_x = np.clip(self.mirror1_screw_x + normalized_step_length, -1, 1)
        elif action_id == 1:
            self.mirror1_screw_y = np.clip(self.mirror1_screw_y + normalized_step_length, -1, 1)
        elif action_id == 2:
            self.mirror2_screw_x = np.clip(self.mirror2_screw_x + normalized_step_length, -1, 1)
        elif action_id == 3:
            self.mirror2_screw_y = np.clip(self.mirror2_screw_y + normalized_step_length, -1, 1)
        elif action_id == 4:
            self.reduced_lens_dist = np.clip(self.reduced_lens_dist + normalized_step_length, -1, 1)
        else:
            raise ValueError(f"unknown action id {action_id}")

    def _points(self):
        """The camera pixel grid, cached.

        ``_calc_image`` rebuilds its own copy per call, which is fine at one
        render per step; the ``r_optimal`` solve hits this hundreds of times.
        """
        if self._grid_points is None:
            pixel_size = (self.y_max - self.y_min) / self.n_points
            idx = np.arange(self.n_points)
            xs = self.x_min + idx * pixel_size
            ys = self.y_min + idx * pixel_size
            grid_x, grid_y = np.meshgrid(xs, ys, indexing="ij")
            self._grid_points = np.stack([grid_x, grid_y, np.zeros_like(grid_x)], axis=-1)
        return self._grid_points

    def _render(self):
        center1, k1, center2, k2, self.angle = self._calc_centers_and_wave_vectors()
        proj_1, proj_2, self.dist = self._calc_projection_distance(center1, k1, center2, k2)
        self.info["dist"] = self.dist
        self.info["angle_between_beams"] = self.angle

        # Signed offset and tilt, for state_vector -- see there for why the
        # norms above are not enough. Both are free: proj_2 and k2 are already
        # in hand.
        self.offset = (proj_2 - proj_1)[:2]
        self.tilt = k2[:2].copy()

        radius_bottom, curvature = self._calc_beam_propagation(self.reduced_lens_dist)
        self.beam2_radius = radius_bottom
        self.beam2_curvature = curvature
        beam2_amplitude = self._radius_eff / radius_bottom

        pixel_size = (self.y_max - self.y_min) / self.n_points
        state, tot_intens = _calc_image(
            self.x_min,
            self.y_min,
            self.n_points,
            pixel_size,
            k1,
            center1,
            self._radius_eff,
            self.beam1_sigmax,
            self.beam1_sigmay,
            1.0,
            self.beam1_rotation,
            k2,
            center2,
            radius_bottom,
            self.beam2_sigmax,
            self.beam2_sigmay,
            beam2_amplitude,
            self.beam2_rotation,
            curvature,
            self.n_frames - self.backward_frames,
            self.backward_frames,
            self.lamb,
            self.omega,
            self.noise_coef,
            self.ampl_std,
            self.phase_std,
            self.np_random,
        )
        return state, tot_intens

    def _calc_centers_and_wave_vectors(self):
        m1x = self.mirror1_screw_x * self._mirror1_x_max_screw_value_eff
        m1y = self.mirror1_screw_y * self._mirror1_y_max_screw_value_eff
        m1_xc = -m1x / np.sqrt(m1x**2 + 1)
        m1_yc = -m1y / np.sqrt(m1y**2 + 1)
        m1_zc = np.sqrt(1 - m1_xc**2 - m1_yc**2)
        mirror1_normal = _rotate_x(np.array([m1_xc, m1_yc, m1_zc]), self.mirror1_x_rotation_angle)

        m2x = self.mirror2_screw_x * self._mirror2_x_max_screw_value_eff
        m2y = self.mirror2_screw_y * self._mirror2_y_max_screw_value_eff
        m2_xc = -m2x / np.sqrt(m2x**2 + 1)
        m2_yc = -m2y / np.sqrt(m2y**2 + 1)
        m2_zc = np.sqrt(1 - m2_xc**2 - m2_yc**2)
        mirror2_normal = _rotate_x(np.array([m2_xc, m2_yc, m2_zc]), self.mirror2_x_rotation_angle)

        wave_vector1 = np.array([0.0, 0.0, 1.0])
        center1 = np.array([0.0, 0.0, -self.c])

        center2 = np.array([0.0, -self.a, -(self.b + self.c)])
        wave_vector2 = np.array([0.0, 0.0, 1.0])

        # reflect the second beam off both mirrors
        center2 = _project(center2, wave_vector2, mirror1_normal, np.array([0.0, -self.a, -self.c]))
        wave_vector2 = _reflect(wave_vector2, mirror1_normal)

        center2 = _project(center2, wave_vector2, mirror2_normal, np.array([0.0, 0.0, -self.c]))
        wave_vector2 = _reflect(wave_vector2, mirror2_normal)

        angle = _angle_between(wave_vector1, wave_vector2)
        return center1, wave_vector1, center2, wave_vector2, angle

    def _calc_projection_distance(self, center1, k1, center2, k2):
        plane_normal = np.array([0.0, 0.0, 1.0])
        plane_center = np.array([0.0, 0.0, 0.0])
        proj_1 = _project(center1, k1, plane_normal, plane_center)
        proj_2 = _project(center2, k2, plane_normal, plane_center)
        return proj_1, proj_2, _dist(proj_1, proj_2)

    def _calc_beam_propagation(self, lens_dist):
        """Propagate the lower beam through the single BS1->lens1->lens2->camera
        telescope (Makarenko et al. 2021, Appendix B / Table 5): lens1 is fixed
        ``dist_bs1_to_lens1`` after BS1, lens2 sits ``gap`` further along and is
        the only movable element (the ``lens_dist`` handle)."""
        lens_dist = lens_dist * self._lens_mount_max_screw_value_eff
        if lens_dist == 0:
            lens_dist = 1e-6

        def free_space(length):
            return np.array([[1.0, length], [0.0, 1.0]])

        def lens(focal_length):
            return np.array([[1.0, 0.0], [-1.0 / focal_length, 1.0]])

        gap = 2 * self._f2_eff + lens_dist
        dist_to_camera = (self.a + self.b + self.c) - self.dist_bs1_to_lens1 - gap

        abcd = (
            free_space(dist_to_camera)
            @ lens(self._f2_eff)
            @ free_space(gap)
            @ lens(self._f1_eff)
            @ free_space(self.dist_bs1_to_lens1)
        )
        inv_q = -1j * self.lamb / (np.pi * self._radius_eff**2)
        inv_q_prime = (abcd[1][0] + abcd[1][1] * inv_q) / (abcd[0][0] + abcd[0][1] * inv_q)

        curvature_radius = 1.0 / (np.real(inv_q_prime) + 1e-9)
        beam_radius = np.sqrt(-self.lamb / np.imag(inv_q_prime) / np.pi)
        return beam_radius, curvature_radius

    # ------------------------------------------------------------------ #
    # reward / visibility
    # ------------------------------------------------------------------ #
    @staticmethod
    def _visib(tot_intens):
        vmin = float(np.min(tot_intens))
        vmax = float(np.max(tot_intens))
        return (vmax - vmin) / (vmax + vmin)

    def _reward_visib_minus_1(self, tot_intens):
        self.visibility = self._visib(tot_intens)
        self.info["visib"] = self.visibility
        return self.visibility - 1.0

    def _reward_delta_visib(self, tot_intens):
        prev = self.visibility
        self.visibility = self._visib(tot_intens)
        self.info["visib"] = self.visibility
        return self.visibility - prev

    def _reward_visib_log(self, tot_intens):
        """``R = V - log(1 - V)``, Eq. 4 of Makarenko et al. 2021 (arXiv:2107.04457).

        Near V=1 the ``-log(1-V)`` term grows without bound, so precise final
        alignment is rewarded far more than an equal improvement far from the
        optimum. V is clipped below 1 by a small epsilon before the log.
        """
        self.visibility = self._visib(tot_intens)
        self.info["visib"] = self.visibility
        v = min(self.visibility, 1.0 - 1e-9)
        return float(v - np.log(1.0 - v))

    def _visibility_exact(self, handles=None):
        """Fringe visibility in the noise-free, continuous-scan limit,

            visibility = |sum_pixels cross * exp(i * delta_phase)| / sum(i1 + i2),

        the limit of ``_visib`` for many frames and no noise. The ``r_optimal``
        solve and ``reference_metrics`` use it because the sampled ``_visib``
        cannot resolve the home-to-optimum gap at the default noise. ``handles``
        evaluates an arbitrary configuration without touching the env.
        """
        saved = self.r
        try:
            if handles is not None:
                self._set_handles(handles)
            center1, k1, center2, k2, _ = self._calc_centers_and_wave_vectors()
            radius_bottom, curvature = self._calc_beam_propagation(self.reduced_lens_dist)
        finally:
            if handles is not None:
                self._set_handles(saved)

        points = self._points()
        no_noise = np.ones((self.n_points, self.n_points))
        ampl_a, z1, _ = _beam_field(
            points,
            k1,
            center1,
            self._radius_eff,
            self.beam1_sigmax,
            self.beam1_sigmay,
            self.beam1_rotation,
            1.0,
            no_noise,
        )
        ampl_b, z2, r2_b = _beam_field(
            points,
            k2,
            center2,
            radius_bottom,
            self.beam2_sigmax,
            self.beam2_sigmay,
            self.beam2_rotation,
            self._radius_eff / radius_bottom,
            no_noise,
        )

        k = 2 * pi / self.lamb
        delta_phase = z1 * k - (z2 * k + 0.5 * k * r2_b / curvature)
        i1 = ampl_a**2
        i2 = ampl_b**2
        total = float(np.sum(i1 + i2))
        if total <= 0.0:
            return 0.0
        cross = 2.0 * np.sqrt(i1 * i2)
        return float(np.abs(np.sum(cross * np.exp(1j * delta_phase))) / total)

    def _solve_optimal_handles(self):
        """Numerically maximize the exact visibility over the handles.

        Only the lens distance is searched (the mirrors are optimal at 0, see
        ``r_optimal``): a coarse grid picks the start, bounded Powell refines it.
        """
        optimal = np.zeros(self.n_actions)
        if self.n_actions <= 4:
            return optimal

        n_lens = self.n_actions - 4

        def negative_visibility(lens):
            handles = np.zeros(self.n_actions)
            handles[4:] = np.clip(np.atleast_1d(lens), -1.0, 1.0)
            return -self._visibility_exact(handles)

        scan = np.linspace(-1.0, 1.0, self.optimum_scan_points)
        starts = [np.array(point) for point in product(scan, repeat=n_lens)]
        best_start = starts[int(np.argmin([negative_visibility(s) for s in starts]))]
        result = minimize(
            negative_visibility,
            best_start,
            method="Powell",
            bounds=[(-1.0, 1.0)] * n_lens,
            options={"xtol": 1e-6, "ftol": 1e-8, "maxfev": self.optimum_max_evals},
        )
        # Powell can return a point worse than its start when the budget runs
        # out mid-direction-set; keep whichever actually scored best.
        best = result.x if -result.fun >= -negative_visibility(best_start) else best_start
        optimal[4:] = np.clip(np.atleast_1d(best), -1.0, 1.0)
        return optimal

    # -- planner / evaluation interface (shared with OptilandEnv) ------------ #

    objective = "maximize_sum"  # no target vector; maximize the predicted visibility
    target = None
    metric_name = "visib_shortfall"
    sigma_dims = ()

    @property
    def goal_dims(self):
        """Index of the visibility inside the state vector."""
        return [self.n_actions + 6]

    @property
    def metric(self):
        """Visibility shortfall (lower is better, strictly positive -- the
        rollout abort rule is a ratio against the best-so-far)."""
        return float(1.0 - self.visibility)

    def compute_objective(self):
        """``O(x)``, the level the reward is the negative of (``reward == -compute_objective()``)
        for ``visib_minus_1`` and ``visib_log``, which the offline collector needs
        per frame to store anchored walks reversed. ``delta_visib`` is a potential
        difference, not a level, so this does not equal ``-reward`` under it."""
        if self.reward_kind == "visib_log":
            v = min(self.visibility, 1.0 - 1e-9)
            return float(np.log(1.0 - v) - v)  # -reward, matching _reward_visib_log's clip
        return float(self.metric)  # 1 - visibility == -reward for visib_minus_1

    def physical(self, metric):
        """Interpretable renaming of ``metric``, as {name: value}, for logging."""
        return {"visib_shortfall": float(metric), "visib": float(1.0 - metric)}

    def reference_metrics(self):
        """Reference policies for the CURRENT episode, as {name: metric}: "home"
        drives every handle to 0 and stops (visibility 0.99687 of the attainable
        0.99992 at ``W`` = all-ones), the bar to clear; "optimum" is the ceiling
        for this episode's calibration. Both use ``_visibility_exact``."""
        return {
            "no_action": float(self.metric),
            "home": float(1.0 - self._visibility_exact(np.zeros(self.n_actions))),
            "optimum": float(1.0 - self._visibility_exact(self.r_optimal)),
        }

    def termination_fn(self, obs):
        """Which predicted next states are terminal, for model rollouts.

        Exact: ``step`` terminates precisely when the visibility in the state
        vector clears ``done_visibility`` (essentially never at the default noise).
        """
        obs = np.asarray(obs, dtype=np.float64)
        return obs[:, self.n_actions + 6] > self.done_visibility

    def reward_fn(self, obs, next_obs):
        """The env reward exactly, batched, for every reward setting: the visibility
        the env scores is a component of the state vector. ``obs`` is unused for
        ``visib_minus_1`` and ``visib_log``, which have no potential term."""
        idx = self.n_actions + 6
        nxt = np.asarray(next_obs, dtype=np.float64)[:, idx]
        if self.reward_kind == "delta_visib":
            return nxt - np.asarray(obs, dtype=np.float64)[:, idx]
        if self.reward_kind == "visib_log":
            v = np.minimum(nxt, 1.0 - 1e-9)
            return v - np.log(1.0 - v)
        return nxt - 1.0
