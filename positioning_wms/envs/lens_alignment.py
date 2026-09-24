"""Optiland-based sensor-alignment environment.

All three elements of a Cooke triplet are randomly decentered/tilted once per
episode -- an assembly defect the agent cannot correct directly. The agent can
only reposition the sensor (image plane): z defocus and rx/ry tilt. The
observation is the MTF at a fixed spatial frequency on a 3x3 grid of field
points in both azimuths (18 scalars in [0, 1]); the reward is their sum. The
task is the best achievable compensation, not a perfect fix. Sensor x/y
decenter is not an action: the image plane has no aperture, so sliding it
sideways leaves the MTF unchanged (see ``axial_image_offset``).
"""

import hashlib
import json
import os
from importlib.resources import files
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from PIL import Image
from scipy.optimize import minimize

import optiland.backend as be
from optiland.samples.objectives import CookeTriplet
from optiland.mtf import FFTMTF
from optiland.analysis.image_simulation import ImageSimulationEngine


_OPTIMUM_CACHE_WARNED = False


class OptilandEnv(gym.Env):
    """MTF-based sensor alignment task on a Cooke triplet.

    Actions are continuous per-step increments (in [-1, 1]) to the 3 sensor
    pose components ``[z, rx, ry]`` (mm / rad / rad), each scaled by its own
    step size and clipped to a fixed travel range. The reward is always the
    sum of the MTF (at ``mtf_target_freq``) over a 3x3 field grid in both
    azimuths (18 values). By default the observation is that same 18-vector;
    ``observation_mode="image"`` (or ``img_obs=True``) observes a simulated
    grayscale image of the reference target through the current lens instead.
    On reset every lens element is rigidly decentered/tilted for the episode
    and, unless ``randomize_start=False``, the sensor starts at a random pose.

    ``r`` is the sensor pose and ``r_optimal`` the pose maximizing the reward:
    exactly ``(0, 0, 0)`` with no defect (see ``reference_z_offsets_mm``),
    otherwise solved numerically on first access and cached for the episode.
    """

    metadata = {"render_modes": []}

    # z, rx, ry. x/y decenter is deliberately absent -- see module docstring.
    n_actions = 3
    # (front, back) surface index of each lens element. Both surfaces of an
    # element move together as one rigid body; index 0 is the object surface,
    # 4 is the stop, 7 the image plane.
    lens_elements = ((1, 2), (3, 4), (5, 6))
    sensor_surface_index = -1  # image plane

    # 3x3 field grid -> 9 observation values. Normalized field coordinates
    # are only valid within the unit circle (Hx^2 + Hy^2 <= 1); a plain
    # (-1, 0, 1) x (-1, 0, 1) grid puts the 4 corners at |H| = sqrt(2), i.e.
    # outside the lens's specified field of view, where MTF is ~0 always --
    # not because of any defect, the lens is simply never corrected there.
    # Scaling by 1/sqrt(2) keeps every point (including the corners) at
    # |H| <= 1.
    field_grid = (-1.0 / np.sqrt(2), 0.0, 1.0 / np.sqrt(2))
    mtf_wavelength = 0.587  # um
    mtf_num_rays = 32
    # Which azimuth(s) of the MTF are measured at each field point. FFTMTF returns a
    # (tangential, sagittal) pair per field, each with its own frequency axis (the working
    # F/# differs between them).
    #
    # Both, not just tangential as originally: measuring one azimuth breaks the x/y
    # symmetry that a rotationally symmetric lens on a symmetric field grid must have. On
    # an *undisturbed* lens, half the tilt range costs 30% of the tangential-only reward
    # about x but 78% about y (mirrored for sagittal-only); with both, 54% and 54%. The
    # cost of the asymmetry was not cosmetic: rx became a nearly free direction, so
    # r_optimal's rx component wandered over +-0.75 of the travel range across episodes
    # (std 0.45, against 0.17 for ry) and was unpredictable from the observation -- a
    # k-NN bound of -0.09 R^2, against +0.38 for ry. With both azimuths the two tilts
    # behave identically (r_optimal std 0.31 vs 0.31).
    mtf_azimuths = ("tangential", "sagittal")
    # lp/mm, interpolated per field (see _compute_obs). 80 lp/mm is too
    # demanding for this lens/defect magnitude -- MTF is near-zero almost
    # everywhere, giving a flat, uninformative reward. 30 lp/mm keeps
    # meaningful dynamic range (~0.1-4 sum) across the sensor travel range.
    mtf_target_freq = 30.0

    # Sensor zero point, as an offset from the Cooke triplet's nominal image plane, per
    # azimuth set -- the constant is a property of the *objective*, so it has to be keyed
    # by `mtf_azimuths` or "pose zero" silently stops being the undisturbed optimum (and
    # `pose_zero`, the reference policy the agents are measured against, stops meaning
    # what it says). The design's own image plane is NOT where this env's reward peaks:
    # maximizing the *sum* of the MTF at 30 lp/mm over a 3x3 field grid is a different
    # objective than the one the lens was designed against, and with field curvature
    # present, backing focus off trades the center against the corners in the sum's
    # favour. Offsetting the zero point by that amount is what makes pose (0, 0, 0) the
    # true optimum of an undisturbed lens -- physically, a factory focus calibration
    # against a good sample. Recompute any entry with `calibrate_reference_z_offset` if an
    # `mtf_*` setting or `field_grid` changes; tilt needs no calibration (0 by symmetry,
    # which is *why* `mtf_azimuths` has to be a symmetric set).
    reference_z_offsets_mm = {
        ("tangential", "sagittal"): -0.148391,  # 8.200 of 18 on the perfect lens
        ("tangential",): -0.150217,  # 4.034 of 9  (the historical default)
        ("sagittal",): -0.146422,  # 4.165 of 9
    }

    # Per-step travel scale, applied to the [-1, 1] action before clipping.
    # The reward signal in z lives within roughly +-0.6mm of the zero point
    # (beyond +-1mm the MTF is dead at ~0.3 of 18), so the range is sized to
    # that rather than to the sensor's mechanical travel -- a wider range would
    # be almost entirely a flat zero-reward zone. The tilt range is set by how
    # much tilt the defects actually call for: at +-1.5deg the optimum sat
    # exactly on the boundary in 2 of 6 sampled episodes (which wanted 1.9 and
    # 2.4deg), so +-2.5deg keeps it interior for the large majority. Step sizes
    # are then chosen so 50 steps out-travel the full range of every component,
    # which is what makes a random start correctable within max_steps.
    defocus_step_mm = 0.03
    tilt_step_deg = 0.12
    max_defocus_mm = 0.6
    max_tilt_deg = 2.5

    # Per-element episode-defect ranges sampled on reset. Errors from three
    # independent elements compound fast: at +-0.5mm/+-1.0deg the triplet is
    # destroyed, with almost nothing recoverable by repositioning. Measured at
    # the values below over 200 episodes (both MTF azimuths, so out of 18):
    # 3.3-6.6 at pose zero, +0.04 to +1.5 recoverable, i.e. degraded but
    # clearly still compensable. Worth knowing when reading r_optimal: the best
    # focus of a misaligned sample is consistently *behind* the calibrated zero
    # (z = +0.02 to +0.33mm, 5-95%, never below -0.01), so r_optimal is biased
    # in z rather than scattered around the origin; the tilt components are
    # centred (mean 0.006/0.009 of the range) but wide (std 0.31 both), and no
    # episode's optimum reached the tilt boundary.
    lens_decenter_range_mm = (-0.1, 0.1)
    lens_tilt_range_deg = (-0.2, 0.2)

    # r_optimal solver budget. Defocus dominates and is strongly multi-modal,
    # so a coarse 1-D scan over z picks the starting point (a local method
    # started at the origin readily stalls on a flat/zero shoulder), then
    # bounded Powell refines all 3 DOF. Powell needs no gradient and, unlike
    # Nelder-Mead, does not collapse when started at an all-zero vector.
    optimum_scan_points = 9
    optimum_max_evals = 150

    # Reference target for the image observation, and the physical scale needed to place a
    # pattern's spatial frequency.
    #
    # "siemens_6.png" is the original choice and is a poor instrument for reading a *local*
    # MTF off the render: a centred Siemens star is neither stationary (its local frequency
    # falls as 1/radius, so only one annulus sits in any given band) nor isotropic (the
    # local line orientation is set by the azimuth around the star's own centre, so a field
    # point sees one orientation, and which one depends on where it sits relative to the
    # pattern rather than to the optical axis). Reading *both* MTF azimuths at a field point
    # needs both orientations there.
    #
    # "noise_band" is the alternative: Gaussian noise band-limited to
    # `ref_pattern_band_lpmm`, which is stationary, isotropic and puts all of the pattern's
    # energy in the band the reward is scored at. Measured against the star by ridge
    # regression from per-block spectra to the sensor pose offset, leave-one-context-out:
    # mean R^2 0.385 vs 0.345 over 8 contexts and 0.304 vs 0.279 over 16, and -- the part
    # that matters for a 3-DOF controller -- a worst-DOF R^2 of 0.24 against 0.12. A real
    # but small effect, which is why the default is unchanged.
    ref_pattern = "siemens_6.png"
    ref_pattern_band_lpmm = (20.0, 40.0)
    ref_pattern_seed = 0
    # Field half-height in mm, i.e. half the physical extent the simulated image covers.
    # Measured by tracing the chief ray to the edge of the field; recompute with
    # `measure_field_half_height` if the lens or `field_grid` changes.
    field_half_height_mm = 18.295

    # image-observation settings (only used when img_obs=True); same fast
    # config validated offline (odd psf_grid_shape -- see field_grid
    # comment above for why that matters -- plus reduced num_rays/psf_size).
    #
    # Simulating directly at img_size looks artificially blurry: the PSF
    # kernel's pixel footprint doesn't shrink with the image array, so a
    # small simulation resolution makes it cover a disproportionate share
    # of the image. Simulate at img_sim_size, then Lanczos-downsample to
    # img_size for the actual observation.
    img_size = 400
    img_sim_size = 5000
    img_wavelength = 0.587
    img_psf_grid_shape = (3, 3)
    # The PSF array covers a FIXED physical extent (~2.9um per num_rays unit
    # for this lens), independent of psf_size -- it does not grow with the
    # actual defocus blur. At num_rays=16 that's only ~44um, but sensor
    # travel of a few tenths of a mm produces defocus blur circles of
    # hundreds of um: the rendered image looks artificially sharp because
    # the PSF window is simply too small to capture the true blur (the MTF
    # reward is unaffected -- it always uses its own num_rays=32 separately).
    # num_rays=128 (with psf_size=256 to keep the sampling ratio Q~2, see
    # a psf_size sweep) covers ~370um, enough for the
    # 0.1-0.5mm range where the reward signal actually varies.
    img_num_rays = 128
    img_psf_size = 256
    img_n_components = 3
    img_padding = 8

    # GPU is only a net win at img_sim_size roughly >=1000 -- below that the
    # many small sequential ray-trace/PSF calls are launch-overhead bound and
    # CPU wins (measured: 400px CPU=175ms vs GPU=676ms, but
    # 4096px CPU=11.5s vs GPU=0.74s). At the current defaults (img_sim_size
    # >= 1000) this always uses GPU when available.
    img_gpu_threshold = 1000

    def __init__(
        self,
        max_steps=50,
        img_obs=False,
        randomize_start=True,
        observation_mode=None,
        mtf_azimuths=None,
    ):
        super().__init__()
        self.max_steps = max_steps
        self.img_obs = img_obs
        self.randomize_start = randomize_start
        # Constructor argument rather than an attribute assigned afterwards: it sizes the
        # observation space, so it has to be known before the spaces are built.
        if mtf_azimuths is not None:
            self.mtf_azimuths = tuple(mtf_azimuths)
        key = tuple(self.mtf_azimuths)
        if key not in self.reference_z_offsets_mm:
            raise ValueError(
                f"no focus calibration for mtf_azimuths={key}; run "
                f"OptilandEnv.calibrate_reference_z_offset() for it and add the value to "
                f"reference_z_offsets_mm, or pose (0, 0, 0) will not be the undisturbed optimum"
            )
        self.reference_z_offset_mm = self.reference_z_offsets_mm[key]

        # "mtf"      -- the MTF values alone, `n_mtf` of them (the historical default)
        # "features" -- [pose(3)/limits, mtf(n_mtf)], the full vector state; 21-d with the
        #               default pair of azimuths, 12-d with tangential only
        # "image"    -- the simulated target image, (1, H, W) uint8
        # None keeps the old img_obs-driven behaviour, so existing callers are
        # unaffected. "features" exists so a model-free policy can be given the
        # same information the world model reads via state_vector: the MTF
        # alone omits the sensor pose, i.e. the very thing being controlled,
        # which would make that comparison a partial-observability handicap
        # rather than a planning-vs-policy one. "state" is kept as a silent
        # legacy alias so stored run configs keep instantiating.
        if observation_mode is None:
            observation_mode = "image" if img_obs else "mtf"
        self.observation_mode = {"state": "features"}.get(
            str(observation_mode), str(observation_mode)
        )
        if self.observation_mode not in ("mtf", "features", "image"):
            raise ValueError(
                f"observation_mode must be 'mtf', 'features' or 'image', got {observation_mode!r}"
            )
        self.img_obs = self.observation_mode == "image"

        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(self.n_actions,), dtype=np.float32)
        if self.observation_mode == "image":
            # (C, H, W) like beam_alignment's image mode, so the image encoders see
            # one layout across envs
            self.observation_space = gym.spaces.Box(
                0, 255, shape=(1, self.img_size, self.img_size), dtype=np.uint8
            )
        elif self.observation_mode == "features":
            self.observation_space = gym.spaces.Box(
                -np.inf, np.inf, shape=(self.n_actions + self.n_mtf,), dtype=np.float32
            )
        else:
            self.observation_space = gym.spaces.Box(0.0, 1.0, shape=(self.n_mtf,), dtype=np.float32)

        self.lens = None
        self.lens_gpu = None  # only set when img_obs uses the GPU path
        self.sensor_pose = np.zeros(self.n_actions)  # z, rx, ry
        self._last_mtf = None  # cached by _compute_obs_and_reward for state_vector
        self._sensor_nominal_z = 0.0
        self._sensor_nominal_z_gpu = 0.0
        # (n_elements, 4) rows of (decenter_x_mm, decenter_y_mm, tilt_x_rad,
        # tilt_y_rad), resampled every reset.
        self._defects = np.zeros((len(self.lens_elements), 4))
        self._r_optimal = None
        self.n_steps = 0
        self.info = {}
        self._source_image = None

    @property
    def n_mtf(self):
        """Number of MTF values in an observation: field points x azimuths."""
        return len(self.field_grid) ** 2 * len(self.mtf_azimuths)

    @property
    def pose_step(self):
        """Per-step increment of each pose component, in its own unit."""
        return np.array([self.defocus_step_mm] + [np.radians(self.tilt_step_deg)] * 2)

    @property
    def pose_limit(self):
        """Travel range of each pose component, in its own unit."""
        return np.array([self.max_defocus_mm] + [np.radians(self.max_tilt_deg)] * 2)

    @property
    def r(self):
        """Current sensor pose ``[z, rx, ry]`` (the controllable DOF)."""
        return self.sensor_pose.copy()

    @property
    def r_optimal(self):
        """Reward-maximizing sensor pose for this episode's lens defect.

        Zeros for an undisturbed lens; otherwise ``argmax_pose sum(MTF)`` solved
        numerically on first access and cached (up to ``optimum_max_evals`` MTF
        evaluations, ~0.16 s each). A strong local optimum, not a certified
        global one: the landscape is multi-modal in defocus.
        """
        if self._r_optimal is None:
            self._r_optimal = self._cached_optimal_pose()
        return self._r_optimal.copy()

    def clamp_action(self, action):
        """Shrink ``action`` so the pose lands inside the travel range without clipping,
        keeping every stored transition exactly reversible, ``(o_{t+1}, -a_t) -> o_t``,
        as the offline collector's anchored mode requires."""
        room_lo = (-self.pose_limit - self.sensor_pose) / self.pose_step
        room_hi = (self.pose_limit - self.sensor_pose) / self.pose_step
        return np.clip(np.asarray(action, dtype=np.float64), room_lo, room_hi).astype(np.float32)

    def move_to_optimum(self):
        """Place the sensor at this episode's ``r_optimal``; return the fresh obs.

        For the offline collector's anchored episodes; call right after ``reset``.
        The stored reversal is exact as long as the walk stays inside the travel
        limits, since the pose is additive in the action.
        """
        self.sensor_pose = np.clip(self.r_optimal, -self.pose_limit, self.pose_limit)
        self._apply_sensor_pose()
        obs, reward = self._compute_obs_and_reward()
        self.info["mtf_sum"] = reward
        self.info["metric"] = float(self.mtf_max_sum - reward)
        return obs

    def compute_objective(self):
        """O(x) = -sum(MTF), the level the reward is the negative of
        (``reward == -compute_objective()``), which the offline collector needs
        per frame to store anchored walks reversed."""
        if "mtf_sum" not in self.info:  # before the first reset/step
            return -float(self._compute_obs_and_reward()[1])
        return -float(self.info["mtf_sum"])  # cached by the last reset/step: no re-render

    def get_position_diff_to_optimum(self):
        return self.r_optimal - self.r

    def compute_distance(self):
        """Distance to the optimal pose, with each component normalized by its
        own travel range (mm and rad are not comparable raw)."""
        return float(np.linalg.norm(self.get_position_diff_to_optimum() / self.pose_limit))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.n_steps = 0
        self._r_optimal = None

        # options can pin the episode for reproducible testing:
        #   env.reset(options={"lens_decenter_mm": 0.05, "lens_tilt_deg": 0.1})
        # broadcasts those values to every element/axis, and
        #   env.reset(options={"defects": np.zeros((3, 4))})
        # sets the (n_elements, 4) table directly -- all-zero gives the
        # undisturbed lens, for which r_optimal is (0, 0, 0).
        # "sensor_pose" pins the start pose regardless of randomize_start.
        options = options or {}
        self._defects = self._sample_defects(options)

        # self.lens (MTF/reward) always stays on numpy: MTF is 9 small,
        # sequential ray-trace/PSF calls, and GPU is *slower* than CPU for
        # that (measured: 400px CPU=175ms vs GPU=676ms). Only the image
        # simulation -- one big convolution over img_sim_size pixels --
        # benefits from GPU, so it gets its own lens copy on its own backend.
        be.set_backend("numpy")
        self.lens = CookeTriplet()
        self._sensor_nominal_z = self._nominal_z(self.lens)
        self._apply_lens_defects(self.lens)

        use_gpu = (
            self.img_obs
            and self.img_sim_size >= self.img_gpu_threshold
            and torch.cuda.is_available()
        )
        self.lens_gpu = None
        if use_gpu:
            be.set_backend("torch")
            be.set_device("cuda")
            self.lens_gpu = CookeTriplet()
            self._sensor_nominal_z_gpu = self._nominal_z(self.lens_gpu)
            self._apply_lens_defects(self.lens_gpu)
            be.set_backend("numpy")  # restore default for MTF/other code

        start = options.get("sensor_pose")
        if start is not None:
            self.sensor_pose = np.clip(
                np.asarray(start, dtype=np.float64), -self.pose_limit, self.pose_limit
            )
        elif self.randomize_start:
            self.sensor_pose = self.np_random.uniform(-self.pose_limit, self.pose_limit)
        else:
            self.sensor_pose = np.zeros(self.n_actions)

        self.info = {
            "lens_decenter_mm": self._defects[:, :2].copy(),
            "lens_tilt_deg": np.degrees(self._defects[:, 2:]),
        }
        self._apply_sensor_pose()
        obs, reward = self._compute_obs_and_reward()
        self.info["mtf_sum"] = reward
        # metric: positive, lower-is-better shortfall from the best possible sum
        self.info["metric"] = float(self.mtf_max_sum - reward)
        return obs, dict(self.info)

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        limit = self.pose_limit
        self.sensor_pose = np.clip(self.sensor_pose + action * self.pose_step, -limit, limit)
        self._apply_sensor_pose()

        self.n_steps += 1
        obs, reward = self._compute_obs_and_reward()
        self.info["mtf_sum"] = reward
        self.info["metric"] = float(self.mtf_max_sum - reward)

        terminated = False
        truncated = self.n_steps >= self.max_steps
        return obs, reward, terminated, truncated, dict(self.info)

    def render(self):
        return None

    def _sample_defects(self, options):
        if options.get("defects") is not None:
            defects = np.asarray(options["defects"], dtype=np.float64)
            if defects.shape != (len(self.lens_elements), 4):
                raise ValueError(
                    f"defects must have shape ({len(self.lens_elements)}, 4), got {defects.shape}"
                )
            return defects

        n = len(self.lens_elements)
        decenter = options.get("lens_decenter_mm")
        if decenter is None:
            decenter = self.np_random.uniform(*self.lens_decenter_range_mm, size=(n, 2))
        else:
            decenter = np.broadcast_to(decenter, (n, 2))
        tilt_deg = options.get("lens_tilt_deg")
        if tilt_deg is None:
            tilt_deg = self.np_random.uniform(*self.lens_tilt_range_deg, size=(n, 2))
        else:
            tilt_deg = np.broadcast_to(tilt_deg, (n, 2))
        return np.hstack([decenter, np.radians(tilt_deg)]).astype(np.float64)

    def _nominal_z(self, lens):
        return float(be.to_numpy(lens.surfaces[self.sensor_surface_index].geometry.cs.z))

    def _apply_lens_defects(self, lens):
        """Rigidly decenter/tilt each element on ``lens`` (assumed nominal).

        Tilt is about the element's front vertex (the CODE V / Zemax convention);
        optiland rotates each surface about its own origin, so the back surface
        gets the rotated thickness offset applied explicitly.
        """
        for (front, back), (dx, dy, tx, ty) in zip(self.lens_elements, self._defects):
            thickness = float(
                be.to_numpy(lens.surfaces[back].geometry.cs.z)
                - be.to_numpy(lens.surfaces[front].geometry.cs.z)
            )
            front_z = float(be.to_numpy(lens.surfaces[front].geometry.cs.z))
            # R @ (0, 0, thickness) for optiland's R = Rz @ Ry @ Rx with rz=0.
            offset = thickness * np.array(
                [
                    np.sin(ty) * np.cos(tx),
                    -np.sin(tx),
                    np.cos(ty) * np.cos(tx),
                ]
            )
            for surface, (ox, oy, oz) in (
                (front, (0.0, 0.0, 0.0)),
                (back, offset),
            ):
                cs = lens.surfaces[surface].geometry.cs
                cs.x = dx + ox
                cs.y = dy + oy
                cs.z = front_z + oz
                cs.rx = tx
                cs.ry = ty

    def _apply_sensor_pose(self):
        be.set_backend("numpy")
        self._set_sensor_pose(self.lens, self._sensor_nominal_z, self.sensor_pose)
        if self.lens_gpu is not None:
            be.set_backend("torch")
            be.set_device("cuda")
            self._set_sensor_pose(self.lens_gpu, self._sensor_nominal_z_gpu, self.sensor_pose)
            be.set_backend("numpy")

    def _set_sensor_pose(self, lens, nominal_z, pose):
        geometry = lens.surfaces[self.sensor_surface_index].geometry
        z, rx, ry = pose
        geometry.cs.z = nominal_z + self.reference_z_offset_mm + z
        geometry.cs.rx = rx
        geometry.cs.ry = ry

    def state_vector(self):
        """The ``[pose(3), mtf(n_mtf)]`` vector state, 21-d with both azimuths.

        Pose normalized by its travel range so both blocks are O(1); the MTF is
        the one cached by the last ``_compute_obs_and_reward``. Both
        ``observation_mode='features'`` and the world model use this definition.
        """
        if self._last_mtf is None:
            self._last_mtf = self._compute_mtf()
        pose = np.asarray(self.sensor_pose, dtype=np.float32) / np.asarray(
            self.pose_limit, dtype=np.float32
        )
        return np.concatenate([pose, self._last_mtf]).astype(np.float32)

    def _compute_obs_and_reward(self):
        """Reward always comes from the MTF, whatever the observation is -- the
        image/state is only ever the observation, never what's being optimized."""
        mtf_values = self._compute_mtf()
        self._last_mtf = mtf_values
        reward = float(mtf_values.sum())
        if self.observation_mode == "image":
            obs = self._compute_image_obs()
        elif self.observation_mode == "features":
            obs = self.state_vector()
        else:
            obs = mtf_values
        return obs, reward

    def _compute_mtf(self):
        be.set_backend("numpy")  # self.lens is always numpy-backed
        fields = [(x, y) for x in self.field_grid for y in self.field_grid]
        mtf = FFTMTF(
            self.lens,
            fields=fields,
            wavelength=self.mtf_wavelength,
            num_rays=self.mtf_num_rays,
        )
        # The frequency axis differs per field *and* per azimuth (the working F/# depends
        # on the chief-ray angle and on the azimuth), so the same array index is a
        # different physical frequency each time -- interpolate every curve onto
        # mtf_target_freq instead of indexing, so all values refer to the same lp/mm.
        # Azimuths are concatenated in the order of `mtf_azimuths`, field-major within
        # each: [tangential(9), sagittal(9)] for the default pair.
        axes = {"tangential": (0, mtf.freq_tang), "sagittal": (1, mtf.freq_sag)}
        values = []
        for azimuth in self.mtf_azimuths:
            index, freqs = axes[azimuth]
            values += [
                float(np.interp(self.mtf_target_freq, be.to_numpy(freq), be.to_numpy(curve[index])))
                for curve, freq in zip(mtf.mtf, freqs)
            ]
        return np.clip(np.array(values, dtype=np.float32), 0.0, 1.0)

    def _reward_at(self, pose):
        """Reward for an arbitrary pose, bypassing the GPU lens (the MTF only
        ever uses the numpy one). Leaves the sensor at ``pose``."""
        self._set_sensor_pose(self.lens, self._sensor_nominal_z, pose)
        return float(self._compute_mtf().sum())

    def _optimum_cache_key(self):
        """Everything ``r_optimal`` depends on (defect table, objective and solver
        settings) as one hash, stable across processes without the episode's seed."""
        payload = json.dumps(
            {
                "defects": np.asarray(self._defects).round(12).tolist(),
                "azimuths": list(self.mtf_azimuths),
                "freq": float(self.mtf_target_freq),
                "field_grid": [float(f) for f in self.field_grid],
                "num_rays": int(self.mtf_num_rays),
                "wavelength": float(self.mtf_wavelength),
                "z_offset": float(self.reference_z_offset_mm),
                "limits": [float(x) for x in self.pose_limit],
                "scan": int(self.optimum_scan_points),
                "evals": int(self.optimum_max_evals),
                "lens": type(self.lens).__name__,
            },
            sort_keys=True,
        )
        return hashlib.sha1(payload.encode()).hexdigest()[:24]

    def _cached_optimal_pose(self):
        """``_solve_optimal_pose`` memoized on disk (see ``optimum_cache_dir``): the
        search costs ~28 s and the same contexts recur across collection and
        evaluation. Set ``OPTILAND_OPTIMUM_CACHE=""`` to switch it off."""
        root = self.optimum_cache_dir()
        if root is None:
            return self._solve_optimal_pose()
        path = root / f"{self._optimum_cache_key()}.npy"
        if path.exists():
            try:
                return np.load(path)
            except (OSError, ValueError):
                pass  # truncated by a crash mid-write; just solve again
        pose = self._solve_optimal_pose()
        try:
            root.mkdir(parents=True, exist_ok=True)
            # keep the .npy suffix: np.save appends it otherwise, and os.replace would
            # then have nothing to move
            tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npy")
            np.save(tmp, pose)
            os.replace(tmp, path)  # atomic, so concurrent workers cannot read a partial file
        except OSError as err:
            # Not fatal, but not silent either: a cache that never writes costs 28 s per
            # episode and is otherwise invisible (it was, twice).
            global _OPTIMUM_CACHE_WARNED
            if not _OPTIMUM_CACHE_WARNED:
                _OPTIMUM_CACHE_WARNED = True
                print(
                    f"optiland: cannot write the optimum cache in {root} ({err}); "
                    f"every episode will re-solve r_optimal"
                )
        return pose

    @classmethod
    def optimum_cache_dir(cls):
        """Where solved optima are memoized; ``None`` disables the cache."""
        override = os.environ.get("OPTILAND_OPTIMUM_CACHE")
        if override is not None:
            return Path(override) if override else None
        # First *writable* candidate: on a shared machine $WORKING_DIR may belong to another
        # user, and a cache that silently never writes is worse than a repo-local one -- it
        # costs 28 s per episode, invisibly.
        repo = Path(__file__).resolve().parents[2]
        for base in (
            Path(os.environ.get("WORKING_DIR", repo / "outputs")) / "positioning_wms",
            repo / "outputs" / "positioning_wms",
        ):
            root = base / "optiland_optima"
            try:
                root.mkdir(parents=True, exist_ok=True)
                probe = root / ".writable"
                probe.touch()
                probe.unlink()
                return root
            except OSError:
                continue
        return None

    def _solve_optimal_pose(self):
        """Numerically maximize the reward over the sensor pose; the undisturbed
        lens is short-circuited to the origin (tilt by symmetry, focus by the
        ``reference_z_offset_mm`` calibration)."""
        if not self._defects.any():
            return np.zeros(self.n_actions)

        saved_pose = self.sensor_pose.copy()
        limit = self.pose_limit
        try:
            scan = np.linspace(-limit[0], limit[0], self.optimum_scan_points)
            starts = [np.array([z, 0.0, 0.0]) for z in scan]
            best_start = starts[int(np.argmax([self._reward_at(p) for p in starts]))]
            result = minimize(
                lambda pose: -self._reward_at(pose),
                best_start,
                method="Powell",
                bounds=list(zip(-limit, limit)),
                options={
                    "xtol": 1e-3,
                    "ftol": 1e-4,
                    "maxfev": self.optimum_max_evals,
                },
            )
            # Powell can return a point worse than its start when the budget
            # runs out mid-direction-set; keep whichever actually scored best.
            if -result.fun >= self._reward_at(best_start):
                return np.clip(result.x, -limit, limit)
            return best_start
        finally:
            self.sensor_pose = saved_pose
            self._apply_sensor_pose()

    def axial_image_offset(self):
        """Where the axial chief ray lands on the image plane, in mm ``(x, y)``:
        zero for an undisturbed lens, the part of the alignment problem the MTF
        reward is blind to. Diagnostic only."""
        be.set_backend("numpy")
        self.lens.trace_generic(Hx=0.0, Hy=0.0, Px=0.0, Py=0.0, wavelength=self.mtf_wavelength)
        surfaces = self.lens.surfaces
        return np.array(
            [
                float(be.to_numpy(surfaces.x)[-1, 0]),
                float(be.to_numpy(surfaces.y)[-1, 0]),
            ]
        )

    @classmethod
    def calibrate_reference_z_offset(cls, bracket=(-0.3, 0.0)):
        """Recompute the focus offset for the current ``mtf_*``/``field_grid`` settings.

        Returns the offset in mm without assigning it; put it into
        ``reference_z_offsets_mm`` under the azimuth set it was measured for.
        """
        env = cls()
        env.reset(options={"defects": np.zeros((len(cls.lens_elements), 4))})
        # Measure from the *uncalibrated* plane: zero the offset on this instance (it is set
        # per instance from reference_z_offsets_mm, keyed by mtf_azimuths).
        env.reference_z_offset_mm = 0.0
        # 1-D in z only: tilt is 0 by symmetry for a rotationally symmetric
        # lens on a symmetric field grid.
        result = minimize(
            lambda z: -env._reward_at(np.array([z[0], 0.0, 0.0])),
            np.array([float(np.mean(bracket))]),
            method="Powell",
            bounds=[bracket],
            options={"xtol": 1e-5, "ftol": 1e-6},
        )
        return float(result.x[0])

    # -- planner / evaluation interface (shared with CheetahEnv) ------------ #

    objective = "maximize_sum"  # no target vector; maximize the predicted MTF sum
    target = None
    metric_name = "mtf_shortfall"
    sigma_dims = ()

    @property
    def mtf_max_sum(self):
        """Upper bound on the reward (each of the ``n_mtf`` values is in [0, 1]), the
        basis of the lower-is-better ``info["metric"]``."""
        return float(self.n_mtf)

    @property
    def goal_dims(self):
        """Indices of the MTF block inside the state vector."""
        return list(range(self.n_actions, self.n_actions + self.n_mtf))

    @property
    def metric(self):
        """MTF shortfall (lower is better, strictly positive -- the rollout
        abort rule is a ratio against the best-so-far)."""
        mtf = self.state_vector()[self.n_actions :]
        return float(self.mtf_max_sum - mtf.sum())

    def physical(self, metric):
        """Interpretable renaming of ``metric``, as {name: value}, for logging."""
        return {"mtf_shortfall": float(metric), "mtf_sum": float(self.mtf_max_sum - metric)}

    def reference_metrics(self):
        """Reference policies for the CURRENT episode, as {name: metric}: "pose_zero"
        drives to the calibrated nominal pose and stops, a strong policy and the bar
        to clear. Leaves the env untouched."""
        refs = {"no_action": float(self.metric)}
        saved = self.sensor_pose.copy()
        try:
            at_zero = self._reward_at(np.zeros(self.n_actions))
            refs["pose_zero"] = float(self.mtf_max_sum - at_zero)
        finally:
            self.sensor_pose = saved
            self._apply_sensor_pose()
        return refs

    def termination_fn(self, obs):
        """Which predicted next states are terminal, for model rollouts.

        Exact: ``step`` always returns ``terminated=False`` here.
        """
        return np.zeros(len(np.asarray(obs)), dtype=bool)

    def reward_fn(self, obs, next_obs):
        """The env reward exactly, batched: the MTF sum read off the next state
        vector. ``obs`` is unused: this reward has no potential term."""
        return np.asarray(next_obs, dtype=np.float64)[:, self.n_actions :].sum(axis=1)

    @property
    def sim_pixel_um(self):
        """Physical size of one pixel of the *simulated* image, in micrometres."""
        return 2e3 * self.field_half_height_mm / self.img_sim_size

    def measure_field_half_height(self):
        """Trace the chief ray to the edge of the field; returns mm. See `field_half_height_mm`."""
        be.set_backend("numpy")
        self.lens.trace_generic(Hx=0.0, Hy=1.0, Px=0.0, Py=0.0, wavelength=self.mtf_wavelength)
        return float(np.abs(be.to_numpy(self.lens.surfaces.y)[-1, 0]))

    def _make_source_image(self):
        """The reference target, as a float32 array in [0, 255] at `img_sim_size`."""
        size = self.img_sim_size
        if self.ref_pattern.endswith(".png"):
            path = os.path.join(
                str(files("positioning_wms")), "data", "ref_patterns", self.ref_pattern
            )
            return np.array(Image.open(path).resize((size, size))).astype(np.float32)
        if self.ref_pattern != "noise_band":
            raise ValueError(
                f"unknown ref_pattern {self.ref_pattern!r}; expected a .png in "
                f"positioning_wms/data/ref_patterns or 'noise_band'"
            )
        # Generated rather than stored: a noise field at this resolution is ~17 M pixels of
        # incompressible bytes, and a seed reproduces it exactly.
        lo, hi = self.ref_pattern_band_lpmm
        f = np.fft.fftfreq(size)[:, None] ** 2 + np.fft.fftfreq(size)[None, :] ** 2
        lpmm = np.sqrt(f) * 1e3 / self.sim_pixel_um / 2  # cycles/px -> lp/mm
        band = ((lpmm > lo) & (lpmm < hi)).astype(np.float32)
        rng = np.random.default_rng(self.ref_pattern_seed)
        img = np.fft.ifft2(np.fft.fft2(rng.normal(size=(size, size))) * band).real
        img = img / (img.std() + 1e-12)
        return np.clip(127.5 + 60.0 * img, 0.0, 255.0).astype(np.float32)

    def _compute_image_obs(self):
        if self._source_image is None:
            self._source_image = self._make_source_image()

        if self.lens_gpu is not None:
            be.set_backend("torch")
            be.set_device("cuda")
            lens = self.lens_gpu
        else:
            be.set_backend("numpy")
            lens = self.lens

        engine = ImageSimulationEngine(
            lens,
            config={
                "wavelengths": [self.img_wavelength],
                "psf_grid_shape": self.img_psf_grid_shape,
                "num_rays": self.img_num_rays,
                "psf_size": self.img_psf_size,
                "n_components": self.img_n_components,
                "padding": self.img_padding,
            },
        )
        out = engine.run(source_image=self._source_image)
        image = be.to_numpy(out)[0, 0].astype(np.float32)
        be.set_backend("numpy")  # restore default (self.lens is numpy-backed)

        image = np.array(
            Image.fromarray(image, mode="F").resize((self.img_size, self.img_size), Image.LANCZOS)
        )
        return np.clip(image, 0, 255).astype(np.uint8)[None]  # (1, H, W)
