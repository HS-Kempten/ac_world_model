"""ARES accelerator beam-tuning environment.

Simplified port of the ARES Experimental Area (EA) transverse beam-tuning task
of Kaiser, Stein & Eichler, "Learning-based Optimisation of Particle
Accelerators under Partial Observability without Real-World Training" (ICML
2022, PMLR v162), simulated with the differentiable ``cheetah`` beam-dynamics
library (https://github.com/desy-ml/cheetah). The agent controls three
quadrupole magnets and two steering correctors along a short beamline (Q1 ->
Q2 -> vertical corrector -> Q3 -> horizontal corrector -> diagnostic screen)
to focus and center the incoming beam on the screen. ``r`` is the measured
beam ``(mu_x, sigma_x, mu_y, sigma_y)`` and ``r_optimal`` the target beam.
"""

import cheetah as ch
import gymnasium as gym
import numpy as np
import torch
from cheetah import ParameterBeam


class CheetahEnv(gym.Env):
    """ARES EA beam-tuning environment.

    Domain randomisation is three flags: ``randomize_incoming`` (random
    incoming beam, default on), ``randomize_target`` (random vs. fixed
    centred/focused target, default off) and ``randomize_start`` (random vs.
    fixed initial magnet settings, default on; ``start_spread`` narrows it).
    Reward: ``-O(x)`` with ``O(x) = ln(sum_p w_p |beam_p - target_p|)``, the
    paper's log-weighted L1 beam error (see ``compute_objective``).
    """

    metadata = {"render_modes": ["rgb_array"]}

    QUAD_LENGTH = 0.122
    CORRECTOR_LENGTH = 0.02
    DRIFTS = (0.428, 0.204, 0.204, 0.179, 0.45)

    def __init__(
        self,
        resolution=64,
        pixel_size=6.5e-5,
        max_steps=50,
        target_beam=(0.0, 2.0e-4, 0.0, 2.0e-4),
        beam_param_weights=(1.0, 1.0, 2.0, 2.0),
        randomize_incoming=True,
        randomize_target=False,
        randomize_start=True,
        start_spread=None,
        observation_mode="image",
        beam_scale=1000.0,
        frozen_actuator=None,
    ):
        super().__init__()
        self.resolution = int(resolution)
        self.pixel_size = float(pixel_size)
        self.max_steps = int(max_steps)
        self.target_beam = np.asarray(target_beam, dtype=np.float64)
        self.weights = np.asarray(beam_param_weights, dtype=np.float64)
        self.randomize_incoming = bool(randomize_incoming)
        self.randomize_target = bool(randomize_target)
        self.randomize_start = bool(randomize_start)
        self.start_spread = None if start_spread is None else float(start_spread)

        # magnet limits: 3 quadrupole strengths [1/m^2], 2 corrector angles [rad]
        quad_k_limit = 30.0
        corrector_angle_limit = 1.0e-3
        self._actuator_limits = np.array(
            [
                quad_k_limit,
                quad_k_limit,
                corrector_angle_limit,
                quad_k_limit,
                corrector_angle_limit,
            ],
            dtype=np.float64,
        )
        self._delta_scale = np.array([6.0, 6.0, 2.0e-4, 6.0, 2.0e-4], dtype=np.float64)
        self.initial_actuators = np.array([10.0, -10.0, 0.0, 10.0, 0.0], dtype=np.float64)

        # "features" is the canonical name of the vector mode; "state" is kept
        # as a silent alias so stored run configs (.hydra) keep instantiating.
        # "beam_only" is the beam block of the vector state alone -- the exact
        # 4 values the screen image is rendered from (the marginals stay
        # Gaussian along this beamline, so the image carries nothing beyond
        # them). It exists as the control for image-vs-vector comparisons:
        # beam_only against image isolates the vision encoder, features
        # against beam_only isolates the missing magnet block.
        self.observation_mode = {"state": "features"}.get(str(observation_mode), str(observation_mode))
        if self.observation_mode not in ("image", "features", "beam_only"):
            raise ValueError(f"observation_mode must be 'image', 'features' or 'beam_only', got {observation_mode!r}")
        self.beam_scale = float(beam_scale)
        if self.observation_mode == "features":
            n_state = len(self._actuator_limits) + len(self.target_beam)
            self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(n_state,), dtype=np.float32)
        elif self.observation_mode == "beam_only":
            self.observation_space = gym.spaces.Box(
                low=-np.inf, high=np.inf, shape=(len(self.target_beam),), dtype=np.float32
            )
        else:
            self.observation_space = gym.spaces.Box(
                low=0, high=255, shape=(1, self.resolution, self.resolution), dtype=np.uint8
            )
        # frozen_actuator: index of one actuator the agent does NOT control.
        # Its value is pinned per episode to a random point on the 5-magnet
        # solution manifold (see reset), so the target stays exactly reachable
        # with the remaining four -- 4 knobs for 4 beam targets makes the
        # optimum a point instead of a 1-d line. Freeze a quadrupole (0, 1 or
        # 3); freezing a corrector would lose a centroid degree of freedom.
        self.frozen_actuator = None if frozen_actuator is None else int(frozen_actuator)
        self._free = np.arange(5) if self.frozen_actuator is None else np.delete(np.arange(5), self.frozen_actuator)
        self._optimal_actuators = self.initial_actuators.copy()
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(len(self._free),), dtype=np.float32)

        self._build_segment()
        self._actuators = self.initial_actuators.copy()
        self._incoming = self._sample_incoming_beam()
        self._elapsed_steps = 0
        self.r = np.zeros(4, dtype=np.float64)
        self.r_optimal = self.target_beam.copy()

    def _build_segment(self):
        def _t(value):
            return torch.tensor(value)

        d = self.DRIFTS
        self.segment = ch.Segment(
            elements=[
                ch.Quadrupole(length=_t(self.QUAD_LENGTH), k1=_t(0.0), name="Q1"),
                ch.Drift(length=_t(d[0])),
                ch.Quadrupole(length=_t(self.QUAD_LENGTH), k1=_t(0.0), name="Q2"),
                ch.Drift(length=_t(d[1])),
                ch.VerticalCorrector(length=_t(self.CORRECTOR_LENGTH), angle=_t(0.0), name="CV"),
                ch.Drift(length=_t(d[2])),
                ch.Quadrupole(length=_t(self.QUAD_LENGTH), k1=_t(0.0), name="Q3"),
                ch.Drift(length=_t(d[3])),
                ch.HorizontalCorrector(length=_t(self.CORRECTOR_LENGTH), angle=_t(0.0), name="CH"),
                ch.Drift(length=_t(d[4])),
                ch.Screen(
                    resolution=(self.resolution, self.resolution),
                    pixel_size=torch.tensor([self.pixel_size, self.pixel_size]),
                    is_active=True,
                    name="screen",
                ),
            ]
        )

    def _sample_incoming_beam(self):
        rng = self.np_random if hasattr(self, "np_random") else np.random.default_rng()
        if self.randomize_incoming:
            mu_x = float(rng.uniform(-5.0e-4, 5.0e-4))
            mu_y = float(rng.uniform(-5.0e-4, 5.0e-4))
            sigma_x = float(rng.uniform(1.0e-4, 3.0e-4))
            sigma_y = float(rng.uniform(1.0e-4, 3.0e-4))
        else:
            mu_x, mu_y, sigma_x, sigma_y = 0.0, 0.0, 3.0e-4, 3.0e-4
        return ParameterBeam.from_parameters(
            mu_x=torch.tensor(mu_x),
            mu_y=torch.tensor(mu_y),
            sigma_x=torch.tensor(sigma_x),
            sigma_y=torch.tensor(sigma_y),
            energy=torch.tensor(1.07e8),
        )

    def _sample_target(self):
        rng = self.np_random
        return np.array(
            [
                rng.uniform(-2.0e-3, 2.0e-3),
                rng.uniform(0.0, 2.0e-3),
                rng.uniform(-2.0e-3, 2.0e-3),
                rng.uniform(0.0, 2.0e-3),
            ],
            dtype=np.float64,
        )

    def _sample_start(self):
        """Random initial magnet/corrector setting: uniform over the whole actuator
        range for ``start_spread=None``, else within +-spread x range around
        ``initial_actuators``."""
        rng = self.np_random
        if self.start_spread is None:
            return rng.uniform(-self._actuator_limits, self._actuator_limits)
        half = self.start_spread * self._actuator_limits
        return np.clip(
            self.initial_actuators + rng.uniform(-half, half),
            -self._actuator_limits,
            self._actuator_limits,
        )

    def _set_actuators(self):
        def _t(value):
            return torch.tensor(float(value), dtype=torch.float32)

        self.segment.Q1.k1 = _t(self._actuators[0])
        self.segment.Q2.k1 = _t(self._actuators[1])
        self.segment.CV.angle = _t(self._actuators[2])
        self.segment.Q3.k1 = _t(self._actuators[3])
        self.segment.CH.angle = _t(self._actuators[4])

    @torch.no_grad()
    def _track(self):
        self._set_actuators()
        outgoing = self.segment.track(self._incoming)
        self.r = np.array(
            [
                float(outgoing.mu_x),
                float(outgoing.sigma_x),
                float(outgoing.mu_y),
                float(outgoing.sigma_y),
            ],
            dtype=np.float64,
        )

    def state_vector(self, beam_scale=None):
        """The 9-d ``[magnets(5), beam(4)]`` vector state: magnets normalized by
        their limits, beam multiplied by ``beam_scale`` (beam sizes are ~1e-4 m).
        Both ``observation_mode='features'`` and the world model use it."""
        scale = self.beam_scale if beam_scale is None else float(beam_scale)
        magnets = np.asarray(self._actuators, dtype=np.float32) / np.asarray(self._actuator_limits, dtype=np.float32)
        return np.concatenate([magnets, np.asarray(self.r, dtype=np.float32) * scale]).astype(np.float32)

    def _obs(self):
        if self.observation_mode == "features":
            return self.state_vector()
        if self.observation_mode == "beam_only":
            # exactly the beam block of state_vector, so the features/beam_only
            # comparison changes only what is REMOVED, never how it is scaled
            return (np.asarray(self.r, dtype=np.float32) * self.beam_scale).astype(np.float32)
        return self._screen_image()

    def _screen_image(self):
        reading = self.segment.screen.reading.detach().cpu().numpy().astype(np.float32)
        peak = float(reading.max())
        reading = reading / peak if peak > 1e-12 else np.zeros_like(reading)
        image = np.clip(reading * 255.0, 0.0, 255.0).astype(np.uint8)
        return image[None, :, :]

    def move_to_optimum(self, x0=None, restarts=2, rng=None):
        """Set the magnets so the beam sits on the target; return the fresh obs.
        Jumps to the optimum stored by ``reset`` when ``frozen_actuator`` is set,
        otherwise inverts the optics via ``_solve_optimum``."""
        if self.frozen_actuator is not None:
            self._actuators = self._optimal_actuators.copy()
        else:
            self._actuators = self._solve_optimum(x0=x0, restarts=restarts, rng=rng)
        self._track()
        return self._obs()

    def _solve_optimum(self, x0=None, restarts=2, rng=None):
        """Invert the optics numerically; returns the actuator solution.

        4 targets for 5 magnets is under-determined, so a tiny pull towards
        ``x0`` (default: the nominal setting) picks one point of the solution
        manifold. Leaves ``self._actuators`` at the solution. ``diff_step`` is
        explicit because float32 actuators underflow the default step for the
        1e-3-scale corrector angles.
        """
        from scipy.optimize import least_squares

        lim, w = self._actuator_limits, np.sqrt(self.weights)
        anchor = self.initial_actuators if x0 is None else np.asarray(x0, dtype=np.float64)
        rng = rng or np.random.default_rng(0)

        def res(x):
            self._actuators = np.clip(x, -lim, lim)
            self._track()
            return np.concatenate([w * (self.r - self.r_optimal), 1e-6 * (x - anchor) / lim])

        best, bx = np.inf, anchor
        for i in range(restarts):
            start = anchor if i == 0 else np.clip(anchor + rng.normal(0, 0.3, lim.shape[0]) * lim, -lim, lim)
            out = least_squares(
                res,
                start,
                method="lm",
                xtol=1e-14,
                ftol=1e-14,
                x_scale=lim,
                diff_step=1e-4,
                max_nfev=2000,
            )
            err = float(np.abs(out.fun[: len(self.r)]).sum())
            if err < best:
                best, bx = err, out.x
            if best < 1e-9:
                break
        self._actuators = np.clip(bx, -lim, lim)
        return self._actuators.copy()

    # The fixed machine setting a beam-agnostic operator would leave the magnets at:
    # argmin_m E_W[sum_p w_p |beam_p(m, W) - target_p|] over the incoming-beam
    # distribution -- the analogue of lens_alignment's calibrated pose zero, i.e. a
    # factory calibration against the beam DISTRIBUTION rather than one good sample
    # (no fixed setting is optimal for any particular beam here). The nominal
    # ``initial_actuators`` is NOT that setting: it is ~2.5x worse on average
    # (1.46e-3 vs 5.9e-4 weighted L1 on 100 held-out beams). The average-error
    # landscape is nearly flat along a manifold of equally good settings (5 Powell
    # restarts land within 1.5% of each other at very different quadrupole values),
    # so the constant is pinned by the same canonical convention the collector uses:
    # solved FROM the nominal setting. The correctors are 0 by the symmetry of the
    # incoming distribution. Recompute with ``calibrate_average_actuators`` if the
    # beam distribution, ``target_beam`` or ``beam_param_weights`` change.
    calibrated_actuators = np.array([0.86891, -11.20057, 0.0, 18.55271, 0.0])

    @classmethod
    def calibrate_average_actuators(cls, n_beams=200, seed=0):
        """Recompute ``calibrated_actuators`` (returned, not assigned): the mean
        weighted L1 beam error over ``n_beams`` incoming beams, tracked as one
        batch, Powell-minimized from the nominal ``initial_actuators``."""
        from scipy.optimize import minimize

        env = cls(observation_mode="features")
        env.reset(seed=seed)
        samples = [env._sample_incoming_beam() for _ in range(int(n_beams))]
        stack = lambda attr: torch.tensor(  # noqa: E731
            [float(getattr(b, attr)) for b in samples], dtype=torch.float32
        )
        batch = ParameterBeam.from_parameters(
            mu_x=stack("mu_x"),
            sigma_x=stack("sigma_x"),
            mu_y=stack("mu_y"),
            sigma_y=stack("sigma_y"),
            energy=stack("energy"),
        )
        lim = env._actuator_limits
        weights, target = torch.tensor(env.weights), torch.tensor(env.target_beam)

        @torch.no_grad()
        def mean_err(m):
            env._actuators = np.clip(m, -lim, lim)
            env._set_actuators()
            out = env.segment.track(batch)
            beam = torch.stack([out.mu_x, out.sigma_x, out.mu_y, out.sigma_y], dim=-1)
            return float((weights * (beam - target).abs()).sum(dim=-1).mean())

        result = minimize(
            mean_err,
            env.initial_actuators,
            method="Powell",
            bounds=list(zip(-lim, lim)),
            options={"xtol": 1e-5, "ftol": 1e-8, "maxfev": 6000},
        )
        return np.clip(result.x, -lim, lim)

    @property
    def dataset_key(self):
        """Part of the offline-store identity (``positioning_wms.data``): data collected
        with a fixed incoming beam must never be served to a run that expects the random
        one. ``None`` for the default, so existing files keep matching."""
        return None if self.randomize_incoming else "fixedctx"

    @property
    def actuators(self):
        """Current magnet/corrector setting, all 5 components."""
        return self._actuators.copy()

    @property
    def actuator_step(self):
        """Per-step increment of each FREE actuator (what one unit of action moves)."""
        return self._delta_scale[self._free].copy()

    @property
    def free_actuators(self):
        """Indices of the actuators the agent controls (all 5, or 4 with one frozen)."""
        return self._free.copy()

    def optimal_actuators(self):
        """Actuator setting that puts the beam on this episode's target -- the
        actuator-space counterpart of ``r_optimal``. The manifold point stored by
        ``reset`` when ``frozen_actuator`` is set, otherwise the solution anchored
        at the nominal setting (~seconds); leaves the env state untouched."""
        if self.frozen_actuator is not None:
            return self._optimal_actuators.copy()
        saved = self._actuators.copy()
        try:
            return self._solve_optimum()
        finally:
            self._actuators = saved
            self._track()

    def get_position_diff_to_optimum(self):
        return self.r_optimal - self.r

    def compute_distance(self):
        return float(np.sum(self.weights * np.abs(self.get_position_diff_to_optimum())))

    def compute_objective(self):
        """O(x) = ln(sum_p w_p |beam_p - target_p|), the paper's log-weighted L1
        beam error over (mu_x, sigma_x, mu_y, sigma_y)."""
        return float(np.log(self.compute_distance() + 1.0e-12))

    def _info(self):
        """``metric`` is the convention every env here follows: a positive,
        lower-is-better scalar for evaluation (beam MAE in metres)."""
        return {"metric": float(np.mean(np.abs(self.r - self.r_optimal)))}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._incoming = self._sample_incoming_beam()
        self.r_optimal = self._sample_target() if self.randomize_target else self.target_beam.copy()
        start = self._sample_start() if self.randomize_start else self.initial_actuators.copy()
        if self.frozen_actuator is not None:
            # pin the frozen actuator to a RANDOM point on this episode's
            # solution manifold: the target stays exactly reachable with the
            # four remaining actuators, and the pinned value varies per
            # episode (the manifold point follows the random x0 pull)
            x0 = self.np_random.uniform(-self._actuator_limits, self._actuator_limits)
            self._optimal_actuators = self._solve_optimum(
                x0=x0, rng=np.random.default_rng(int(self.np_random.integers(1 << 30)))
            )
            start[self.frozen_actuator] = self._optimal_actuators[self.frozen_actuator]
        self._actuators = start
        self._elapsed_steps = 0
        self._track()
        return self._obs(), self._info()

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        delta = np.zeros(5, dtype=np.float64)
        delta[self._free] = action  # the frozen actuator never moves
        self._actuators = np.clip(
            self._actuators + delta * self._delta_scale,
            -self._actuator_limits,
            self._actuator_limits,
        )
        self._elapsed_steps += 1
        self._track()

        # Reward: -ln(weighted beam error), a pure function of the current
        # observation. The log makes it scale-invariant -- halving 1mm -> 0.5mm
        # is worth as much as halving 2um -> 1um, so the final micrometre still
        # pays; on a raw distance the coarse opening moves would dominate.
        reward = -self.compute_objective()

        # No success termination: episodes always run their full length, like
        # every other env here. "final" then means holding the target, not
        # having touched it once -- stopping on success would let a policy
        # freeze its best moment into the episode-end metric.
        terminated = False
        truncated = bool(self._elapsed_steps >= self.max_steps)
        return self._obs(), float(reward), terminated, truncated, self._info()

    def render(self):
        img = self._screen_image()[0]
        return np.repeat(img[:, :, None], 3, axis=2)
