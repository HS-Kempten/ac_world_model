"""The physical Sphero BOLT+, wrapped to the same interface as the simulated one.

``positioning_wms/envs/sphero.py`` wraps ``rlive_sim.SimulationEnv``; this wraps
``rlive_env.RemoteWorldEnv``, the HTTP client of the ``rlive-world`` server that owns the
overhead camera and drives the robot over BLE. They are separate modules because their
action pipelines differ in exactly the sign that matters (``_command``); the other
hardware-specific parts are the anchor (``move_to_optimum``) and ball detection (``_locate``).
"""

import atexit
import math

import cv2 as cv
import gymnasium as gym
import numpy as np

from rlive_common.core.action_space import ActionSpaceType
from rlive_common.utils.visualisation_utils import compute_goal_radius, draw_goal
from rlive_env.remote_env import RemoteWorldEnv

from positioning_wms.errors import BallNotDetected

# RemoteWorldEnv hardcodes this and the localiser resizes every frame to it, so ball and
# goal pixels are always in this frame no matter what the camera actually delivers.
NATIVE_HW = (480, 640)


def _wrap180(deg):
    """Fold an angle in degrees into (-180, 180]."""
    return ((float(deg) + 180.0) % 360.0) - 180.0


class AbsoluteRealBoltEnv(gym.Wrapper):
    """Real Sphero with a world-fixed action frame, matching ``AbsoluteBoltEnv``.

    Observations are re-emitted as ``(C, H, W)`` float in [0, 1] and downscaled to the
    simulated env's 150x200 (both 4:3, so one factor of 0.3125 and distances as a fraction
    of the diagonal are unchanged). ``r`` and ``r_optimal`` are the ball and goal in that
    frame and ``info["metric"]`` their Euclidean distance in pixels, lower is better.

    ``absolute`` and ``random_orientation`` select the action frame, i.e. ``B_W``: one
    fixed frame for the whole session (``absolute=True``, the counterpart of ``env=sphero``);
    a frame rotated by an angle psi drawn once per reset and held for the episode
    (``random_orientation=True``, the counterpart of ``env=sphero_rotated``); or the robot's
    own relative convention, in which the frame turns with every step (``absolute=False``).
    """

    def __init__(
        self,
        base_url="http://127.0.0.1:8000",
        absolute=True,
        random_orientation=False,
        n_scatter=5,
        obs_hw=(150, 200),
        speed_factor=0.09,
        duration=None,
        goal_box=None,
        # 30 = the shared evaluation horizon (conf/ac_wm.yaml eval.steps), same as the
        # simulated bolt; trainers override via env.max_steps for collection anyway
        max_episode_steps=30,
        n_detect_retries=3,
        save_failed_detections=True,
        attach=True,
    ):
        # decay=0 is load-bearing, not a preference. RemoteWorldEnv.reset would otherwise
        # send `decay` scatter actions that it samples internally from action_space.sample()
        # and never reports. Every one of them turns the robot's heading accumulator by an
        # amount this wrapper cannot see, which would leave the action frame rotated by an
        # unknown, uncontrollable angle in every episode -- random_orientation whether or
        # not it was asked for. The scatter still happens; reset() below runs it through
        # this wrapper's own step path, where the heading is tracked.
        # attach=False defers the BLE handshake to the first reset(). Offline training reads
        # a stored dataset and never steps the env, but the trainers still BUILD it -- for
        # the dataset identity, the action dimension and the evaluation that may follow --
        # and RemoteWorldEnv attaches the hardware in its constructor. A sleeping or flat
        # BOLT+ therefore killed a pure training run before a single episode was loaded
        # (503 /attach_hardware: available Toys: []), although every byte it needed was
        # already on disk. Deferring costs nothing: reset() attaches before it needs the
        # robot, so a run that does reach the hardware behaves exactly as before.
        env = RemoteWorldEnv(
            base_url=base_url,
            decay=0,
            max_episode_steps=max_episode_steps,
            action_space_type=ActionSpaceType.CARTESIAN,
            save_failed_detections=save_failed_detections,
            auto_attach=bool(attach),
        )
        super().__init__(env)

        u = env
        u.action_transformer.speed_factor = float(speed_factor)
        if duration is not None:
            u.action_transformer.duration = float(duration)
        # BallLocalisator is constructed with debug=True, which pops an OpenCV window after
        # every single detection -- unusable for an unattended collection run.
        u.localiser.debug = False

        h, w = int(obs_hw[0]), int(obs_hw[1])
        nh, nw = NATIVE_HW
        if not math.isclose(w / nw, h / nh, rel_tol=1e-9):
            raise ValueError(
                f"obs_hw {obs_hw} has a different aspect ratio than the {NATIVE_HW} camera "
                "frame; a non-uniform rescale would break the distance-to-diagonal identity "
                "that compute_objective() relies on"
            )
        self._obs_hw = (h, w)
        self._scale = w / nw
        self.observation_space = gym.spaces.Box(0.0, 1.0, shape=(3, h, w), dtype=np.float32)

        self.absolute = bool(absolute)
        self.random_orientation = bool(random_orientation)
        self.n_scatter = int(n_scatter)
        self.n_detect_retries = int(n_detect_retries)
        self.goal_box = None if goal_box is None else tuple(int(v) for v in goal_box)
        self._psi = 0.0
        # Mirrors SpheroBoltPlus.heading on the server: that accumulator starts at 0 when
        # the hardware is attached and is pure dead reckoning over the commanded deltas, so
        # tracking the same deltas here reproduces it exactly. Degrees, CW, [0, 360).
        self._heading = 0.0
        self._rng = np.random.default_rng()
        self._closed = False
        atexit.register(self.close)

    # ------------------------------------------------------------------ identity

    @property
    def dataset_key(self):
        # Part of the offline-store identity. Beyond the frame regime, speed_factor and the
        # roll duration both change how far one action moves the ball -- they ARE B -- so a
        # dataset collected at one calibration must never be served to a run at another.
        t = self.env.unwrapped.action_transformer
        parts = ["real"]
        if self.random_orientation:
            parts.append("rot")
        if not self.absolute:
            parts.append("rel")
        parts.append(f"v{t.speed_factor:g}")
        parts.append(f"d{t.duration:g}")
        return "_".join(parts)

    # ------------------------------------------------------------------ conversions

    def _obs(self, obs):
        """Native HWC uint8 camera frame -> CHW float32 in [0, 1] at the sim's resolution."""
        h, w = self._obs_hw
        small = cv.resize(np.asarray(obs), (w, h), interpolation=cv.INTER_AREA)
        return np.transpose(small.astype(np.float32) / 255.0, (2, 0, 1))

    def _info(self, info):
        info = dict(info or {})
        info["metric"] = float(np.linalg.norm(self.r - self.r_optimal))  # px, lower-better
        return info

    @property
    def r(self):
        loc = self.env.unwrapped.ball_location
        if loc is None:
            raise BallNotDetected("ball position requested before a successful detection")
        return np.array(loc.as_tuple(), dtype=np.float64) * self._scale

    @property
    def r_optimal(self):
        return np.array(self.env.unwrapped.goal_position, dtype=np.float64) * self._scale

    def compute_objective(self):
        """O(x) with reward == -O(next state): distance / image diagonal minus the bonus.

        Computed on the native pixels with the server's own constants, so the identity
        holds exactly however the goal radius is set (``compute_goal_radius`` truncates to
        a whole pixel, which does not commute with the rescale). The collector checks it to
        recognize the reward as a level, re-read at the destination frame of a reversed episode.
        """
        u = self.env.unwrapped
        dist = float(np.linalg.norm(self.r - self.r_optimal)) / self._scale
        radius = compute_goal_radius(u.observation_space.shape)
        return dist / float(u._max_distance) - float(dist <= radius)

    # ------------------------------------------------------------------ vision

    def _locate(self):
        """Ensure ``ball_location`` describes the current frame, or raise ``BallNotDetected``.

        A retry re-grabs the frame with a zero action: the robot does not move but the ball
        gets another roll duration to settle, which clears motion blur. Retries are not
        task steps, so the inner step counter is restored afterwards. Goes through
        ``_raw_step`` so a transport failure during recovery surfaces as itself.
        """
        u = self.env.unwrapped
        loc = u.localiser.get_position(u._raw_image)
        budget = u._episode
        for _ in range(self.n_detect_retries):
            if loc is not None:
                break
            self._raw_step(np.zeros(2, dtype=np.float32))
            loc = u.localiser.get_position(u._raw_image)
        u._episode = budget
        if loc is None:
            raise BallNotDetected(
                f"ball not detected after {self.n_detect_retries} retries; check lighting, "
                "the goal overlay colour and the BALL_* thresholds in rlive-env's config"
            )
        u.ball_location = loc
        return loc

    # ------------------------------------------------------------------ actions

    def _raw_step(self, vec):
        """One inner step, turning the inner env's swallowed errors back into exceptions.

        ``RemoteWorldEnv.step`` catches everything and returns a stale observation with
        ``info["error"]`` set. Ball loss is recoverable and reported as ``ok=False``;
        anything else (the transport, a dropped BLE link) raises.
        """
        out = self.env.step(vec)
        info = out[4]
        err = info.get("error") if isinstance(info, dict) else None
        if err is not None:
            if "Ball not detected" in err:
                return out, False
            raise RuntimeError(f"real bolt step failed: {err}")
        return out, True

    def _command(self, action):
        """Send one action in the configured frame; returns ``(5-tuple, detection_ok)``.

        Sign convention. ``CartesianActionTransformer`` turns ``[vx, vy]`` into
        ``heading = atan2(vy, vx)``, and every consumer treats that angle as a *relative*
        delta on a heading accumulator: the SAPIEN engine subtracts it (CCW), the robot adds
        it (CW). To command an absolute direction the accumulator is cancelled, so
        ``AbsoluteBoltEnv`` sends ``have - want`` to the simulator and this class sends
        ``want - have`` to the robot, against the shadow accumulator ``_heading`` that
        mirrors the server's dead reckoning (degrees, CW, [0, 360)). Reusing the simulator's
        formula here translates twice. The Cartesian vector handed down carries
        ``(delta, magnitude)``; it is not a velocity.
        """
        a = np.asarray(action, dtype=np.float32)
        if self.random_orientation:
            c, s = math.cos(self._psi), math.sin(self._psi)
            a = np.array([c * a[0] - s * a[1], s * a[0] + c * a[1]], dtype=np.float32)
        mag = float(np.linalg.norm(a))
        if mag < 1e-8:
            # no motion, no heading change: skip the frame maths and avoid atan2(0, 0)
            return self._raw_step(np.zeros(2, dtype=np.float32))
        if self.absolute:
            want = math.degrees(math.atan2(float(a[1]), float(a[0])))
            delta = math.radians(_wrap180(want - self._heading))
            vec = np.array([mag * math.cos(delta), mag * math.sin(delta)], dtype=np.float32)
        else:
            vec = a
        # Ask the transformer what it will actually emit rather than recomputing it here:
        # it rounds the heading to a whole degree, and the shadow accumulator has to track
        # the rounded value or it drifts a fraction of a degree every step.
        emitted = self.env.unwrapped.action_transformer.transform(vec)
        self._heading = (self._heading + float(emitted[0])) % 360.0
        return self._raw_step(vec)

    def step(self, action):
        out, ok = self._command(action)
        if not ok:
            self._locate()  # retries with settling frames, or raises
            out, ok = self._raw_step(np.zeros(2, dtype=np.float32))
            if not ok:
                raise BallNotDetected("ball still not detected after a settling step")
        obs, reward, terminated, truncated, info = out
        return self._obs(obs), float(reward), bool(terminated), bool(truncated), self._info(info)

    # ------------------------------------------------------------------ episode

    def _resolve_goal(self, options):
        """Resolve the reset goal: an explicit ``options["goal_position"]`` wins, else ``goal_box``.

        ``RemoteWorldEnv.set_random_goal`` samples over the whole frame inset by the goal
        radius, which on hardware includes pixels outside the physical arena; ``goal_box``
        (x0, y0, x1, y1 in native pixels) restricts the draw to a measured rectangle.
        """
        if options is not None and options.get("goal_position") is not None:
            return options
        if self.goal_box is None:
            return options
        x0, y0, x1, y1 = self.goal_box
        out = dict(options or {})
        out["goal_position"] = (
            int(self._rng.integers(x0, x1)),
            int(self._rng.integers(y0, y1)),
        )
        return out

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(int(seed))
        u = self.env.unwrapped
        # no-op when the constructor already attached (attach=True, the default)
        if not u._hardware_attached:
            u.attach_hardware()
        _obs, info = self.env.reset(seed=seed, options=self._resolve_goal(options))
        # The scatter RemoteWorldEnv would have done, moved here so the heading stays
        # tracked (see the decay=0 note in __init__) and so it is seeded. It is what
        # decorrelates consecutive episodes, and under anchoring it is also what makes the
        # anchor pixel differ from episode to episode -- the job the simulator's teleport
        # does there.
        for _ in range(self.n_scatter):
            self._command(self._rng.uniform(-1.0, 1.0, size=2).astype(np.float32))
        u._episode = 0
        self._psi = float(self._rng.uniform(0.0, 2.0 * math.pi)) if self.random_orientation else 0.0
        self._locate()
        u.obs = draw_goal(u._raw_image, u.goal_position)
        return self._obs(u.obs), self._info(info)

    def move_to_optimum(self):
        """Declare the ball's current position to be the optimum; returns the observation.

        The collector's anchoring hook (``dataset.anchor_start=true``), called right after
        ``reset``. Hardware cannot teleport the ball onto a goal, so the goal is moved to
        the ball: the current state is the optimum by definition and the episode walks away
        from it; the anchor pixel differs across episodes through the scatter moves in
        ``reset``. ``psi`` is not redrawn, so anchored and random data share a frame regime.
        """
        u = self.env.unwrapped
        self._locate()
        u.goal_position = u.ball_location.as_tuple()
        u.obs = draw_goal(u._raw_image, u.goal_position)
        return self._obs(u.obs)

    # ------------------------------------------------------------------ plumbing

    @property
    def max_steps(self):
        return int(self.env.unwrapped._max_episode_steps)

    @max_steps.setter
    def max_steps(self, value):
        # trainers assign env.max_steps to switch collection/eval episode lengths; a plain
        # attribute on a gym.Wrapper would swallow it
        self.env.unwrapped._max_episode_steps = int(value)

    def close(self):
        # No trainer calls close(), so this is also registered with atexit -- otherwise the
        # BLE link and the server's hardware lock outlive the process.
        if self._closed:
            return
        self._closed = True
        try:
            self.env.close()
        except Exception:  # teardown must not mask whatever actually went wrong
            pass
