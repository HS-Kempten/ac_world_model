import numpy as np
import math
import gymnasium as gym
from rlive_sim import (
    SimulationConfig,
    SimulationEnv,
    IntegratedConfig,
    IntegratedBackend,
)
from rlive_sim.engine.core.base_physics_engine import PhysicsState
from rlive_common import ActionSpaceType


class BoltEnv(SimulationEnv):
    def __init__(self, width=200, height=150, goal_radius=15):
        # Configure integrated backend with robot loading option
        integrated_config = IntegratedConfig(
            backend=IntegratedBackend.SAPIEN,
            width=width,
            height=height,
            extra={},
        )

        sim_config = SimulationConfig(
            use_integrated=True,
            integrated=integrated_config,
        )

        super().__init__(
            config=sim_config,
            # 30 = the shared evaluation horizon (conf/ac_wm.yaml eval.steps), so a
            # truncation-respecting evaluator sees the same episode length the AC-WM
            # protocol rolls; trainers override via env.max_steps for collection anyway
            max_episode_steps=30,
            action_space_type=ActionSpaceType.CARTESIAN,
            options={"goal_radius": goal_radius},
        )

    @property
    def r(self):
        return np.array(self.engine.get_ball_2d_position())

    @property
    def r_optimal(self):
        return np.array(self.goal_position)


def _controller(env):
    eng = env.unwrapped.engine
    return getattr(eng, "controller", None) or eng._engine.controller


class AbsoluteBoltEnv(gym.Wrapper):
    """An easier version where actions are not relative to bolt but global.

    Observations are re-emitted as ``(C, H, W)`` float in [0, 1] instead of the
    inner env's HWC uint8. The [0, 1] scaling matters for learning: the world
    model sums reconstruction and reward losses, and on raw 0..255 pixels the
    reconstruction term would drown the reward term by ~10^4.
    """

    def __init__(
        self, width=200, height=150, goal_radius=15, speed_factor=0.09, random_orientation=False
    ):
        env = BoltEnv(width=width, height=height, goal_radius=goal_radius)
        super().__init__(env)
        env.unwrapped.action_transformer.speed_factor = float(speed_factor)
        h, w, c = env.observation_space.shape
        self.observation_space = gym.spaces.Box(0.0, 1.0, shape=(c, h, w), dtype=np.float32)
        # random_orientation: the action frame is rotated by an angle psi drawn once per reset
        # and held for the episode -- a real sphero calibrates its heading at start and
        # keeps it, so every command is relative to that fixed, unobserved frame (the
        # ball is a sphere; nothing in the image shows psi). For the world models this is
        # B_W constant within an episode but varying across episodes: exactly what a
        # per-episode fit of B identifies from the probing steps, and what a shared B
        # or a memoryless learned dynamics cannot represent.
        self.random_orientation = bool(random_orientation)
        self._psi = 0.0

    @property
    def dataset_key(self):
        # part of the offline-store identity: rotated-frame data must never be served
        # to (or load) a fixed-frame run
        return "rot" if self.random_orientation else None

    @staticmethod
    def _obs(obs):
        return np.transpose(np.asarray(obs, dtype=np.float32) / 255.0, (2, 0, 1))

    def _info(self, info):
        info = dict(info or {})
        info["metric"] = float(np.linalg.norm(self.r - self.r_optimal))  # px, lower-better
        return info

    def compute_objective(self):
        """O(x) with reward == -O(next state): distance / image diagonal minus the success bonus.

        Mirrors rlive's dense reward exactly (Euclidean px distance on the integer ball
        and goal pixels, ``<= goal_radius`` inclusive, diagonal = 250 px for 150x200), so the
        offline collector recognizes the reward as a level: anchored episodes are stored
        reversed, and a level is re-read from the destination frame, not negated as a
        potential difference would be.
        """
        u = self.env.unwrapped
        dist = float(np.linalg.norm(self.r - self.r_optimal))
        return dist / float(u._max_distance) - float(
            dist <= float(u.options.get("goal_radius", 15))
        )

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        if self.random_orientation:
            self._psi = float(self.unwrapped.np_random.uniform(0.0, 2.0 * math.pi))
        return self._obs(obs), self._info(info)

    def step(self, action):
        a = np.asarray(action, dtype=np.float32)
        if self.random_orientation:
            c, s = math.cos(self._psi), math.sin(self._psi)
            a = np.array([c * a[0] - s * a[1], s * a[0] + c * a[1]], dtype=np.float32)
        mag = float(np.linalg.norm(a))
        if mag < 1e-8:
            out = self.env.step(np.zeros(2, dtype=np.float32))
        else:
            want = math.degrees(math.atan2(a[1], a[0]))
            have = float(_controller(self.env).heading_deg)
            # engine will apply (have - delta), so ask for delta = have - want
            delta = math.radians(((have - want + 180.0) % 360.0) - 180.0)
            out = self.env.step(
                np.array([mag * math.cos(delta), mag * math.sin(delta)], dtype=np.float32)
            )
        obs, reward, terminated, truncated, info = out
        return self._obs(obs), reward, terminated, truncated, self._info(info)

    def move_to_optimum(self):
        """Teleport the ball onto a freshly drawn goal; returns the observation there.

        The dataset collector's anchoring hook (``dataset.anchor_start=true``). The inner
        reset randomizes the goal but always spawns the ball at the world origin, so
        re-labelling the goal would anchor every episode at the same pixel. Instead a world
        point is drawn the way ``set_random_goal`` draws goals (uniform in the reachable
        bounds, projecting inside the frame with a goal-radius margin) and the env is
        re-reset with the ball there and the goal on its projection. The draw uses the
        env's own ``np_random``, so it follows the preceding reset's seed.
        """
        u = self.env.unwrapped
        shell = u.engine._engine.shell_link
        z = float(getattr(shell, "get_entity_pose", shell.get_pose)().p[2])
        x0, y0, x1, y1 = u.engine.get_reachable_bounds()  # (min_x, min_y, max_x, max_y)
        radius = int(u.options.get("goal_radius", 15))
        height, width, _ = self.env.observation_space.shape
        for _ in range(100):
            wx, wy = u.np_random.uniform(x0, x1), u.np_random.uniform(y0, y1)
            px = u.engine.project_position_to_2d((wx, wy, z))
            if px is None:
                continue
            gx, gy = px
            if radius <= gx < width - radius and radius <= gy < height - radius:
                break
        else:
            raise RuntimeError("no reachable world point projects into the frame")
        obs, _info = self.env.reset(
            options={
                "initial_state": PhysicsState(position=[wx, wy, z]),
                "goal_position": (int(gx), int(gy)),
            }
        )
        return self._obs(obs)

    @property
    def r(self):
        return self.unwrapped.r

    @property
    def r_optimal(self):
        return self.unwrapped.r_optimal

    @property
    def max_steps(self):
        return int(self.unwrapped._max_episode_steps)

    @max_steps.setter
    def max_steps(self, value):
        # trainers assign env.max_steps to switch collection/eval episode
        # lengths; a plain attribute on a gym.Wrapper would swallow it
        self.unwrapped._max_episode_steps = int(value)
