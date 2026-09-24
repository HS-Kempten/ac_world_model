r"""Analytic positioning systems whose action-coordinates are known in closed form.

A :class:`SyntheticEnv` is a choice of three registries,

    dynamics     f(s, a, W)   how an action moves the position
    observation  O(s, W)      what the agent reads: a low-dimensional noised lift
    reward       R(s, W)      what it is scored on, and hence what M_W is,

each entry a worked example of the paper's appendix or a deliberate violation of one of
its hypotheses. Position, context, chart, gain and optimum are available in closed form
(``chart``, ``gain``, ``jacobian``), so every experiment carries an analytic reference.
Actions are in $[-1, 1]^d$ and one unit action moves the position by
$\alpha$ = ``STEP_SCALE``.

``dynamics``

``linear``      $f = s + A_W a$, $A_W$ invertible (condition number ``cond``). Chart
                $s - s_W$, gain $A_W$; equivalently $A_W^{-1}(s - s_W)$ with gain $I$.
``rotdrift``    $f_\lambda = s + \mathrm{Rot}(\lambda s_1)\,A_W a$ on $\R^2$: driftless and
                fully actuated for every $\lambda$, ``linear`` at $\lambda = 0$, and for
                $\lambda \neq 0$ **no** action-coordinate system of any rank exists (mixed
                partials of $Dg = B J^{-1}(s)$ force $\lambda = 0$ or $B = 0$).
``mult``        $f = (s_i e^{\alpha a_i})_i$ on $(0,\infty)^d$. Chart $\log(s/s_W)$, gain
                $\alpha I$; the norm that counts steps is $\|\cdot\|_\infty/\alpha$.
``ramp``        $f = (s_1+a_1',\ s_2+a_2',\ s_3+a_3'+h(s_1{+}a_1')-h(s_1))$, $h(t)=t^2/2$,
                $a' = \alpha a$: a carriage on a ramp carrying a tool. With the clearance
                reward the chart is $s_3 - h(s_1) - c_W$, gain $(0\ 0\ \alpha)$, rank 1.
``ramp2``       two tools on two ramps $h$ and $\tilde h(t) = -t^2/3$ (they must differ).
                With the clearance reward the target set is a curve, the chart the pair of
                clearances, gain $\alpha\,(e_2\ e_3)^\top$, rank 2 -- an interior rank.
``wide``        $f = s + A_W a$ with $A_W \in \R^{2\times 5}$, $\ell = 2 < 5 = d$; rows
                $(1,2,4,8,16)$ and its reverse, the paper's counterexample to the
                time-optimality of the closed-form policy.

``observation`` -- $C \in \R^{3m\times m}$ and $b$ are drawn once from ``obs_seed`` and shared
by every context; $u$ is the position relative to a fixed representative of the target set
(``_lift_input``); $\eta\sim N(0,\sigma_o^2)$, $\sigma_o$ = ``obs_noise``.

``direct``      $O = u + \eta$: the chart itself plus noise, nothing to invert.
``lift``        $O = \tanh(C u/\sigma + b) + \eta$. Injective in $u$, so the offset is read
                from one frame ($k_{\mathrm{fit}} = 1$) but pinning $B = I$ costs
                $k_{\mathrm{pin}} = d+1$ frames.
``even``        $O = \tanh(C u^{\odot 2}/\sigma + b) + \eta$: the sign of every coordinate
                is discarded, so no horizon below $3$ realizes any family.

``reward`` -- every entry is $R = \exp(-(\mathrm{error}/\sigma_R)^2)$, $\sigma_R$ =
``REWARD_WIDTH_FRAC`` times the reset spread: $1$ on $\mathcal{M}_W = \argmax_s R$, $0$ far
from it; only the error differs.

``quad``        $\|s - s_W\|$, a singleton target.
``radial``      $\max_i |\log(s_i/s_{W,i})|$ on ``mult``: $\|z\|_\infty$ in the chart.
``aniso``       $\|Q\log(s/s_W)\|_2$ on ``mult``, $Q$ diagonal with axis ratio ``aniso``:
                elliptic level sets where $B\cdot\mathcal{A}$ is a box, hence not radial.
``clearance``   $|s_3 - h(s_1) - c_W|$ on ``ramp`` ($\mathcal{M}_W$ a $2$-manifold); the norm
                of both clearance deviations on ``ramp2`` ($\mathcal{M}_W$ a curve).
``twopoint``    $\min_i\|s - p_i\|$, $p_{1,2} = s_W \mp \tfrac{\mathrm{gap}}{2}e_1$: two
                isolated optima, at which no separating system can be anchored.

Conventions: ``compute_objective`` returns the level $O(x) = -R(s,W)$ and ``step`` returns
$R$ of the destination. ``get_position_diff_to_optimum`` is the displacement onto
$\mathcal{M}_W$ (not onto a representative), and ``info["metric"]`` its mean absolute value,
lower is better. ``move_to_optimum`` teleports to a random point of $\mathcal{M}_W$.
``dataset_key`` carries every parameter that changes the data, since all variants share one
class name.
"""

import numpy as np
from gymnasium import Env, spaces

#: Position step of one unit action, in position units, for every dynamics. Sized against
#: the reset spread below: a full action covers most of a typical offset, so a controller
#: that plans well converges in a few steps and the walk of an anchored collection
#: (action scale 0.3, T = 10, hence an rms displacement of 0.15*sqrt(10) = 0.47) covers the
#: region the controller is started in. Both numbers move together; changing one alone
#: decouples the training data from the evaluation.
STEP_SCALE = 0.5

#: Width of the reward basin, as a fraction of the reset spread. Every reward here is
#: $\exp(-(\mathrm{error}/\sigma_R)^2)$, so it is bounded by $1$ on the target set and falls
#: to $0$ away from it -- the form the main figures of the paper plot.
#:
#: The width has to follow the system's own reach, not be a constant: one exponential cannot
#: resolve both a reset four action steps out and a controller sitting on the observation
#: noise floor, and which of the two the axis shows is decided here. At half the reset
#: spread a fresh episode starts between $0.02$ and $0.13$ -- the spread across systems is
#: how many directions the deviation sums over -- and a converged one sits near $0.99$, so the
#: whole range is readable on a linear axis; differences finer than that are below the
#: resolution of the observation anyway, which is why compressing them is right rather than
#: a loss.
REWARD_WIDTH_FRAC = 0.5

#: Half-width of the reset offset from the target, in position units. Overridable per
#: system: the comparison of the closed-form step against the box program needs an episode
#: long enough for a per-step penalty to accumulate, hence a start many steps out.
START_SPREAD = 0.6

#: Half-width of the box the target is drawn from, and of the position space. The position
#: space has to be wide enough that the collection walk never reaches it -- a position
#: resting on a face stops moving, which violates the driftless assumption and makes the
#: recorded action differ from the executed one. An ill-conditioned gain moves the position
#: by up to ``sqrt(cond)`` times the nominal step, so the box grows with it: at ``cond=100``
#: and the fixed half-width of $3$, $14\%$ of the walk steps clipped, which would have been
#: read as an effect of the conditioning. ``clip_rate`` reports what actually happened.
TARGET_SPREAD = 1.0
BOUND = 3.0

#: Actuators of the over-actuated system. Two degrees of freedom driven by five actuators:
#: the gap between the closed-form step and the step-optimal one grows with the dimension of
#: the solution set it picks a point from, and at five it is large enough to read off an
#: episode rather than only off a step count (measured: the closed form needs more steps on
#: 93% of latents against 43% at three actuators).
WIDE_ACTIONS = 5

DYNAMICS = ("linear", "rotdrift", "mult", "ramp", "ramp2", "wide")
#: Family the per-episode gain is drawn from. ``rotation`` (the default, and what a fixed
#: condition number produces) turns the action box without deforming it; ``general`` is any
#: invertible matrix of unit spectral norm. Which one it is decides how much of the gain a
#: single window reveals -- see :func:`_general_gain`.
GAINS = ("rotation", "general")

OBSERVATIONS = ("direct", "lift", "even")
REWARDS = ("quad", "radial", "aniso", "clearance", "twopoint")


def _ramp(t):
    """The ramp profile $h(t) = t^2/2$ of the paper's carriage example."""
    return 0.5 * t * t


def _ramp2(t):
    r"""The second ramp $\tilde h(t) = -t^2/3$ of the double-ramp system; it must differ from $h$."""
    return -t * t / 3.0


def _rotation(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def _random_rotation(rng, n):
    """A Haar-distributed rotation of $\\R^n$, via the QR of a Gaussian matrix."""
    q, r = np.linalg.qr(rng.normal(size=(n, n)))
    q = q * np.sign(np.diag(r))
    return q if np.linalg.det(q) > 0 else q * np.array([-1.0] + [1.0] * (n - 1))


def _general_gain(rng, m, d):
    r"""A general invertible $m\times d$ gain, normalised to unit spectral norm.

    Not a rotation, and the distinction decides a lookback horizon: a rotation of the plane
    is fixed by its action on one non-zero vector, so a window holding one action reveals it
    and the family with $B=I$ is realizable at horizon $2$; a general gain is pinned only on
    the span of the actions the window contains, at horizon $d+1$. Rejection keeps the draw
    away from singular matrices, whose inverse would otherwise decide the scale of the chart.
    """
    while True:
        a = rng.normal(size=(m, d))
        sv = np.linalg.svd(a, compute_uv=False)
        if sv[-1] / sv[0] > 0.2:
            return a / sv[0]


def _conditioned_gain(rng, m, d, cond):
    """An $m \\times d$ gain of condition number ``cond`` and unit geometric mean gain.

    Singular values are geometrically spaced over $[\\kappa^{-1/2}, \\kappa^{1/2}]$, so their
    product is $1$ and the step size does not drift with ``cond``.
    """
    k = min(m, d)
    sv = np.geomspace(cond**-0.5, cond**0.5, k) if k > 1 else np.ones(1)
    s = np.zeros((m, d))
    s[:k, :k] = np.diag(sv)
    return _random_rotation(rng, m) @ s @ _random_rotation(rng, d)


class SyntheticEnv(Env):
    """One analytic positioning system; see the module docstring for the registries."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        dynamics="linear",
        observation="lift",
        reward="quad",
        gain="rotation",
        dim=2,
        n_actions=None,
        lam=0.0,
        cond=1.0,
        aniso=8.0,
        gap=1.0,
        clearance=0.5,
        obs_noise=0.02,
        obs_seed=0,
        max_steps=30,
        start_spread=None,
        bound=None,
    ):
        if dynamics not in DYNAMICS:
            raise ValueError(f"unknown dynamics {dynamics!r}, expected one of {DYNAMICS}")
        if observation not in OBSERVATIONS:
            raise ValueError(f"unknown observation {observation!r}, expected one of {OBSERVATIONS}")
        if reward not in REWARDS:
            raise ValueError(f"unknown reward {reward!r}, expected one of {REWARDS}")
        self.dynamics, self.observation, self.reward_kind = dynamics, observation, reward
        # The two dynamics whose shape is fixed by the example they come from.
        if dynamics == "rotdrift":
            dim = 2
        if dynamics in ("ramp", "ramp2"):
            dim = 3
        if dynamics == "wide":
            dim, n_actions = 2, WIDE_ACTIONS
        self.m = int(dim)
        self.n_actions = self.m if n_actions is None else int(n_actions)
        if gain not in GAINS:
            raise ValueError(f"unknown gain {gain!r}, expected one of {GAINS}")
        self.gain_kind = gain
        self.lam, self.cond, self.aniso = float(lam), float(cond), float(aniso)
        self.gap, self.clearance = float(gap), float(clearance)
        self.clearance2 = float(clearance)  # the second tool of the double ramp
        self.obs_noise, self.obs_seed = float(obs_noise), int(obs_seed)
        self.max_steps = int(max_steps)
        self.start_spread = START_SPREAD if start_spread is None else float(start_spread)
        self.reward_width = REWARD_WIDTH_FRAC * self.start_spread
        # The position box has to hold the collection walk. It grows with an ill-conditioned
        # gain, which moves the position by up to sqrt(cond) nominal steps, and with a start
        # spread that puts the controller many steps out.
        self.bound = (
            max(BOUND * max(1.0, self.cond**0.5), 4.0 * self.start_spread)
            if bound is None
            else float(bound)
        )
        self._check_pairing()

        self.action_space = spaces.Box(-1.0, 1.0, shape=(self.n_actions,), dtype=np.float32)
        # What the lift is applied to is usually the whole position, but not always: the
        # double ramp is read by a clearance sensor per tool, which is its chart and is two
        # numbers where the position is three. See :meth:`_lift_input`.
        self.lift_dim = 2 if self.dynamics == "ramp2" else self.m
        # 'direct' reads the chart itself, so it has the width of the chart and not of the
        # lift. The lift is still drawn below, at the width it would have: it costs nothing
        # and keeps one draw per obs_seed, so the two observations of one system differ in
        # what they show and in nothing else.
        p = self.lift_dim if self.observation == "direct" else 3 * self.lift_dim
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(p,), dtype=np.float32)
        # The lift is part of the system, not of the episode: one draw, shared by every
        # context, so that what the encoder has to invert is fixed across the benchmark.
        lift_rng = np.random.default_rng(self.obs_seed)
        q = 3 * self.lift_dim
        self._C = lift_rng.normal(size=(q, self.lift_dim)) / np.sqrt(self.lift_dim)
        self._b = lift_rng.uniform(-0.5, 0.5, size=q)

        self.np_random = np.random.default_rng(0)
        self._t = 0
        self._clipped = 0
        self._steps_taken = 0
        self.reset(seed=0)

    @property
    def aniso_weights(self):
        r"""The diagonal of $Q$ in the anisotropic reward, normalised to unit rms.

        Normalising fixes the scale and leaves the axis ratio ``aniso`` alone: the level sets
        stay ellipsoids ``aniso`` times longer in the last coordinate, hence not radial where
        $B\cdot\mathcal{A}$ is a box, while a fresh episode starts at the same reward as on
        the isotropic systems (with the raw ratio the reward would be numerically zero over
        most of the reset region).
        """
        q = np.ones(self.m)
        q[-1] = self.aniso
        return q / float(np.sqrt(np.mean(q**2)))

    def _check_pairing(self):
        """Refuse the combinations whose chart the module docstring does not define."""
        if self.reward_kind in ("radial", "aniso") and self.dynamics != "mult":
            raise ValueError(f"reward {self.reward_kind!r} is defined on the 'mult' dynamics only")
        if self.reward_kind == "clearance" and self.dynamics not in ("ramp", "ramp2"):
            raise ValueError("reward 'clearance' is defined on the ramp dynamics only")
        if self.dynamics in ("ramp", "ramp2") and self.reward_kind not in ("clearance", "quad"):
            raise ValueError("a ramp dynamics pairs with the 'clearance' or 'quad' reward")
        if self.dynamics == "mult" and self.reward_kind not in ("radial", "aniso", "quad"):
            raise ValueError("the 'mult' dynamics pairs with the 'radial', 'aniso' or 'quad' reward")

    # ------------------------------------------------------------------ identity

    @property
    def dataset_key(self):
        """Everything that changes the collected data; see the module docstring."""
        parts = [
            self.dynamics,
            self.observation,
            self.reward_kind,
            f"m{self.m}",
            f"d{self.n_actions}",
            f"n{self.obs_noise:g}",
            # The basin width defines the reward, and the reward is stored in the file. It
            # is in the identity so that changing the reward cannot silently reuse a file
            # collected under the old one -- the failure this key exists to prevent.
            f"w{self.reward_width:g}",
        ]
        if self.dynamics == "rotdrift":
            parts.append(f"lam{self.lam:g}")
        if self.cond != 1.0:
            parts.append(f"cond{self.cond:g}")
        if self.gain_kind != "rotation":
            parts.append(self.gain_kind)
        # The position box and the reset spread are recorded because a file collected under
        # either is different data, and the store matches on this string alone.
        if self.start_spread != START_SPREAD:
            parts.append(f"sp{self.start_spread:g}")
        if self.bound != BOUND:
            parts.append(f"b{self.bound:g}")
        if self.lift_dim != self.m:
            # the lift reads the chart and not the position, which is different data
            parts.append(f"lift{self.lift_dim}")
        if self.reward_kind == "aniso":
            # the *normalised* weights, not the raw ratio: two systems with the same ratio
            # and different dimensions have different rewards, hence different data
            parts.append("q" + "-".join(f"{v:.3g}" for v in self.aniso_weights))
        if self.reward_kind == "twopoint":
            parts.append(f"gap{self.gap:g}")
        # The clearance is redrawn per episode on the ramp -- it is the context, not a
        # setting, so it must stay out of the identity of the stored file.
        return "_".join(parts)

    # ------------------------------------------------------------------ the system

    @property
    def gain(self):
        r"""The true gain $B_W$ of the system's action-coordinates, or ``None`` if there is none.

        Returned in the chart the module docstring names, which for ``linear`` and ``wide``
        is the offset $s - s_W$ and for ``mult`` the log-ratio.
        """
        if self.dynamics == "rotdrift":
            return None if self.lam else self._A
        if self.dynamics == "ramp2":
            return STEP_SCALE * np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        if self.dynamics == "ramp":
            return np.array([[0.0, 0.0, STEP_SCALE]])
        if self.dynamics == "mult":
            return STEP_SCALE * np.eye(self.m)
        return self._A

    def jacobian(self, s=None):
        r"""The actuation Jacobian $J(s) = \partial_a f(s, 0, W)$, in closed form.

        Where a chart exists this is redundant with :attr:`gain`; where none does
        (``rotdrift`` with $\lambda \neq 0$) it is still the matrix a policy that knows the
        system inverts, and it differs from position to position.
        """
        s = self._s if s is None else np.asarray(s, dtype=np.float64)
        if self.dynamics == "rotdrift":
            return _rotation(self.lam * s[0]) @ self._A
        if self.dynamics == "mult":
            return STEP_SCALE * np.diag(s)
        if self.dynamics == "ramp2":
            j = STEP_SCALE * np.eye(3)
            j[1, 0] = STEP_SCALE * s[0]           # d h(s_1) / d s_1
            j[2, 0] = STEP_SCALE * (-2.0 * s[0] / 3.0)  # d htilde(s_1) / d s_1
            return j
        if self.dynamics == "ramp":
            j = STEP_SCALE * np.eye(3)
            j[2, 0] = STEP_SCALE * s[0]  # d h(s_1) / d s_1 = s_1
            return j
        return self._A

    def chart(self, s=None):
        """The true action-coordinates of ``s`` (the current position by default)."""
        s = self._s if s is None else np.asarray(s, dtype=np.float64)
        if self.dynamics == "mult":
            return np.log(s / self._s_w)
        if self.dynamics == "ramp2":
            return np.array([s[1] - _ramp(s[0]) - self.clearance,
                             s[2] - _ramp2(s[0]) - self.clearance2])
        if self.dynamics == "ramp":
            return np.array([s[2] - _ramp(s[0]) - self.clearance])
        if self.dynamics == "rotdrift" and self.lam:
            return None
        return s - self._s_w

    def _sample_context(self, rng):
        self._s_w = rng.uniform(-TARGET_SPREAD, TARGET_SPREAD, size=self.m)
        if self.dynamics == "mult":
            self._s_w = np.exp(self._s_w)
        if self.dynamics == "ramp":
            # The clearance is the context: it displaces the whole target manifold.
            self.clearance = float(rng.uniform(0.2, 1.0))
            self._s_w = np.array([0.0, 0.0, self.clearance])
        if self.dynamics == "ramp2":
            # one clearance per tool, so the context displaces the target curve in both
            self.clearance = float(rng.uniform(0.2, 1.0))
            self.clearance2 = float(rng.uniform(0.2, 1.0))
            self._s_w = np.array([0.0, self.clearance, self.clearance2])
        if self.dynamics == "wide":
            # Geometric rows, the shape of the paper's counterexample to the closed-form
            # policy carried to five actuators: the entries of a row span a factor of 16, so
            # the Euclidean-smallest solution of Ba = -z and the sup-norm-smallest one point
            # in very different directions. Rotated and scaled per context, so identifying
            # the gain is still a real task.
            row = 2.0 ** np.arange(WIDE_ACTIONS)
            base = np.stack([row, row[::-1]])
            self._A = STEP_SCALE * _random_rotation(rng, 2) @ (base / np.linalg.norm(base, 2))
        elif self.dynamics in ("linear", "rotdrift"):
            self._A = STEP_SCALE * (
                _general_gain(rng, self.m, self.n_actions)
                if self.gain_kind == "general"
                else _conditioned_gain(rng, self.m, self.n_actions, self.cond)
            )
        else:
            self._A = STEP_SCALE * np.eye(self.m)

    def _f(self, s, a):
        """One transition $f(s, a, W)$ of the selected dynamics."""
        a = np.asarray(a, dtype=np.float64)
        if self.dynamics == "linear" or self.dynamics == "wide":
            return s + self._A @ a
        if self.dynamics == "rotdrift":
            return s + _rotation(self.lam * s[0]) @ (self._A @ a)
        if self.dynamics == "mult":
            return s * np.exp(STEP_SCALE * a)
        # ramp: the carriage rides h, so advancing it lifts the tool on top of a_3
        step = STEP_SCALE * a
        s1 = s[0] + step[0]
        if self.dynamics == "ramp2":
            # two tools on one carriage, each on its own ramp
            return np.array([
                s1,
                s[1] + step[1] + _ramp(s1) - _ramp(s[0]),
                s[2] + step[2] + _ramp2(s1) - _ramp2(s[0]),
            ])
        return np.array([s1, s[1] + step[1], s[2] + step[2] + _ramp(s1) - _ramp(s[0])])

    def _clip(self, s):
        b = self.bound
        lo, hi = (np.exp(-b), np.exp(b)) if self.dynamics == "mult" else (-b, b)
        out = np.clip(s, lo, hi)
        if not np.allclose(out, s):
            self._clipped += 1
        return out

    # ------------------------------------------------------------------ target and reward

    @property
    def _optima(self):
        """The representative points of $\\mathcal{M}_W$ the metric is scored against."""
        if self.reward_kind == "twopoint":
            off = np.zeros(self.m)
            off[0] = 0.5 * self.gap
            return [self._s_w - off, self._s_w + off]
        return [self._s_w]

    def get_position_diff_to_optimum(self):
        r"""The displacement onto $\mathcal{M}_W$, not onto a representative of it.

        For the clearance reward $\mathcal{M}_W$ is the graph of the ramp raised by $c_W$, so
        only the tool height is off target and the carriage may sit anywhere; for the
        two-point reward the nearer of the two optima counts.
        """
        if self.reward_kind == "clearance":
            d = np.zeros(self.m)
            if self.dynamics == "ramp2":
                # straight onto the curve at the carriage position the system stands on --
                # a point of M_W, and the one the reward measures against
                d[1] = _ramp(self._s[0]) + self.clearance - self._s[1]
                d[2] = _ramp2(self._s[0]) + self.clearance2 - self._s[2]
            else:
                d[2] = _ramp(self._s[0]) + self.clearance - self._s[2]
            return d
        cand = [p - self._s for p in self._optima]
        return min(cand, key=lambda v: float(np.linalg.norm(v)))

    def _reward(self, s):
        r"""$R(s,W) = \exp(-(\mathrm{error}/\sigma_R)^2)$, maximal at $1$ on $\mathcal{M}_W$.

        The error is the paper's deviation $\delta(s, W)$. Every entry has the same shape,
        so the reward axis means the same on every system; all five are strictly decreasing
        in the error, so the ordering the radial term constrains is the ordering of the error.
        """
        w = self.reward_width
        if self.reward_kind == "quad":
            err2 = float(np.sum((s - self._s_w) ** 2))
        elif self.reward_kind == "radial":
            err2 = float(np.max(np.log(s / self._s_w) ** 2))
        elif self.reward_kind == "aniso":
            err2 = float(np.sum((self.aniso_weights * np.log(s / self._s_w)) ** 2))
        elif self.reward_kind == "clearance":
            if self.dynamics == "ramp2":
                err2 = float(
                    (s[1] - _ramp(s[0]) - self.clearance) ** 2
                    + (s[2] - _ramp2(s[0]) - self.clearance2) ** 2
                )
            else:
                err2 = float((s[2] - _ramp(s[0]) - self.clearance) ** 2)
        else:
            err2 = float(min(np.sum((s - p) ** 2) for p in self._optima))
        return float(np.exp(-err2 / (w * w)))

    def compute_objective(self):
        """The level $O(x) = -R(s, W)$; ``step`` returns $-O$ of the destination."""
        return -self._reward(self._s)

    # ------------------------------------------------------------------ gym interface

    def _observe(self):
        u = self._lift_input()
        if self.observation == "direct":
            o = u
        else:
            if self.observation == "even":
                u = u * u
            o = np.tanh(self._C @ u + self._b)
        o = o + self.np_random.normal(0.0, self.obs_noise, size=o.shape)
        return o.astype(np.float32)

    def _lift_input(self):
        r"""What the lift reads: a fixed function of the position and of $W$.

        For ``mult`` the log-ratio to the target; for the single ramp the position relative
        to the point of the manifold above the origin; otherwise the offset $s - s_W$.
        ``ramp2`` reads the chart itself, one clearance per tool: a clearance sensor reports
        the deviation and nothing about where along the ramp the carriage sits, so no point
        of $\mathcal{M}_W$ is distinguished and a carriage action is exactly the invisible one.
        """
        if self.dynamics == "mult":
            return np.log(self._s / self._s_w)
        if self.dynamics == "ramp2":
            return self.chart()
        if self.reward_kind == "clearance":
            return self._s - np.array([0.0, 0.0, self.clearance])
        return self._s - self._s_w

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = np.random.default_rng(seed) if seed is not None else self.np_random
        self.np_random = rng
        self._sample_context(rng)
        off = rng.uniform(-self.start_spread, self.start_spread, size=self.m)
        self._s = self._s_w * np.exp(off) if self.dynamics == "mult" else self._s_w + off
        if self.reward_kind == "clearance":
            # the carriage may start anywhere along the ramp, each tool off its clearance
            if self.dynamics == "ramp2":
                self._s = np.array([off[0], _ramp(off[0]) + self.clearance + off[1],
                                    _ramp2(off[0]) + self.clearance2 + off[2]])
            else:
                self._s = np.array([off[0], off[1], _ramp(off[0]) + self.clearance + off[2]])
        self._s = self._clip(self._s)
        self._t = 0
        return self._observe(), self._info()

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self._s = self._clip(self._f(self._s, a))
        self._t += 1
        self._steps_taken += 1
        return self._observe(), self._reward(self._s), False, self._t >= self.max_steps, self._info()

    def _info(self):
        return {"metric": float(np.mean(np.abs(self.get_position_diff_to_optimum())))}

    # ------------------------------------------------------------------ introspection

    @property
    def r(self):
        return self._s.copy()

    @property
    def r_optimal(self):
        """The point of $\\mathcal{M}_W$ nearest to the current position."""
        return self._s + self.get_position_diff_to_optimum()

    @property
    def clip_rate(self):
        """Fraction of steps whose destination hit a face of the position space.

        A position resting on a face stops moving, which is the one standing assumption
        these systems could violate by accident rather than by design.
        """
        return self._clipped / max(self._steps_taken, 1)

    def move_to_optimum(self):
        r"""Teleport to a point of $\mathcal{M}_W$, drawn at random where it is not a point.

        The two-point target picks one of the two optima, the clearance target a point of the
        manifold above a random carriage position, which gives the anchor frames of an
        anchored collection their diversity across episodes.
        """
        if self.reward_kind == "twopoint":
            self._s = self._optima[int(self.np_random.integers(2))].copy()
        elif self.reward_kind == "clearance":
            base = self.np_random.uniform(-self.start_spread, self.start_spread, size=2)
            if self.dynamics == "ramp2":
                self._s = np.array([base[0], _ramp(base[0]) + self.clearance,
                                    _ramp2(base[0]) + self.clearance2])
            else:
                self._s = np.array([base[0], base[1], _ramp(base[0]) + self.clearance])
        else:
            self._s = self._s_w.copy()
        return self._observe()
