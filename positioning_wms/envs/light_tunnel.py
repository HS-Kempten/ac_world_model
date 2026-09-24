"""Camera and polarizer tuning on the real light tunnel (Causal Chambers, *Light Tunnel Mk2*).

``LightTunnelFocusEnv`` drives the chamber over the Remote Lab API. No simulator is
involved: every observation and every reward is a measurement. The LED colour is drawn
fresh each episode and never shown, so it is the hidden context ``W``. The agent moves
four actuators -- camera focus, sensor gain and both polarizer angles -- to bring the LED
array into focus at a prescribed exposure, and the reward is one number read off a single
frame: the image sharpness (``lattice_modulation``) weighted by how close the crop's
level sits to that exposure.

The maximum is a two-dimensional surface rather than a point, on purpose: only the
*difference* of the polarizer angles reaches the camera, and gain and transmission reach
it only through their product, so two directions of the position box are invisible to
any camera and the reward leaves them degenerate.

Needs ``CAUSALCHAMBER_ID``, ``CAUSALCHAMBER_USER`` and ``CAUSALCHAMBER_PW`` in the
environment. A step costs ~1.2 s (one batched round trip to the chamber).
"""

import gymnasium as gym
import os
import numpy as np
import tempfile

import causalchamber.lab as lab


# --------------------------------------------------------------------------- #
# sharpness
# --------------------------------------------------------------------------- #
#: Radial band (cycles/px) that brackets the LED-lattice line of the light
#: tunnel's camera image. The array's pitch images to ~21.5 px at the sharp
#: focus (0.047 cyc/px) and focus breathing walks it to ~0.055 at the ends of
#: the focus range. The line stands 1.5-2 decades above its surroundings, so
#: the exact edges are irrelevant: every band from [0.04, 0.06] to [0.025, 0.10]
#: gives the identical value and argmax on all measured sweeps.
LATTICE_BAND = (0.03, 0.09)


def lattice_modulation(img, band=LATTICE_BAND):
    """Modulation depth of the LED lattice: the chamber's MTF at one frequency.

    The regular pitch of the LED array puts a sharp line into the image's power spectrum at
    the lattice frequency (``LATTICE_BAND``), and this returns its depth,

        m = 2 * max_{f in band} |I(f)| / I(0),

    on a Hann-windowed, channel-averaged crop. It is a *sharpness* measure: defocus
    attenuates the line, and so does clipping, which flattens the LED cores into one
    saturated patch. Numerator and denominator both scale with the illumination, so ``m`` is
    invariant to it and comparable across LED colours: over the env's colour range its peak
    value spreads by 1.15x, against 2.4x for the normalized Tenengrad. Repeated frames agree
    to 0.4%, and it falls off as a gaussian in the defocus (``FOCUS_FALLOFF``).

    Parameters
    ----------
    img : ndarray
        ``(H, W)`` or ``(H, W, 3)``, channels last. Integer dtypes are read as 0-255, floats
        as already normalized. Channels are averaged rather than luminance-weighted, so a
        blue-only scene is not discounted.
    band : (float, float)
        Radial frequency band searched for the lattice line, in cycles/px.
    """
    x = np.asarray(img)
    x = x.astype(np.float64) / 255.0 if np.issubdtype(x.dtype, np.integer) else x.astype(np.float64)
    if x.ndim == 3:
        # Channels last, as the chamber hands frames over. A channel-first ``(3, H, W)``
        # observation would silently average over the columns instead, so reject it.
        if x.shape[-1] not in (1, 3):
            raise ValueError(
                f"expected (H, W) or (H, W, 3), got {x.shape}; "
                "channel-first images must be transposed to channels-last first"
            )
        x = x.mean(axis=-1)
    elif x.ndim != 2:
        raise ValueError(f"expected (H, W) or (H, W, 3), got {x.shape}")

    window = np.hanning(x.shape[0])[:, None] * np.hanning(x.shape[1])[None, :]
    mean_level = (x * window).sum()
    if mean_level <= 0.0:
        return 0.0

    power = np.abs(np.fft.fft2((x - x.mean()) * window)) ** 2
    freq = np.hypot(np.fft.fftfreq(x.shape[0])[:, None], np.fft.fftfreq(x.shape[1])[None, :])
    line = (freq >= band[0]) & (freq <= band[1])
    return float(2 * np.sqrt(power[line].max()) / mean_level)


class ExposureOutOfRange(RuntimeError):
    """No gain exposes the crop to the target: the scene is too bright or too dim.

    Raised by ``_calibrate_gain`` and caught by ``reset``, which then draws another colour.
    """


def _connect_to_chamber(config, verbose=0):
    """Open a Remote Lab session on the chamber named in the process environment."""
    try:
        chamber_id = os.environ["CAUSALCHAMBER_ID"]
        user = os.environ["CAUSALCHAMBER_USER"]
        pwd = os.environ["CAUSALCHAMBER_PW"]
    except KeyError as missing:
        raise RuntimeError(
            f"{missing.args[0]} is not set: the light tunnel needs CAUSALCHAMBER_ID, "
            "CAUSALCHAMBER_USER and CAUSALCHAMBER_PW in the environment"
        ) from None
    credentials = f"""[api_keys]\nuser = {user}\npassword = {pwd}"""

    with tempfile.NamedTemporaryFile(mode="w+", encoding="utf-8") as tmp:
        tmp.write(credentials)
        tmp.flush()
        return lab.Chamber(
            chamber_id=chamber_id, config=config, credentials_file=tmp.name, verbose=verbose
        )


class LightTunnelFocusEnv(gym.Env):
    """Camera and polarizer tuning on the *real* light tunnel.

    The chamber's camera looks down the tunnel at a hexagonal array of LEDs through a pair
    of linear polarizers. The position ``r`` collects four actuators -- the camera's
    ``focus`` and sensor ``gain`` (integers in ``[0, ACTUATOR_MAX]``) and the angles of both
    polarizers (degrees over ``POL1_RANGE`` / ``POL2_RANGE``) -- each normalized to
    ``[0, 1]`` over its own travel, so one scalar ``action_scale`` serves all four. Actions
    are increments on ``r``, as in the sibling envs.

    Every ``reset`` draws an LED colour and never shows it: ``W = colour`` is the context of
    the paper's ``s' = f(s, a, W)``, ``R(s, W)``. It enters by fixing how much light a given
    gain delivers, hence where the exposure is right.

    Reward
    ------
    One number off one frame::

        R(s, W) = lattice_modulation(crop) / MODULATION_AT_OPTIMUM
                  * exp(-EXPOSURE_WEIGHT * log(crop_level / EXPOSURE_TARGET)^2)

    i.e. how sharply the lattice is imaged, weighted by how close the frame sits to the
    prescribed exposure. Nothing outside the camera enters it and no per-episode calibration
    does either. It is bounded in ``[0, 1]`` and attains ``REWARD_AT_OPTIMUM = 1`` on the
    optimum. The constants are measurements; each carries a note in its comment.

    The maximum is a two-dimensional surface in the four-dimensional position box, and both
    flat directions are physics. By Malus' law the polarizer pair passes
    ``cos^2(theta_2 - theta_1)``, so turning both stages together changes no frame. And
    ``lattice_modulation`` is invariant to the illumination, so gain and polarizers reach the
    reward only through the scalar crop level, and attenuating with one while opening the
    other returns the same frame. Both directions are unobservable from the camera and the
    reward does not pretend otherwise: an action-coordinate chart may have rank ``l < d``,
    and these are its fibers.

    Action coordinates
    ------------------
    ``chart()`` returns the rank-two chart, both coordinates measured on the frame,

        u = (focus - OPTIMAL_FOCUS) / action_scale                       (defocus, in actions)
        w = log(crop_level / EXPOSURE_TARGET) / LOG_LEVEL_PER_ACTION     (exposure, in actions)

    with ``gain_matrix`` its ``B`` and the optimum ``M_W = {u = 0, w = 0}``. The sharpness
    falls off as a gaussian in the defocus (``FOCUS_FALLOFF``, measured) and the exposure
    factor is given the same gaussian shape in ``w``, so

        R = exp(-FOCUS_FALLOFF * (u^2 + w^2)) = rho(||g(s)||),

    a strictly decreasing profile of the chart norm. Measured at 80 positions drawn
    uniformly over the position box, the rank correlation between ``R`` and ``-||g(s)||``
    is 0.988.

    Two caveats. The crop level is not quite independent of the focus (it rises by about 4%
    per action of defocus, an even function that vanishes at the optimum), so the chart is
    affine only near the optimum. And one action of gain moves ``log(level)`` by 0.15-0.35
    depending on where the context's optimal gain sits, so ``B`` depends on the context,
    which is what the reset-time calibration measures.

    A single frame gives neither the sign of the defocus nor the sign of the exposure error
    (the agent knows neither the colour nor the transmission). Two frames at a known
    displacement do, so reading the context off this env takes a probing action.

    Cost
    ----
    Every step is one batched round trip to the chamber (four SETs and a MSR), ~1.2 s, plus
    the polarizer moves. ``reset`` spends up to ``len(EXPOSURE_SCAN)`` further round trips
    locating the gain that exposes the frame to ``EXPOSURE_TARGET`` at the reference angles.
    That scan fixes ``r_optimal`` (a distinguished point of ``M_W`` for the offline collector
    to anchor at) and the gain column of ``gain_matrix``; it does not enter the reward.
    """

    CONFIG = "camera_fast"
    #: Side of the square frames the chamber returns; the crop is expressed in those pixels.
    FRAME_SIZE = 1024
    #: (row, column) of the LED array in the frame, and the side of the crop the reward and
    #: the observation are computed on: 192 px covers the ~180 px array with a small margin.
    CROP_CENTER = (505, 570)
    CROP_SIZE = 192
    ACTUATORS = ("focus", "gain", "pol_1", "pol_2")
    ACTUATOR_MAX = 63

    #: Camera and illumination settings the env does not control but the reward depends on,
    #: pinned once per episode. White balance at unity gain (the chamber default boosts red,
    #: which pushed red-heavy colours' exposure optimum onto the actuator floor); IR and UV LEDs
    #: off (IR at full scale reads as veiling glare and drops the modulation from 1.37 to 0.09).
    FIXED_SETTINGS = {
        "gain_red": 0,
        "gain_blue": 0,
        **{f"led_{station}_{band}": 0 for station in (1, 2, 3) for band in ("ir", "uv")},
    }

    #: Travel of the two polarizer stages, in degrees. Offset against each other so that the
    #: relative angle ``delta = theta_2 - theta_1`` covers ``[0, 90]`` exactly, the widest
    #: interval on which ``cos^2`` is injective: one light level is one relative angle. Both
    #: stages accept ``[-180, 180]``; 45 degrees each makes the flat diagonal
    #: ``theta_2 - theta_1 = const`` cross the whole box.
    POL1_RANGE = (-45.0, 0.0)
    POL2_RANGE = (0.0, 45.0)
    #: Relative angle the reset-time gain scan runs at, in degrees, and the polarizer
    #: component of ``r_optimal``: the centre of the box and the angle at which ``log cos^2``
    #: is least curved, i.e. where the exposure coordinate is closest to affine.
    REFERENCE_DELTA = 45.0

    #: Measured angles of the two polarizer stages, in degrees. Sensor channels in their own
    #: right (commanded to the same angle the two read up to ~1.5 degrees apart). The reward
    #: does not read them; they go to ``info`` and the self-check below.
    SENSOR_ANGLES = ("angle_1", "angle_2")
    #: How far the measured relative angle may sit from the commanded one, in degrees, before
    #: ``reset`` refuses the episode; checked once per episode from a relative angle of at
    #: least ``ANGLE_CHECK_MINIMUM``.
    ANGLE_TOLERANCE = 5.0
    ANGLE_CHECK_MINIMUM = 10.0

    #: Focus that maximizes the sharpness, in actuator units. Colour-independent: fine sweeps
    #: at the exposure target put the argmax at 19 +- 1, i.e. +-0.08 of an action.
    OPTIMAL_FOCUS = 19
    #: ``lattice_modulation`` at the optimum, which normalizes the sharpness factor to one.
    #: Measured 1.33-1.39 across colours and gains, a spread of a few percent.
    MODULATION_AT_OPTIMUM = 1.36
    #: Level the exposure factor asks the channel-averaged crop to reach, in 8-bit units: the
    #: level at which the camera images the lattice best (modulation 1.34 at 5-8, lower on
    #: both sides: quantization-limited below, clipping-limited above). Absolute rather than
    #: relative to the scene, so that the optimal gain tracks the hidden colour.
    EXPOSURE_TARGET = 6.0
    #: Curvature of the sharpness in defocus: ``-log(m / m*) = FOCUS_FALLOFF * u^2`` with
    #: ``u`` the defocus in actions. Measured 0.312 and 0.316 on two colours, with the free
    #: exponent fitting at 1.7-2.4, i.e. a gaussian. A description of the hardware, not a
    #: setting: it enters the reward only through ``EXPOSURE_WEIGHT``.
    FOCUS_FALLOFF = 0.31
    #: How much one action moves ``log(crop level)`` at the optimum, which turns the exposure
    #: error into actions. The norm of the per-action gradient runs 0.28 to 0.43 over the
    #: measured contexts (the gain component varies with the optimal gain); 0.38 is its
    #: middle. Only the basin's shape depends on it, not the radiality of the reward.
    LOG_LEVEL_PER_ACTION = 0.38
    #: How much one action of either polarizer moves ``log(crop level)`` at the reference
    #: angle. Colour-independent (0.173 and 0.174 measured); only ``gain_matrix`` reads it.
    POLARIZER_LOG_LEVEL_PER_ACTION = 0.17
    #: Stiffness of the exposure factor, ``exp(-EXPOSURE_WEIGHT * log^2(L / L*))``. Not tuned:
    #: ``FOCUS_FALLOFF / LOG_LEVEL_PER_ACTION ** 2`` makes the exposure coordinate fall off
    #: exactly as fast per action as the defocus, which makes ``R`` a function of ``||g(s)||``.
    EXPOSURE_WEIGHT = FOCUS_FALLOFF / LOG_LEVEL_PER_ACTION**2
    #: Value of the reward at the optimum; what ``metric`` measures the optimality gap against.
    REWARD_AT_OPTIMUM = 1.0

    #: Gains the reset calibration measures the level at, in actuator units. The level is
    #: strictly monotone in gain, so the scan stops at the first crossing of ``EXPOSURE_TARGET``
    #: and interpolates in ``(gain, log level)``. Measured per episode rather than fitted: the
    #: camera tone-maps and the LEDs are nonlinear at low settings, and a log-separable fit in
    #: (brightness, transmission, gain) leaves a 22% residual.
    EXPOSURE_SCAN = (0, 9, 18, 27, 36, 45, 54, 63)

    #: Per-channel contribution to the crop level at equal settings, normalized so that a
    #: grey's weighted brightness equals its channel sum (green leads, blue trails, following
    #: the sensor's response). An empirical equalizer for the colour draw, not a photometric
    #: law: it centres ``_sample_color`` well enough that ``GAIN_OPTIMUM_BAND`` is usually met
    #: on the first draw; that it is met at all is guaranteed by resampling.
    CHANNEL_WEIGHTS = (1.016, 1.342, 0.642)
    #: Dirichlet concentration of the hue draw. Above 1, so that near-pure colours are rare.
    HUE_CONCENTRATION = 3.0
    #: Band the measured exposure optimum has to fall in, as a fraction of the gain travel,
    #: or ``reset`` draws another colour. This is what guarantees the optimum surface passes
    #: through the interior with a window of one full action on either side.
    GAIN_OPTIMUM_BAND = (0.2, 0.8)
    #: Colours ``reset`` may draw before giving up. Each costs one calibration scan, so this
    #: is a wall-clock budget as much as a retry count.
    MAX_COLOR_DRAWS = 6

    def __init__(
        self,
        max_episode_steps=50,
        action_scale=0.2,
        brightness_range=(6.5, 11.0),
        start_spread=None,
        crop_size=None,
        goal_threshold=0.05,
        chamber=None,
        always_reconnect=False,
        cache=False,
        verbose=0,
    ):
        """Parameters
        ----------
        max_episode_steps : int
            Truncation horizon. At ~1.2 s per step this is also the wall clock.
        action_scale : float
            Travel that one unit of action moves, in normalized position units; 0.2 is 12.6
            actuator steps of focus or gain and 9 degrees of either polarizer. The action space
            itself is ``[-1, 1]^4``.
        brightness_range : (float, float)
            Range the *weighted* brightness ``CHANNEL_WEIGHTS . colour`` is drawn from,
            log-uniformly. The default is the band on which the exposure optimum stays inside
            ``GAIN_OPTIMUM_BAND`` at the reference angle: above ~12 the LED cores saturate the
            sensor, below ~4 the lattice is quantization-limited and the modulation collapses.
        start_spread : float or None
            If set, the start is drawn within this distance of ``r_optimal`` per coordinate
            instead of over the whole box (beyond focus ~48 the array is one blurred blob and
            the sharpness is a flat shelf).
        crop_size : int or None
            Side of the crop, default ``CROP_SIZE``. Reward and observation are computed on it.
            Do not go below ~64: the lattice period is 21.5 px.
        goal_threshold : float or None
            Terminate once ``compute_distance()`` -- the distance to the optimum *surface* --
            falls below this. ``None`` never terminates early.
        chamber : lab.Chamber or None
            An existing session to drive; ``None`` connects on first use. Connecting resets the
            hardware (~7 s), and the Remote Lab admits one session at a time.
        always_reconnect : bool
            Re-open the session on every ``reset``.
        cache : bool
            Reuse the frame already measured for a command tuple within the same episode. Saves
            a round trip per repeated state at the cost of freezing out drift and the
            measurement noise (0.4% on the modulation, 1.2% on the level).
        verbose : int
            Passed to ``lab.Chamber``.
        """
        super().__init__()

        self.max_episode_steps = int(max_episode_steps)
        self.action_scale = float(action_scale)
        self.brightness_range = tuple(float(b) for b in brightness_range)
        self.start_spread = None if start_spread is None else float(start_spread)
        self.crop_size = int(self.CROP_SIZE if crop_size is None else crop_size)
        self.goal_threshold = None if goal_threshold is None else float(goal_threshold)
        self.always_reconnect = bool(always_reconnect)
        self.cache = bool(cache)
        self.verbose = int(verbose)

        self.n_actions = len(self.ACTUATORS)
        # ``[-1, 1]^4``, as every other env here; the magnitude lives in ``action_scale``
        # and is applied in ``step``, because the trainers scale a *unit* action themselves.
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(self.n_actions,), dtype=np.float32
        )
        self.observation_space = gym.spaces.Box(
            low=0.0,
            high=1.0,
            shape=(3, self.crop_size, self.crop_size),
            dtype=np.float32,
        )

        self.chamber = chamber
        self.color = None
        self.img = None
        self.r = np.full(self.n_actions, 0.5)
        self._elapsed_steps = 0
        self._angles = (np.nan, np.nan)
        self._optimal_gain = None
        self._gain_log_slope = None
        self._frames = {}

    # ------------------------------------------------------------------ #
    # hardware
    # ------------------------------------------------------------------ #
    def _ensure_chamber(self):
        if self.chamber is None:
            self.chamber = _connect_to_chamber(self.CONFIG, self.verbose)
        return self.chamber

    def _crop(self, frame):
        row, col = self.CROP_CENTER
        half = self.crop_size // 2
        return frame[row - half : row + half, col - half : col + half]

    def _angle_range(self, index):
        return self.POL1_RANGE if index == 0 else self.POL2_RANGE

    def _commands(self, r=None):
        """``r`` in [0, 1]^4 as the commands the chamber takes.

        Focus and gain quantize to 64 steps, so the reward is a step function of those two.
        The polarizers are float angles, rounded to 0.1 degrees so that the cache key is well
        defined.
        """
        r = self.r if r is None else r
        r = np.clip(np.asarray(r, dtype=float).reshape(self.n_actions), 0.0, 1.0)
        angles = []
        for index, value in enumerate(r[2:]):
            low, high = self._angle_range(index)
            angles.append(round(float(low + (high - low) * value), 1))
        return {
            "focus": int(round(self.ACTUATOR_MAX * r[0])),
            "gain": int(round(self.ACTUATOR_MAX * r[1])),
            "pol_1": angles[0],
            "pol_2": angles[1],
        }

    def _reference_commands(self, gain):
        """The commands the reset-time gain scan measures at: the optimal focus and the
        polarizers at ``REFERENCE_DELTA``, centred in their box.
        """
        half = 0.5 * self.REFERENCE_DELTA
        return {
            "focus": int(self.OPTIMAL_FOCUS),
            "gain": int(gain),
            "pol_1": round(-half, 1),
            "pol_2": round(half, 1),
        }

    def _measure_commands(self, commands):
        """One round trip: set exactly these commands and take one frame.

        Uncached and indifferent to ``self.r``, which the reset-time gain calibration needs.
        Returns the cropped image and the two angle-sensor readings.
        """
        chamber = self._ensure_chamber()
        batch = chamber.new_batch()
        for name, value in commands.items():
            batch.set(name, value)
        batch.measure(n=1)
        observations, frames = batch.submit()
        missing = set(self.SENSOR_ANGLES) - set(observations.columns)
        if missing:
            raise RuntimeError(
                f"chamber configuration {self.CONFIG!r} does not report {sorted(missing)}; "
                f"measured variables are: {sorted(observations.columns)}"
            )
        angles = tuple(float(observations[name].iloc[-1]) for name in self.SENSOR_ANGLES)
        return self._crop(frames[0]), angles

    def _measure(self, r=None):
        """Set the four actuators and take one frame."""
        commands = self._commands(r)
        key = tuple(commands.values())
        if self.cache and key in self._frames:
            return self._frames[key]
        measurement = self._measure_commands(commands)
        if self.cache:
            self._frames[key] = measurement
        return measurement

    def _observation(self, img):
        return np.transpose(img.astype(np.float32) / 255.0, (2, 0, 1))

    def _check_measured_angle(self):
        """Refuse an episode whose angle sensors disagree with the command.

        Catches a stage that is not moving and angles reported in something other than degrees.
        Only meaningful away from alignment, hence the minimum.
        """
        commanded = self._commands()
        delta = commanded["pol_2"] - commanded["pol_1"]
        measured = self._angles[1] - self._angles[0]
        if abs(delta) < self.ANGLE_CHECK_MINIMUM or not np.isfinite(measured):
            return
        if abs(abs(measured) - abs(delta)) > self.ANGLE_TOLERANCE:
            raise RuntimeError(
                f"{self.SENSOR_ANGLES} report a relative angle of {measured:.2f} where "
                f"{delta:.2f} degrees were commanded; check that they are reported in "
                "degrees and that both stages move"
            )

    # ------------------------------------------------------------------ #
    # what the camera says
    # ------------------------------------------------------------------ #
    @staticmethod
    def crop_level(img):
        """Mean of the channel-averaged crop, in 8-bit units: what the exposure reads.

        The plain mean rather than a high percentile because it stays strictly monotone in the
        light over the whole gain range (a percentile saturates once the LED cores reach 255).
        Expects the raw 0-255 crop, as ``lattice_modulation`` does.
        """
        return float(np.asarray(img, dtype=np.float64).mean())

    def _reward(self, img=None):
        """Normalized sharpness, weighted by how close the exposure is to its target.

        Both factors are read off the same single frame and no calibration enters either.
        """
        img = self.img if img is None else img
        sharpness = lattice_modulation(img) / self.MODULATION_AT_OPTIMUM
        exposure = np.log(max(self.crop_level(img), 1e-6) / self.EXPOSURE_TARGET)
        return float(sharpness * np.exp(-self.EXPOSURE_WEIGHT * exposure**2))

    # ------------------------------------------------------------------ #
    # action coordinates
    # ------------------------------------------------------------------ #
    def chart(self, img=None):
        """``g(s)``: the action coordinates of the current position, in actions.

        Rank two in a four-dimensional position box: the defocus, which the focus actuator alone
        decides, and the exposure error, which gain and polarizers reach only through the light.
        Its kernel is the two flat directions of the reward and ``M_W = g^{-1}(0)``. The second
        component is *measured* off the same frame the reward is, so the chart carries the
        camera's response and the colour with it; see the class docstring for the caveats.
        """
        img = self.img if img is None else img
        defocus = (self.r[0] - self.OPTIMAL_FOCUS / self.ACTUATOR_MAX) / self.action_scale
        exposure = np.log(max(self.crop_level(img), 1e-6) / self.EXPOSURE_TARGET)
        return np.array([defocus, exposure / self.LOG_LEVEL_PER_ACTION], dtype=float)

    @property
    def gain_matrix(self):
        """``B``: how one unit of action moves the chart, a ``2 x 4`` matrix of rank two.

        The focus row is the identity by construction. The exposure row is the measured
        log-level gradient: the gain component is this episode's, from the reset scan, and the
        polarizer components are ``+-POLARIZER_LOG_LEVEL_PER_ACTION``, equal and opposite
        because only the difference of the angles reaches the camera. Exact at the optimum,
        first-order away from it.
        """
        slope = self._gain_log_slope
        if slope is None:
            raise RuntimeError("gain_matrix is only defined after reset()")
        polarizer = self.POLARIZER_LOG_LEVEL_PER_ACTION
        return np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [
                    0.0,
                    slope / self.LOG_LEVEL_PER_ACTION,
                    polarizer / self.LOG_LEVEL_PER_ACTION,
                    -polarizer / self.LOG_LEVEL_PER_ACTION,
                ],
            ]
        )

    def get_position_diff_to_optimum(self):
        """The smallest displacement of ``r`` that lands on the optimum surface.

        With a degenerate optimum there is no single ``r_optimal - r`` to report; this is the
        minimum-norm solution of ``B a = -g(s)``, in position units. It vanishes exactly on
        ``M_W`` and ignores displacements along the flat directions.
        """
        step = -np.linalg.pinv(self.gain_matrix) @ self.chart()
        return self.action_scale * step

    def compute_distance(self):
        """Distance to the optimum *surface*, in normalized position units: the norm of
        ``get_position_diff_to_optimum`` rather than of ``r_optimal - r``.
        """
        return float(np.linalg.norm(self.get_position_diff_to_optimum()))

    # ------------------------------------------------------------------ #
    # colour context
    # ------------------------------------------------------------------ #
    def _sample_color(self):
        """A random LED colour whose *weighted* brightness is log-uniform over
        ``brightness_range``, as three 0-255 channels.

        The weighting (``CHANNEL_WEIGHTS``) makes the draw track the light that reaches the
        sensor rather than the channel sum. The hue is Dirichlet with concentration
        ``HUE_CONCENTRATION`` so that near-pure colours, whose dim channels are
        quantization-limited, are rare.
        """
        lo, hi = self.brightness_range
        target = float(np.exp(self.np_random.uniform(np.log(lo), np.log(hi))))
        hue = self.np_random.dirichlet(np.full(3, self.HUE_CONCENTRATION))
        weights = np.asarray(self.CHANNEL_WEIGHTS, dtype=float)
        color = np.maximum(np.round(target * hue / max(float(hue @ weights), 1e-9)), 0)
        color = color.astype(int)
        if color.sum() == 0:  # rounding can empty a very dim draw
            color[self.np_random.integers(3)] = 1
        return color

    def _set_scene(self, color):
        """Light the LEDs and pin the frame size and ``FIXED_SETTINGS``. The polarizers are
        position coordinates and are not set here.
        """
        chamber = self._ensure_chamber()
        batch = chamber.new_batch()
        batch.set("image_size", self.FRAME_SIZE)
        for name, value in self.FIXED_SETTINGS.items():
            batch.set(name, value)
        for name, value in zip(("red", "green", "blue"), color):
            batch.set(name, int(value))
        batch.measure(n=1)
        batch.submit()

    def _calibrate_gain(self):
        """Measure the gain that exposes the crop to ``EXPOSURE_TARGET``, in actuator units.

        Run once per ``reset``, at the optimal focus and the reference polarizer angles, so
        what comes back is a point of the optimum surface. Returns that gain and the local slope
        of ``log(level)`` per action, the gain column of ``gain_matrix``. None of this reaches
        the reward.

        Raises ``ExposureOutOfRange`` when no gain reaches the target: the optimum surface would
        then leave the position box through the gain face.
        """
        gains, levels = [], []
        for gain in self.EXPOSURE_SCAN:
            img, _ = self._measure_commands(self._reference_commands(gain))
            gains.append(float(gain))
            levels.append(self.crop_level(img))
            if levels[-1] >= self.EXPOSURE_TARGET:
                break

        if levels[0] >= self.EXPOSURE_TARGET:
            raise ExposureOutOfRange(
                f"colour {tuple(int(c) for c in self.color)} already reads {levels[0]:.2f} at "
                f"gain 0, above the exposure target {self.EXPOSURE_TARGET}: its optimum is on "
                f"the actuator floor. Lower brightness_range or raise EXPOSURE_TARGET"
            )
        if levels[-1] < self.EXPOSURE_TARGET:
            raise ExposureOutOfRange(
                f"colour {tuple(int(c) for c in self.color)} only reaches {levels[-1]:.2f} at "
                f"gain {gains[-1]:.0f}, below the exposure target {self.EXPOSURE_TARGET}: its "
                f"optimum is on the actuator ceiling. Raise brightness_range or lower "
                f"EXPOSURE_TARGET"
            )
        # The loop stopped at the first crossing, so the bracket is the last interval.
        # Interpolate in log level, then settle the last actuator unit by measurement: gain
        # is quantized to an integer, so the optimum is one of the two integers bracketing
        # the crossing, and comparing them removes the interpolation error from ``r_optimal``.
        lo, hi = np.log(levels[-2]), np.log(levels[-1])
        span = gains[-1] - gains[-2]
        slope = (hi - lo) / span * self.ACTUATOR_MAX * self.action_scale
        fraction = (np.log(self.EXPOSURE_TARGET) - lo) / (hi - lo)
        crossing = gains[-2] + fraction * span
        candidates = {
            int(np.clip(g, 0, self.ACTUATOR_MAX)) for g in (np.floor(crossing), np.ceil(crossing))
        }
        best, error = None, None
        for gain in sorted(candidates):
            img, _ = self._measure_commands(self._reference_commands(gain))
            deviation = abs(np.log(max(self.crop_level(img), 1e-6) / self.EXPOSURE_TARGET))
            if error is None or deviation < error:
                best, error = gain, deviation
        return float(best), float(slope)

    # ------------------------------------------------------------------ #
    # gym API
    # ------------------------------------------------------------------ #
    def _draw_context(self, options):
        """Light a colour whose exposure optimum is interior, and calibrate it.

        Draws up to ``MAX_COLOR_DRAWS`` colours and keeps the first whose exposure optimum lands
        inside ``GAIN_OPTIMUM_BAND``; rejection rather than construction, because the crop level
        admits no usable model in the colour (see ``CHANNEL_WEIGHTS``). A colour pinned through
        ``options`` is taken as given, one draw and no band check.
        """
        pinned = "color" in options
        attempts = 1 if pinned else self.MAX_COLOR_DRAWS
        low, high = self.GAIN_OPTIMUM_BAND
        for attempt in range(attempts):
            last = attempt == attempts - 1
            self.color = np.asarray(options["color"] if pinned else self._sample_color(), dtype=int)
            self._set_scene(self.color)
            try:
                self._optimal_gain, self._gain_log_slope = self._calibrate_gain()
            except ExposureOutOfRange:
                if pinned or last:
                    raise
                continue
            if pinned or low <= self._optimal_gain / self.ACTUATOR_MAX <= high:
                return
            if last:
                raise RuntimeError(
                    f"{attempts} colours drawn and none put the exposure optimum inside "
                    f"{self.GAIN_OPTIMUM_BAND} of the gain travel; the last was "
                    f"{tuple(int(c) for c in self.color)}, whose optimum is gain "
                    f"{self._optimal_gain:.0f}/{self.ACTUATOR_MAX}. Re-centre brightness_range"
                )

    def reset(self, seed=None, options=None):
        """Draw a context and a start position; ``options`` may pin either.

        ``options={"color": (r, g, b)}`` fixes the LED context and
        ``options={"start": (focus, gain, pol_1, pol_2)}`` the start, in normalized
        position units -- for evaluation protocols that need the same episode twice.
        """
        super().reset(seed=seed)
        options = options or {}
        self._elapsed_steps = 0
        self._frames = {}

        if self.always_reconnect:
            self.chamber = None

        self._draw_context(options)

        if "start" in options:
            self.r = np.clip(np.asarray(options["start"], dtype=float), 0.0, 1.0)
        elif self.start_spread is None:
            self.r = self.np_random.uniform(0.0, 1.0, size=self.n_actions)
        else:
            self.r = np.clip(
                self.r_optimal
                + self.np_random.uniform(-self.start_spread, self.start_spread, self.n_actions),
                0.0,
                1.0,
            )

        self.img, self._angles = self._measure()
        self._check_measured_angle()
        return self._observation(self.img), self._info()

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=float).reshape(self.n_actions), -1.0, 1.0)
        self._elapsed_steps += 1
        self.r = np.clip(self.r + self.action_scale * action, 0.0, 1.0)

        self.img, self._angles = self._measure()
        reward = self._reward()

        truncated = self._elapsed_steps >= self.max_episode_steps
        terminated = bool(
            self.goal_threshold is not None and self.compute_distance() < self.goal_threshold
        )
        return self._observation(self.img), reward, terminated, truncated, self._info(reward)

    def _info(self, reward=None):
        """``metric`` follows the sibling envs' convention (positive, lower is better): the
        optimality gap in reward units, which needs no calibration and no decision about the
        two degenerate directions.
        """
        if reward is None:
            reward = self._reward()
        commands = self._commands()
        measured_delta = self._angles[1] - self._angles[0]
        return {
            "metric": max(self.REWARD_AT_OPTIMUM - reward, 0.0),
            "reward": reward,
            "color": self.color.copy(),
            "level": self.crop_level(self.img),
            "modulation": lattice_modulation(self.img),
            "chart": self.chart(),
            "delta": commands["pol_2"] - commands["pol_1"],
            "delta_measured": measured_delta,
            "transmission": float(np.cos(np.deg2rad(measured_delta)) ** 2),
            "optimal_gain": self._optimal_gain,
            "commands": commands,
        }

    def close(self):
        """Drop the session. The Remote Lab API has no explicit teardown."""
        self.chamber = None

    # ------------------------------------------------------------------ #
    # introspection (the r / r_optimal / compute_distance interface)
    # ------------------------------------------------------------------ #
    @property
    def r_optimal(self):
        """*A* point of the optimum surface for the current context, not the only one.

        The distinguished point where the focus is optimal, the polarizers sit at
        ``REFERENCE_DELTA`` centred in their box, and the gain is the one ``_calibrate_gain``
        measured for this episode. The offline collector anchors its walks here; what the
        reward is scored against is ``compute_distance``, the distance to the whole surface.
        Reported normalized, like ``r``.
        """
        if self.color is None or self._optimal_gain is None:
            raise RuntimeError("r_optimal is only defined after reset()")
        half = 0.5 * self.REFERENCE_DELTA
        low_1, high_1 = self.POL1_RANGE
        low_2, high_2 = self.POL2_RANGE
        return np.array(
            [
                self.OPTIMAL_FOCUS / self.ACTUATOR_MAX,
                self._optimal_gain / self.ACTUATOR_MAX,
                (-half - low_1) / (high_1 - low_1),
                (half - low_2) / (high_2 - low_2),
            ],
            dtype=float,
        )

    def move_to_optimum(self):
        """Drive to ``r_optimal`` and return the fresh observation.

        A mid-episode move for the offline collector's anchored walks: step counter, context
        and RNG are untouched.
        """
        self.r = self.r_optimal
        self.img, self._angles = self._measure()
        return self._observation(self.img)

    @property
    def max_steps(self):
        """Truncation horizon under the name the trainers use: they *assign* ``env.max_steps``
        to switch between collection and evaluation episode lengths.
        """
        return self.max_episode_steps

    @max_steps.setter
    def max_steps(self, value):
        self.max_episode_steps = int(value)

    def compute_objective(self):
        """``O(s) = -R``, the level whose negative this env's reward is.

        The offline collector stores anchored walks goal-ward and needs the level per frame,
        including the anchor frame no executed step produced. Reads the cached crop, not the
        chamber.
        """
        return -self._reward()

    @property
    def dataset_key(self):
        """What distinguishes this env's data from a file of an earlier version of the same
        class: keyed on the actuator count, so the key keeps telling the truth if the position
        space changes again.
        """
        return f"{self.n_actions}act"

    @property
    def name(self):
        return "lighttunnel_focus"
