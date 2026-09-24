"""Exceptions an env may raise that the dataset collector knows how to handle.

At the package top level rather than under ``positioning_wms/envs`` so that the collector
in ``positioning_wms/data.py`` can catch ``BallNotDetected`` without importing the env
package, whose ``__init__`` loads torch and sapien.
"""


class BallNotDetected(RuntimeError):
    """The vision pipeline could not locate the ball, and retrying did not help.

    Raised by ``AbsoluteRealBoltEnv`` once its retries are exhausted. The collector drops
    the episode in progress and redraws it rather than storing a transition whose position,
    and hence reward, metric and objective, is unknown.
    """
