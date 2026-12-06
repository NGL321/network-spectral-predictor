"""S9c: the sentinel's test in a damped world. S8 as it stands (s8_sentinel.py: S8's new world, layouts, runs, band
and registered test, its structure read with the time-symmetric fit), with friction the same for every body
(`world.gamma`): each body's rate loses gamma times itself per second. S8's results are the undamped baseline (the
same draws, friction 0).

S9a found the time-symmetric fit still ranks every spring first under friction, every body sensed, but bends its
angles (0.13 degrees at 0.1/s at twenty runs, against 0.015 without), and S2b's design test saw the hidden body's
estimate degrade steeply with spring-angle error. Here the reading runs through a narrow band, with a hidden body
counted from what the fit leaves unexplained, which under friction also carries the misfit.
"""

from common import main
from s8_sentinel import run as s8_run


def run(cfg: dict, seed: int):
    return s8_run({**cfg, "s8": cfg["s9c"]}, seed)


if __name__ == "__main__":
    main("s9c", run)
