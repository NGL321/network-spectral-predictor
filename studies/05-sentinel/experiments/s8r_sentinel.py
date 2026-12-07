"""S8r: the sentinel's test again, its directions read by each balanced pattern's least stretch (min over the hidden
channels h of |C [v; h]| / |v|) instead of S5's nearest pattern to the span of the four least-stiff motions, which
misread 4 of S8's 9 layouts where a fifth motion was nearly as soft. Everything else is S8's (s8_sentinel.py), on
seeds 12 to 14, which no stage has used. Registered before it runs (PLAN.md, 7 Dec).
"""

from common import main
from s8_sentinel import run as s8_run


def run(cfg: dict, seed: int):
    return s8_run({**cfg, "s8": cfg["s8r"]}, seed)


if __name__ == "__main__":
    main("s8r", run)
