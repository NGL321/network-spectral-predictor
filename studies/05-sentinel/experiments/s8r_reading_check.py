"""S8r, an inspection after the run: where its reading still misses, and what turns each miss.

S8r reads the directions by the stretch each pattern causes; the rest of the reading is S8's (four steps, set out in
`s9c_reading_check.py`). This rebuilds each S8r layout (seeds 12 to 14, the same named random streams, the main level)
and reads it with `s9c_reading_check.read`, without friction, three ways:

  - as S8r reads it (it reproduces the run's marks);
  - with the hidden body's own readings (noisy as any sensed body's) in place of its completion, an oracle no reading
    has, which isolates the completion;
  - with four times the runs: 80 training runs from the same named streams (drawn afresh: not S8r's 20 and 60 more),
    which shows what more evidence buys;

and both changes together. For each: the hidden body's two residual directions over the noise; whether the directions,
the bodies and the actuators come out right; and the pairing's margin, the true pairing's score over the best other's
(below 1 the true pairing wins). The springs need the graph learned and are left out. About ten seconds in all.

    python experiments/s8r_reading_check.py
"""

from __future__ import annotations

import copy
import time

import s9c_reading_check as rc
from common import CONFIGS

from nsp import config

WAYS = {"s8r": ("S8r's reading", {"friction": False, "stretch": True}),
        "s8r_hidden": ("S8r's reading, the hidden body given", {"friction": False, "stretch": True, "hidden": True}),
        "s8r_more": ("S8r's reading, four times the runs", {"friction": False, "stretch": True, "runs": 4}),
        "s8r_both": ("the hidden body given and four times the runs",
                     {"friction": False, "stretch": True, "hidden": True, "runs": 4})}
LABELS = {way: label for way, (label, _) in WAYS.items()}


def config_for_check():
    """S8r's configuration in the form `s9c_reading_check.read` reads (its section under the name s9c, no friction)."""
    cfg = copy.deepcopy(config.load(CONFIGS / "s8r.toml"))
    cfg["s9c"] = cfg.pop("s8r")
    cfg["world"]["gamma"] = 0.0
    return cfg


def check(layouts=None):
    """Every S8r layout read every way: {way: [result per layout]}."""
    rc.WAYS.update(WAYS)
    cfg = config_for_check()
    layouts = layouts or [(s, k) for s in cfg["run"]["seeds"] for k in range(cfg["s9c"]["layouts"])]
    return {way: [rc.read(cfg, s, k, way) for s, k in layouts] for way in WAYS}


def main():
    t0 = time.time()
    res = check()
    print("the hidden body's two residual directions over the noise | directions, bodies, actuators (✓ right) | the "
          "pairing's margin (the true pairing's score ÷ the best other's: below 1 the true one wins)")
    for way, rs in res.items():
        print(f"\n{LABELS[way]}: {sum(rc.right(r) for r in rs)} of {len(rs)} read right")
        for r in rs:
            print(f"  {r['seed']}·{r['layout']}  {rc.row_text(r)}")
    print(f"\n{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
