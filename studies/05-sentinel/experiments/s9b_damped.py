"""S9b: the graph's own prediction in a damped world. S0's world, layouts, runs and graph (the same named random
streams), every body sensed and the springs known, with friction the same for every body at each of `frictions`.

The graph is S0's: difference edges along the springs, split vertices, two hops, a linear readout, its tanks tuned to
the training runs' band (their decay is the reservoir's own, `ring_decay`, whatever the world's friction). Its edges
are learned as S0 learns them (`crossfit`: 60 Adam steps on the energy cross-fitted over all 20 training runs) and set
along the true axes (`true`); both are scored against the exact Kalman filter of the damped world, on the clean next
tilt, as S0 scores them, with Part 1's tank readout beside them and each spring's cost in angle (S0's diagnostics).
Friction takes the swing away (a run keeps about a fifth of it at 0.1/s, 1 to 2% at 0.3/s), so what each run says
about the world fades; the question is whether a reservoir whose memory has its own fixed decay still predicts a world
that forgets on its own schedule. S0's results are the undamped baseline (the same runs' draws, friction 0).
"""

import copy
import os

import numpy as np
import torch
from common import finished, main
from s0_edges import setting as s0_setting


def run(cfg: dict, seed: int):
    torch.set_num_threads(os.cpu_count() or 1)
    p = cfg["s9b"]
    rows, arrays = [], {}
    for g in p["frictions"]:
        c = copy.deepcopy(cfg)
        c["world"]["gamma"] = g
        c["s0"] = p
        for k in range(p["layouts"]):                   # one setting at a time: learning needs ~3.4 GB
            for q in p["levels"]:
                row, arr = finished((g, k, q), lambda c=c, k=k, q=q: s0_setting(c, seed, k, q))
                rows.append({**row, "friction": g})
                arrays.update({f"{key}/{g}": v for key, v in arr.items()})
    summary = {}
    for g in p["frictions"]:
        for q in p["levels"]:
            sel = [r for r in rows if r["q"] == q and r["friction"] == g]
            summary[f"{g}/{q}"] = {a: float(np.median([r["arms"][a]["over_exact"] for r in sel])) for a in p["arms"]}
            summary[f"{g}/{q}"]["part1"] = float(np.median([r["part1"] for r in sel]))
    return {"rows": rows, "summary": summary, "sigma": p["noise"] * p["amplitude"]}, arrays


if __name__ == "__main__":
    main("s9b", run)
