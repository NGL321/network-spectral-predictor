"""R1w: when does ringing water beat settling water?

Everything but the tank is R1's: the same layouts, runs and oracle (random streams are named per layout and run, so
every tank sees the same data). Scored on the clean next tilt against the exact Kalman filter, at R1's three rate-jolt
levels, with the shared readout at one and two hops.

At R1's size, 8 numbers per direction (the current reading plus 7 of memory):
  diffusive      R1's tank: seven decays at 1, 2, 4, ..., 64 ticks
  mixed_offset   the fast decays (1, 2, 4 ticks) kept, the slow half ringing: decay times 16 and 64 ticks, periods 32
                 and 128 (outside the networks' band)
  mixed_aligned  the same with periods 32 and 64: the slow mode rings near the lone pendulum's period (62.8 ticks)
At 14 numbers per direction: R1's tank plus 6 more, three ways
  half_octave    decays at 1, 1.4, 2, 2.8, ..., 64 ticks: denser, no ringing
  ring_band      R1's tank plus three ringing modes fading over 32 ticks, with periods read off the training runs'
                 spectrum (the power-weighted 20/50/80% quantiles of frequency): the data's own band
  ring_slow      the same at twice those periods (below the band)
  ring_fast      the same at half those periods (above the band)
The first R1w (3 Dec) also had two slow-ringing tanks without fast decays; they lost clearly and are not rerun.
"""

import copy

import numpy as np
from common import main

import r1_tanks

VARIANTS = ("diffusive", "mixed_offset", "mixed_aligned", "half_octave", "ring_band", "ring_slow", "ring_fast")


def tank_params(p, variant):
    if variant == "diffusive":
        return {"tank": "diffusive", "traces": p["traces"]}
    if variant == "half_octave":
        return {"tank": "diffusive", "traces": p["half_octave_traces"], "ratio": 2**0.5}
    if variant.startswith("ring_"):
        return {"tank": "ringing", "traces": p["traces"], "ring_decay": p["ring_decay"],
                "ring_scale": p["ring_scales"][variant.split("_")[1]]}
    periods = p[f"mixed_{variant.split('_')[1]}_periods"]
    fast = list(p["mixed_fast"])
    return {"tank": "wave", "wave_timescales": fast + list(p["mixed_ring_timescales"]),
            "wave_freqs": [0.0] * len(fast) + [2 * np.pi / T for T in periods]}


def run(cfg: dict, seed: int):
    p = cfg["r1w"]
    out_m, out_a = {"variants": {}}, {}
    for variant in VARIANTS:
        pv = {**copy.deepcopy(p), **tank_params(p, variant), "light": True}
        m, a = r1_tanks.run({"world": cfg["world"], "run": cfg["run"], "r1": pv}, seed)
        rows = m["per_layout"]
        out_m["variants"][variant] = {
            "summary": m["summary"], "learned": m["learned_numbers_layout0"], "features": m["tank_features"],
            "errors": [row["errors"] for row in rows], "clean": [row["clean"] for row in rows],
            "state_vs_oracle": [row["state_vs_oracle"] for row in rows],
            "ring_periods": [row.get("ring_periods") for row in rows],
        }
        out_m["mode_periods"] = [row["mode_periods"] for row in rows]
        out_m["oracle_memory"] = [row["oracle_memory"] for row in rows]
        out_m["models"] = m["models"]
        out_a[f"kernels_{variant}"] = a["kernels"]
    return out_m, out_a


if __name__ == "__main__":
    main("r1w", run)
