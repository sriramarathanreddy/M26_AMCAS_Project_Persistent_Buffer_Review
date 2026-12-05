"""STT-MRAM with a DDR4 interface (course-project model, not a JEDEC standard).

Derived from DDR4. Changes:
  * nWR is reinterpreted as the array write-pulse occupancy (pulse + driver settling).
  * WR_S: a second write command with a shorter pulse (nWRS), used for the
    low-significance mantissa plane (significance-aware writes).
  * Bank level: a bank's write drivers are busy for one pulse after each WR/WR_S.
  * Rank level: write-current budget -> at most K array pulses in flight per chip
    (rolling window of K writes; K set by STTMRAM.set_current_budget()).
  * Non-volatile: run with the NoRefresh manager.
"""
import copy

from ramulator.dram.ddr4 import DDR4
from ramulator.dram.spec import TimingConstraint

_WR = ["WR", "WRA"]


def _derive(K):
    cons = []
    for tc in DDR4.timing_constraints:
        tc = copy.deepcopy(tc)
        pre_wr = any(c in _WR for c in tc.preceding)
        if any(c in _WR for c in tc.following):
            tc.following = tc.following + ["WR_S"]
        if pre_wr and "nWR" in tc.latency:
            cons.append(tc)  # long-pulse version (WR/WRA -> ...)
            s = copy.deepcopy(tc)
            s.preceding = ["WR_S"]
            s.latency = tc.latency.replace("nWR", "nWRS")
            cons.append(s)
            continue
        if pre_wr:
            tc.preceding = tc.preceding + ["WR_S"]
        cons.append(tc)
    cons += [
        # bank write drivers occupied for one pulse
        TimingConstraint(level="Bank", preceding=["WR"], following=["WR", "WR_S"], latency="nWR"),
        TimingConstraint(level="Bank", preceding=["WR_S"], following=["WR", "WR_S"], latency="nWRS"),
    ]
    if K is not None:
        cons += [
            # write-current budget: <= K pulses in flight per chip (rank-wide, lock-step chips)
            TimingConstraint(level="Rank", preceding=["WR"], following=["WR", "WR_S"], latency="nWR", window=K),
            TimingConstraint(level="Rank", preceding=["WR", "WR_S"], following=["WR", "WR_S"], latency="nWRS",
                             window=K, shared_window=True),
        ]
    return cons


class STTMRAM(DDR4):
    name = "STTMRAM"
    commands = DDR4.commands + ["WR_S"]
    timing_params = DDR4.timing_params + ["nWRS"]
    timing_constraints = _derive(6)

    @classmethod
    def set_current_budget(cls, K):
        cls.timing_constraints = _derive(K)

    @classmethod
    def resolve_secondary_timings(cls, timing_dict, org_dict):
        super().resolve_secondary_timings(timing_dict, org_dict)
        timing_dict.setdefault("nWRS", timing_dict["nWR"])


STTMRAM.org_presets = DDR4.org_presets
STTMRAM.timing_presets = DDR4.timing_presets
