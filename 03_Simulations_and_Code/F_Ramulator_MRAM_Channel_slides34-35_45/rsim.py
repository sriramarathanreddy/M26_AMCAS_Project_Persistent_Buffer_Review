
import sys, os, json, math
sys.path.insert(0, "/root/ram/ramulator2/python")
import ramulator
from ramulator.dram.sttmram import STTMRAM
cfg = json.loads(sys.argv[1])
ORG = "DDR4_8Gb_x8"; TIM = cfg.get("tim", "DDR4_2400R")
TCK = ramulator.dram.DDR4.timing_presets[TIM]["tCK_ps"] / 1000
dev = cfg.get("dev", "STTMRAM")
if dev == "STTMRAM":
    STTMRAM.set_current_budget(cfg.get("K"))
    kw = {"nWR": max(1, math.ceil(cfg["nWR_ns"] / TCK)),
          "nWRS": max(1, math.ceil(cfg.get("nWRS_ns", cfg["nWR_ns"]) / TCK))}
    d = ramulator.dram.STTMRAM(org_preset=ORG, timing_preset=TIM, rank=1, **kw)
else:
    d = ramulator.dram.DDR4(org_preset=ORG, timing_preset=TIM, rank=1)
fe = ramulator.frontend.ReadWriteTrace(clock_ratio=1, path=cfg["trace"])
ctrl = ramulator.controller.GenericDDR(dram=d, scheduler=ramulator.scheduler.FRFCFS(),
        refresh_manager=(ramulator.refresh_manager.AllBank() if cfg.get("refresh", dev != "STTMRAM") else ramulator.refresh_manager.NoRefresh()),
        row_policy=ramulator.row_policy.Open(), addr_mapper=ramulator.addr_mapper.PassThroughAddrMapper())
mem = ramulator.memory_system.GenericDRAM(clock_ratio=1, controllers=[ctrl],
        channel_mapper=ramulator.channel_mapper.CacheLineInterleave())
sim = ramulator.Simulation(fe, mem); sim.run()
s = sim.stats["memory_system"]["controller"]
out = {k: v for k, v in s.items() if not isinstance(v, (dict, list))}
out["GBps"] = s["num_write_reqs_served"] * 64 / (s["cycles"] * TCK)
print("JSON" + json.dumps(out))
