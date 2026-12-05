# Cell parameter sets for NVSim, each traced to a source. Areas in F^2 at the 45 nm node used by Seo & Roy.
# F^2 at 45 nm = 0.002025 um^2.
CELLS = {
 # Seo & Roy 2018 (TVLSI) Table I/III: 1T-1MTJ STT, 440 nm access Tx, 155 uA Ic(10 ns), 5 % write margin,
 # 208.9 uW write power x 10 ns = 2.09 pJ/bit; area 0.0896 um^2 = 44.2 F^2. Low RA needed to pass write current.
 "STT_1T1MTJ": dict(area=44.2, ar=1.0, ron=2500, roff=6250, rd_v=0.20, rd_p=22.86, iw=163, tw=10, ew=2.09, wacc=9.8),
 # Same paper: conventional 2T SOT, 180 nm write + 180 nm read Tx, 47 uA Ic, 6.06 uW x 10 ns = 0.06 pJ, 0.1104 um^2 = 54.5 F^2.
 # Read MTJ can use high RA (no write current through barrier): Zeng 2026 TMR 156 %.
 "SOT_2T_conv":  dict(area=54.5, ar=1.0, ron=10000, roff=25600, rd_v=0.20, rd_p=7.08, iw=49, tw=10, ew=0.06, wacc=4.0),
 # Same paper: shared-bitline SOT, 80 nm write Tx -> needs 0.96 V write; 29.62 uW x 10 ns = 0.30 pJ; 0.0874 um^2 = 43.2 F^2.
 "SOT_sharedBL": dict(area=43.2, ar=1.0, ron=10000, roff=25600, rd_v=0.20, rd_p=7.08, iw=49, tw=10, ew=0.30, wacc=4.0),
 # Zeng et al. 2026 (EDL) measured pSOT: 0.89 pJ/bit at 2 ns. Vc 0.41-0.65 V -> I ~ 0.89 pJ/(0.65 V*2 ns) ~ 0.7 mA.
 # Write Tx must carry ~0.7 mA -> ~26 F wide at ~600 uA/um; area ESTIMATED as ~100 F^2 (shared-BL style). Labelled estimate.
 "SOT_exp_Zeng": dict(area=100.0, ar=1.0, ron=19700, roff=50400, rd_v=0.20, rd_p=7.08, iw=700, tw=2, ew=0.89, wacc=4.0),
 # Rho et al. ISSCC 2017: 4 Gb 9F^2 1T1MTJ STT. Write current not published; assume a scaled pMTJ at ~60 uA, 10 ns, ~1.0 pJ (estimate).
 "STT_9F2_dense": dict(area=9.0, ar=1.0, ron=2500, roff=6250, rd_v=0.15, rd_p=10.0, iw=60, tw=10, ew=1.0, wacc=1.5),
}
def cell_text(p):
    return f"""-MemCellType: MRAM
-CellArea (F^2): {p['area']}
-CellAspectRatio: {p['ar']}
-ResistanceOn (ohm): {p['ron']}
-ResistanceOff (ohm): {p['roff']}
-ReadMode: current
-ReadVoltage (V): {p['rd_v']}
-MinSenseVoltage (mV): 25
-ReadPower (uW): {p['rd_p']}
-ResetMode: current
-ResetCurrent (uA): {p['iw']}
-ResetPulse (ns): {p['tw']}
-ResetEnergy (pJ): {p['ew']}
-SetMode: current
-SetCurrent (uA): {p['iw']}
-SetPulse (ns): {p['tw']}
-SetEnergy (pJ): {p['ew']}
-AccessType: CMOS
-VoltageDropAccessDevice (V): 0.15
-AccessCMOSWidth (F): {p['wacc']}
"""
