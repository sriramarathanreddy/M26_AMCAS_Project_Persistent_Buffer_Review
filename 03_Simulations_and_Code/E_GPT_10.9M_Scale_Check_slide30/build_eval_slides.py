"""Eval slides (new results, 3 Dec 2026) on the course template, Logo_and_Title_Only layout, 4:3."""
import json, copy
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

TPL = "/mnt/user-data/uploads/df7f2d64-AMCAS_Project.pptx"
OUT = "/mnt/user-data/outputs/AMCAS_Eval_NewResults.pptx"
RES = "/root/gptckpt/res/"
DARK, MUTED, ACC, LINK = RGBColor(0x26, 0x32, 0x3F), RGBColor(0x55, 0x5F, 0x6B), RGBColor(0xC0, 0x6A, 0x2B), RGBColor(0x1F, 0x5F, 0xA8)
HEAD_FILL, ROW_FILL = RGBColor(0xDC, 0xE6, 0xF0), RGBColor(0xF5, 0xF7, 0xFA)

REFS = [
 ("[R1]", "A. Ranjan et al., “Approximate storage for energy efficient spintronic memories,” DAC 2015", "https://doi.org/10.1145/2744769.2744799"),
 ("[R2]", "A. Sampson et al., “Approximate storage in solid-state memories,” MICRO 2013", "https://doi.org/10.1145/2540708.2540712"),
 ("[R3]", "W. Li et al., “ExCP: Extreme LLM checkpoint compression via weight-momentum joint shrinking,” ICML 2024", "https://proceedings.mlr.press/v235/li24m.html"),
 ("[R4]", "S. Biderman et al., “Pythia: A suite for analyzing large language models across training and scaling,” ICML 2023", "https://proceedings.mlr.press/v202/biderman23a.html"),
 ("[R5]", "Z. Diao et al., “Spin-transfer torque switching in magnetic tunnel junctions,” / J. Z. Sun, “Spin-current interaction with a monodomain magnetic body,” Phys. Rev. B 62, 570, 2000", "https://doi.org/10.1103/PhysRevB.62.570"),
 ("[R6]", "W. Zhao and Y. Cao, “New generation of predictive technology model for sub-45 nm early design exploration,” IEEE TED, 2006", "https://doi.org/10.1109/TED.2006.884077"),
 ("[R7]", "Y. Seo and K. Roy, “High-density SOT-MRAM based on shared bitline structure,” IEEE TVLSI, 2018", "https://doi.org/10.1109/TVLSI.2018.2822841"),
 ("[R8]", "S. Cho and H. Lee, “Flip-N-Write: A simple deterministic technique to improve PRAM write performance, energy and endurance,” MICRO 2009", "https://doi.org/10.1145/1669112.1669157"),
]
REFS[4] = ("[R5]", "J. Z. Sun, “Spin-current interaction with a monodomain magnetic body: A model study,” Phys. Rev. B 62, 570, 2000", "https://doi.org/10.1103/PhysRevB.62.570")
REF = {k: (t, u) for k, t, u in REFS}

prs = Presentation(TPL)
# drop all existing slides
sldIdLst = prs.slides._sldIdLst
for sid in list(sldIdLst):
    prs.part.drop_rel(sid.rId)
    sldIdLst.remove(sid)
LAY = prs.slide_layouts[12]


def new_slide(title):
    s = prs.slides.add_slide(LAY)
    s.shapes.title.text = title
    for r in s.shapes.title.text_frame.paragraphs[0].runs:
        r.font.size = Pt(22)
    return s


def tb(s, x, y, w, h, paras, size=12, color=DARK, bullet=False, spacing=4):
    box = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.04)
    for i, p in enumerate(paras):
        par = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        par.space_after = Pt(spacing)
        runs = p if isinstance(p, list) else [(p, {})]
        if bullet:
            runs = [("• ", {})] + runs
        for text, st in runs:
            r = par.add_run()
            r.text = text
            r.font.size = Pt(st.get("size", size))
            r.font.bold = st.get("b", False)
            r.font.italic = st.get("i", False)
            r.font.color.rgb = st.get("c", color)
    return box


def caption(s, x, y, w, num, text, h=0.5):
    tb(s, x, y, w, h, [[(f"{num} ", {"b": True, "size": 9.5}), (text, {"i": True, "size": 9.5})]], size=9.5)


def footer(s, keys):
    box = s.shapes.add_textbox(Inches(0.21), Inches(7.12), Inches(8.85), Inches(0.33))
    tf = box.text_frame
    tf.word_wrap = True
    par = tf.paragraphs[0]
    r0 = par.add_run(); r0.text = ""; r0.font.size = Pt(8)
    for i, k in enumerate(keys):
        t, u = REF[k]
        short = t.split(",")[0] + ", " + t.split("”")[-1].strip(", ") if "”" in t else t
        r = par.add_run()
        r.text = f"{k} {short}"
        r.font.size = Pt(8)
        r.font.color.rgb = LINK
        r.font.underline = True
        r.hyperlink.address = u
        if i < len(keys) - 1:
            r2 = par.add_run(); r2.text = "   "; r2.font.size = Pt(8)


def table(s, x, y, w, rows, colw, size=10, rowh=0.3):
    shp = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(rowh * len(rows)))
    t = shp.table
    for j, cw in enumerate(colw):
        t.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = t.cell(i, j)
            c.text = str(val)
            c.margin_left = c.margin_right = Inches(0.05)
            c.margin_top = c.margin_bottom = Inches(0.02)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid()
            c.fill.fore_color.rgb = HEAD_FILL if i == 0 else (ROW_FILL if i % 2 else RGBColor(0xFF, 0xFF, 0xFF))
            for p in c.text_frame.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(size)
                    r.font.bold = (i == 0)
                    r.font.color.rgb = DARK
    return t


sig = json.load(open(RES + "sig_summary.json"))
share = json.load(open(RES + "low_bit_share.json"))
fl = json.load(open(RES + "flips.json"))
ring = {r["C_over_S"]: r for r in fl["ring"]}
r2000 = [r for r in fl["interval_phase"] if r["start"] == 2000]
full = [r["byte_weighted"] for r in fl["interval_phase"]]
s16 = share["16"]

# ------------------------------------------------------------------ slide 1: real AdamW state statistics
s = new_slide("New: Bit Changes in AdamW State")
tb(s, 0.3, 0.92, 9.4, 0.62, [[("Gap: ", {"b": True}), ("Pythia publishes weights only, so we trained a 1.9 M-parameter GPT with LLM-style "
   "AdamW and dumped the complete checkpoint (bf16 weights, fp32 master, Adam m, v) every 50 steps.", {})]], size=11.5)
s.shapes.add_picture(RES + "fig_adamw_bits.png", Inches(0.3), Inches(1.6), width=Inches(9.4))
caption(s, 0.3, 4.62, 9.4, "Fig. A.", "Full training state of the GPT, 4,000 AdamW steps. (a) Fraction of each bit position that changes "
        "between checkpoints at steps 2,000 and 2,100. (b) Fraction of stored bits that change versus checkpoint interval. "
        "(c) Cell writes avoided by compare-then-write when the checkpoint stream is written into an MRAM ring of capacity C.", h=0.62)
tb(s, 0.3, 5.3, 9.4, 1.8, [
    [("All 23 mantissa bits of master, m and v change with probability ≈ 0.5: ", {"b": True}),
     (f"they are random to the memory. The low 16 bits carry {s16*100:.0f}% of all cell writes.", {})],
    [(f"{min(full)*100:.0f}–{max(full)*100:.0f}% of the full state changes per checkpoint ", {"b": True}),
     ("(toy model: 39%; Pythia weights: 12–19%), almost independent of interval (50 to 1,000 steps).", {})],
    [("Compare-then-write saves ", {}), (f"{ring[1.0]['ctw_saving']*100:.1f}%", {"b": True}),
     (" only in a home layout (C = S); a ring smaller than the checkpoint saves ", {}),
     (f"{min(r['ctw_saving'] for k, r in ring.items() if k < 1)*100:.0f}–{max(r['ctw_saving'] for k, r in ring.items() if k < 1)*100:.0f}%", {"b": True}),
     (", because each word then overwrites unrelated data.", {})],
], size=11, bullet=True)
footer(s, ["[R3]", "[R4]", "[R8]"])

# ------------------------------------------------------------------ slide 2: significance-aware writes
s = new_slide("New: Significance-Aware Writes")
tb(s, 0.3, 0.92, 9.4, 1.05, [
    [("Idea: ", {"b": True}), ("write sign, exponent and the top 7 mantissa bits with a safe STT pulse (24 ns, WER ≤ 10⁻⁹); "
     "write the low k mantissa bits, which change randomly, with a short pulse. A failed STT write leaves the old bit, so an error "
     "restores that bit from the previous checkpoint.", {})],
    [("Test: ", {"b": True}), ("restore the step-2,000 state written this way, resume training to step 3,000, compare validation loss "
     "with the exact restore. WER from our SPICE currents and the precessional model [R5], 5% I₀ variation.", {})]], size=11)
s.shapes.add_picture(RES + "fig_sigwrite.png", Inches(0.3), Inches(2.05), width=Inches(9.4))
caption(s, 0.3, 5.2, 9.4, "Fig. B.", "(a) Validation loss after restoring a checkpoint whose low k mantissa bits (fp32 master, Adam m, v) were "
        "written with a short pulse, minus the exact restore; dashed: exact restore with a different data order (run-to-run noise). "
        "(b) STT write time and energy saved, weighting each field by its measured share of cell writes; bf16 copy rebuilt from the master.", h=0.62)


def d3(n):
    return sig.get(n, {}).get("d3000", float("nan"))


base = {x["step"]: x["val"] for x in json.load(open(RES + "sig_exact.json"))["log"]}


def maxdev(n, skip_first=False):
    L = json.load(open(RES + f"sig_{n}.json"))["log"][1 if skip_first else 0:]
    return max(abs(x["val"] - base[x["step"]]) for x in L)


noise = maxdev("noise_seed1")
tb(s, 0.3, 5.85, 9.4, 1.25, [
    [("k = 16 at 10 ns (WER 1.2\u00d710\u207b\u00b3 P\u2192AP): ", {"b": True}),
     (f"max |\u0394loss| {maxdev('k16_10ns'):.4f} over 1,000 steps vs. {noise:.3f} run-to-run spread; "
      f"saves {s16*(1-10/24)*100:.0f}% of write time and energy.", {})],
    [("Low 16 bits not written (one checkpoint stale): ", {"b": True}),
     (f"max |\u0394loss| {maxdev('k16_skip'):.4f}; saves {s16*100:.0f}%. Whole mantissa stale: +{maxdev('k23_skip'):.3f} at restore, "
      f"within the spread after 100 steps. Builds on approximate spintronic storage [R1, R2].", {})],
], size=11, bullet=True)
footer(s, ["[R1]", "[R2]", "[R5]", "[R6]"])

# ------------------------------------------------------------------ slide 2b: scale check 10.9 M
R2 = "/root/gpt11m/res/"
fl2 = json.load(open(R2 + "flips.json"))
sh2 = sum(sum(fl2["per_bit_2000_2100"][t][:16]) for t in ("master", "m", "v")) / sum(sum(fl2["per_bit_2000_2100"][t]) for t in ("master", "m", "v"))
ring2 = {r["C_over_S"]: r for r in fl2["ring"]}
sm2 = json.load(open(R2 + "sig_summary.json"))
base1 = {x["step"]: x["val"] for x in json.load(open(RES + "sig_exact.json"))["log"]}


def md1(n):
    L = json.load(open(RES + f"sig_{n}.json"))["log"]
    return max(abs(x["val"] - base1[x["step"]]) for x in L)


bw = lambda fl, a, b: [r["byte_weighted"] for r in fl["interval_phase"] if r["start"] == a and r["interval"] == b][0]
lo2 = min(r["ctw_saving"] for k, r in ring2.items() if k < 1); hi2 = max(r["ctw_saving"] for k, r in ring2.items() if k < 1)
lo1 = min(r["ctw_saving"] for k, r in ring.items() if k < 1); hi1 = max(r["ctw_saving"] for k, r in ring.items() if k < 1)
val2 = json.load(open("/root/gpt11m/train_log.json"))[-1]["val"]
val1 = json.load(open("/root/gptckpt/train_log.json"))[-1]["val"]
s = new_slide("Scale Check: 1.9 M vs. 10.9 M Model")
s.shapes.add_picture(R2 + "fig_scale.png", Inches(0.3), Inches(0.95), width=Inches(9.4))
caption(s, 0.3, 4.12, 9.4, "Fig. C.", "Second GPT, 5.7\u00d7 larger (6 layers, d = 384, 10.9 M parameters, 3,000 AdamW steps). (a) Per-bit change "
        "between steps 2,000 and 2,100: solid 10.9 M, dotted 1.9 M. (b) Validation loss after a significance-aware restore at step 2,000, "
        "minus the exact restore; dashed: exact restore with a different data order.", h=0.62)
f = lambda x: f"{x:.4f}" if x >= 1e-4 else "< 0.0001"
rows = [["Quantity (steps 2,000\u21922,100)", "1.9 M model", "10.9 M model"],
        ["Checkpoint size (14 B/parameter)", "26.6 MB", "152 MB"],
        ["Final validation loss (nats/byte)", f"{val1:.3f}", f"{val2:.3f}"],
        ["Full state bits changed per checkpoint", f"{bw(fl,2000,100)*100:.1f}%", f"{bw(fl2,2000,100)*100:.1f}%"],
        ["Cell writes in low 16 mantissa bits", f"{s16*100:.1f}%", f"{sh2*100:.1f}%"],
        ["Compare-then-write saving: home / ring C < S", f"{ring[1.0]['ctw_saving']*100:.1f}% / {lo1*100:.0f}\u2013{hi1*100:.0f}%",
         f"{ring2[1.0]['ctw_saving']*100:.1f}% / {lo2*100:.0f}\u2013{hi2*100:.0f}%"],
        ["max |\u0394loss|: k = 16 at 10 ns / run-to-run spread", f"{f(md1('k16_10ns'))} / {md1('noise_seed1'):.4f}",
         f"{f(sm2['k16_10ns']['max_abs'])} / {sm2['noise_seed1']['max_abs']:.4f}"],
        ["max |\u0394loss|: k = 16 not written", f(md1("k16_skip")), f(sm2["k16_skip"]["max_abs"]) if "k16_skip" in sm2 else "running"],
        ["\u0394loss at restore / after 100 steps: k = 23 not written", f"{md1('k23_skip'):.3f} / {max(abs(x['val'] - base1[x['step']]) for x in json.load(open(RES + 'sig_k23_skip.json'))['log'][1:]):.4f}",
         (f"{sm2['k23_skip']['d_restore']:.3f} / {sm2['k23_skip']['max_abs_after100']:.4f}" if "k23_skip" in sm2 else "running")]]
caption(s, 0.3, 4.72, 9.4, "Table B.", "Same measurements on both models; restore at step 2,000 from a step-1,900 previous copy.", h=0.25)
table(s, 0.3, 4.98, 9.4, rows, [4.3, 2.55, 2.55], size=9, rowh=0.235)
footer(s, ["[R4]", "[R5]"])

# ------------------------------------------------------------------ slide 3: proposed buffer + claims
s = new_slide("Proposed Buffer and Our Contribution")
rows = [["Design choice", "Value", "Basis"],
        ["Memory, placement", "9F² STT-MRAM beside DRAM staging", "7-requirement screen, SPICE, NVSim"],
        ["Capacity", "4 GB data ring + 64 MB circular log", "benefit = C / R_out; hot-spot fix"],
        ["Bandwidth", "40 GB/s = 8 dies × 5 GB/s", "100 mA budget, 250 µA per STT write"],
        ["Write policy", "high bits 24 ns; low 16 mantissa bits 10 ns", f"Fig. B: −{s16*(1-10/24)*100:.0f}% time and energy"],
        ["Content", "bf16 copy not stored (rebuilt)", "S − 14%: 12.4 → 10.7 s to durable"],
        ["Endurance", "1.2×10⁶ writes/cell in 3 years", "vs. ≥ 10¹²: margin 8×10⁵"]]
table(s, 0.3, 0.95, 9.4, rows, [2.0, 3.9, 3.5], size=10, rowh=0.33)
caption(s, 0.3, 3.3, 9.4, "Table A.", "Proposed per-node MRAM checkpoint tier for the 405B worst node (94 GB every 30 min, shared storage 7.6 GB/s).", h=0.3)
tb(s, 0.3, 3.7, 9.4, 3.3, [
    [("What is known (we reproduce it to validate the models): ", {"b": True}),
     ("MRAM device physics, NVM trade-offs, compare-then-write, approximate STT storage [R1].", {})],
    [("Claim 1, measured: ", {"b": True, "c": ACC}),
     ("bit-level write statistics of complete AdamW training state and of real LLM weights (30 Pythia pairs): "
      "every word changes, 23 mantissa bits are random, change saturates with interval.", {})],
    [("Claim 2, measured: ", {"b": True, "c": ACC}),
     (f"low-significance STT writes on checkpoints leave resumed training unchanged and cut write time and energy by "
      f"{s16*(1-10/24)*100:.0f}% (10 ns) to {s16*100:.0f}% (not written).", {})],
    [("Claim 3, modelled: ", {"b": True, "c": ACC}),
     ("on MLPerf Storage v3.0 the tier is capacity-bound: 4 GB shortens time to durable by 0.6 s; endurance and energy are not limits.", {})],
    [("Limits: ", {"b": True}),
     ("1.9 M and 10.9 M-parameter models on CPU, one restore point, 500\u20131,000 steps after it; 100 M+ on GPU next.", {})],
], size=11, bullet=True)
footer(s, ["[R1]", "[R3]", "[R4]"])

# ------------------------------------------------------------------ slide 4: backup, method
s = new_slide("Backup: Method of New Results")
tb(s, 0.3, 0.95, 9.4, 6.1, [
    [("Model and data: ", {"b": True}), ("byte-level GPT, 4 layers, d = 192, 4 heads, context 128, 1.90 M parameters; "
     "11.4 MB of Python source text (95/5 split); batch 16 × 128; 4,000 steps on CPU; validation loss 1.88 → 0.95 nats/byte.", {})],
    [("Optimizer (LLM-style): ", {"b": True}), ("AdamW lr 10⁻³, β = (0.9, 0.95), weight decay 0.1 on 2-D weights, "
     "gradient clip 1.0, 200-step warm-up, cosine decay to 10%, init σ = 0.02. Data batch seeded by step: runs are reproducible "
     "and the exact restore matches the original run.", {})],
    [("Checkpoint: ", {"b": True}), ("bf16 weights (rounded master), fp32 master, Adam m, v; snapshots every 50 steps from 500.", {})],
    [("Bit statistics: ", {"b": True}), ("XOR of raw bits, byte-weighted over the four tensors. Ring: the checkpoint stream is "
     "written into C bytes; byte p overwrites byte p − C.", {})],
    [("Write errors: ", {"b": True}), ("WER(tₚ) = 1 − exp[−(π²Δ/4) exp(−2(i−1)tₚ/τ_D)], "
     "Δ = 60, τ_D = 1.93 ns, i = I_w/I_c0 with I_w from ngspice (PTM 45 nm, W = 440 nm, 1.0 V: 218 µA P→AP, "
     "374 µA AP→P), I_c0 ~ N(100 µA, 5%) Monte Carlo. 10 ns: 1.2×10⁻³ / 3.4×10⁻¹⁰; "
     "24 ns: ≤ 5×10⁻¹⁰.", {})],
    [("Error injection: ", {"b": True}), ("only bits that change are written (compare-then-write, home layout); a 0→1 write fails "
     "with WER(P→AP), 1→0 with WER(AP→P); a failed bit keeps its previous-checkpoint value.", {})],
    [("Saving: ", {"b": True}), ("share of cell writes in the low k bits × (1 − t_short / 24 ns), energy and time ∝ pulse "
     "length at fixed drive; bf16 copy not stored.", {})],
    [("Noise floor: ", {"b": True}), (f"exact state, different data order: max |Δloss| = {noise:.4f} over steps 2,000–3,000.", {})],
], size=10.5, bullet=True, spacing=5)
footer(s, ["[R5]", "[R6]", "[R7]"])

# ------------------------------------------------------------------ slide 5: references
s = new_slide("References (New Results)")
box = s.shapes.add_textbox(Inches(0.3), Inches(1.0), Inches(9.4), Inches(5.9))
tf = box.text_frame
tf.word_wrap = True
for i, (k, t, u) in enumerate(REFS):
    par = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
    par.space_after = Pt(6)
    r = par.add_run(); r.text = f"{k} {t}. "; r.font.size = Pt(11); r.font.color.rgb = DARK
    r = par.add_run(); r.text = u; r.font.size = Pt(11); r.font.color.rgb = LINK; r.font.underline = True; r.hyperlink.address = u

prs.save(OUT)
print("saved", OUT)
