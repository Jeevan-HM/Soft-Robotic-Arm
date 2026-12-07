import copy
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

TPL = "/Users/g1/Downloads/Soft Robotics Arm.pptx"
OUT = "/Users/g1/Developer/Soft-Robot-Arm/output/Soft_Robotics_Arm_Sim_Limit_Cycles.pptx"
FIG = "/Users/g1/Developer/Soft-Robot-Arm/mujoco/output/sim_limit_cycle_2026-12-06/"
INK, MUTED, MAROON, GOLD, CARD = (RGBColor(0x19, 0x19, 0x19), RGBColor(0x59, 0x59, 0x59),
                                  RGBColor(0x8C, 0x1D, 0x40), RGBColor(0xFF, 0xC6, 0x27), RGBColor(0xF4, 0xF1, 0xF2))

p = Presentation(TPL)
# keep the cover only
ids = p.slides._sldIdLst
for sid in list(ids)[1:]:
    p.part.drop_rel(sid.rId)
    ids.remove(sid)
cover = p.slides[0]
title_ph = [s for s in cover.shapes if s.has_text_frame and 'Physical' in s.text_frame.text][0]
tf = title_ph.text_frame
runs = [r for para in tf.paragraphs for r in para.runs]
runs[0].text = "Physical Reservoir Computing"
runs[-1].text = "Limit Cycles in MuJoCo and SOFA"
for r in runs[1:-1]:
    r.text = ""
cover.notes_slide.notes_text_frame.text = (
    "Last meeting's action item was to run the limit cycles in MuJoCo and SOFA. I replayed the exact 30 drives "
    "we ran on the robot through both calibrated simulators and compared the tip motion run by run.")

LAYOUT = [l for l in p.slide_layouts if l.name == "TITLE_2"][0]


def text(slide, x, y, w, h, paras, size=14, color=INK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, font=None):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, 0)
    for i, para in enumerate(paras if isinstance(paras, list) else [paras]):
        pg = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        pg.alignment = align
        pg.space_after = Pt(6)
        for seg in (para if isinstance(para, list) else [(para, {})]):
            t, o = seg if isinstance(seg, tuple) else (seg, {})
            r = pg.add_run()
            r.text = t
            r.font.size = Pt(o.get("size", size))
            r.font.bold = o.get("bold", bold)
            r.font.color.rgb = o.get("color", color)
            if font or o.get("font"):
                r.font.name = o.get("font", font)
    return tb


def slide(title, notes):
    s = p.slides.add_slide(LAYOUT)
    text(s, 0.39, 0.3, 9.2, 0.6, title, size=28, bold=True, font="Times New Roman", anchor=MSO_ANCHOR.MIDDLE)
    s.notes_slide.notes_text_frame.text = notes
    return s


def card(s, x, y, w, h, num, label, numcolor=MAROON, numsize=26):
    b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    b.adjustments[0] = .08
    b.fill.solid(); b.fill.fore_color.rgb = CARD
    b.line.fill.background()
    b.shadow.inherit = False
    text(s, x + .2, y + .15, w - .4, .6, num, size=numsize, bold=True, color=numcolor, font="Times New Roman")
    text(s, x + .2, y + .8, w - .4, h - .9, label, size=12, color=INK)


REF = FIG + "refit/"
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def box(s, x, y, w, h, fill=CARD):
    b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    b.adjustments[0] = .06
    b.fill.solid(); b.fill.fore_color.rgb = fill
    b.line.fill.background(); b.shadow.inherit = False
    return b


def guide(s, x, y, w, h, how, shows):
    """Side panel: how to read the plot, and what it shows."""
    box(s, x, y, w, h)
    text(s, x + .15, y + .12, w - .3, h - .2,
         [[("How to read it", {"bold": True, "color": MAROON})], how,
          [("What it shows", {"bold": True, "color": MAROON})], shows], size=11)


def under(s, y, how, shows, h=.75, w=9.3):
    """Two-column reading guide under a full-width figure."""
    box(s, .35, y, w, h)
    text(s, .5, y + .08, w / 2 - .25, h - .1, [[("How to read it  ", {"bold": True, "color": MAROON}), (how, {})]], size=10.5)
    text(s, .35 + w / 2 + .1, y + .08, w / 2 - .25, h - .1, [[("What it shows  ", {"bold": True, "color": MAROON}), (shows, {})]], size=10.5)


# 2. What we ran ---------------------------------------------------------------
s = slide("Same 30 robot drives, replayed in MuJoCo and SOFA",
          "I took the 30 robot recordings from December 4 and replayed the logged regulator commands, sample for sample at 20 Hz, "
          "into the calibrated MuJoCo and SOFA models. I did this twice: first with the existing calibration, fitted on November data, "
          "then with a new calibration fitted on the December runs. For the refit, 19 runs were used to fit and 7 were held out and "
          "never seen by the fit, so the held-out numbers are real predictions.")
steps = [("Robot log", "30 runs, Dec 4\nsines 1.5 to 5/7/9 psi\n0.1 Hz, 20 cycles"),
         ("Calibration", "Nov 19 fit (old)\nDec refit: 19 runs fit,\n7 runs held out"),
         ("Simulators", "MuJoCo and SOFA\ndriven by the logged\ncommands, 20 Hz"),
         ("Compare", "loop shape, swing,\nsettling, creep,\npulse recovery")]
for i, (h, body) in enumerate(steps):
    x = 0.45 + i * 2.35
    box(s, x, 1.5, 1.95, 1.9, MAROON if i == 2 else CARD)
    text(s, x + .15, 1.65, 1.65, .4, h, size=16, bold=True, color=GOLD if i == 2 else MAROON)
    text(s, x + .15, 2.15, 1.65, 1.2, body.split("\n"), size=12, color=WHITE if i == 2 else INK)
    if i < 3:
        a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + 2.0), Inches(2.3), Inches(.3), Inches(.3))
        a.fill.solid(); a.fill.fore_color.rgb = GOLD; a.line.fill.background(); a.shadow.inherit = False
text(s, 0.45, 3.7, 8.0, 1.0,
     ["Drive: each driven regulator follows a sine from 1.5 psi up to 5, 7 or 9 psi, 10 s per cycle, 20 cycles. The phase between "
      "segments makes the pattern: one segment gives a line, four a quarter-cycle apart give a circle. Some runs add a +2 psi pulse in cycle 10.",
      "Held out: the four 7 psi lines, the 9 psi reverse circle, the figure eight and the all-in-phase run."],
     size=11, color=MUTED)

# 3. Glossary -------------------------------------------------------------------
s = slide("How to read the plots",
          "Terms and colours used on every plot from here on. Black is always the robot. Maroon is the simulator with the new December "
          "calibration; grey is the simulator with the old November calibration.")
terms = [("Colours", "Black = robot. Maroon = simulator, Dec refit. Grey = simulator, Nov calibration."),
         ("Mean steady loop", "Tip path averaged over cycles 5–18, after start-up. Seen from above (x, y) and as height z over one 10 s cycle."),
         ("Shape R²", "How well the sim loop's shape matches the robot's, ignoring where it sits. 1 = identical; 0 = no better than a dot."),
         ("Swing ratio", "Size of the sim loop ÷ size of the robot loop, along its longest direction. 1.0 = same size."),
         ("Loop-centre offset", "Distance between where the sim loop sits and where the robot loop sits (mm)."),
         ("Held out", "Runs never shown to the fit. Scores on these are real predictions."),
         ("cmd / meas", "Sim driven by the logged commands (the real prediction) / by measured pressures (a mechanics check)."),
         ("Flagged", "Robot runs with a known problem (big start offset, slow settling, tiny motion). Shown, not used in the fit.")]
for i, (h, body) in enumerate(terms):
    x, y = .35 + (i % 4) * 2.35, 1.1 + (i // 4) * 1.75
    box(s, x, y, 2.2, 1.6)
    text(s, x + .12, y + .1, 1.96, .35, h, size=13, bold=True, color=MAROON)
    text(s, x + .12, y + .45, 1.96, 1.1, body, size=10.5)

# Robot-only limit-cycle section (Dec 4 runs) ----------------------------------------
ROB = "/Users/g1/Developer/Soft-Robot-Arm/mujoco/output/limit_cycle_analysis_2026-12-04/"

s = slide("Robot alone: every drive settles onto a limit cycle",
          "Before any simulator, this is what the robot itself does. All 30 runs drive one or more segments with a 0.1 Hz sine for 20 cycles. "
          "In every condition the tip settles onto the same closed path each cycle: a driven limit cycle. It repeats to under a tenth of a "
          "millimetre per cycle against a 5 to 14 mm swing, it forms within 3 to 5 cycles, over 99.9 percent of the motion is locked to the "
          "drive, and there is no period doubling. The map on the left shows each steady loop from above; each segment pushes the tip in its "
          "own direction, and together they cover the plane.")
s.shapes.add_picture(ROB + "fig_2_workspace_map.png", Inches(0.35), Inches(0.95), height=Inches(4.45))
for i, (num, lab) in enumerate((("0.07–0.09 mm", "cycle-to-cycle repeat, against a 5–14 mm swing (≈1%)"),
                                ("3–5 cycles", "to form the orbit; cycle 3 is within 0.2–0.4 mm of the final shape"),
                                (">99.9%", "of tip motion at the drive frequency and its harmonics; no period doubling"),
                                ("|μ| < 1", "Poincaré return map: every Floquet multiplier inside the unit circle (stable)"))):
    x, y = 5.0 + (i % 2) * 2.3, 1.0 + (i // 2) * 1.95
    card(s, x, y, 2.15, 1.8, num, lab, numsize=20)

s = slide("Robot: swing per psi falls as pressure rises",
          "Each segment bends the arm in its own fixed direction, and the loop gets bigger with pressure, but by less than the pressure does. "
          "Each extra psi moves the tip less: S3 goes from 1.8 to 1.25 millimetres per psi, S4 from 2.8 to 1.7. The arm stiffens as it is "
          "inflated. S1, the East column, moves least per psi.")
s.shapes.add_picture(ROB + "fig_1_segment_response.png", Inches(0.35), Inches(1.0), width=Inches(9.3))
under(s, 3.85, "Per segment vs peak pressure: loop size (swing), mean bend, and swing per psi. × = flagged run.",
      "Swing grows sub-linearly: S3 1.8 → 1.25 mm/psi, S4 2.8 → 1.7 mm/psi from 5 to 9 psi. S1 moves least.", h=.8)

s = slide("Robot: hysteresis is small and mostly lag",
          "Plotting tip position along the swing against measured pressure gives a thin loop. The loop index is 0.08 to 0.14, where zero is a "
          "single line and 0.79 would be a full ellipse, and it shrinks with pressure. Most of the opening is the 0.15 to 0.25 second mechanical "
          "lag between pressure and tip, not friction-like memory. The pneumatics are the slower part: 1.1 to 1.45 seconds from command to "
          "pressure on the segments where one regulator fills five pouches.")
s.shapes.add_picture(ROB + "fig_3_hysteresis.png", Inches(0.35), Inches(1.0), width=Inches(9.3))
under(s, 3.45, "Tip along its swing direction vs measured pressure, one panel per segment, 5/7/9 psi.",
      "Thin loops (index 0.08–0.14) that narrow with pressure. Lags: command → pressure 1.1–1.45 s (0.45 s for S1); pressure → tip 0.12–0.26 s.",
      h=.95)

s = slide("Robot: segments stop adding up at 9 psi",
          "I fitted a linear model with lags on the single-segment runs and used it to predict the whole-arm patterns. At 5 psi it predicts the "
          "circles well, R squared 0.95. At 9 psi it fails: 0.33 for the circle and 0.50 for the reverse circle. The measured 9 psi circle is "
          "about 12 by 9 millimetres, where adding the single segments predicts 23 by 16. With several segments inflated they stiffen one "
          "another and the motion roughly halves. This coupling is what the refitted model's interaction terms had to capture.")
s.shapes.add_picture(ROB + "fig_5_superposition.png", Inches(0.35), Inches(1.0), width=Inches(9.3))
under(s, 3.55, "Grey = measured whole-arm loop. Red = sum of the single-segment responses (linear superposition).",
      "5 psi: superposition works (R² 0.95). 9 psi: fails (R² 0.33 / 0.50); real circle ≈ half the predicted size.", h=.8)

s = slide("Robot: the orbit forms fast, then creeps slowly",
          "Left: each cycle's shape distance from the final orbit, on a log scale. There are two stages. A fast stage shrinks the distance to "
          "about a fifth each cycle, so the orbit forms within 2 to 3 cycles. A slow stage, about 0.8 to 0.95 per cycle, takes another ten "
          "cycles to reach the noise floor of about 0.05 millimetres; that is the fabric creeping. Right: the spectrum. Almost all power sits "
          "on the drive frequency and its harmonics, nothing at half the drive frequency, so no period doubling.")
s.shapes.add_picture(ROB + "fig_6_convergence_spectrum.png", Inches(0.6), Inches(0.95), width=Inches(8.8))
under(s, 3.85, "Left (log): shape distance from the final orbit per cycle. Right: tip spectrum, drive harmonics dotted.",
      "Fast factor 0.17–0.33 per cycle (≈6 s), slow 0.80–0.95 (50–200 s). Half-harmonic power < 1e-4; 2nd harmonic grows with pressure.",
      h=.85)

s = slide("Robot: stable in every direction (Poincaré sections)",
          "Top: tip position against velocity for cycles 3 to 20; each run traces one closed curve. Bottom: the tip sampled at four fixed "
          "phases every cycle. The points sit in tight clusters, 0.05 to 0.2 millimetres across. A return map fitted to these points gives "
          "Floquet multipliers all below one in size, median largest about 0.6, so small disturbances shrink every cycle. Where the points "
          "slide along the orbit, as in S1 at 9 psi, it is slow creep, not instability.")
s.shapes.add_picture(ROB + "fig_7_phase_portraits_poincare.png", Inches(0.35), Inches(0.95), height=Inches(3.6))
guide(s, 8.1, 0.95, 1.55, 3.75,
      "Top: tip vs velocity, cycles 3–20. Bottom: Poincaré points at 4 phases; later cycles darker.",
      "Tight clusters (0.05–0.2 mm). Largest |μ| 0.21–0.84, median ≈0.6: stable.")

s = slide("Robot: a push is forgotten within two cycles",
          "Some runs add a 2 psi pulse for 2 seconds in cycle 10. Left: distance from the expected orbit around the push. The pushed cycle is "
          "0.5 to 1.9 millimetres off; the next keeps 10 to 40 percent of that; two cycles later the shape is back at its pre-push level in "
          "every clean run. S1, with one regulator per pouch, recovers fastest. Right: where in the cycle the orbit is least repeatable; the "
          "spread is 0.06 to 0.16 millimetres RMS.")
s.shapes.add_picture(ROB + "fig_4_perturbation_recovery.png", Inches(0.35), Inches(1.0), width=Inches(4.65))
s.shapes.add_picture(ROB + "fig_8_phase_spread.png", Inches(5.05), Inches(1.0), width=Inches(4.6))
under(s, 3.65, "Left: distance from the expected orbit, push at cycle 0. Right: cycle-to-cycle RMS spread along the cycle, 9 psi runs.",
      "Back to pre-push shape by +2 cycles; lasting centre offset 0.03–0.2 mm. Spread 0.06–0.16 mm RMS.", h=.8)

# 4. One run end to end ------------------------------------------------------------
s = slide("What one run looks like",
          "This is a single held-out run, S2 line from 1.5 to 7 psi, from start to finish. The top panel is pressure: orange is what we "
          "commanded, black what the sensor measured, maroon dashed what the refitted simulator predicts. Note the measured pressure never "
          "falls back to 1.5 psi; one regulator can't vent five pouches fast enough, and the refit reproduces that. The three lower panels are "
          "the tip position in x, y and z. Grey, the old calibration, barely moves in y and has the x swing too small. Maroon, the refit, "
          "follows the robot's swing in all three directions, but sits a few millimetres off in y and z.")
s.shapes.add_picture(REF + "fig_sim_5_one_run.png", Inches(0.45), Inches(0.9), height=Inches(3.6))
under(s, 4.55, "Top: pressure. Below: tip x, y, z over 220 s. Shading: blue baseline, orange ramp-down, grey rest.",
      "Refit predicts pressure and tip swing; it sits a few mm off in y and z. Grey (old) misses y entirely.", h=.62, w=8.0)

# 5. MuJoCo vs SOFA ---------------------------------------------------------------
s = slide("MuJoCo and SOFA on the same drive",
          "Same drive in both engines with the refit. Top: the tip's y position, MuJoCo in maroon and SOFA dashed green on top: you can't "
          "tell them apart. Bottom: the distance between them, in micrometres: 20 to 40 µm during the drive. Over all 30 runs the largest gap "
          "is 0.12 mm. Both engines run the same fitted response model, so they're one model run twice, not two independent checks.")
s.shapes.add_picture(REF + "fig_sim_11_engines.png", Inches(0.3), Inches(0.95), width=Inches(6.4))
guide(s, 6.95, 0.95, 2.75, 3.6,
      "Top: tip y in MuJoCo and SOFA. Bottom: their distance apart, in µm (1000 µm = 1 mm).",
      "They overlap. The largest gap over all 30 runs is 0.12 mm. Both run the same fitted model, so they are one model run twice.")

# 6. Old calibration missed ----------------------------------------------------
s = slide("First pass: the November calibration missed the loops",
          "First pass, with the calibration we had. Each column is one run; black is the robot's mean steady loop, orange dashed the "
          "simulator on commands, green dotted the simulator on measured pressures. The loops formed, but swing was half to 2.5 times "
          "the robot's, loop-shape R squared was 0.27, centres were about 16 mm off, and S2 and S4 bent the wrong way.")
s.shapes.add_picture(FIG + "fig_sim_1_loops.png", Inches(0.3), Inches(1.0), width=Inches(9.4))
under(s, 3.5, "Each column is one run. Top: from above. Bottom: height over a cycle. Black = robot, orange = sim (MuJoCo; SOFA identical).",
      "Shape R² 0.27, swing 0.5–2.5× the robot's, centres about 16 mm off, S2 and S4 bending the wrong way.", h=.85)

# 7. Why: pressure ------------------------------------------------------------------
s = slide("Why: its pressure model predates the regulator fix",
          "Two cycles of the 9 psi circle, one panel per segment. Orange dotted is the command, black the measured pressure, grey the old "
          "calibration's prediction, maroon dashed the refit's. For S2 to S4 the old model's peaks are 1.4 to 2.6 psi too low. It was fitted on "
          "November runs, before we fixed the Pi's psi-to-volt conversion, which was only right at 10 psi. The refit, fitted on December "
          "runs, sits on top of the measured pressure, including the lag and the high trough where S2 to S4 can't vent fully.")
s.shapes.add_picture(REF + "fig_sim_8_pressure.png", Inches(0.3), Inches(0.95), width=Inches(9.4))
under(s, 3.75, "Pressure over two 10 s cycles. Black = measured. Grey = old model. Maroon dashed = refit. Orange dotted = command.",
      "Old model: S2–S4 peaks 1.4–2.6 psi too low (S2: 7.4 vs 9.9 psi). Refit: on top of the measured pressure.", h=.8)

# 8. Refit ---------------------------------------------------------------------
s = slide("Refit on the December runs",
          "I refitted the calibration on the December data, where the regulators are fixed and the sensors calibrated. Same model and "
          "fitting code as before, with two changes: the December runs only tracked the tip marker, and the old fitting code never applied "
          "a delayed command when the command changes every sample, as a sine does. 19 runs were fitted; 7 held out. Optimiser budgets were "
          "capped so it finished in about an hour and a half: a good local fit, not an exhaustive one.")
cards = [("19 / 7", "runs fitted / runs held out (flagged runs not used)"),
         ("0–20 psi", "fixed regulators, calibrated sensors: the new command-to-pressure map"),
         ("2 fixes", "tip-only tracking; delayed commands queued as in the simulator")]
for i, (n, l) in enumerate(cards):
    card(s, 0.45 + i * 3.1, 1.45, 2.85, 1.9, n, l)
text(s, 0.45, 3.65, 8.0, .9, ["Fit error on the 19 fitted runs: 0.59 mm² per axis (commands to tip).",
                              "Optimiser iterations capped for run time: a local fit, not an exhaustive search."], size=12, color=MUTED)

# 9. Refit loops ------------------------------------------------------------------
s = slide("After the refit, the simulated loops match the robot",
          "Same plot as before, after the refit. The loop shapes, sizes and bend directions now line up with the robot, including the circles "
          "and the figure eight. What's left is a steady offset of where the loop sits, mostly vertical: in the bottom row the sim curves "
          "have the right shape but sit a few mm above the robot.")
s.shapes.add_picture(REF + "fig_sim_1_loops.png", Inches(0.3), Inches(1.0), width=Inches(9.4))
for i, (n, l) in enumerate((("R² 0.91", "median shape fit, held-out runs"), ("1.04×", "median swing ratio, held out"),
                            ("6.0 mm", "median loop-centre offset, held out"), ("+4 mm", "median vertical offset (sim higher)"))):
    x = 0.45 + i * 2.35
    text(s, x, 3.5, 2.1, .45, n, size=24, bold=True, color=MAROON, font="Times New Roman")
    text(s, x, 3.98, 2.1, .5, l, size=11)

# 10. Held-out gallery ------------------------------------------------------------
s = slide("MuJoCo: the 7 held-out runs the fit never saw",
          "These seven runs were never shown to the fit, so this is the honest test. Black robot, grey old calibration, maroon refit. Five "
          "of seven have shape R squared 0.89 or better. The weakest is all-in-phase, where every segment inflates together: R squared 0.59, "
          "the loop is 1.4 times too large and sits in the wrong place. The 7 psi lines test pressures between the fitted 5 and 9 psi runs; "
          "the figure eight and reverse circle test patterns.")
s.shapes.add_picture(REF + "fig_sim_6_heldout_gallery.png", Inches(0.3), Inches(0.95), width=Inches(9.4))
under(s, 3.95, "One column per held-out run, in MuJoCo (SOFA on the next slides). Title: refit shape R² and swing ratio.",
      "5 of 7 at R² ≥ 0.89. Weakest: all-in-phase (R² 0.59, 1.4× too large). Grey (old) is far off on all 7.", h=.8)

# 11. Old vs new held out --------------------------------------------------------------
s = slide("Old vs new, on runs the fit never saw",
          "Each pair of bars is one held-out run. Grey is the November calibration, maroon the December refit. Shape R squared rises from "
          "a median of 0.22 to 0.91, and the mean-loop error falls from 19 to 6 mm. On the 19 fitted runs it's similar, 0.93 and 4.7 mm, so "
          "held-out runs are only slightly worse than fitted ones: the refit generalises across pressure and pattern.")
s.shapes.add_picture(REF + "fig_sim_4_old_vs_new.png", Inches(0.35), Inches(0.95), width=Inches(6.6))
rows = [("Median", "Nov", "Dec refit"), ("Shape R², held out", "0.22", "0.91"), ("Shape R², fitted", "0.29", "0.93"),
        ("Loop error, held out", "19.0 mm", "6.0 mm"), ("Loop error, fitted", "15.9 mm", "4.7 mm")]
tb = s.shapes.add_table(5, 3, Inches(7.05), Inches(1.0), Inches(2.65), Inches(2.0)).table
tb.columns[0].width = Inches(1.2); tb.columns[1].width = Inches(.7); tb.columns[2].width = Inches(.75)
for r, row in enumerate(rows):
    for c, v in enumerate(row):
        cell = tb.cell(r, c); cell.text = v
        cell.margin_left = Inches(.05); cell.margin_right = Inches(.05)
        run = cell.text_frame.paragraphs[0].runs[0]
        run.font.size = Pt(10); run.font.bold = r == 0 or c == 2
        run.font.color.rgb = WHITE if r == 0 else (MAROON if c == 2 else INK)
        cell.fill.solid(); cell.fill.fore_color.rgb = MAROON if r == 0 else (CARD if r % 2 else WHITE)
under(s, 3.6, "Left: shape R² per held-out run (higher is better). Right: mean-loop error in mm (lower is better).",
      "The refit is better on every held-out run. Held-out scores are close to fitted-run scores.", h=.75)

# 11b. SOFA held-out -------------------------------------------------------------------
s = slide("SOFA: the same held-out test",
          "The same seven held-out runs, now run in SOFA. Black is the robot, grey SOFA with the November calibration, green SOFA with the "
          "December refit. The scores in the titles are SOFA's own: they match MuJoCo's to two decimals, 0.59 to 0.98. SOFA with the refit "
          "predicts the loop shape and size on runs the fit never saw, with the same remaining offset: the green curves sit a few mm above "
          "the robot in the bottom row.")
s.shapes.add_picture(REF + "fig_sim_13_sofa_heldout.png", Inches(0.3), Inches(0.95), width=Inches(9.4))
under(s, 3.95, "One column per held-out run, simulated in SOFA. Black = robot, grey = SOFA Nov, green = SOFA Dec refit.",
      "SOFA held-out shape R² median 0.91 (MuJoCo 0.91), error 6.0 mm in both. Same gaps as MuJoCo.", h=.8)

# 11c. Both engines, every metric ---------------------------------------------------------
s = slide("MuJoCo and SOFA, every metric side by side",
          "Every run scored separately in MuJoCo and in SOFA. Each dot is one run; if the engines agree, it falls on the dotted line. They do, "
          "for both calibrations and every metric: shape, swing, error and creep. The table gives the medians for the refit. So everything "
          "said about MuJoCo in this deck holds for SOFA too. That's expected: both engines run the same calibrated tip model. The SOFA FEM, "
          "which models the pouches and material directly and is needed for design changes, is a separate model and is not fitted yet.")
s.shapes.add_picture(REF + "fig_sim_12_engines_per_run.png", Inches(0.3), Inches(0.9), width=Inches(9.4))
rows = [("Dec refit", "MuJoCo", "SOFA", "Robot"),
        ("Shape R², held out (median)", "0.909", "0.908", "—"),
        ("Swing ratio, held out (median)", "1.04", "1.04", "1.00"),
        ("Mean-loop error, held out (median)", "6.04 mm", "6.04 mm", "—"),
        ("Cycle-3 distance from final loop", "0.43–0.67 mm", "0.43–0.68 mm", "0.22–0.58 mm"),
        ("Loop-centre drift, cycles 5–18", "0.10–0.27 mm", "0.10–0.27 mm", "0.8–3.2 mm"),
        ("Centre offset 2 cycles after pulse", "0.24 mm", "0.24 mm", "about 0.6 mm")]
tb = s.shapes.add_table(len(rows), 4, Inches(0.45), Inches(3.42), Inches(7.9), Inches(1.6)).table
for c, wdt in enumerate((3.1, 1.6, 1.6, 1.6)):
    tb.columns[c].width = Inches(wdt)
for r, row in enumerate(rows):
    tb.rows[r].height = Inches(.23)
    for c, v in enumerate(row):
        cell = tb.cell(r, c); cell.text = v
        cell.margin_top = cell.margin_bottom = Inches(.02)
        run = cell.text_frame.paragraphs[0].runs[0]
        run.font.size = Pt(9.5); run.font.bold = r == 0
        run.font.color.rgb = WHITE if r == 0 else INK
        cell.fill.solid(); cell.fill.fore_color.rgb = MAROON if r == 0 else (CARD if r % 2 else WHITE)

# 12. Scoreboard --------------------------------------------------------------------
s = slide("Every run, old vs new",
          "All 30 runs in one view. Each run has a grey bar, the old calibration, and a maroon bar, the refit. Bars to the right are good; "
          "1 is a perfect shape match. The refit improves every run except the flagged S1 wave, where the tip barely moves, a 1.5 mm swing, "
          "and both calibrations fail. Runs in maroon text are held out; grey text marks flagged runs.")
s.shapes.add_picture(REF + "fig_sim_7_scoreboard.png", Inches(0.35), Inches(0.9), width=Inches(9.3))
under(s, 4.5, "One pair of bars per run; taller = better shape match (1 = perfect). Shaded = held out; right = flagged.",
      "Refit 0.8–0.99 on every unflagged run except all-in-phase (0.59). Fails on the flagged S1 wave (1.5 mm swing, R² −3.5).", h=.75, w=8.0)

# 13. Gain ---------------------------------------------------------------------------
s = slide("Swing against pressure",
          "Swing for each single-segment line run against commanded peak pressure: solid robot, dashed simulator on commands, dotted simulator "
          "on measured pressures; one colour per segment. On the right, swing per psi. The refit tracks the robot across 5, 7 and 9 psi and "
          "reproduces the fall in swing per psi as pressure rises. The 7 psi points were held out, so they are predictions.")
s.shapes.add_picture(REF + "fig_sim_2_gain.png", Inches(0.45), Inches(0.95), width=Inches(9.1))
under(s, 4.25, "Left: loop size vs peak pressure. Right: loop size per psi. Solid = robot, dashed = refit sim. Colour = segment.",
      "Sim within 0.78–1.43× of the robot (unflagged runs). Both get less swing per psi at higher pressure.", h=.6)

# 14. Settling & creep ----------------------------------------------------------------
s = slide("Settling is right; slow creep is missing",
          "Left: for each cycle, how far its shape is from the final loop shape, on a log scale. Robot in black, MuJoCo in maroon, SOFA in green dashed on top of it, median of 16 "
          "unpulsed runs. Both reach the loop shape in about three cycles. After that the simulator locks in, below 0.01 mm, while the robot keeps "
          "changing at about 0.1 mm. Right: how far the loop centre has moved since cycle 5. The robot creeps steadily, about 1.5 mm by cycle "
          "20; the simulator's centre stops moving after a few cycles, at about 0.2 mm. That missing slow creep is the main gap left.")
s.shapes.add_picture(REF + "fig_sim_9_settling_creep.png", Inches(0.3), Inches(0.95), width=Inches(9.4))
under(s, 4.1, "Left (log): each cycle's shape distance from the final loop. Right: centre shift since cycle 5. Black = robot, maroon = MuJoCo, green dashed = SOFA.",
      "Both engines settle in ~3 cycles, like the robot. Robot creeps ~1.5 mm by cycle 20; MuJoCo and SOFA stop at ~0.2 mm.", h=.65)

# 15. Spectrum -------------------------------------------------------------------------
s = slide("Spectrum: a clean periodic response in both",
          "Frequency content of the tip motion over cycles 5 to 18 of the 9 psi circle. Grey vertical lines mark the drive frequency, 0.1 Hz, "
          "and its multiples. Both robot and simulator put their energy only at those lines: the response repeats with the drive. The orange "
          "dashed line is half the drive frequency, where period doubling would appear; neither shows anything there. The robot's higher floor "
          "between the lines is sensor noise and slow creep.")
s.shapes.add_picture(REF + "fig_sim_10_spectrum.png", Inches(0.3), Inches(0.95), width=Inches(9.4))
under(s, 4.4, "Share of tip-motion power vs frequency (log scale). Peaks on grey lines = motion locked to the drive.",
      "Both have peaks only at 0.1 Hz multiples, with nothing at 0.05 Hz: a period-1 limit cycle.", h=.55)

# 16. Pulse ------------------------------------------------------------------------
s = slide("Pulse recovery: shape recovers, robot keeps an offset",
          "Runs with a +2 psi pulse in cycle 10. Each line is one run; thick lines are medians. The plot shows how far each cycle's loop shape is "
          "from the pre-pulse loop. Both recover the shape within one to two cycles: the robot to its noise floor, about 0.14 mm, the simulator "
          "further. The difference is the loop centre: after the pulse the simulated centre returns within two to three cycles, while the "
          "robot's stays about 0.6 to 0.7 mm off. Again, the robot has more memory than the model.")
s.shapes.add_picture(REF + "fig_sim_3_pulse.png", Inches(0.35), Inches(0.95), height=Inches(3.5))
guide(s, 6.95, 0.95, 2.75, 3.6,
      "Log scale: loop-shape distance from the pre-pulse loop, pulse cycle and 4 cycles after. Black = robot, orange = sim on commands, green = sim on measured pressures. Thin = single runs.",
      "Shape recovers in 1–2 cycles in both. Centre: sim back to 0.24 mm after 2 cycles; robot stays about 0.6 mm off.")

# SOFA FEM design sweep (Dec 7) ---------------------------------------------------------
FEMD = "/Users/g1/Developer/Soft-Robot-Arm/mujoco/output/fem_design_2026-12-07/"

s = slide("Varying the design in the SOFA FEM",
          "The calibrated model can't change the design: it maps pressure to tip pose for this one arm. The SOFA finite-element model can: "
          "it has material, geometry, mass, valves and damping as parameters. I drove it with the same waveforms as the robot, a 0.1 Hz sine "
          "from 1.5 psi, and changed one thing at a time against a baseline. Two caveats. First, the FEM is not fitted to the robot, so only "
          "the change from baseline means anything, not the absolute millimetres. Second, I found the FEM's pressure force scales with its "
          "time step; I fixed the step at 20 ms with a matching pressure gain, which gives about 21 mm of bend at 5 psi. 31 runs, about 10 "
          "minutes each.")
designs = [("Material", "Young's modulus ×0.5, ×2\nPoisson ratio 0.45 → 0.49"),
           ("Geometry", "Arm length ×0.8, ×1.2"),
           ("Mass", "Tip mass ×3 (0.08 → 0.24 kg)"),
           ("Valves", "Fill time constant\n0.6 s → 0.3 s, 1.2 s"),
           ("Damping", "Rayleigh damping ×10")]
for i, (h, body) in enumerate(designs):
    x = .35 + i * 1.88
    box(s, x, 1.05, 1.75, 1.6, MAROON if i == 0 else CARD)
    text(s, x + .12, 1.15, 1.5, .35, h, size=14, bold=True, color=GOLD if i == 0 else MAROON)
    text(s, x + .12, 1.55, 1.5, 1.05, body.split("\n"), size=10.5, color=WHITE if i == 0 else INK)
for i, (num, lab) in enumerate((("4 drives", "line S2 at 5 and 9 psi, circle at 5 psi (+ figure eight for the baseline)"),
                                ("≤ 0.15 mm", "between the last two of 3 cycles, every design: all settle onto one loop"),
                                ("Unfitted", "read the change from baseline, not the absolute mm"))):
    card(s, .35 + i * 3.13, 2.9, 2.95, 1.55, num, lab, numsize=20)
text(s, .35, 4.6, 9.2, .5, "Not varied here: pouch layout and plumbing (the FEM mesh is fixed), and drive frequency (all runs at 0.1 Hz, like the robot).",
     size=10.5, color=MUTED)

s = slide("FEM: the loop for each design",
          "Left and middle: tip bend against the commanded pressure on the driven column, for the 5 and 9 psi lines; the loop opens because the "
          "tip lags the command. Right: the 5 psi circle from above. Length and stiffness scale the loop; valves and damping mostly tilt and "
          "open it. The softer material is dotted: the pouches hit the FEM's volume-growth cap and the tip sits on a hard stop, so that design "
          "is outside what the model can represent.")
s.shapes.add_picture(FEMD + "fig_fem_1_loops.png", Inches(0.35), Inches(0.95), width=Inches(9.3))
under(s, 4.05, "Left/middle: tip bend vs command, last cycle. Right: circle from above. Thick blue = baseline; dotted = saturated.",
      "Geometry and material set the size; valves and damping set the lag (loop opening). Softer arm saturates.", h=.8)

s = slide("FEM: what each change does, relative to baseline",
          "Each row is one design change; each cell is the change from the baseline. Length works as a beam would: 20 percent longer gives about "
          "40 percent more swing, 20 percent shorter about 33 percent less, close to length squared. Doubling stiffness cuts swing by two "
          "thirds. A nearly incompressible material, Poisson 0.49, halves it. Tripling the tip mass does nothing at 0.1 Hz: the arm is "
          "quasi-static at this speed. Valve speed moves the lag by 12 to 18 degrees. Ten times the damping adds about 45 degrees of lag, "
          "cuts the swing by 35 to 45 percent, and is the only change that leaves the loop still settling after three cycles.")
s.shapes.add_picture(FEMD + "fig_fem_4_heatmap.png", Inches(0.35), Inches(0.95), height=Inches(3.85))
guide(s, 7.85, 0.95, 1.8, 3.85,
      "Rows: one change each. Cells: % change in swing, or degrees change in lag, vs baseline. Last column: last two cycles apart.",
      "Length ≈ L². Stiffness and Poisson cut swing most. Tip mass: no effect. Valves and damping set the lag.")

s = slide("FEM: every metric, every design",
          "The same results as bars, with the baseline as a dashed line. Bottom left: how far the first cycle after the ramp is from the steady "
          "loop; slower valves and more damping make the start-up longer. Top middle: phase lag; at baseline the 20 degree lag on the circle is "
          "what a 0.6 second valve gives at 0.1 Hz, so the lag is the valves, not the arm. Top right: only the damped and slow-valve arms are "
          "still changing between the last two cycles.")
s.shapes.add_picture(FEMD + "fig_fem_2_metrics.png", Inches(0.45), Inches(0.9), height=Inches(4.15))

s = slide("What the design sweep says",
          "Three things. First, the levers: arm length and material stiffness set how far the tip moves; valve speed sets the lag; tip mass "
          "doesn't matter at 0.1 Hz. Second, every design still settles onto a single repeating loop, so the limit-cycle behaviour is robust to "
          "design. Third, where the FEM disagrees with the robot, which tells us what to fit: in the FEM, swing per psi rises with pressure, "
          "plus 48 percent from 5 to 9 psi, while on the robot it falls. And the FEM has no slow creep unless damping is raised ten times; "
          "that is the only knob that gave robot-like slow settling.")
rows = (("Size", "Length ±20% → swing −33% / +39% (≈ L²). E ×2 → −65%. Poisson 0.49 → −51%."),
        ("Lag", "Valve τ 0.3 s / 1.2 s → −12° / +18°. Damping ×10 → +44–49°. Tip mass ×3 → no change."),
        ("Robust", "Every design settles onto one repeating loop (last two cycles ≤ 0.15 mm apart); the softer arm saturates the model."),
        ("Mismatch", "FEM swing/psi rises with pressure (+48%, 5→9 psi); robot's falls. FEM has no creep at default damping."))
for i, (h, body) in enumerate(rows):
    y = 1.0 + i * 1.0
    box(s, .45, y, 8.9, .85)
    text(s, .65, y + .1, 1.5, .65, h, size=16, bold=True, color=MAROON, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 2.15, y + .1, 7.0, .65, body, size=12.5, anchor=MSO_ANCHOR.MIDDLE)

# 17. Next ----------------------------------------------------------------------------
s = slide("Where it stands and next steps",
          "The refitted MuJoCo and SOFA models now predict the robot's limit-cycle loops on runs they never saw: shape R squared 0.91, median "
          "swing 1.04 times the robot's. Gaps: about 6 mm loop-centre offset, mostly vertical; too little slow creep and memory; the all-in-phase "
          "pattern. The FEM design sweep shows which levers matter, but the FEM is unfitted: next, fit its stiffness, damping and pressure gain "
          "to these robot loops so the design trends become quantitative, and run a frequency sweep.")
for i, (h, body) in enumerate((("Now", "Refitted MuJoCo and SOFA predict held-out loops: R² 0.91, median swing 1.04×."),
                               ("Gaps", "~6 mm centre offset (mostly vertical); too little slow creep; all-in-phase R² 0.59."),
                               ("Next", "Fit the FEM (stiffness, damping, pressure gain) to the robot loops so design trends become numbers; frequency sweep 0.05–0.5 Hz."))):
    y = 1.2 + i * 1.15
    box(s, .45, y, 8.9, .95)
    text(s, .7, y + .12, 1.6, .7, h, size=18, bold=True, color=MAROON, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 2.3, y + .12, 6.9, .7, body, size=14, anchor=MSO_ANCHOR.MIDDLE)

p.save(OUT)
print("saved", OUT, len(p.slides), "slides")
