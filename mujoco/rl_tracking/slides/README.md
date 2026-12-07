# RAS556 slide workflow

The builder imports the supplied ASU PowerPoint template, keeps eight layouts, edits their native text objects, and adds two editable evidence charts. The original template stays unchanged.

The authoring-operation marker was run once on October 27, 2026 before preparing this workflow. Do not rerun it during revisions to this deck.

`slide-data.pending.json` contains pending content for Cartesian tip-position tracking. It intentionally cannot build a final presentation. Copy it to `slide-data.json`, fill the new evaluation evidence, and change `status` to `verified` only after checking the source metrics. The previous angular tracking audit is not a matched benchmark for this new task and does not supply final chart values.

Required result format:

```json
{
  "results": {
    "categories": ["Scenario A", "Scenario B"],
    "series": [{"name": "PID", "values": [0.0, 0.0]}, {"name": "Learned policy", "values": [0.0, 0.0]}],
    "caption": "Matched frozen evaluation in mm. State the scenario count, duration, and completion result.",
    "notes": "Actual evidence source and exact evaluation definition."
  },
  "trace": {
    "time_s": [0.0, 0.1],
    "series": [{"name": "PID tip error", "values": [0.0, 0.0]}, {"name": "Learned tip error", "values": [0.0, 0.0]}],
    "yAxisTitle": "Tip position error (mm)",
    "caption": "Identify the held-out trajectory and report the measured error.",
    "notes": "Trace source and whether the trajectory influenced model selection."
  }
}
```

The numbers above illustrate the schema only and are never used in a deck. The builder validates finite arrays, matching lengths, and verified status before exporting.

For the experiment's saved Cartesian report, generate the slide data automatically. This checks the frozen policy hash, matched controllers, full-horizon completion, summary arithmetic, and the trace RMSE against the report:

```sh
/Users/g1/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 rl_tracking/slides/prepare_slide_data.py rl_tracking/runs/tip-held-out/results.json
```

The example trace uses the fixed `test-ellipse-0` case because the family was absent from training. It is not selected for the smallest error. The full 3D metric uses every sample while the editable y-coordinate chart uses every fifth sample for responsiveness.

Build with the bundled Node executable:

```sh
/Users/g1/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node rl_tracking/slides/build_deck.mjs rl_tracking/slides/slide-data.json
```

Build previews and private validation files stay in `build/`. The final editable presentation goes in `output/`. Inspect all eight PNG previews at full size and compare the template styling before handing it over. Revisions need a new output filename because the finalizer does not overwrite existing deliverables.

## Controller explanation and random-reference update

The expanded presentation retains the supplied ASU template and explains the runtime architecture, pressure allocation, nine-parameter preview policy, CEM training process, PID baseline, held-out metrics, and fresh random-reference audit. Its 18 slides include two editable architecture diagrams, four native data charts, and four native tables.

`prepare_explained_data.py` reads the completed frozen random evaluation, checks the policy hash, all 192 complete episodes and absence of faults/limit violations, then prepares `random-slide-data.json`. It uses the waypoint illustration fixed before evaluation. Full 3D metrics use all samples. Native XY and error charts display every fifth 100 Hz sample plus the final sample.

```sh
../course-project/.venv/bin/python rl_tracking/slides/prepare_explained_data.py
/Users/g1/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node rl_tracking/slides/build_explained_deck.mjs rl_tracking/slides/random-slide-data.json
/Users/g1/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node rl_tracking/slides/render_explained_final.mjs
```

The verified deliverable is `output/RAS556_Controller_Design_and_Random_Test_v2.pptx`. Private previews and validation receipts are in `build-explained/`. The finalizer requires a new output filename and receipt filename for future revisions. It checks native chart workbooks, native table presence, slide size, fonts, package structure and geometry. The exact final PPTX was reimported and all 18 slides rendered for visual inspection. This does not claim a PowerPoint application check.
