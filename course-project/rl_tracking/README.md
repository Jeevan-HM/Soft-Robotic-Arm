# Cartesian tip-position controller

This package contains the course project's CEM-trained Cartesian controller,
the matched PID benchmark, training and evaluation programs, a sample reference
path, the frozen trained policy, and compact quantitative result summaries.

Run commands from the `course-project` root. The quickest example is:

```bash
uv run python -m rl_tracking.follow_path \
  --policy rl_tracking/policies/tip-cem-seed7.json \
  --reference rl_tracking/examples/ellipse.csv \
  --output runs/cartesian-ellipse
```

To train and run the held-out evaluation:

```bash
uv run python -m rl_tracking.tip_experiment train \
  --seed 7 --generations 10 --population 16 --workers 4 \
  --output runs/cartesian-training

uv run python -m rl_tracking.tip_experiment evaluate \
  --policy runs/cartesian-training/policy.json \
  --output runs/cartesian-held-out
```

To test unseen random paths with the supplied policy:

```bash
uv run python -m rl_tracking.random_evaluation \
  --policy rl_tracking/policies/tip-cem-seed7.json \
  --output runs/cartesian-random --workers 4
```

The separately trained four-column controller uses
`policies/tip-four-cem-seed7.json` and `full_actuation.py`. S1--S4 are all
active. Run it with:

```bash
uv run python -m rl_tracking.full_actuation follow \
  --policy rl_tracking/policies/tip-four-cem-seed7.json \
  --reference rl_tracking/examples/ellipse.csv \
  --output runs/cartesian-four-ellipse
```

The complete illustrated explanation and new evaluation results are provided
in `docs/Cartesian_RL_Controller_System_and_Results.docx` at the project root.

Main files:

- `tip_policy.py`: learned nine-parameter preview/feedback control law.
- `tip_experiment.py`: CEM training, Cartesian PID, and held-out evaluation.
- `follow_path.py`: run a `time_s,x_mm,y_mm,z_mm` reference CSV.
- `random_evaluation.py`: generate and test fresh random references.
- `policies/tip-cem-seed7.json`: supplied trained controller.
- `docs/controller_design.md`: equations, architecture, training, and results.

The tested performance applies to the documented local workspace, smooth path
bandwidth, reference preview, and simulated plant conditions. It is not a claim
that every physically possible reference can be tracked.
