"""Independent read-only reconstruction of all four-column evaluation metrics."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
ROOT = parser.parse_args().root.resolve()
OUT = ROOT / "runs/cartesian-four-evaluation"
path = OUT / "results.json"
if not path.exists():
    print(
        json.dumps(
            {"status": "pending", "traces_present": len(list((OUT / "traces").glob("*.npz")))}
        )
    )
    raise SystemExit(0)
report = json.loads(path.read_text())
rows = report["results"]
policy_bytes = (OUT / "frozen-policy.json").read_bytes()
assert hashlib.sha256(policy_bytes).hexdigest() == report["frozen_policy_sha256"]
assert policy_bytes == Path(report["policy"]).read_bytes()
source_manifest = json.loads((OUT / "source-manifest.json").read_text())
assert (
    hashlib.sha256(json.dumps(source_manifest, sort_keys=True).encode()).hexdigest()
    == report["evaluation_source_manifest_sha256"]
)
assert all(
    hashlib.sha256((OUT / "source" / name).read_bytes()).hexdigest() == digest
    for name, digest in source_manifest.items()
)
assert len(rows) == 360
max_differences = {
    "rmse": 0.0,
    "cost": 0.0,
    "max_error": 0.0,
    "p95": 0.0,
    "pressure": 0.0,
    "axis": 0.0,
}
references, domains = {}, {}
learned_spans = []
count_faults = count_completed = count_bounds = count_slews = 0
for row in rows:
    data = np.load(OUT / row["trace"])
    trace, names = data["trace"], data["columns"].tolist()
    assert names == report["trace_columns"]
    assert trace.shape[1] == len(names)
    ix = {name: i for i, name in enumerate(names)}
    error = (
        trace[:, [ix[f"ref_{a}_mm"] for a in "xyz"]] - trace[:, [ix[f"tip_{a}_mm"] for a in "xyz"]]
    )
    squared = np.sum(error**2, axis=1)
    applied = trace[:, [ix[f"applied_s{i}_psi"] for i in range(1, 5)]]
    measured = trace[:, [ix[f"measured_s{i}_psi"] for i in range(1, 5)]]
    delta = np.diff(np.vstack([np.full(4, 4.5), applied]), axis=0)
    np.testing.assert_allclose(
        trace[:, ix["command_delta_squared"]], np.sum(delta**2, axis=1), atol=1e-15
    )
    assert row["samples"] == len(trace)
    assert row["expected_samples"] == round(row["case"]["duration_s"] * 100)
    expected = row["expected_samples"]
    fault_count = row["faults"]
    cost = (
        squared.sum() / expected
        + 0.002 * np.sum(delta**2) / expected
        + 1000 * (expected - len(trace)) / expected
        + 1000 * fault_count
    )
    rmse = np.sqrt(np.mean(squared))
    max_error = np.sqrt(squared.max())
    p95 = np.percentile(np.sqrt(squared), 95)
    axis_rmse = np.sqrt(np.mean(error**2, axis=0))
    pressure = measured.max()
    values = {
        "rmse": abs(rmse - row["rmse_mm"]),
        "cost": abs(cost - row["cost"]),
        "max_error": abs(max_error - row["max_error_mm"]),
        "p95": abs(p95 - row["p95_error_mm"]),
        "pressure": abs(pressure - row["max_measured_pressure_psi"]),
        "axis": float(np.max(abs(axis_rmse - row["axis_rmse_mm"]))),
    }
    for name, value in values.items():
        max_differences[name] = max(max_differences[name], value)
        assert value < 1e-12, (row["case"]["name"], name, value)
    steady = trace[:, ix["time_s"]] >= 3.0
    assert abs(np.sqrt(np.mean(squared[steady])) - row["steady_rmse_mm"]) < 1e-12
    bounds = int(np.sum(np.any((applied < -1e-8) | (applied > 9 + 1e-8), axis=1)))
    slews = int(np.sum(np.any((delta > 0.06 + 1e-8) | (delta < -0.08 - 1e-8), axis=1)))
    assert bounds == row["command_bound_violations"]
    assert slews == row["command_slew_violations"]
    assert row["completed"] == (len(trace) == expected)
    span = np.ptp(applied, axis=0)
    np.testing.assert_allclose(span, row["command_span_psi"], atol=1e-14)
    if row["controller"] == "learned":
        learned_spans.append(span)
        assert np.all(span > 1e-6)
    key = row["case"]["name"]
    reference_trace = trace[:, :4]
    if key in references:
        np.testing.assert_array_equal(reference_trace, references[key])
        assert row["domain"] == domains[key]
    else:
        references[key] = reference_trace
        domains[key] = row["domain"]
    count_completed += row["completed"]
    count_faults += fault_count
    count_bounds += bounds
    count_slews += slews

old = json.loads((ROOT / "rl_tracking/results/held-out/results.json").read_text())
old_by_name = {r["case"]["name"]: r for r in old["results"] if r["controller"] == "learned"}
new_by_name = {
    r["case"]["name"]: r for r in rows if r["controller"] == "learned" and r["suite"] == "held-out"
}
assert len(old_by_name) == len(new_by_name) == 42
assert old_by_name.keys() == new_by_name.keys()
assert all(old_by_name[name]["case"] == new_by_name[name]["case"] for name in old_by_name)
pairs = []
for family in sorted({r["case"]["family"] for r in old_by_name.values()}):
    old_scores = [r["rmse_mm"] for r in old_by_name.values() if r["case"]["family"] == family]
    new_scores = [r["rmse_mm"] for r in new_by_name.values() if r["case"]["family"] == family]
    pairs.append(
        {
            "family": family,
            "prc_mean_rmse_mm": float(np.mean(old_scores)),
            "four_active_mean_rmse_mm": float(np.mean(new_scores)),
        }
    )
audit = {
    "status": "verified",
    "traces": len(rows),
    "matched_scenarios": len(references),
    "completed": count_completed,
    "faults": count_faults,
    "bound_violations": count_bounds,
    "slew_violations": count_slews,
    "metric_max_abs_differences": max_differences,
    "minimum_learned_channel_span_psi": np.min(learned_spans, axis=0).tolist(),
    "same_prc_reference_protocol_42": True,
    "family_pairs": pairs,
    "old_prc_mean_rmse_mm": float(np.mean([r["rmse_mm"] for r in old_by_name.values()])),
    "new_four_mean_rmse_mm": float(np.mean([r["rmse_mm"] for r in new_by_name.values()])),
    "summaries": report["summary"],
    "policy_sha256": report["frozen_policy_sha256"],
}
print(json.dumps(audit, indent=2))
