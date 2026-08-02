"""
run_experiments.py — crash-resumable driver for the Round 2 ablation and seed runs.

Session teardowns have already destroyed one 14-epoch training run. This driver
executes each configuration as a subprocess and treats a written metrics.json as
the completion marker: any output directory that already has one is skipped. A
teardown therefore costs at most the single in-flight run, and re-invoking the
script resumes from where it stopped.

Every config is identical to the Round 1 reference run except the one factor
being varied — same data, same seed (except where seed IS the variable), same
epochs, batch size, LR, and early-stopping patience — so each row's delta is
attributable to that factor alone.

Usage:
    python run_experiments.py              # run all pending
    python run_experiments.py --list       # show status, run nothing
    python run_experiments.py --only ls01  # run one by key
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

BASE_DIR = Path(__file__).resolve().parent
REFERENCE_DIR = BASE_DIR / "smartbiz_layoutlmv3_model_cord"

# Hyperparameters shared by every run — these mirror the Round 1 reference run
# exactly. Nothing here may differ between configs, or the ablation deltas stop
# being attributable to the varied factor.
COMMON = [
    "--cord-base",
    "--epochs", "20",
    "--train-batch-size", "2",
    "--gradient-accumulation-steps", "4",
    "--eval-batch-size", "2",
    "--early-stopping-patience", "3",
]

# key -> (output dir suffix, extra args, human description, add|remove|seed)
EXPERIMENTS: Dict[str, tuple] = {
    "no_cw": (
        "_ablation_no_cw",
        ["--no-class-weights"],
        "Ablation: class-weighted loss removed",
        "remove",
    ),
    "ls01": (
        "_ablation_ls01",
        ["--label-smoothing", "0.1"],
        "Ablation: label smoothing 0.1 ADDED (reference run used 0.0, so a "
        "removal would be a no-op)",
        "add",
    ),
    "no_aug": (
        "_ablation_no_aug",
        ["--no-augmentation"],
        "Ablation: augmentation removed",
        "remove",
    ),
    "plain": (
        "_ablation_plain",
        ["--no-class-weights", "--no-augmentation"],
        "Ablation: neither class weights nor augmentation",
        "remove",
    ),
    "seed1337": (
        "_seed1337",
        ["--seed", "1337"],
        "Seed variance: 1337",
        "seed",
    ),
    "seed2024": (
        "_seed2024",
        ["--seed", "2024"],
        "Seed variance: 2024",
        "seed",
    ),
}


def output_dir_for(key: str) -> Path:
    return BASE_DIR / f"smartbiz_layoutlmv3_model_cord{EXPERIMENTS[key][0]}"


def is_done(key: str) -> bool:
    """A written metrics.json is the completion marker."""
    return (output_dir_for(key) / "metrics.json").exists()


def print_status() -> None:
    print(f"{'key':<10} {'status':<9} {'kind':<7} description")
    print("-" * 88)
    ref = "DONE" if (REFERENCE_DIR / "metrics.json").exists() else "MISSING"
    print(f"{'reference':<10} {ref:<9} {'base':<7} Round 1 best config (not re-run)")
    for key, (_, _, desc, kind) in EXPERIMENTS.items():
        print(f"{key:<10} {'DONE' if is_done(key) else 'pending':<9} {kind:<7} {desc}")


def run_one(key: str) -> bool:
    suffix, extra, desc, _ = EXPERIMENTS[key]
    out_dir = output_dir_for(key)

    print("\n" + "=" * 78)
    print(f"  [{key}] {desc}")
    print(f"  output: {out_dir.name}")
    print("=" * 78, flush=True)

    cmd = [sys.executable, "-u", str(BASE_DIR / "train_layoutlm.py"),
           "--output-dir", str(out_dir), *COMMON, *extra]
    print("  " + " ".join(cmd[2:]) + "\n", flush=True)

    started = time.time()
    result = subprocess.run(cmd, cwd=str(BASE_DIR))
    elapsed = time.time() - started

    if result.returncode != 0:
        print(f"\n  [{key}] FAILED with exit code {result.returncode} "
              f"after {elapsed / 60:.1f} min", flush=True)
        return False

    metrics_path = out_dir / "metrics.json"
    if not metrics_path.exists():
        print(f"\n  [{key}] exited 0 but wrote no metrics.json — treating as failed",
              flush=True)
        return False

    # Record wall-clock alongside the metrics; train_layoutlm.py does not.
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics.setdefault("config", {})["wall_clock_seconds"] = round(elapsed, 1)
    metrics["config"]["experiment_key"] = key
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    val = metrics.get("validation", {}).get("eval_f1", 0)
    test = metrics.get("test", {}).get("eval_f1", 0)
    print(f"\n  [{key}] done in {elapsed / 60:.1f} min — "
          f"val F1 {val:.4f} | test F1 {test:.4f}", flush=True)
    return True


def summarize() -> None:
    """Print the ablation and seed tables from whatever has completed."""
    def load(path: Path):
        p = path / "metrics.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    ref = load(REFERENCE_DIR)

    print("\n" + "=" * 78)
    print("  ABLATION  (each row differs from the reference by one factor)")
    print("=" * 78)
    print(f"{'configuration':<34} {'kind':<7} {'val F1':>8} {'test F1':>8} {'epochs':>7}")
    print("-" * 78)
    if ref:
        print(f"{'reference (CW on, LS 0.0, aug on)':<34} {'base':<7} "
              f"{ref['validation']['eval_f1']:>8.4f} {ref['test']['eval_f1']:>8.4f} "
              f"{ref['config'].get('epochs_trained', 0):>7.0f}")
    for key in ("no_cw", "ls01", "no_aug", "plain"):
        m = load(output_dir_for(key))
        kind = EXPERIMENTS[key][3]
        if not m:
            print(f"{EXPERIMENTS[key][2][:34]:<34} {kind:<7} {'pending':>8} {'':>8} {'':>7}")
            continue
        print(f"{EXPERIMENTS[key][2][:34]:<34} {kind:<7} "
              f"{m['validation']['eval_f1']:>8.4f} {m['test']['eval_f1']:>8.4f} "
              f"{m['config'].get('epochs_trained', 0):>7.0f}")

    print("\n" + "=" * 78)
    print("  SEED VARIANCE  (reference config, three seeds)")
    print("=" * 78)
    runs = [("42", ref)] + [(k.replace("seed", ""), load(output_dir_for(k)))
                            for k in ("seed1337", "seed2024")]
    vals, tests = [], []
    print(f"{'seed':<8} {'val F1':>8} {'test F1':>8}")
    print("-" * 26)
    for name, m in runs:
        if not m:
            print(f"{name:<8} {'pending':>8}")
            continue
        v, t = m["validation"]["eval_f1"], m["test"]["eval_f1"]
        vals.append(v)
        tests.append(t)
        print(f"{name:<8} {v:>8.4f} {t:>8.4f}")
    if len(vals) > 1:
        import statistics as st
        print("-" * 26)
        print(f"{'mean':<8} {st.mean(vals):>8.4f} {st.mean(tests):>8.4f}")
        print(f"{'std':<8} {st.stdev(vals):>8.4f} {st.stdev(tests):>8.4f}")
        print(f"\nval  F1 = {st.mean(vals):.4f} +/- {st.stdev(vals):.4f}  (n={len(vals)})")
        print(f"test F1 = {st.mean(tests):.4f} +/- {st.stdev(tests):.4f}  (n={len(tests)})")
    else:
        print("\n(need at least 2 completed seeds for a std)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="Show status and exit")
    parser.add_argument("--only", default=None, help="Run a single experiment by key")
    parser.add_argument("--summarize", action="store_true", help="Print tables and exit")
    args = parser.parse_args()

    if args.list:
        print_status()
        return 0
    if args.summarize:
        summarize()
        return 0

    if not (REFERENCE_DIR / "metrics.json").exists():
        print(f"[ERROR] Reference run missing at {REFERENCE_DIR}. "
              f"The ablation has nothing to compare against.")
        return 1

    keys: List[str] = [args.only] if args.only else list(EXPERIMENTS)
    for key in keys:
        if key not in EXPERIMENTS:
            print(f"[ERROR] Unknown experiment '{key}'. Known: {list(EXPERIMENTS)}")
            return 1

    print_status()
    pending = [k for k in keys if not is_done(k)]
    if not pending:
        print("\nAll requested experiments already have metrics.json — nothing to do.")
        summarize()
        return 0

    print(f"\n{len(pending)} run(s) pending: {', '.join(pending)}")
    failures = []
    for key in pending:
        if not run_one(key):
            failures.append(key)

    summarize()
    if failures:
        print(f"\n[WARN] Failed runs (re-invoke to retry): {', '.join(failures)}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
