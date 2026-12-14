"""Run sequential Optuna trials for raw ccBench67 Orca on CloudLab node0."""

import argparse
import fcntl
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from statistics import mean

from plots.utils import read_sum_file


ROOT = Path(__file__).resolve().parents[1]
ARCHITECTURES = {"256x256": (256, 256), "512x256": (512, 256), "512x512": (512, 512)}
BASELINE = {"batch_size": 512, "lr_a": 1e-4, "lr_c": 1e-3}
TRAIN_CONSTRAINT_ID = "6"  # Uses the launcher's 2× BDP fallback. Raw reward skips constraints.
TRAIN_BDP = "2"
EVAL_BDP = "5"


class TrialFailed(RuntimeError):
    """Training or evaluation did not produce a usable result."""


def write_json(path, data):
    path.write_text(json.dumps(data, indent=4) + "\n")


def ensure_logs_empty():
    log_dir = Path("/mydata/log")
    if log_dir.exists() and any(log_dir.iterdir()):
        raise RuntimeError(
            "Preserve or move the existing files in /mydata/log before running another trial."
        )


def run(command, cwd, env, log_path):
    with log_path.open("ab") as log:
        log.write(("\nRunning " + repr(command) + "\n").encode())
        log.flush()
        result = subprocess.run(command, cwd=cwd, env=env, stdout=log, stderr=log)
    if result.returncode:
        raise TrialFailed(f"Command failed with status {result.returncode}. See {log_path}.")


def learner_step(checkpoint_dir):
    state = checkpoint_dir / "checkpoint"
    if not state.is_file():
        raise TrialFailed(f"No learner checkpoint at {checkpoint_dir}.")
    match = re.search(r'^model_checkpoint_path: "([^"]+)-(\d+)"$', state.read_text(), re.M)
    if match is None or int(match[2]) == 0:
        raise TrialFailed(f"No checkpoint with a positive learner step in {state}.")
    prefix = checkpoint_dir / f"{match[1]}-{match[2]}"
    if not Path(f"{prefix}.index").is_file() or not any(
        prefix.parent.glob(f"{prefix.name}.data-*")
    ):
        raise TrialFailed(f"Checkpoint files are missing for {prefix}.")
    return int(match[2])


def score_results(traces, trial_dir, model_name, delay_limit, analysis_python, env):
    log_path = trial_dir / "eval.log"
    eval_lines = log_path.read_text(errors="replace").splitlines()
    results = trial_dir / "eval" / "run1"
    metrics = {}

    for trace in traces:
        if f"Completed Orca evaluation: {trace}" not in eval_lines:
            raise TrialFailed(f"Orca did not complete evaluation for {trace}. See {log_path}.")
        files = list(results.glob(f"down-orca-cubic-{trace}-wired192-10-20-*-{model_name}-*"))
        if len(files) != 1 or not files[0].stat().st_size:
            raise TrialFailed(f"Expected one nonempty downlink log for {trace} in {results}.")
        downlink = files[0]
        run(
            [str(analysis_python), "process_down_files.py", str(downlink)],
            ROOT / "scripts",
            env,
            trial_dir / "metrics.log",
        )
        trimmed = results / ("trimmed-" + downlink.name[5:])
        summary = results / ("trimmedsum-" + downlink.name[5:])
        with summary.open("wb") as output:
            result = subprocess.run(
                [str(ROOT / "rl-module/mm-thr"), "--stats-only", "500", str(trimmed)],
                cwd=ROOT,
                env=env,
                stderr=output,
            )
        lines = summary.read_text(errors="replace")
        if result.returncode or "utilization" not in lines or "95th" not in lines:
            raise TrialFailed(f"Missing throughput or delay metrics in {summary}.")
        try:
            util_percent, _, p95, _ = read_sum_file(summary)
        except (ValueError, IndexError) as exc:
            raise TrialFailed(f"Could not parse metrics in {summary}.") from exc
        if not (0 <= util_percent <= 100 and math.isfinite(p95) and p95 >= 0):
            raise TrialFailed(f"Invalid utilization or delay in {summary}.")
        metrics[trace] = {"utilization": util_percent / 100, "p95_ms": p95}

    utilization = mean(metric["utilization"] for metric in metrics.values())
    worst_p95 = max(metric["p95_ms"] for metric in metrics.values())
    score = utilization if worst_p95 <= delay_limit else (delay_limit - worst_p95) / delay_limit
    return {
        "score": score,
        "mean_utilization": utilization,
        "worst_p95_ms": worst_p95,
        "traces": metrics,
    }


def objective(trial, args, base, traces):
    ensure_logs_empty()
    architecture = trial.suggest_categorical("architecture", list(ARCHITECTURES))
    h1, h2 = ARCHITECTURES[architecture]
    hyperparameters = {
        "h1_shape": h1,
        "h2_shape": h2,
        "batch_size": trial.suggest_categorical("batch_size", [256, 512, 1024]),
        "lr_a": trial.suggest_float("lr_a", 3e-5, 3e-4, log=True),
        "lr_c": trial.suggest_float("lr_c", 3e-4, 3e-3, log=True),
    }

    trial_id = f"{args.study_name}-bo{trial.number}"
    trial_dir = args.output / f"trial-{trial.number:04d}"
    trial_dir.mkdir()
    config = trial_dir / "training_input.json"
    write_json(config, {**base, **hyperparameters, "ckptdir": None})
    trial.set_user_attr("trial_dir", str(trial_dir))
    trace_list = trial_dir / "validation_traces.txt"
    trace_list.write_text("\n".join(traces) + "\n")

    name = (
        f"learner0-v9_actorNum{len(base['actor_ip'])}_multi_lambda0_ksymbolic5_k3"
        f"_raw_threshold25_seed0_constraints_id{TRAIN_CONSTRAINT_ID}"
        f"_xtwo25-{trial_id}-scaled-ccbench67"
    )
    checkpoint = ROOT / "rl-module/train_dir/seed0" / name
    trial.set_user_attr("checkpoint", str(checkpoint))
    if checkpoint.exists():
        raise TrialFailed(f"Checkpoint already exists at {checkpoint}. Use a distinct study name.")

    env = {
        **os.environ,
        "C3_CCBENCH_FEATURES": "append",
        "C3_TRIAL_ID": trial_id,
        "C3_TRAIN_PARAMS": str(config),
        "C3_TRAIN_ACTOR_EPOCHS": str(args.actor_epochs),
    }
    run(
        ["bash", "scripts/v9_multi_train.sh", "0", "5", "3", "raw", "25", "0",
         TRAIN_CONSTRAINT_ID, "25", os.environ["USER"]],
        ROOT,
        env,
        trial_dir / "train.log",
    )
    step = learner_step(checkpoint)
    effective = json.loads((ROOT / "rl-module/params.json").read_text())
    write_json(checkpoint / "training_params.json", effective)
    write_json(trial_dir / "training_params.json", effective)
    trial.set_user_attr("learner_step", step)

    ensure_logs_empty()
    env.update(
        C3_EVAL_TRAIN_PARAMS=str(checkpoint / "training_params.json"),
        C3_EVAL_TRACE_LIST=str(trace_list),
        EVAL_C3_THRESHOLD="25",
    )
    run(
        ["bash", "scripts/eval_orca.sh", name, str(args.trace_dir), str(trial_dir / "eval"),
         "1", "1", "11", EVAL_BDP, "25"],
        ROOT,
        env,
        trial_dir / "eval.log",
    )
    metrics = score_results(traces, trial_dir, name, args.p95_limit_ms, args.analysis_python, env)
    write_json(trial_dir / "metrics.json", metrics)
    trial.set_user_attr("mean_utilization", metrics["mean_utilization"])
    trial.set_user_attr("worst_p95_ms", metrics["worst_p95_ms"])
    return metrics["score"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-dir", type=Path, required=True, help="Validation directory with real .down trace files and a wired192 uplink")
    parser.add_argument("--output", type=Path, required=True, help="Directory for logs, metrics, and the Optuna database")
    parser.add_argument("--study-name", required=True, help="Unique ID used in checkpoint names")
    parser.add_argument("--p95-limit-ms", type=float, required=True)
    parser.add_argument("--trials", type=int, default=2, help="Number of new trials to run")
    parser.add_argument("--actor-epochs", type=int, default=50_000)
    parser.add_argument("--analysis-python", type=Path, default=Path.home() / "venv/bin/python3")
    args = parser.parse_args()

    if not re.fullmatch(r"[A-Za-z0-9_-]{1,24}", args.study_name):
        parser.error("--study-name must be 1–24 letters, digits, underscores, or hyphens.")
    if args.trials < 1 or not 1 <= args.actor_epochs <= 50_000:
        parser.error("--trials must be positive and --actor-epochs must be from 1 to 50000.")
    if not math.isfinite(args.p95_limit_ms) or args.p95_limit_ms <= 0:
        parser.error("--p95-limit-ms must be positive and finite.")
    process_name = Path("/proc/self/comm")
    if process_name.is_file() and process_name.read_text().strip() == "python":
        parser.error("Launch with python3 so the existing CloudLab killall python commands spare the driver.")

    args.trace_dir = args.trace_dir.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    # The existing shell and Mahimahi launchers use unquoted trace and result paths.
    for path in (ROOT, args.trace_dir, args.output):
        if not re.fullmatch(r"[/A-Za-z0-9_.-]+", str(path)):
            parser.error(f"Path contains characters unsupported by the launchers: {path}")
    if not (args.trace_dir / "wired192").is_file():
        parser.error("--trace-dir must include the wired192 uplink.")
    traces = sorted(
        path.name for path in args.trace_dir.glob("*.down")
        if path.is_file() and not path.is_symlink()
    )
    if not traces or any(not re.fullmatch(r"[A-Za-z0-9_.-]+", trace) for trace in traces):
        parser.error("--trace-dir needs regular .down files with shell-safe names.")
    if not args.analysis_python.expanduser().is_file():
        parser.error("--analysis-python must point to the Python executable with NumPy for trace trimming.")
    args.analysis_python = args.analysis_python.expanduser()

    base = json.loads((ROOT / "rl-module/params_distributed.json").read_text())
    if not base.get("use_TCP") or base.get("logdir") != "train_dir":
        parser.error("The distributed config must use TCP and the default train_dir.")

    import optuna

    # Different studies still share params.json, actor processes, and /mydata/log.
    with (ROOT / "rl-module/.orca-tuning.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another tuning driver is already running in this checkout.")
        ensure_logs_empty()
        args.output.mkdir(parents=True, exist_ok=True)
        study = optuna.create_study(
            study_name=args.study_name,
            storage=f"sqlite:///{args.output / 'study.db'}",
            direction="maximize",
            sampler=optuna.samplers.TPESampler(n_startup_trials=4),
            load_if_exists=True,
        )
        settings = {
            "trace_dir": str(args.trace_dir),
            "traces": traces,
            "p95_limit_ms": args.p95_limit_ms,
            "actor_epochs": args.actor_epochs,
            "train_bdp": TRAIN_BDP,
            "eval_bdp": EVAL_BDP,
            "distributed_config": base,
        }
        previous = study.user_attrs.get("settings")
        if previous is not None and previous != settings:
            parser.error("Study settings changed. Use a new study name and output directory.")
        if not study.trials:
            study.set_user_attr("settings", settings)
            study.enqueue_trial({"architecture": "256x256", **BASELINE})
            study.enqueue_trial({"architecture": "512x256", **BASELINE})
            study.enqueue_trial({"architecture": "512x512", **BASELINE})
        study.optimize(
            lambda trial: objective(trial, args, base, traces),
            n_trials=args.trials,
            n_jobs=1,
            catch=(TrialFailed,),
        )
        if any(trial.state == optuna.trial.TrialState.COMPLETE for trial in study.trials):
            print(f"Best trial {study.best_trial.number}: {study.best_params}, score={study.best_value}")
        else:
            raise SystemExit("No trial produced an evaluation score. See the trial logs.")


if __name__ == "__main__":
    main()
