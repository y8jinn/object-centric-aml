"""Print a study execution sequence, or run the selected stage in a fresh workspace."""

import argparse, json, subprocess, sys
from workspace import ROOT, WORK


def launch(command):
    """Preview or execute one command in the isolated workspace."""
    import shlex

    command = shlex.split(command) if isinstance(command, str) else command
    print(shlex.join(command), flush=True)
    if args.execute:
        subprocess.run([sys.executable, "-B", *command], cwd=WORK, check=True)


def transfer_names():
    """Materialize name-only contracts used by the original adapters."""
    for name, metadata in json.loads((ROOT / "config/transfer_columns.json").read_text()).items():
        dst = WORK / name
        if dst.exists():
            actual = json.loads(dst.read_text())
            for k, v in metadata.items():
                if k == "arms":
                    assert all(actual[k][m] == v[m] for m in v)
                else:
                    assert actual[k] == v
        elif args.execute:
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(json.dumps(metadata, indent=2))


def small():
    """Build the HI-Small input blocks and the original population-specific splits."""
    transfer_names()
    for cmd in [
        "outputs/amlworld_feasibility_poc/project_transactions.py",
        "src/account_event_ocel.py --outdir outputs/amlworld_account_event_ocel_v1/full",
        "src/evaluation_truth.py",
        "src/gfp.py --scope full --threads 12 --batch-size 2048 --max-wall-seconds 86400 --max-rss-mib 49152",
        "src/gfp_account_features.py",
        "src/phase3_candidates.py",
        "src/phase3_group_splits.py",
        "src/fanin_context.py",
        "src/short_cycles_target_candidates.py",
    ]:
        launch(cmd)
    launch([str(ROOT / "scripts/small.py"), "adapt"])
    launch("src/small_small_truth.py cohort")
    launch("src/small_small_truth.py truth")
    launch([str(ROOT / "scripts/small.py"), "split"])
    for cmd in [
        "small_cycle_context.py",
        "small_cycle_process12.py search",
        "small_cycle_process12.py extract",
        "small_fanin_e123.py",
    ]:
        launch("src/" + cmd)


def transfer(medium, stage):
    """Run the named dataset adapter with serial execution and ledger checks."""
    transfer_names()
    folder = (
        "outputs/amlworld_"
        + ("hi_medium" if medium else "hi_small" if args.dataset == "HI-Small" else "li_small")
        + "_validation_v1/"
    )

    def run(action, local, extra=""):
        cmd = (
            folder + "run_reused_stage.py " + action
            if medium
            else "src/"
            + (local.replace("li_", "small_", 1) if args.dataset == "HI-Small" else local)
        )
        launch((cmd + " " + extra).strip())

    if stage == "inputs":
        if medium:
            launch("outputs/amlworld_hi_medium_preflight_v1/check_inputs.py")
        for action in ["freeze", "project", "ocel", "gfp"]:
            if medium:
                launch(folder + "prepare_medium.py " + action)
            else:
                launch(
                    "src/li_small_gfp_adapter.py"
                    if action == "gfp"
                    else "src/li_small_adapter.py " + action
                )
        for action, local in [
            ("fanin_candidates", "li_small_candidates.py fanin"),
            ("cycle_candidates", "li_small_candidates.py cycle"),
            ("cohort", "li_small_truth.py cohort"),
            ("truth", "li_small_truth.py truth"),
            ("splits", "li_group_splits.py"),
            ("gfp_account", "li_reuse_hi_builders.py gfp_account"),
            ("fanin_context", "li_reuse_hi_builders.py fanin_context"),
            ("cycle_context", "li_cycle_context.py"),
            ("cycle_search", "li_cycle_process12.py search"),
            ("cycle_process", "li_cycle_process12.py extract"),
            ("fanin_e123", "li_fanin_e123.py"),
        ]:
            run(action, local)
    if stage == "executions":
        run("fanin_batch_init", "li_fanin_execution_batch.py init")
        if args.execute:
            n = json.loads((WORK / folder / "15_fanin_executions/PLAN.json").read_text())["count"]
            for start in [1, *range(101, n + 1, 1000)]:
                end = 100 if start == 1 else min(n, start + 999)
                run(
                    "fanin_batch",
                    "li_fanin_execution_batch.py batch",
                    f"--start {start} --end {end}",
                )
        else:
            print("Process the first 100 candidates, then batches of at most 1,000.")
        if not medium:
            launch([str(ROOT / "scripts/empty_views.py"), folder])
        for action, local in [
            ("fanin_v2", "li_aggregate_hi_process.py v2"),
            ("fanin_rich", "li_aggregate_hi_process.py rich"),
            ("fanin_ledger_check", "li_role_ledger_check.py"),
            ("fanin_assemble", "li_aggregate_hi_process.py assemble"),
        ]:
            run(action, local)
    if stage == "fit":
        if medium:
            for t in ["fanin", "cycle"]:
                launch(folder + "train_typology.py " + t)
        run("overall_prepare", "li_overall_supervised.py prepare")
        for arms in ["M0 M1 M2", "M3"]:
            run("overall_train", "li_overall_supervised.py train", arms)
        run("overall_evaluate", "li_overall_supervised.py evaluate")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=["HI-Small", "HI-Medium", "LI-Small"])
    p.add_argument("stage", choices=["inputs", "executions", "verify", "fit"])
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    if not __debug__:
        p.error("Python assertions must be enabled")
    if args.stage == "inputs":
        launch([str(ROOT / "scripts/check_inputs.py"), args.dataset])
    if args.dataset == "HI-Small":
        if args.stage == "inputs":
            small()
        elif args.stage == "executions":
            transfer(False, args.stage)
        else:
            for task, arms in json.loads((ROOT / "config/columns.json").read_text())[
                args.dataset
            ].items():
                matrix = WORK / (task + ".parquet")
                launch([str(ROOT / "scripts/assemble_small.py"), task])
                if args.stage == "fit":
                    for arm in arms:
                        launch(
                            [
                                str(ROOT / "scripts/rank.py"),
                                args.dataset,
                                task,
                                arm,
                                str(matrix),
                                str(WORK / "ranking" / task / arm),
                            ]
                        )
            if args.stage == "verify":
                launch([str(ROOT / "scripts/check_inputs.py"), "matrices"])
    elif args.stage == "verify":
        p.error(
            "verify assembles HI-Small matrices. Transfer datasets use their native preparation checks."
        )
    else:
        transfer(args.dataset == "HI-Medium", args.stage)
