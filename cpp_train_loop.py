"""Full AlphaZero cycle loop using the fast C++ self-play engine.

Neither existing script does the whole loop by itself:
  - selfplay_cpp.py generates one cycle_NNNN.npz of self-play data (fast,
    C++ engine) but never trains or touches best.pt.
  - train.py --train-only trains on whatever's already on disk and updates
    best.pt + a checkpoint, but does not generate new data.

This script alternates the two, in separate subprocesses, for a configurable
number of cycles:

    1. selfplay_cpp.py   - self-play with the current best.pt -> new
                           cycle_NNNN.npz in the data dir
    2. train.py --resume --train-only --cycles 1
                        - trains on the buffer (including the file just
                          produced), overwrites best.pt, saves a checkpoint,
                          appends a training_stats.csv row.

Both scripts agree on the fixed paths MODEL_PATH (default models_9x9_scratch/best.pt)
and DATA_DIR (default data_9x9_scratch), overridable via --model-dir/--data-dir, so
nothing needs to be passed between the two steps beyond those paths.

Example:
    python cpp_train_loop.py --cycles 20 --games 500 --sims 400

--pipeline overlaps the two steps instead of alternating them: self-play for
cycle i runs at the same time as training on the data up to cycle i-1, so the
GPU and the CPU cores stay busy together. Self-play then uses weights that are
one cycle stale (a snapshot of best.pt, deleted when the loop ends), as in
asynchronous AlphaZero/KataGo setups. --cycles N still means N self-play runs
and N training runs; the last training run happens after the last self-play.
"""

import argparse
import os
import shutil
import subprocess
import sys
import time

MODEL_PATH = "runs/models_9x9_scratch/best.pt"
DATA_DIR = "runs/data_9x9_scratch"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--cycles", type=int, default=20,
                   help="number of self-play+train cycles to run")
    p.add_argument("--model-dir", type=str, default=None, metavar="DIR",
                   help=f"override the models dir (default: {os.path.dirname(MODEL_PATH)!r})")
    p.add_argument("--pipeline", action="store_true",
                   help="run self-play for cycle i concurrently with training on the data "
                        "up to cycle i-1 (self-play weights one cycle stale); see the module "
                        "docstring")
    p.add_argument("--data-dir", type=str, default=None, metavar="DIR",
                   help=f"override the data dir (default: inferred from --model-dir by "
                        f"swapping its 'models_' prefix for 'data_', or {DATA_DIR!r} "
                        f"if --model-dir is also omitted)")

    # Self-play (selfplay_cpp.py) options.
    p.add_argument("--games", type=int, default=2048)
    p.add_argument("--sims", type=int, default=800)
    p.add_argument("--threads", type=int, default=7)
    p.add_argument("--parallel", type=int, default=2048)
    p.add_argument("--leaf-batch", type=int, default=1)
    p.add_argument("--max-batch", type=int, default=1024)
    p.add_argument("--boardsize", type=int, default=9)
    p.add_argument("--walls", type=int, default=10)
    p.add_argument("--temp-early", type=float, default=1.0)
    p.add_argument("--temp-final", type=float, default=0.2)
    p.add_argument("--temp-halflife", type=float, default=10.0)
    p.add_argument("--temp-prune-visits", type=int, default=4)
    p.add_argument("--max-moves", type=int, default=160)
    p.add_argument("--tt-max-depth", type=int, default=-1)
    p.add_argument("--tt-max-entries", type=int, default=5_000_000)
    p.add_argument("--solver-max-total-walls", type=int, default=1)
    p.add_argument("--solver-node-limit", type=int, default=5_000_000)
    p.add_argument("--solver-time-limit-s", type=float, default=4.0)
    p.add_argument("--mcts-solver-max-total-walls", type=int, default=0)
    p.add_argument("--mcts-solver-node-limit", type=int, default=20_000)
    p.add_argument("--mcts-solver-time-limit-s", type=float, default=0.02)
    # Playout cap randomization, on by default; --pcr-full-prob 1.0 disables it.
    # See selfplay_cpp.py for the full explanation.
    p.add_argument("--pcr-full-prob", type=float, default=0.25)
    p.add_argument("--pcr-cheap-sims", type=int, default=160)
    p.add_argument("--pcr-cheap-noise", action="store_true")
    p.add_argument("--abandon-stragglers-below", type=int, default=48,
                   help="forwarded to selfplay_cpp.py --abandon-stragglers-below "
                        "(stop and discard the last few in-flight games instead "
                        "of waiting out the GPU-starved tail; 0 disables)")
    p.add_argument("--bf16", action="store_true",
                   help="forwarded to selfplay_cpp.py --bf16 (bfloat16 autocast inference, CUDA only)")
    p.add_argument("--compile", action="store_true",
                   help="forwarded to selfplay_cpp.py --compile (torch.compile the model)")
    p.add_argument("--seed", type=int, default=0,
                   help="base seed for self-play; incremented once per cycle")

    # Training (train.py) options; omitted flags fall back to train.py's own defaults.
    p.add_argument("--train-positions", type=int, default=None,
                   help="forwarded to train.py --train-positions")
    p.add_argument("--batch", type=int, default=None,
                   help="forwarded to train.py --batch")
    p.add_argument("--lr", type=float, default=None,
                   help="forwarded to train.py --lr (Adam learning rate; set by hand per run)")
    p.add_argument("--recency-decay", type=float, default=None,
                   help="forwarded to train.py --recency-decay (per-cycle buffer sampling "
                        "weight decay; higher = flatter/less recency-biased, 1.0 = uniform)")
    p.add_argument("--buffer-cycles", type=int, default=None,
                   help="forwarded to train.py --buffer-cycles (how many recent cycles of "
                        "self-play data to keep in the replay buffer)")

    args = p.parse_args()

    model_dir = args.model_dir if args.model_dir is not None else os.path.dirname(MODEL_PATH)
    model_path = os.path.join(model_dir, "best.pt")
    if args.data_dir is not None:
        data_dir = args.data_dir
    elif args.model_dir is not None:
        # Swap the models_/data_ prefix but keep the parent dir: lineages live
        # side by side under runs/, so basename alone would resolve to a
        # non-existent top-level data_<x> and silently self-play into it.
        norm = os.path.normpath(model_dir)
        base = os.path.basename(norm)
        data_dir = (os.path.join(os.path.dirname(norm), "data_" + base[len("models_"):])
                    if base.startswith("models_") else DATA_DIR)
    else:
        data_dir = DATA_DIR

    if not os.path.exists(model_path):
        # --cycles 0 initialises and exits: train.py creates the model dir,
        # checkpoints/ and the paired data dir, and saves random-init weights
        # before entering the (empty) cycle loop. Note `selfplay_cpp.py` with no
        # --model does build a random net, but never saves one, so it can't
        # bootstrap a lineage; and plain `train.py` would run a full cycle of
        # slow pure-Python self-play just to get here.
        sys.exit(
            f"{model_path} does not exist yet. Create the lineage first with:\n"
            f"    python train.py --model-dir {model_dir} --cycles 0\n"
            f"That writes random-init weights and sets up {data_dir}, "
            f"after which this loop can run."
        )

    def selfplay_cmd(model: str, cycle: int) -> list:
        cmd = [
            sys.executable, "selfplay_cpp.py",
            "--model", model,
            "--out-dir", data_dir,
            "--games", str(args.games),
            "--sims", str(args.sims),
            "--threads", str(args.threads),
            "--parallel", str(args.parallel),
            "--leaf-batch", str(args.leaf_batch),
            "--max-batch", str(args.max_batch),
            "--boardsize", str(args.boardsize),
            "--walls", str(args.walls),
            "--temp-early", str(args.temp_early),
            "--temp-final", str(args.temp_final),
            "--temp-halflife", str(args.temp_halflife),
            "--temp-prune-visits", str(args.temp_prune_visits),
            "--max-moves", str(args.max_moves),
            "--tt-max-depth", str(args.tt_max_depth),
            "--tt-max-entries", str(args.tt_max_entries),
            "--solver-max-total-walls", str(args.solver_max_total_walls),
            "--solver-node-limit", str(args.solver_node_limit),
            "--solver-time-limit-s", str(args.solver_time_limit_s),
            "--mcts-solver-max-total-walls", str(args.mcts_solver_max_total_walls),
            "--mcts-solver-node-limit", str(args.mcts_solver_node_limit),
            "--mcts-solver-time-limit-s", str(args.mcts_solver_time_limit_s),
            "--pcr-full-prob", str(args.pcr_full_prob),
            "--pcr-cheap-sims", str(args.pcr_cheap_sims),
            "--abandon-stragglers-below", str(args.abandon_stragglers_below),
            "--seed", str(args.seed + cycle),
        ]
        if args.pcr_cheap_noise:
            cmd.append("--pcr-cheap-noise")
        if args.bf16:
            cmd.append("--bf16")
        if args.compile:
            cmd.append("--compile")
        return cmd

    def train_cmd(selfplay_time_s: float) -> list:
        # Pass the self-play wall time so train.py can record self-play + training
        # in training_stats.csv (self-play ran here, in a separate subprocess, so
        # train.py can't measure it itself).
        cmd = [
            sys.executable, "train.py", "--resume", "--train-only", "--cycles", "1",
            "--model-dir", model_dir, "--data-dir", data_dir,
            "--selfplay-time-s", f"{selfplay_time_s:.1f}",
        ]
        if args.train_positions is not None:
            cmd += ["--train-positions", str(args.train_positions)]
        if args.batch is not None:
            cmd += ["--batch", str(args.batch)]
        if args.lr is not None:
            cmd += ["--lr", str(args.lr)]
        if args.recency_decay is not None:
            cmd += ["--recency-decay", str(args.recency_decay)]
        if args.buffer_cycles is not None:
            cmd += ["--buffer-cycles", str(args.buffer_cycles)]
        if args.bf16:
            cmd.append("--bf16")
        return cmd

    def banner(text: str) -> None:
        print(f"\n{'#' * 70}\n# {text}\n{'#' * 70}", flush=True)

    if not args.pipeline:
        for cycle in range(args.cycles):
            banner(f"Cycle {cycle + 1}/{args.cycles}: self-play")
            t_selfplay = time.perf_counter()
            subprocess.run(selfplay_cmd(model_path, cycle), check=True)
            selfplay_time_s = time.perf_counter() - t_selfplay

            banner(f"Cycle {cycle + 1}/{args.cycles}: train")
            subprocess.run(train_cmd(selfplay_time_s), check=True)
        return

    # ── Pipelined loop ───────────────────────────────────────────────────────
    # Iteration i starts self-play i, trains on the data of self-play i-1 while
    # it runs, then waits for self-play i. Self-play reads a snapshot of best.pt
    # rather than best.pt itself, so a training run that finishes while a
    # self-play process is still loading can never hand it a half-written file.
    #
    # training_stats.csv: each row gets, as its self-play time, only the part of
    # that self-play's wall time that training did not hide (the wait after
    # training finished). cycle_time_s = train + that wait, so the cumulative
    # column still adds up to real wall-clock time instead of double-counting
    # the overlap.
    snapshot = os.path.join(model_dir, "selfplay_snapshot.pt")

    def refresh_snapshot() -> None:
        shutil.copy2(model_path, snapshot + ".tmp")
        os.replace(snapshot + ".tmp", snapshot)

    refresh_snapshot()
    try:
        pending_wait_s = None          # exposed self-play time of the not-yet-trained cycle
        for cycle in range(args.cycles):
            banner(f"Cycle {cycle + 1}/{args.cycles}: self-play"
                   + (f" + training on cycle {cycle}'s data" if pending_wait_s is not None else ""))
            t0 = time.perf_counter()
            # Self-play tees its full output to runs/logs/selfplay_<timestamp>.log;
            # keep it off the console so it doesn't interleave with train.py's.
            sp = subprocess.Popen(selfplay_cmd(snapshot, cycle),
                                  stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
            try:
                if pending_wait_s is not None:
                    subprocess.run(train_cmd(pending_wait_s), check=True)
            except BaseException:
                sp.terminate()
                sp.wait()
                raise
            t_trained = time.perf_counter()
            rc = sp.wait()
            if rc != 0:
                raise subprocess.CalledProcessError(rc, sp.args)
            pending_wait_s = time.perf_counter() - t_trained
            refresh_snapshot()
            print(f"[pipeline] cycle {cycle + 1}: {time.perf_counter() - t0:.0f}s wall, "
                  f"self-play waited on for {pending_wait_s:.0f}s after training", flush=True)

        if pending_wait_s is not None:
            banner(f"Cycle {args.cycles}/{args.cycles}: train (last)")
            subprocess.run(train_cmd(pending_wait_s), check=True)
    finally:
        # The snapshot lives in the model dir; don't leave it behind to be committed.
        if os.path.exists(snapshot):
            os.remove(snapshot)


if __name__ == "__main__":
    main()
