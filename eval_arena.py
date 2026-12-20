"""Portable Fastchess evaluation harness for nano-chesszero.

Supports:
  1. Timed matches (default 8+0.08) against full-strength historic 1-core Stockfish binaries
     (--sf-bin third_party/historic_sf/stockfish_sf_11 --sf-name SF11_1t)
  2. Timed matches against Stockfish UCI_LimitStrength (--sf-elo) or full strength (--sf-full)
  3. Fixed-node head-to-head matches between two trained .pt checkpoints (--weights & --weights2)
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
UCI_ENGINE = str(ROOT / "uci_engine.py")


def _default_fastchess() -> str:
    local = ROOT / "third_party" / "fastchess" / "fastchess"
    if local.exists():
        return str(local)
    found = shutil.which("fastchess")
    return found if found else str(local)


def _default_sf() -> str:
    for cand in (
        ROOT / "third_party" / "historic_sf" / "stockfish_sf_11",
        ROOT / "third_party" / "historic_sf" / "stockfish_sf_10",
        ROOT / "third_party" / "stockfish" / "stockfish",
    ):
        if cand.exists():
            return str(cand)
    found = shutil.which("stockfish")
    return found if found else str(ROOT / "third_party" / "historic_sf" / "stockfish_sf_11")


def _default_book() -> str:
    for cand in (
        ROOT / "books" / "uho_eval_2k.pgn",
        ROOT / "books" / "eval.pgn",
    ):
        if cand.exists():
            return str(cand)
    return str(ROOT / "books" / "uho_eval_2k.pgn")


def make_engine_spec(
    weights: str,
    tag: str,
    mode: str,
    nodes: int,
    tc: str,
    minibatch: int = 128,
    pst: float = 1.45,
    vst: float = 0.90,
    extra_args: str = "",
) -> list[str]:
    w_abs = os.path.abspath(weights)
    ex = f" {extra_args.strip()}" if extra_args.strip() else ""
    spec = [
        f"cmd={sys.executable}",
        f"name={tag}_{Path(weights).parent.name}",
        f"args={UCI_ENGINE} --ckpt {w_abs} --minibatch {minibatch} --pst {pst} --vst {vst}{ex}",
    ]
    if mode == "tc":
        spec.append(f"tc={tc}")
    else:
        spec.append(f"nodes={nodes}")
        spec.append("tc=inf")
    return spec


def _opening_flags(book_path: str) -> list[str]:
    p = Path(book_path)
    if p.exists():
        fmt = "epd" if p.suffix.lower() in (".epd", ".fen") else "pgn"
        return ["-openings", f"file={p.resolve()}", f"format={fmt}", "order=sequential"]
    print(f"[WARN] Opening book not found at {p}; playing from standard startpos.", flush=True)
    return []


def run_match_vs_sf(
    weights: str,
    fastchess_bin: str,
    sf_bin: str,
    book_path: str,
    mode: str = "tc",
    tc: str = "8+0.08",
    sf_elo: int = 0,
    sf_nodes: int = 1000,
    lc0_nodes: int = 2000,
    rounds: int = 10,
    concurrency: int = 1,
    pgn_out: str | None = None,
    minibatch: int = 128,
    pst: float = 1.45,
    vst: float = 0.90,
    extra_args: str = "",
    sf_name: str | None = None,
    sf_threads: int = 1,
    sf_hash: int = 64,
):
    if mode == "tc" and concurrency > 1:
        print("[WARN] For uncontended GPU-vs-CPU timed matches, --concurrency 1 is strongly recommended.", flush=True)

    cmd = [fastchess_bin]
    cmd += ["-engine"] + make_engine_spec(weights, "Model", mode, lc0_nodes, tc, minibatch, pst, vst, extra_args)

    sf_tag = sf_name if sf_name else Path(sf_bin).name
    e2 = [f"cmd={os.path.abspath(sf_bin)}", f"name={sf_tag}", f"option.Threads={sf_threads}", f"option.Hash={sf_hash}"]
    if mode == "tc":
        if sf_elo > 0:
            e2 += ["option.UCI_LimitStrength=true", f"option.UCI_Elo={sf_elo}"]
        e2 += [f"tc={tc}"]
    else:
        e2 += [f"nodes={sf_nodes}", "tc=inf"]
    cmd += ["-engine"] + e2

    cmd += _opening_flags(book_path)
    cmd += [
        "-rounds", str(rounds), "-games", "2", "-repeat",
        "-concurrency", str(concurrency),
        "-recover",
        "-draw", "movenumber=40", "movecount=8", "score=10",
        "-resign", "movecount=4", "score=800",
    ]
    if pgn_out:
        Path(pgn_out).parent.mkdir(parents=True, exist_ok=True)
        cmd += ["-pgnout", f"file={pgn_out}"]

    print(f"Running {rounds * 2} games ({mode}, tc={tc}, conc={concurrency}): Model vs {sf_tag}", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    for line in proc.stdout.splitlines():
        if any(k in line for k in ("Score of", "Elo difference", "LOS:", "Ptnml", "Points:", "Games:", "Error", "forfeit", "illegal")):
            print(" ", line, flush=True)
    if proc.returncode != 0:
        print("  STDERR:", proc.stderr[-800:], flush=True)
        sys.exit(proc.returncode)


def run_h2h(
    w1: str,
    w2: str,
    fastchess_bin: str,
    book_path: str,
    mode: str = "nodes",
    tc: str = "8+0.08",
    lc0_nodes: int = 2000,
    rounds: int = 20,
    concurrency: int = 2,
    pgn_out: str | None = None,
    minibatch: int = 128,
    pst: float = 1.45,
    vst: float = 0.90,
    extra_args: str = "",
    extra_args2: str = "",
):
    cmd = [fastchess_bin]
    for idx, (w, ex) in enumerate(((w1, extra_args), (w2, extra_args2 if extra_args2 else extra_args)), 1):
        cmd += ["-engine"] + make_engine_spec(w, f"M{idx}", mode, lc0_nodes, tc, minibatch, pst, vst, ex)

    cmd += _opening_flags(book_path)
    cmd += [
        "-rounds", str(rounds), "-games", "2", "-repeat",
        "-concurrency", str(concurrency),
        "-recover",
        "-draw", "movenumber=40", "movecount=8", "score=10",
        "-resign", "movecount=4", "score=800",
    ]
    if pgn_out:
        Path(pgn_out).parent.mkdir(parents=True, exist_ok=True)
        cmd += ["-pgnout", f"file={pgn_out}"]

    print(f"Running {rounds * 2} H2H games ({mode}, nodes={lc0_nodes}, conc={concurrency})", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    for line in proc.stdout.splitlines():
        if any(k in line for k in ("Score of", "Elo difference", "LOS:", "Ptnml", "Points:", "Games:", "Error", "forfeit", "illegal")):
            print(" ", line, flush=True)
    if proc.returncode != 0:
        print("  STDERR:", proc.stderr[-800:], flush=True)
        sys.exit(proc.returncode)


def main():
    ap = argparse.ArgumentParser(description="nano-chesszero Fastchess evaluation arena")
    ap.add_argument("--weights", required=True, help="Path to trained .pt checkpoint")
    ap.add_argument("--weights2", default=None, help="Optional second .pt checkpoint for H2H match")
    ap.add_argument("--fastchess", default=_default_fastchess(), help="Path to fastchess binary")
    ap.add_argument("--sf-bin", default=_default_sf(), help="Path to Stockfish binary (default: full-strength 1-core)")
    ap.add_argument("--sf-name", default=None, help="Display name for Stockfish opponent")
    ap.add_argument("--sf-elo", type=int, default=0, help="Optional UCI_Elo limit (0 = full strength)")
    ap.add_argument("--sf-threads", type=int, default=1)
    ap.add_argument("--sf-hash", type=int, default=64)
    ap.add_argument("--sf-nodes", type=int, default=1000)
    ap.add_argument("--book", default=_default_book(), help="Held-out opening book (.pgn or .epd)")
    ap.add_argument("--mode", default="tc", choices=["tc", "nodes"])
    ap.add_argument("--tc", default="8+0.08")
    ap.add_argument("--lc0-nodes", type=int, default=2000)
    ap.add_argument("--rounds", type=int, default=10, help="Number of opening pairs (2 games per round)")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--minibatch", type=int, default=128)
    ap.add_argument("--pst", type=float, default=1.45)
    ap.add_argument("--vst", type=float, default=0.90)
    ap.add_argument("--extra-args", default="")
    ap.add_argument("--extra-args2", default="")
    ap.add_argument("--pgn-out", default=None)
    args = ap.parse_args()

    if not Path(args.fastchess).exists() and shutil.which(args.fastchess) is None:
        sys.exit(f"fastchess binary not found at '{args.fastchess}'. Run ./scripts/setup_eval_tools.sh first.")

    if args.weights2:
        run_h2h(
            args.weights, args.weights2, args.fastchess, args.book,
            mode=args.mode, tc=args.tc, lc0_nodes=args.lc0_nodes, rounds=args.rounds,
            concurrency=args.concurrency, pgn_out=args.pgn_out,
            minibatch=args.minibatch, pst=args.pst, vst=args.vst,
            extra_args=args.extra_args, extra_args2=args.extra_args2,
        )
    else:
        if not Path(args.sf_bin).exists() and shutil.which(args.sf_bin) is None:
            sys.exit(f"Stockfish binary not found at '{args.sf_bin}'. Run ./scripts/setup_eval_tools.sh first.")
        run_match_vs_sf(
            args.weights, args.fastchess, args.sf_bin, args.book,
            mode=args.mode, tc=args.tc, sf_elo=args.sf_elo, sf_nodes=args.sf_nodes,
            lc0_nodes=args.lc0_nodes, rounds=args.rounds, concurrency=args.concurrency,
            pgn_out=args.pgn_out, minibatch=args.minibatch, pst=args.pst, vst=args.vst,
            extra_args=args.extra_args, sf_name=args.sf_name,
            sf_threads=args.sf_threads, sf_hash=args.sf_hash,
        )


if __name__ == "__main__":
    main()
