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
STDOUT_FILTER_KEYS = (
    "Score of",
    "Elo difference",
    "Elo",
    "nElo",
    "LOS:",
    "Ptnml",
    "Points:",
    "Games:",
    "LLR",
    "SPRT",
    "H0",
    "H1",
    "Error",
    "forfeit",
    "illegal",
)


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
    pst: float = 1.30,
    vst: float = 0.70,
    extra_args: str = "",
    uci_engine: str = UCI_ENGINE,
) -> list[str]:
    w_abs = os.path.abspath(weights)
    eng_abs = os.path.abspath(uci_engine) if uci_engine else UCI_ENGINE
    ex = f" {extra_args.strip()}" if extra_args.strip() else ""
    spec = [
        f"cmd={sys.executable}",
        f"name={tag}_{Path(weights).parent.name}",
        f"args={eng_abs} --ckpt {w_abs} --minibatch {minibatch} --pst {pst} --vst {vst}{ex}",
    ]
    if mode == "tc":
        spec.append(f"tc={tc}")
    else:
        spec.append(f"nodes={nodes}")
        spec.append("tc=inf")
    return spec


def _opening_flags(
    book_path: str,
    book_order: str = "sequential",
    book_plies: int = 0,
    book_offset: int = 0,
) -> list[str]:
    p = Path(book_path)
    if p.exists():
        fmt = "epd" if p.suffix.lower() in (".epd", ".fen") else "pgn"
        flags = ["-openings", f"file={p.resolve()}", f"format={fmt}", f"order={book_order}"]
        if book_plies > 0:
            flags.append(f"plies={book_plies}")
        if book_offset > 0:
            flags.append(f"start={book_offset + 1}")
        return flags
    print(f"[WARN] Opening book not found at {p}; playing from standard startpos.", flush=True)
    return []


def _sprt_flags(
    sprt: bool,
    elo0: float = 0.0,
    elo1: float = 10.0,
    alpha: float = 0.05,
    beta: float = 0.05,
) -> list[str]:
    if not sprt:
        return []
    return [
        "-sprt",
        f"elo0={elo0}",
        f"elo1={elo1}",
        f"alpha={alpha}",
        f"beta={beta}",
        "model=normalized",
    ]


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
    pst: float = 1.30,
    vst: float = 0.70,
    extra_args: str = "",
    sf_name: str | None = None,
    sf_threads: int = 1,
    sf_hash: int = 64,
    uci_engine: str = UCI_ENGINE,
    book_order: str = "sequential",
    book_plies: int = 0,
    book_offset: int = 0,
    seed: int = 0,
    sprt: bool = False,
    elo0: float = 0.0,
    elo1: float = 10.0,
    alpha: float = 0.05,
    beta: float = 0.05,
):
    if mode == "tc" and concurrency > 1:
        print("[WARN] For uncontended GPU-vs-CPU timed matches, --concurrency 1 is strongly recommended.", flush=True)

    cmd = [fastchess_bin]
    cmd += ["-engine"] + make_engine_spec(
        weights, "Model", mode, lc0_nodes, tc, minibatch, pst, vst, extra_args, uci_engine=uci_engine,
    )

    sf_tag = sf_name if sf_name else Path(sf_bin).name
    e2 = [f"cmd={os.path.abspath(sf_bin)}", f"name={sf_tag}", f"option.Threads={sf_threads}", f"option.Hash={sf_hash}"]
    if mode == "tc":
        if sf_elo > 0:
            e2 += ["option.UCI_LimitStrength=true", f"option.UCI_Elo={sf_elo}"]
        e2 += [f"tc={tc}"]
    else:
        e2 += [f"nodes={sf_nodes}", "tc=inf"]
    cmd += ["-engine"] + e2

    cmd += _opening_flags(book_path, book_order=book_order, book_plies=book_plies, book_offset=book_offset)
    if seed > 0:
        cmd += ["-srand", str(seed)]
    cmd += [
        "-rounds", str(rounds), "-games", "2", "-repeat",
        "-concurrency", str(concurrency),
        "-recover",
        "-draw", "movenumber=40", "movecount=8", "score=10",
        "-resign", "movecount=4", "score=800", "twosided=true",
    ]
    cmd += _sprt_flags(sprt, elo0=elo0, elo1=elo1, alpha=alpha, beta=beta)
    if pgn_out:
        Path(pgn_out).parent.mkdir(parents=True, exist_ok=True)
        cmd += ["-pgnout", f"file={pgn_out}"]

    mode_desc = f"tc={tc}" if mode == "tc" else f"nodes={lc0_nodes}/{sf_nodes}"
    sprt_desc = f", SPRT[{elo0},{elo1}]" if sprt else ""
    print(f"Running {rounds * 2} games ({mode}, {mode_desc}, conc={concurrency}{sprt_desc}): Model vs {sf_tag}", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    for line in proc.stdout.splitlines():
        if any(k in line for k in STDOUT_FILTER_KEYS):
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
    pst: float = 1.30,
    vst: float = 0.70,
    extra_args: str = "",
    extra_args2: str | None = None,
    uci_engine1: str = UCI_ENGINE,
    uci_engine2: str = UCI_ENGINE,
    book_order: str = "sequential",
    book_plies: int = 0,
    book_offset: int = 0,
    seed: int = 0,
    sprt: bool = False,
    elo0: float = 0.0,
    elo1: float = 10.0,
    alpha: float = 0.05,
    beta: float = 0.05,
):
    ex2 = extra_args if extra_args2 is None else extra_args2
    cmd = [fastchess_bin]
    for idx, (w, ex, eng) in enumerate(((w1, extra_args, uci_engine1), (w2, ex2, uci_engine2)), 1):
        cmd += ["-engine"] + make_engine_spec(
            w, f"M{idx}", mode, lc0_nodes, tc, minibatch, pst, vst, ex, uci_engine=eng,
        )

    cmd += _opening_flags(book_path, book_order=book_order, book_plies=book_plies, book_offset=book_offset)
    if seed > 0:
        cmd += ["-srand", str(seed)]
    cmd += [
        "-rounds", str(rounds), "-games", "2", "-repeat",
        "-concurrency", str(concurrency),
        "-recover",
        "-draw", "movenumber=40", "movecount=8", "score=10",
        "-resign", "movecount=4", "score=800", "twosided=true",
    ]
    cmd += _sprt_flags(sprt, elo0=elo0, elo1=elo1, alpha=alpha, beta=beta)
    if pgn_out:
        Path(pgn_out).parent.mkdir(parents=True, exist_ok=True)
        cmd += ["-pgnout", f"file={pgn_out}"]

    mode_desc = f"tc={tc}" if mode == "tc" else f"nodes={lc0_nodes}"
    sprt_desc = f", SPRT[{elo0},{elo1}]" if sprt else ""
    print(f"Running {rounds * 2} H2H games ({mode}, {mode_desc}, conc={concurrency}{sprt_desc})", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    for line in proc.stdout.splitlines():
        if any(k in line for k in STDOUT_FILTER_KEYS):
            print(" ", line, flush=True)
    if proc.returncode != 0:
        print("  STDERR:", proc.stderr[-800:], flush=True)
        sys.exit(proc.returncode)


def main():
    ap = argparse.ArgumentParser(description="nano-chesszero Fastchess evaluation arena")
    ap.add_argument("--weights", required=True, help="Path to trained .pt checkpoint")
    ap.add_argument("--weights2", default=None, help="Optional second .pt checkpoint for H2H match")
    ap.add_argument("--uci-engine1", default=UCI_ENGINE, help="Path to UCI engine script for M1 / Model (default: uci_engine.py)")
    ap.add_argument("--uci-engine2", default=UCI_ENGINE, help="Path to UCI engine script for M2 in H2H (default: uci_engine.py)")
    ap.add_argument("--fastchess", default=_default_fastchess(), help="Path to fastchess binary")
    ap.add_argument("--sf-bin", default=_default_sf(), help="Path to Stockfish binary (default: full-strength 1-core)")
    ap.add_argument("--sf-name", default=None, help="Display name for Stockfish opponent")
    ap.add_argument("--sf-elo", type=int, default=0, help="Optional UCI_Elo limit (0 = full strength)")
    ap.add_argument("--sf-threads", type=int, default=1)
    ap.add_argument("--sf-hash", type=int, default=64)
    ap.add_argument("--sf-nodes", type=int, default=1000)
    ap.add_argument("--book", default=_default_book(), help="Held-out opening book (.pgn or .epd)")
    ap.add_argument("--book-order", choices=["sequential", "random"], default="sequential", help="Opening book traversal order")
    ap.add_argument("--book-plies", type=int, default=0, help="Max plies from PGN opening book (0 = omit/default)")
    ap.add_argument("--book-offset", type=int, default=0, help="0-based opening book offset (passes start=offset+1 if >0)")
    ap.add_argument("--seed", type=int, default=0, help="Random seed for fastchess (-srand, omitted if 0)")
    ap.add_argument("--sprt", action="store_true", help="Enable fastchess pentanomial normalized SPRT stopping")
    ap.add_argument("--elo0", type=float, default=0.0, help="SPRT H0 nElo bound (default: 0.0)")
    ap.add_argument("--elo1", type=float, default=10.0, help="SPRT H1 nElo bound (default: 10.0)")
    ap.add_argument("--alpha", type=float, default=0.05, help="SPRT Type-I error rate alpha (default: 0.05)")
    ap.add_argument("--beta", type=float, default=0.05, help="SPRT Type-II error rate beta (default: 0.05)")
    ap.add_argument("--mode", default="tc", choices=["tc", "nodes"])
    ap.add_argument("--tc", default="8+0.08")
    ap.add_argument("--lc0-nodes", type=int, default=2000)
    ap.add_argument("--rounds", type=int, default=10, help="Number of opening pairs (2 games per round)")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--minibatch", type=int, default=128)
    ap.add_argument("--pst", type=float, default=1.30)
    ap.add_argument("--vst", type=float, default=0.70)
    ap.add_argument("--extra-args", default="")
    ap.add_argument("--extra-args2", default=None, help="Optional extra UCI args for M2 (defaults to --extra-args if omitted)")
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
            uci_engine1=args.uci_engine1, uci_engine2=args.uci_engine2,
            book_order=args.book_order, book_plies=args.book_plies,
            book_offset=args.book_offset, seed=args.seed,
            sprt=args.sprt, elo0=args.elo0, elo1=args.elo1,
            alpha=args.alpha, beta=args.beta,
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
            uci_engine=args.uci_engine1,
            book_order=args.book_order, book_plies=args.book_plies,
            book_offset=args.book_offset, seed=args.seed,
            sprt=args.sprt, elo0=args.elo0, elo1=args.elo1,
            alpha=args.alpha, beta=args.beta,
        )


if __name__ == "__main__":
    main()
