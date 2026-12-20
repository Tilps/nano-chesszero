"""Generate strictly UNLABELED chess FEN curriculum pools (ZERO metadata attached!).
Sources:
  1. Pure rules-only random legal endgames (3-8 pieces): KQ/KR/KBB/KBN/KP/KR+P/KQ+P/etc.
  2. Pure rules-only random legal reduced-material middlegames (9-22 pieces)
  3. Unlabeled opening FENs extracted strictly from books/uho_train_20k.pgn (NEVER uho_eval_2k.pgn!)
Output:
  curations/positions.fen  (1 pure FEN per line, shuffled, ZERO metadata/labels/evals!)
"""
import ctypes
import random
import re
from pathlib import Path

# Pure Python legality helper (fast enough for ~80k FENs in ~10s, or validate via libselfplay!)
PIECE_CHARS = ["P", "N", "B", "R", "Q", "K", "p", "n", "b", "r", "q", "k"]

def board_to_fen(sq_map: dict, stm: str) -> str:
    rows = []
    for r in range(7, -1, -1):
        empty = 0
        s = ""
        for f in range(8):
            ch = sq_map.get(r * 8 + f)
            if ch is None:
                empty += 1
            else:
                if empty:
                    s += str(empty)
                    empty = 0
                s += ch
        if empty:
            s += str(empty)
        rows.append(s)
    return f"{'/'.join(rows)} {stm} - - 0 1"

def kings_adjacent(k1: int, k2: int) -> bool:
    return abs((k1 >> 3) - (k2 >> 3)) <= 1 and abs((k1 & 7) - (k2 & 7)) <= 1

def sample_random_legal_material(rng: random.Random, white_pcs: list, black_pcs: list) -> str:
    while True:
        wk = rng.randrange(64)
        bk = rng.randrange(64)
        if wk == bk or kings_adjacent(wk, bk):
            continue
        used = {wk, bk}
        sq_map = {wk: "K", bk: "k"}
        ok = True
        for ch in white_pcs + black_pcs:
            for _ in range(20):
                if ch in ("P", "p"):
                    sq = rng.randint(8, 55)  # ranks 2..7 only
                else:
                    sq = rng.randrange(64)
                if sq not in used:
                    used.add(sq)
                    sq_map[sq] = ch
                    break
            else:
                ok = False
                break
        if ok:
            stm = "w" if rng.random() < 0.5 else "b"
            return board_to_fen(sq_map, stm)

def generate_endgames(rng: random.Random, n: int) -> list:
    # Diverse legal piece configurations (both winning conversions & balanced endgames)
    templates = [
        (["Q"], []),
        (["R"], []),
        (["B", "B"], []),
        (["B", "N"], []),
        (["P"], []),
        (["P", "P"], ["P"]),
        (["R", "P"], ["R"]),
        (["Q", "P"], ["Q"]),
        (["B", "P"], ["B"]),
        (["N", "P"], ["N"]),
        (["R", "P", "P"], ["R", "P"]),
        (["R"], ["B"]),
        (["R"], ["N"]),
        (["Q"], ["R"]),
        (["R", "P"], ["B", "P"]),
        (["R", "P"], ["N", "P"]),
        (["B", "P", "P"], ["N", "P", "P"]),
        (["Q", "P"], ["R", "P"]),
        (["P", "P", "P"], ["P", "P"]),
        (["R", "N", "P"], ["R", "B", "P"]),
        (["N", "P"], ["P"]),
        (["B", "P"], ["P"]),
        (["Q"], ["R", "P"]),
        (["R", "R"], ["R", "P"]),
    ]
    out = []
    for _ in range(n):
        w, b = rng.choice(templates)
        if rng.random() < 0.5:
            w, b = [c.upper() for c in b], [c.lower() for c in w]
        else:
            b = [c.lower() for c in b]
        out.append(sample_random_legal_material(rng, w, b))
    return out

def generate_middlegames(rng: random.Random, n: int) -> list:
    # Rules-only reduced-material middlegames (9-22 pieces, realistic piece counts)
    out = []
    for _ in range(n):
        # Pick 3..7 non-pawn pieces + 2..5 pawns per side (with occasional slight imbalance)
        def side_pcs(is_white: bool):
            pcs = []
            if rng.random() < 0.75: pcs.append("Q")
            for _ in range(rng.randint(1, 2)): pcs.append("R")
            for _ in range(rng.randint(0, 2)): pcs.append("B")
            for _ in range(rng.randint(0, 2)): pcs.append("N")
            # Keep piece count within 9..22 total
            if len(pcs) > 5:
                rng.shuffle(pcs)
                pcs = pcs[:rng.randint(2, 5)]
            for _ in range(rng.randint(2, 5)): pcs.append("P")
            return pcs if is_white else [c.lower() for c in pcs]

        w = side_pcs(True)
        b = side_pcs(False)
        # Ensure total pieces (incl 2 kings) in [9, 22]
        while len(w) + len(b) + 2 > 22:
            if len(w) >= len(b): w.pop()
            else: b.pop()
        while len(w) + len(b) + 2 < 9:
            w.append("P")
        out.append(sample_random_legal_material(rng, w, b))
    return out

def extract_uho_train_fens(pgn_path: Path, max_n: int = 20000) -> list:
    if not pgn_path.exists():
        print(f"Warning: {pgn_path} not found, skipping UHO train openings")
        return []
    text = pgn_path.read_text(errors="ignore")
    fens = re.findall(r'\[FEN "([^"]+)"\]', text)
    # Strip any extra fields, keep pure 6-field FEN only, zero metadata!
    clean = []
    seen = set()
    for fen in fens:
        parts = fen.strip().split()
        if len(parts) >= 4:
            f6 = " ".join(parts[:6]) if len(parts) >= 6 else " ".join(parts[:4] + ["0", "1"])
            if f6 not in seen:
                seen.add(f6)
                clean.append(f6)
                if len(clean) >= max_n:
                    break
    return clean

def main():
    import argparse
    ap = argparse.ArgumentParser(description="Generate strictly unlabeled chess FEN curriculum pools (zero metadata)")
    ap.add_argument("--openings-file", type=str, default="", help="Optional PGN or EPD file of openings to extract pure unlabeled FENs from")
    ap.add_argument("--eval-exclude", type=str, default="books/uho_eval_2k.pgn", help="Held-out eval PGN/EPD whose positions are strictly excluded")
    ap.add_argument("--max-open", type=int, default=250000)
    ap.add_argument("--out", type=str, default="curations/positions_v2.fen")
    ap.add_argument("--cxx", type=str, default="g++")
    args = ap.parse_args()

    rng = random.Random(20261219)
    print("Generating candidate FENs...")
    raw_end = generate_endgames(rng, 50000)
    raw_mid = generate_middlegames(rng, 45000)
    eval_keys = set()
    if args.eval_exclude and Path(args.eval_exclude).exists():
        etxt = Path(args.eval_exclude).read_text(errors="ignore")
        for f in re.findall(r'\[FEN "([^"]+)"\]', etxt):
            eval_keys.add(" ".join(f.strip().split()[:4]))
    raw_open = []
    if args.openings_file and Path(args.openings_file).exists():
        p = Path(args.openings_file)
        if p.suffix.lower() == ".pgn":
            cand = extract_uho_train_fens(p, args.max_open * 2)
        else:
            cand = []
            for l in p.read_text(errors="ignore").splitlines():
                parts = l.strip().split()
                if len(parts) >= 4:
                    f6 = " ".join(parts[:6]) if (len(parts) >= 6 and parts[4].isdigit() and parts[5].isdigit()) else " ".join(parts[:4] + ["0", "1"])
                    cand.append(f6)
        rng.shuffle(cand)
        seen = set(eval_keys)
        for f in cand:
            k4 = " ".join(f.split()[:4])
            if k4 not in seen:
                seen.add(k4)
                raw_open.append(f)
                if len(raw_open) >= args.max_open:
                    break
    print(f"Raw candidates: end={len(raw_end)}, mid={len(raw_mid)}, open={len(raw_open)} (excluded {len(eval_keys)} eval keys)")

    # Filter strictly for legal non-terminal chess positions using our C++ libselfplay validator!
    # We'll write a temp file, load it into libselfplay to validate, or do fast C++ check.
    # Even simpler: write raw -> filter with a tiny C++ one-liner? No, let's check via Python or C++!
    Path("curations").mkdir(exist_ok=True)
    tmp_path = Path("curations/_raw_positions.fen")
    all_raw = raw_end + raw_mid + raw_open
    rng.shuffle(all_raw)
    tmp_path.write_text("\n".join(all_raw) + "\n")

    # Validate legality (opponent not in check, side to move has >=1 legal move, non-insufficient)
    # using a 15-line C++ filter compiled against cpp/chess.hpp!
    filter_cpp = Path("curations/_filter_fens.cpp")
    filter_cpp.write_text(r'''
#include <fstream>
#include <iostream>
#include <string>
#include "../cpp/chess.hpp"
int main() {
  using namespace fast_rl;
  T();
  std::ifstream ifs("curations/_raw_positions.fen");
  std::ofstream ofs("curations/positions.fen");
  std::string line;
  Board b; Move mv[256];
  int c_end = 0, c_mid = 0, c_open = 0;
  while (std::getline(ifs, line)) {
    if (!b.set_fen(line)) continue;
    if (b.in_check(static_cast<Color>(b.stm ^ 1))) continue;
    if (b.is_insufficient_material()) continue;
    if (b.gen_legal(mv) == 0) continue;
    int pc = b.piece_count();
    if (pc <= 8) { if (c_end >= 30000) continue; ++c_end; }
    else if (pc <= 22) { if (c_mid >= 25000) continue; ++c_mid; }
    else { ++c_open; }
    ofs << line << "\n";
  }
  std::cout << "Filtered valid unlabeled FENs: end=" << c_end
            << " mid=" << c_mid << " open=" << c_open
            << " total=" << (c_end + c_mid + c_open) << "\n";
  return 0;
}
''')
    import subprocess
    subprocess.run([args.cxx, "-O3", "-march=native", "-std=c++20", str(filter_cpp), "-o", "curations/_filter_fens"], check=True)
    subprocess.run(["./curations/_filter_fens"], check=True)
    tmp_path.unlink()
    filter_cpp.unlink()
    Path("curations/_filter_fens").unlink()
    if args.out != "curations/positions.fen":
        Path("curations/positions.fen").rename(args.out)
    print(f"Saved strictly unlabeled FEN list to {args.out}")

if __name__ == "__main__":
    main()
