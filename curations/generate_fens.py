"""Generate strictly UNLABELED chess FEN curriculum pools (ZERO metadata attached!).
Sources:
  1. Pure rules-only random legal endgames (3-8 pieces): KQ/KR/KBB/KBN/KP/KR+P/KQ+P/etc.
  2. Pure rules-only random legal reduced-material middlegames (9-22 pieces)
  3. Unlabeled opening FENs extracted from an external PGN/EPD book (e.g. CC0 UHO/Lichess
     books from official-stockfish/books via --download-openings), strictly excluding
     every position in the held-out evaluation book (books/uho_eval_2k.pgn).
Output:
  1 pure 6-field FEN per line, shuffled, ZERO metadata/labels/evals (gzipped if --out ends in .gz).
"""
import argparse
import gzip
import io
import random
import re
import shutil
import subprocess
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

OFFICIAL_STOCKFISH_BOOKS_REPO = "https://github.com/official-stockfish/books"
OFFICIAL_STOCKFISH_BOOKS_RAW = f"{OFFICIAL_STOCKFISH_BOOKS_REPO}/raw/master"
DEFAULT_OPENINGS_NAME = "UHO_Lichess_4852_v1.epd"
DEFAULT_OPENINGS_PATH = f"third_party/books/{DEFAULT_OPENINGS_NAME}"

# Known CC0/public opening books hosted in official-stockfish/books (stored as <name>.zip)
KNOWN_STOCKFISH_BOOKS = {
    "UHO_Lichess_4852_v1.epd",
    "UHO_4060_v4.epd",
    "UHO_4060_v3.epd",
    "UHO_4060_v2.epd",
    "UHO_4060_v1.epd",
    "UHO_XXL_+0.90_+1.19.epd",
    "8moves_v3.pgn",
    "4moves_noob.epd",
    "2moves_v1.pgn",
    "noob_3moves.epd",
    "popularpos_lichess.epd",
    "Pohl.epd",
}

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

def stockfish_book_archive_name(path: Path) -> str | None:
    """If path's filename matches a book in official-stockfish/books, return its archive filename (<book>.zip)."""
    name = path.name
    base = name[:-4] if name.lower().endswith(".zip") else name
    if base in KNOWN_STOCKFISH_BOOKS or re.fullmatch(r"UHO_[A-Za-z0-9_.+-]+\.(epd|pgn)", base):
        return f"{base}.zip"
    return None


def download_stockfish_book(dest_path: Path) -> Path:
    """Download an opening book from official-stockfish/books into dest_path."""
    name = dest_path.name
    is_zip_dest = name.lower().endswith(".zip")
    archive_name = name if is_zip_dest else f"{name}.zip"
    url = f"{OFFICIAL_STOCKFISH_BOOKS_RAW}/{archive_name}"
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = dest_path.parent / f".{archive_name}.part"
    print(f"Downloading {url} -> {dest_path} ...")
    try:
        with urllib.request.urlopen(url) as resp, open(tmp_zip, "wb") as f_out:
            shutil.copyfileobj(resp, f_out)
    except urllib.error.HTTPError as e:
        tmp_zip.unlink(missing_ok=True)
        raise SystemExit(
            f"Error: Failed to download '{archive_name}' from {OFFICIAL_STOCKFISH_BOOKS_REPO} "
            f"(HTTP {e.code}: {url}).\n"
            f"Verify the filename exists in {OFFICIAL_STOCKFISH_BOOKS_REPO}, or use the default "
            f"--openings-file {DEFAULT_OPENINGS_PATH} --download-openings."
        ) from None
    except urllib.error.URLError as e:
        tmp_zip.unlink(missing_ok=True)
        raise SystemExit(f"Error: Network error downloading {url}: {e.reason}") from None

    if is_zip_dest:
        tmp_zip.replace(dest_path)
        return dest_path

    try:
        with zipfile.ZipFile(tmp_zip, "r") as zf:
            members = [m for m in zf.namelist() if not m.endswith("/") and m.lower().endswith((".epd", ".pgn", ".fen"))]
            if not members:
                raise SystemExit(f"Error: Downloaded archive {archive_name} contained no .epd/.pgn/.fen file.")
            chosen = next((m for m in members if Path(m).name == name), members[0])
            tmp_out = dest_path.parent / f".{dest_path.name}.part"
            with zf.open(chosen, "r") as src, open(tmp_out, "wb") as dst:
                shutil.copyfileobj(src, dst)
            tmp_out.replace(dest_path)
    finally:
        tmp_zip.unlink(missing_ok=True)
    return dest_path


def _read_text_auto(path: Path) -> str:
    low = path.name.lower()
    if low.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
            return f.read()
    if low.endswith(".zip"):
        with zipfile.ZipFile(path, "r") as zf:
            members = [m for m in zf.namelist() if not m.endswith("/") and m.lower().endswith((".epd", ".pgn", ".fen"))]
            if not members:
                raise SystemExit(f"Error: No .epd/.pgn/.fen file found inside {path}")
            with zf.open(members[0], "r") as f:
                return io.TextIOWrapper(f, encoding="utf-8", errors="ignore").read()
    return path.read_text(encoding="utf-8", errors="ignore")


def _extract_fens_from_file(path: Path, max_n: int | None = None) -> list[str]:
    """Extract pure 6-field unlabeled FENs from a PGN, EPD, FEN, .gz, or .zip file."""
    text = _read_text_auto(path)
    inner_name = path.name[:-4] if path.name.lower().endswith(".zip") else path.name
    inner_name = inner_name[:-3] if inner_name.lower().endswith(".gz") else inner_name
    is_pgn = inner_name.lower().endswith(".pgn")

    raw_fens = re.findall(r'\[FEN "([^"]+)"\]', text) if is_pgn else text.splitlines()
    clean = []
    seen = set()
    for line in raw_fens:
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split(";", 1)[0].split()
        if len(parts) < 4 or parts[0].count("/") != 7 or parts[1] not in ("w", "b"):
            continue
        # Strip all EPD opcodes/comments/metadata: keep strictly 6-field FEN!
        if len(parts) >= 6 and parts[4].isdigit() and parts[5].isdigit():
            f6 = " ".join(parts[:6])
        else:
            f6 = " ".join(parts[:4] + ["0", "1"])
        if f6 not in seen:
            seen.add(f6)
            clean.append(f6)
            if max_n is not None and len(clean) >= max_n:
                break
    return clean


def main():
    ap = argparse.ArgumentParser(description="Generate strictly unlabeled chess FEN curriculum pools (zero metadata)")
    ap.add_argument(
        "--openings-file",
        type=str,
        default=DEFAULT_OPENINGS_PATH,
        help=f"PGN/EPD/FEN/ZIP/GZ book to extract pure unlabeled opening FENs from (default: {DEFAULT_OPENINGS_PATH})",
    )
    ap.add_argument(
        "--download-openings",
        action="store_true",
        help=f"If --openings-file is missing, download it from {OFFICIAL_STOCKFISH_BOOKS_REPO}",
    )
    ap.add_argument(
        "--no-openings",
        action="store_true",
        help="Skip opening FENs and generate only pure rules-only endgames & middlegames",
    )
    ap.add_argument("--eval-exclude", type=str, default="books/uho_eval_2k.pgn", help="Held-out eval PGN/EPD whose positions are strictly excluded")
    ap.add_argument("--max-open", type=int, default=250000)
    ap.add_argument("--out", type=str, default="curations/positions_v2.fen", help="Output path (.fen or .fen.gz)")
    ap.add_argument("--cxx", type=str, default="g++")
    args = ap.parse_args()

    eval_keys = set()
    if args.eval_exclude:
        eval_p = Path(args.eval_exclude)
        if not eval_p.exists():
            raise SystemExit(f"Error: --eval-exclude file '{eval_p}' not found.")
        for f in _extract_fens_from_file(eval_p):
            eval_keys.add(" ".join(f.split()[:4]))

    openings_path: Path | None = None
    if not args.no_openings and args.max_open > 0:
        if not args.openings_file:
            raise SystemExit(
                f"Error: No --openings-file specified. Pass a PGN/EPD file, use --download-openings "
                f"(defaults to {DEFAULT_OPENINGS_PATH} from {OFFICIAL_STOCKFISH_BOOKS_REPO}), "
                f"or pass --no-openings for endgames/middlegames only."
            )
        openings_path = Path(args.openings_file)
        if not openings_path.exists():
            if args.download_openings:
                openings_path = download_stockfish_book(openings_path)
            else:
                sf_archive = stockfish_book_archive_name(openings_path)
                if sf_archive:
                    raise SystemExit(
                        f"Error: Openings file '{openings_path}' not found.\n"
                        f"'{openings_path.name}' matches an opening book in {OFFICIAL_STOCKFISH_BOOKS_REPO} "
                        f"({OFFICIAL_STOCKFISH_BOOKS_RAW}/{sf_archive}).\n"
                        f"Re-run with --download-openings to fetch it automatically, or pass --no-openings "
                        f"to generate endgames/middlegames only."
                    )
                raise SystemExit(
                    f"Error: Openings file '{openings_path}' not found.\n"
                    f"Provide an existing PGN/EPD/FEN file via --openings-file, use the default CC0 book "
                    f"with --download-openings ({DEFAULT_OPENINGS_NAME} from {OFFICIAL_STOCKFISH_BOOKS_REPO}), "
                    f"or pass --no-openings for endgames/middlegames only."
                )

    rng = random.Random(20261219)
    print("Generating candidate FENs...")
    raw_end = generate_endgames(rng, 50000)
    raw_mid = generate_middlegames(rng, 45000)

    raw_open = []
    if openings_path is not None:
        cand = _extract_fens_from_file(openings_path, max_n=args.max_open * 2)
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

    Path("curations").mkdir(exist_ok=True)
    tmp_path = Path("curations/_raw_positions.fen")
    tmp_out = Path("curations/_filtered_positions.fen")
    all_raw = raw_end + raw_mid + raw_open
    rng.shuffle(all_raw)
    tmp_path.write_text("\n".join(all_raw) + "\n", encoding="utf-8")

    # Validate legality (opponent not in check, side to move has >=1 legal move, non-insufficient)
    # using a tiny C++ filter compiled against cpp/chess.hpp!
    filter_cpp = Path("curations/_filter_fens.cpp")
    filter_bin = Path("curations/_filter_fens")
    filter_cpp.write_text(r'''
#include <fstream>
#include <iostream>
#include <string>
#include "../cpp/chess.hpp"
int main() {
  using namespace fast_rl;
  T();
  std::ifstream ifs("curations/_raw_positions.fen");
  std::ofstream ofs("curations/_filtered_positions.fen");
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
''', encoding="utf-8")
    try:
        subprocess.run([args.cxx, "-O3", "-march=native", "-std=c++20", str(filter_cpp), "-o", str(filter_bin)], check=True)
        subprocess.run([str(filter_bin.resolve())], check=True)
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        if out_p.suffix.lower() == ".gz":
            with open(tmp_out, "rb") as f_in, gzip.open(out_p, "wb", compresslevel=6) as f_out:
                shutil.copyfileobj(f_in, f_out)
        else:
            tmp_out.replace(out_p)
    finally:
        tmp_path.unlink(missing_ok=True)
        tmp_out.unlink(missing_ok=True)
        filter_cpp.unlink(missing_ok=True)
        filter_bin.unlink(missing_ok=True)
        Path(str(filter_bin) + ".exe").unlink(missing_ok=True)
    print(f"Saved strictly unlabeled FEN list to {args.out}")

if __name__ == "__main__":
    main()
