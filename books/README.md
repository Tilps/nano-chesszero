# Evaluation Opening Books

Place your strictly held-out evaluation opening book here (e.g. `books/uho_eval_2k.pgn` or any UHO/4mvs PGN/EPD book).

Note on strict train/eval separation:
- `curations/positions_v2.fen.gz` contains 303,276 strictly unlabeled pure 6-field FENs (`250,000` diverse opening positions + `53,276` pure rules-only endgames/middlegames) with **zero metadata** and **zero overlap** against the standard 2,000-position UHO evaluation split (`uho_eval_2k.pgn`).
- If you supply a custom evaluation book via `--book path/to/eval.pgn`, you can regenerate an eval-disjoint training FEN list with `python curations/generate_fens.py --download-openings --eval-exclude path/to/eval.pgn --out curations/positions_v3.fen.gz` (or pass your own `--openings-file`).
