#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <string>
#include <vector>

#include "lc0_policy_table.hpp"

namespace fast_rl {

enum Color : uint8_t { WHITE = 0, BLACK = 1 };
enum Piece : uint8_t { PAWN = 0, KNIGHT = 1, BISHOP = 2, ROOK = 3, QUEEN = 4, KING = 5, NO_PIECE = 6 };

// Castling flags
enum CastleRight : uint8_t {
  W_OO  = 1,
  W_OOO = 2,
  B_OO  = 4,
  B_OOO = 8
};

// Compact 16-bit Move:
// bits 0..5: from (0..63, a1=0, h8=63)
// bits 6..11: to (0..63; for castling, king destination g1/c1/g8/c8)
// bits 12..13: promo piece (0=N, 1=B, 2=R, 3=Q) when flag == MT_PROMO
// bits 14..15: move type: 0=normal, 1=promo, 2=enpassant, 3=castle
enum MoveType : uint16_t {
  MT_NORMAL = 0,
  MT_PROMO  = 1,
  MT_EP     = 2,
  MT_CASTLE = 3
};

struct Move {
  uint16_t data = 0;
  constexpr Move() = default;
  constexpr explicit Move(uint16_t d) : data(d) {}
  static constexpr Move make(int from, int to, MoveType mt = MT_NORMAL, int promo = 0) {
    return Move(static_cast<uint16_t>(from | (to << 6) | (promo << 12) | (mt << 14)));
  }
  constexpr int from() const { return data & 63; }
  constexpr int to() const { return (data >> 6) & 63; }
  constexpr int promo_idx() const { return (data >> 12) & 3; } // 0=N,1=B,2=R,3=Q
  constexpr Piece promo_piece() const { return static_cast<Piece>(KNIGHT + promo_idx()); }
  constexpr MoveType type() const { return static_cast<MoveType>(data >> 14); }
  constexpr bool is_null() const { return data == 0; }
  constexpr bool operator==(const Move& o) const { return data == o.data; }
  constexpr bool operator!=(const Move& o) const { return data != o.data; }

  // Exact Lc0 canonical 1858 policy index (flips ranks if Black to move;
  // castling uses e1h1 / e1a1; promo N->0, Q->1, R->2, B->3).
  inline int to_lc0_idx(Color stm) const {
    int f = from();
    int t = to();
    if (stm == BLACK) {
      f ^= 56;
      t ^= 56;
    }
    int pr = 0;
    if (type() == MT_CASTLE) {
      // Canonical castling: king from e1(4) to rook square h1(7) or a1(0)
      t = (t > f) ? 7 : 0;
    } else if (type() == MT_PROMO) {
      // Our promo_idx: 0=N, 1=B, 2=R, 3=Q
      // Lc0 promo:     0=N, 1=Q, 2=R, 3=B
      static constexpr int kMap[4] = {0, 3, 2, 1};
      pr = kMap[promo_idx()];
    }
    return kPackedToLc0Idx[pr * 4096 + f * 64 + t];
  }

  std::string uci() const {
    if (is_null()) return "0000";
    std::string s;
    s += char('a' + (from() & 7));
    s += char('1' + (from() >> 3));
    s += char('a' + (to() & 7));
    s += char('1' + (to() >> 3));
    if (type() == MT_PROMO) {
      static constexpr char kP[4] = {'n', 'b', 'r', 'q'};
      s += kP[promo_idx()];
    }
    return s;
  }
};

// Compact 336-byte GPU-friendly packed board (T=0, T=1, + 16 pure rules-only tactical bitboards in STM POV)
struct alignas(8) PackedBoard {
  uint64_t bb[40];  // [0..5]=ours T0, [6..11]=theirs T0, [12..17]=ours T1, [18..23]=theirs T1,
                    // [24..29]=ours attacks (P,N,B,R,Q,K), [30..35]=theirs attacks (P,N,B,R,Q,K),
                    // [36]=checkers, [37]=ours_pinned, [38]=theirs_pinned, [39]=ep_sq_bb
  uint8_t meta[16]; // 0:we000, 1:we00, 2:they000, 3:they00, 4:we_black, 5:rule50, 6:rep0, 7:rep1
};
static_assert(sizeof(PackedBoard) == 336, "PackedBoard must be 336 bytes");

// ---- Attack & Zobrist Tables (BMI2 PEXT) ----
struct Tables {
  uint64_t knight_att[64]{};
  uint64_t king_att[64]{};
  uint64_t pawn_att[2][64]{};
  uint64_t rook_mask[64]{};
  uint64_t bishop_mask[64]{};
  uint32_t rook_off[64]{};
  uint32_t bishop_off[64]{};
  std::vector<uint64_t> rook_tbl;
  std::vector<uint64_t> bishop_tbl;
  uint64_t between_bb[64][64]{};
  uint64_t line_bb[64][64]{};

  // Zobrist
  uint64_t z_piece[2][6][64]{};
  uint64_t z_castle[16]{};
  uint64_t z_ep[9]{};
  uint64_t z_stm = 0;

  static uint64_t slow_slider(int sq, uint64_t occ, bool rook) {
    uint64_t att = 0;
    int r0 = sq >> 3, f0 = sq & 7;
    const int dr[4] = {rook ? 1 : 1, rook ? -1 : 1, rook ? 0 : -1, rook ? 0 : -1};
    const int df[4] = {rook ? 0 : 1, rook ? 0 : -1, rook ? 1 : 1, rook ? -1 : -1};
    for (int d = 0; d < 4; ++d) {
      int r = r0 + dr[d], f = f0 + df[d];
      while (r >= 0 && r < 8 && f >= 0 && f < 8) {
        uint64_t b = 1ULL << (r * 8 + f);
        att |= b;
        if (occ & b) break;
        r += dr[d];
        f += df[d];
      }
    }
    return att;
  }

  Tables() {
    for (int sq = 0; sq < 64; ++sq) {
      int r = sq >> 3, f = sq & 7;
      // Knight
      const int kdr[8] = {-2,-2,-1,-1,1,1,2,2};
      const int kdf[8] = {-1,1,-2,2,-2,2,-1,1};
      for (int i = 0; i < 8; ++i) {
        int nr = r + kdr[i], nf = f + kdf[i];
        if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) knight_att[sq] |= 1ULL << (nr * 8 + nf);
      }
      // King
      for (int dr = -1; dr <= 1; ++dr) {
        for (int df = -1; df <= 1; ++df) {
          if (!dr && !df) continue;
          int nr = r + dr, nf = f + df;
          if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) king_att[sq] |= 1ULL << (nr * 8 + nf);
        }
      }
      // Pawn attacks
      if (r < 7) {
        if (f > 0) pawn_att[WHITE][sq] |= 1ULL << ((r + 1) * 8 + f - 1);
        if (f < 7) pawn_att[WHITE][sq] |= 1ULL << ((r + 1) * 8 + f + 1);
      }
      if (r > 0) {
        if (f > 0) pawn_att[BLACK][sq] |= 1ULL << ((r - 1) * 8 + f - 1);
        if (f < 7) pawn_att[BLACK][sq] |= 1ULL << ((r - 1) * 8 + f + 1);
      }
      // Relevant occupancy masks
      uint64_t rm = 0;
      for (int nr = r + 1; nr < 7; ++nr) rm |= 1ULL << (nr * 8 + f);
      for (int nr = r - 1; nr > 0; --nr) rm |= 1ULL << (nr * 8 + f);
      for (int nf = f + 1; nf < 7; ++nf) rm |= 1ULL << (r * 8 + nf);
      for (int nf = f - 1; nf > 0; --nf) rm |= 1ULL << (r * 8 + nf);
      rook_mask[sq] = rm;

      uint64_t bm = 0;
      for (int d = 1; r + d < 7 && f + d < 7; ++d) bm |= 1ULL << ((r + d) * 8 + f + d);
      for (int d = 1; r + d < 7 && f - d > 0; ++d) bm |= 1ULL << ((r + d) * 8 + f - d);
      for (int d = 1; r - d > 0 && f + d < 7; ++d) bm |= 1ULL << ((r - d) * 8 + f + d);
      for (int d = 1; r - d > 0 && f - d > 0; ++d) bm |= 1ULL << ((r - d) * 8 + f - d);
      bishop_mask[sq] = bm;
    }

    // Populate PEXT tables
    uint32_t roff = 0, boff = 0;
    for (int sq = 0; sq < 64; ++sq) {
      rook_off[sq] = roff;
      roff += 1u << std::popcount(rook_mask[sq]);
      bishop_off[sq] = boff;
      boff += 1u << std::popcount(bishop_mask[sq]);
    }
    rook_tbl.resize(roff);
    bishop_tbl.resize(boff);
    for (int sq = 0; sq < 64; ++sq) {
      uint64_t m = rook_mask[sq];
      uint32_t n = 1u << std::popcount(m);
      for (uint32_t i = 0; i < n; ++i) {
        uint64_t occ = _pdep_u64(i, m);
        rook_tbl[rook_off[sq] + i] = slow_slider(sq, occ, true);
      }
      m = bishop_mask[sq];
      n = 1u << std::popcount(m);
      for (uint32_t i = 0; i < n; ++i) {
        uint64_t occ = _pdep_u64(i, m);
        bishop_tbl[bishop_off[sq] + i] = slow_slider(sq, occ, false);
      }
    }

    // Between / line tables
    for (int a = 0; a < 64; ++a) {
      for (int b = 0; b < 64; ++b) {
        if (a == b) continue;
        uint64_t ra = slow_slider(a, 0, true), rb = slow_slider(b, 0, true);
        uint64_t ba = slow_slider(a, 0, false), bb = slow_slider(b, 0, false);
        if (ra & (1ULL << b)) {
          line_bb[a][b] = (ra & rb) | (1ULL << a) | (1ULL << b);
          between_bb[a][b] = slow_slider(a, 1ULL << b, true) & slow_slider(b, 1ULL << a, true);
        } else if (ba & (1ULL << b)) {
          line_bb[a][b] = (ba & bb) | (1ULL << a) | (1ULL << b);
          between_bb[a][b] = slow_slider(a, 1ULL << b, false) & slow_slider(b, 1ULL << a, false);
        }
      }
    }

    // Zobrist splitmix64
    uint64_t seed = 0x9E3779B97F4A7C15ULL;
    auto next64 = [&]() {
      uint64_t z = (seed += 0x9E3779B97F4A7C15ULL);
      z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
      z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
      return z ^ (z >> 31);
    };
    for (int c = 0; c < 2; ++c)
      for (int p = 0; p < 6; ++p)
        for (int s = 0; s < 64; ++s)
          z_piece[c][p][s] = next64();
    for (int i = 0; i < 16; ++i) z_castle[i] = next64();
    for (int i = 0; i < 9; ++i) z_ep[i] = next64();
    z_stm = next64();
  }

  inline uint64_t rook_att(int sq, uint64_t occ) const {
    return rook_tbl[rook_off[sq] + _pext_u64(occ, rook_mask[sq])];
  }
  inline uint64_t bishop_att(int sq, uint64_t occ) const {
    return bishop_tbl[bishop_off[sq] + _pext_u64(occ, bishop_mask[sq])];
  }
  inline uint64_t queen_att(int sq, uint64_t occ) const {
    return rook_att(sq, occ) | bishop_att(sq, occ);
  }
};

inline const Tables& T() {
  static const Tables inst;
  return inst;
}

inline uint64_t flip_vertical(uint64_t x) { return __builtin_bswap64(x); }

struct Board {
  uint64_t pc[2][6]{};
  uint64_t occ[2]{};
  uint64_t all_occ = 0;
  uint8_t sq_piece[64]{}; // 0..5 for white, 6..11 for black, 12=empty
  Color stm = WHITE;
  uint8_t castle = 0;
  int8_t ep_sq = -1; // -1 if none, else 0..63
  uint8_t rule50 = 0;
  uint16_t ply = 0;
  uint64_t hash = 0;

  static constexpr uint8_t EMPTY = 12;

  void clear() {
    std::memset(pc, 0, sizeof(pc));
    occ[0] = occ[1] = all_occ = 0;
    std::memset(sq_piece, EMPTY, 64);
    stm = WHITE;
    castle = 0;
    ep_sq = -1;
    rule50 = 0;
    ply = 0;
    hash = 0;
  }

  inline void put(Color c, Piece p, int sq) {
    uint64_t b = 1ULL << sq;
    pc[c][p] |= b;
    occ[c] |= b;
    all_occ |= b;
    sq_piece[sq] = static_cast<uint8_t>(c * 6 + p);
  }

  inline void remove(Color c, Piece p, int sq) {
    uint64_t b = 1ULL << sq;
    pc[c][p] &= ~b;
    occ[c] &= ~b;
    all_occ &= ~b;
    sq_piece[sq] = EMPTY;
  }

  void recompute_hash() {
    const auto& t = T();
    uint64_t h = 0;
    for (int c = 0; c < 2; ++c)
      for (int p = 0; p < 6; ++p) {
        uint64_t b = pc[c][p];
        while (b) {
          int s = std::countr_zero(b);
          b &= b - 1;
          h ^= t.z_piece[c][p][s];
        }
      }
    h ^= t.z_castle[castle];
    if (ep_sq >= 0) h ^= t.z_ep[ep_sq & 7];
    if (stm == BLACK) h ^= t.z_stm;
    hash = h;
  }

  bool set_fen(const std::string& fen) {
    clear();
    size_t i = 0, n = fen.size();
    while (i < n && fen[i] == ' ') ++i;
    int r = 7, f = 0;
    while (i < n && fen[i] != ' ') {
      char ch = fen[i++];
      if (ch == '/') {
        --r; f = 0;
      } else if (ch >= '1' && ch <= '8') {
        f += ch - '0';
      } else {
        Color c = (ch >= 'A' && ch <= 'Z') ? WHITE : BLACK;
        char lc = (c == WHITE) ? char(ch - 'A' + 'a') : ch;
        Piece p = NO_PIECE;
        switch (lc) {
          case 'p': p = PAWN; break;
          case 'n': p = KNIGHT; break;
          case 'b': p = BISHOP; break;
          case 'r': p = ROOK; break;
          case 'q': p = QUEEN; break;
          case 'k': p = KING; break;
          default: return false;
        }
        if (r < 0 || r > 7 || f < 0 || f > 7) return false;
        put(c, p, r * 8 + f);
        ++f;
      }
    }
    if (pc[WHITE][KING] == 0 || pc[BLACK][KING] == 0) return false;
    while (i < n && fen[i] == ' ') ++i;
    if (i < n) stm = (fen[i++] == 'b') ? BLACK : WHITE;
    while (i < n && fen[i] == ' ') ++i;
    while (i < n && fen[i] != ' ') {
      char ch = fen[i++];
      if (ch == 'K') castle |= W_OO;
      else if (ch == 'Q') castle |= W_OOO;
      else if (ch == 'k') castle |= B_OO;
      else if (ch == 'q') castle |= B_OOO;
    }
    while (i < n && fen[i] == ' ') ++i;
    if (i < n && fen[i] != '-') {
      if (i + 1 < n && fen[i] >= 'a' && fen[i] <= 'h' && fen[i + 1] >= '1' && fen[i + 1] <= '8') {
        ep_sq = static_cast<int8_t>((fen[i + 1] - '1') * 8 + (fen[i] - 'a'));
        i += 2;
      }
    } else if (i < n) {
      ++i;
    }
    while (i < n && fen[i] == ' ') ++i;
    int r50 = 0;
    while (i < n && fen[i] >= '0' && fen[i] <= '9') {
      r50 = r50 * 10 + (fen[i++] - '0');
    }
    rule50 = static_cast<uint8_t>(std::min(r50, 200));
    ply = 0;
    recompute_hash();
    return true;
  }

  void set_startpos() {
    set_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
  }

  inline int piece_count() const { return std::popcount(all_occ); }

  inline bool is_sq_attacked(int sq, Color by, uint64_t occ_all) const {
    const auto& t = T();
    if (t.pawn_att[by ^ 1][sq] & pc[by][PAWN]) return true;
    if (t.knight_att[sq] & pc[by][KNIGHT]) return true;
    if (t.king_att[sq] & pc[by][KING]) return true;
    if (t.bishop_att(sq, occ_all) & (pc[by][BISHOP] | pc[by][QUEEN])) return true;
    if (t.rook_att(sq, occ_all) & (pc[by][ROOK] | pc[by][QUEEN])) return true;
    return false;
  }

  inline bool in_check(Color c) const {
    int ksq = std::countr_zero(pc[c][KING]);
    return is_sq_attacked(ksq, static_cast<Color>(c ^ 1), all_occ);
  }

  inline bool in_check() const { return in_check(stm); }

  // Strict FIDE insufficient material (K vs K, KN vs K, KB vs K, KB vs KB same color)
  inline bool is_insufficient_material() const {
    if (pc[0][PAWN] | pc[1][PAWN] | pc[0][ROOK] | pc[1][ROOK] | pc[0][QUEEN] | pc[1][QUEEN])
      return false;
    int n = std::popcount(all_occ);
    if (n <= 3) return true; // K vs K, KN vs K, KB vs K
    if (n == 4 && std::popcount(pc[0][BISHOP]) == 1 && std::popcount(pc[1][BISHOP]) == 1) {
      constexpr uint64_t DARK = 0xAA55AA55AA55AA55ULL;
      bool b0 = (pc[0][BISHOP] & DARK) != 0;
      bool b1 = (pc[1][BISHOP] & DARK) != 0;
      return b0 == b1;
    }
    return false;
  }

  // Generate all strictly legal moves into out[256], returns count.
  int gen_legal(Move* out) const {
    const auto& t = T();
    const Color us = stm;
    const Color them = static_cast<Color>(us ^ 1);
    const int ksq = std::countr_zero(pc[us][KING]);
    const uint64_t our_occ = occ[us];
    const uint64_t their_occ = occ[them];
    const uint64_t all = all_occ;
    int cnt = 0;

    // 1. Find checkers and pinned pieces
    uint64_t checkers =
        (t.pawn_att[us][ksq] & pc[them][PAWN]) |
        (t.knight_att[ksq] & pc[them][KNIGHT]) |
        (t.bishop_att(ksq, all) & (pc[them][BISHOP] | pc[them][QUEEN])) |
        (t.rook_att(ksq, all) & (pc[them][ROOK] | pc[them][QUEEN]));

    uint64_t pinned = 0;
    uint64_t snipers =
        (t.rook_att(ksq, their_occ) & (pc[them][ROOK] | pc[them][QUEEN])) |
        (t.bishop_att(ksq, their_occ) & (pc[them][BISHOP] | pc[them][QUEEN]));
    uint64_t s_tmp = snipers;
    while (s_tmp) {
      int ssq = std::countr_zero(s_tmp);
      s_tmp &= s_tmp - 1;
      uint64_t b = t.between_bb[ksq][ssq] & our_occ;
      if (std::popcount(b) == 1) pinned |= b;
    }

    // 2. King moves (always generated; remove king from occ for slider attacks)
    uint64_t occ_no_k = all ^ (1ULL << ksq);
    uint64_t kmoves = t.king_att[ksq] & ~our_occ;
    while (kmoves) {
      int to = std::countr_zero(kmoves);
      kmoves &= kmoves - 1;
      if (!is_sq_attacked(to, them, occ_no_k)) {
        out[cnt++] = Move::make(ksq, to);
      }
    }

    // Double check -> only king moves legal
    if (std::popcount(checkers) > 1) return cnt;

    // Evasion mask (all squares if not in check, else checker + between squares)
    uint64_t target_mask = ~our_occ;
    uint64_t check_mask = ~0ULL;
    if (checkers) {
      int csq = std::countr_zero(checkers);
      check_mask = checkers | t.between_bb[ksq][csq];
      target_mask &= check_mask;
    } else {
      // Castling (only when not in check)
      if (us == WHITE) {
        if ((castle & W_OO) && !(all & 0x0000000000000060ULL) &&
            !is_sq_attacked(5, BLACK, all) && !is_sq_attacked(6, BLACK, all)) {
          out[cnt++] = Move::make(4, 6, MT_CASTLE);
        }
        if ((castle & W_OOO) && !(all & 0x000000000000000EULL) &&
            !is_sq_attacked(3, BLACK, all) && !is_sq_attacked(2, BLACK, all)) {
          out[cnt++] = Move::make(4, 2, MT_CASTLE);
        }
      } else {
        if ((castle & B_OO) && !(all & 0x6000000000000000ULL) &&
            !is_sq_attacked(61, WHITE, all) && !is_sq_attacked(62, WHITE, all)) {
          out[cnt++] = Move::make(60, 62, MT_CASTLE);
        }
        if ((castle & B_OOO) && !(all & 0x0E00000000000000ULL) &&
            !is_sq_attacked(59, WHITE, all) && !is_sq_attacked(58, WHITE, all)) {
          out[cnt++] = Move::make(60, 58, MT_CASTLE);
        }
      }
    }

    // 3. Pawns (bulk bitboard generation for unpinned non-promoting pawns; per-pawn fallback for pinned/promo)
    const uint64_t all_pawns = pc[us][PAWN];
    const int up = (us == WHITE) ? 8 : -8;
    const uint64_t promo_rank = (us == WHITE) ? 0x00FF000000000000ULL : 0x000000000000FF00ULL;
    const uint64_t start_rank = (us == WHITE) ? 0x000000000000FF00ULL : 0x00FF000000000000ULL;
    const uint64_t empty = ~all;

    const uint64_t fast_pawns = all_pawns & ~pinned & ~promo_rank;
    if (fast_pawns) {
      if (us == WHITE) {
        uint64_t p1 = (fast_pawns << 8) & empty;
        uint64_t p2 = ((p1 & 0x0000000000FF0000ULL) << 8) & empty & check_mask;
        p1 &= check_mask;
        while (p1) { int to = std::countr_zero(p1); p1 &= p1 - 1; out[cnt++] = Move::make(to - 8, to); }
        while (p2) { int to = std::countr_zero(p2); p2 &= p2 - 1; out[cnt++] = Move::make(to - 16, to); }
        uint64_t cL = ((fast_pawns & ~0x0101010101010101ULL) << 7) & their_occ & check_mask;
        uint64_t cR = ((fast_pawns & ~0x8080808080808080ULL) << 9) & their_occ & check_mask;
        while (cL) { int to = std::countr_zero(cL); cL &= cL - 1; out[cnt++] = Move::make(to - 7, to); }
        while (cR) { int to = std::countr_zero(cR); cR &= cR - 1; out[cnt++] = Move::make(to - 9, to); }
      } else {
        uint64_t p1 = (fast_pawns >> 8) & empty;
        uint64_t p2 = ((p1 & 0x0000FF0000000000ULL) >> 8) & empty & check_mask;
        p1 &= check_mask;
        while (p1) { int to = std::countr_zero(p1); p1 &= p1 - 1; out[cnt++] = Move::make(to + 8, to); }
        while (p2) { int to = std::countr_zero(p2); p2 &= p2 - 1; out[cnt++] = Move::make(to + 16, to); }
        uint64_t cL = ((fast_pawns & ~0x0101010101010101ULL) >> 9) & their_occ & check_mask;
        uint64_t cR = ((fast_pawns & ~0x8080808080808080ULL) >> 7) & their_occ & check_mask;
        while (cL) { int to = std::countr_zero(cL); cL &= cL - 1; out[cnt++] = Move::make(to + 9, to); }
        while (cR) { int to = std::countr_zero(cR); cR &= cR - 1; out[cnt++] = Move::make(to + 7, to); }
      }
    }

    if (__builtin_expect(ep_sq >= 0, 0)) {
      uint64_t ep_cand = t.pawn_att[them][ep_sq] & all_pawns;
      while (ep_cand) {
        int sq = std::countr_zero(ep_cand);
        ep_cand &= ep_cand - 1;
        int cap_sq = ep_sq - up;
        uint64_t new_occ = (all ^ (1ULL << sq) ^ (1ULL << cap_sq)) | (1ULL << ep_sq);
        uint64_t their_b = pc[them][BISHOP] | pc[them][QUEEN];
        uint64_t their_r = pc[them][ROOK] | pc[them][QUEEN];
        uint64_t their_p = pc[them][PAWN] ^ (1ULL << cap_sq);
        if (!(t.rook_att(ksq, new_occ) & their_r) &&
            !(t.bishop_att(ksq, new_occ) & their_b) &&
            !(t.knight_att[ksq] & pc[them][KNIGHT]) &&
            !(t.pawn_att[us][ksq] & their_p)) {
          out[cnt++] = Move::make(sq, ep_sq, MT_EP);
        }
      }
    }

    uint64_t pawns = all_pawns & (pinned | promo_rank);
    if (__builtin_expect(pawns != 0, 0)) {
      auto emit_pawn = [&](int f, int to, bool is_promo) {
        if (is_promo) {
          out[cnt++] = Move::make(f, to, MT_PROMO, 3); // Q
          out[cnt++] = Move::make(f, to, MT_PROMO, 2); // R
          out[cnt++] = Move::make(f, to, MT_PROMO, 1); // B
          out[cnt++] = Move::make(f, to, MT_PROMO, 0); // N
        } else {
          out[cnt++] = Move::make(f, to);
        }
      };
      while (pawns) {
        int sq = std::countr_zero(pawns);
        pawns &= pawns - 1;
        uint64_t pin_ray = (pinned & (1ULL << sq)) ? t.line_bb[ksq][sq] : ~0ULL;
        bool is_p = ((1ULL << sq) & promo_rank) != 0;

        int to1 = sq + up;
        if (empty & (1ULL << to1)) {
          if ((check_mask & pin_ray) & (1ULL << to1)) emit_pawn(sq, to1, is_p);
          if ((1ULL << sq) & start_rank) {
            int to2 = to1 + up;
            if ((empty & (1ULL << to2)) && ((check_mask & pin_ray) & (1ULL << to2))) {
              out[cnt++] = Move::make(sq, to2);
            }
          }
        }
        uint64_t caps = t.pawn_att[us][sq] & their_occ & check_mask & pin_ray;
        while (caps) {
          int to = std::countr_zero(caps);
          caps &= caps - 1;
          emit_pawn(sq, to, is_p);
        }
      }
    }

    // 4. Knights (pinned knight can never move)
    uint64_t knights = pc[us][KNIGHT] & ~pinned;
    while (knights) {
      int sq = std::countr_zero(knights);
      knights &= knights - 1;
      uint64_t m = t.knight_att[sq] & target_mask;
      while (m) {
        int to = std::countr_zero(m);
        m &= m - 1;
        out[cnt++] = Move::make(sq, to);
      }
    }

    // 5. Bishops, Rooks, Queens (fast branch-free loop when no pieces are pinned!)
    uint64_t bishops = pc[us][BISHOP] | pc[us][QUEEN];
    uint64_t rooks = pc[us][ROOK] | pc[us][QUEEN];
    if (__builtin_expect(pinned == 0, 1)) {
      while (bishops) {
        int sq = std::countr_zero(bishops);
        bishops &= bishops - 1;
        uint64_t m = t.bishop_att(sq, all) & target_mask;
        while (m) {
          int to = std::countr_zero(m);
          m &= m - 1;
          out[cnt++] = Move::make(sq, to);
        }
      }
      while (rooks) {
        int sq = std::countr_zero(rooks);
        rooks &= rooks - 1;
        uint64_t m = t.rook_att(sq, all) & target_mask;
        while (m) {
          int to = std::countr_zero(m);
          m &= m - 1;
          out[cnt++] = Move::make(sq, to);
        }
      }
    } else {
      while (bishops) {
        int sq = std::countr_zero(bishops);
        bishops &= bishops - 1;
        uint64_t m = t.bishop_att(sq, all) & target_mask;
        if (pinned & (1ULL << sq)) m &= t.line_bb[ksq][sq];
        while (m) {
          int to = std::countr_zero(m);
          m &= m - 1;
          out[cnt++] = Move::make(sq, to);
        }
      }
      while (rooks) {
        int sq = std::countr_zero(rooks);
        rooks &= rooks - 1;
        uint64_t m = t.rook_att(sq, all) & target_mask;
        if (pinned & (1ULL << sq)) m &= t.line_bb[ksq][sq];
        while (m) {
          int to = std::countr_zero(m);
          m &= m - 1;
          out[cnt++] = Move::make(sq, to);
        }
      }
    }

    return cnt;
  }

  // Apply legal move (fast incremental update)
  void make_move(Move m) {
    const auto& t = T();
    const Color us = stm;
    const Color them = static_cast<Color>(us ^ 1);
    const int from = m.from();
    const int to = m.to();
    const MoveType mt = m.type();
    const Piece p = static_cast<Piece>(sq_piece[from] - us * 6);

    // Hash out old ep, castle, stm
    hash ^= t.z_castle[castle];
    if (ep_sq >= 0) hash ^= t.z_ep[ep_sq & 7];
    ep_sq = -1;

    bool is_cap = (sq_piece[to] != EMPTY) || (mt == MT_EP);
    if (p == PAWN || is_cap) rule50 = 0;
    else ++rule50;

    // Remove moving piece
    remove(us, p, from);
    hash ^= t.z_piece[us][p][from];

    // Capture
    if (mt == MT_EP) {
      int cap_sq = (us == WHITE) ? (to - 8) : (to + 8);
      remove(them, PAWN, cap_sq);
      hash ^= t.z_piece[them][PAWN][cap_sq];
    } else if (sq_piece[to] != EMPTY) {
      Piece cap = static_cast<Piece>(sq_piece[to] - them * 6);
      remove(them, cap, to);
      hash ^= t.z_piece[them][cap][to];
    }

    // Place moving piece / promo / castle rook
    if (mt == MT_PROMO) {
      Piece pp = m.promo_piece();
      put(us, pp, to);
      hash ^= t.z_piece[us][pp][to];
    } else {
      put(us, p, to);
      hash ^= t.z_piece[us][p][to];
      if (mt == MT_CASTLE) {
        int rf, rt;
        if (to == 6) { rf = 7; rt = 5; }
        else if (to == 2) { rf = 0; rt = 3; }
        else if (to == 62) { rf = 63; rt = 61; }
        else { rf = 56; rt = 59; }
        remove(us, ROOK, rf);
        put(us, ROOK, rt);
        hash ^= t.z_piece[us][ROOK][rf] ^ t.z_piece[us][ROOK][rt];
      } else if (p == PAWN && std::abs(to - from) == 16) {
        ep_sq = static_cast<int8_t>((from + to) >> 1);
        hash ^= t.z_ep[ep_sq & 7];
      }
    }

    // Update castling rights
    static constexpr uint8_t kCastleMask[64] = {
      13,15,15,15,12,15,15,14, 15,15,15,15,15,15,15,15,
      15,15,15,15,15,15,15,15, 15,15,15,15,15,15,15,15,
      15,15,15,15,15,15,15,15, 15,15,15,15,15,15,15,15,
      15,15,15,15,15,15,15,15,  7,15,15,15, 3,15,15,11
    };
    castle &= kCastleMask[from] & kCastleMask[to];
    hash ^= t.z_castle[castle];
    stm = them;
    hash ^= t.z_stm;
    ++ply;
  }

  // Helper: compute exact rules-only attack bitboards for one side (P, N, B, R, Q, K)
  void compute_attacks(Color c, uint64_t att[6]) const {
    const auto& t = T();
    uint64_t p = pc[c][PAWN];
    if (c == WHITE) {
      att[PAWN] = ((p & ~0x0101010101010101ULL) << 7) | ((p & ~0x8080808080808080ULL) << 9);
    } else {
      att[PAWN] = ((p & ~0x0101010101010101ULL) >> 9) | ((p & ~0x8080808080808080ULL) >> 7);
    }
    uint64_t b = pc[c][KNIGHT], a = 0;
    while (b) { int s = std::countr_zero(b); b &= b - 1; a |= t.knight_att[s]; }
    att[KNIGHT] = a;

    b = pc[c][BISHOP]; a = 0;
    while (b) { int s = std::countr_zero(b); b &= b - 1; a |= t.bishop_att(s, all_occ); }
    att[BISHOP] = a;

    b = pc[c][ROOK]; a = 0;
    while (b) { int s = std::countr_zero(b); b &= b - 1; a |= t.rook_att(s, all_occ); }
    att[ROOK] = a;

    b = pc[c][QUEEN]; a = 0;
    while (b) { int s = std::countr_zero(b); b &= b - 1; a |= t.queen_att(s, all_occ); }
    att[QUEEN] = a;

    int ksq = std::countr_zero(pc[c][KING]);
    att[KING] = t.king_att[ksq];
  }

  uint64_t compute_pinned(Color c) const {
    const auto& t = T();
    Color enemy = static_cast<Color>(c ^ 1);
    int ksq = std::countr_zero(pc[c][KING]);
    uint64_t pinned = 0;
    uint64_t snipers =
        (t.rook_att(ksq, occ[enemy]) & (pc[enemy][ROOK] | pc[enemy][QUEEN])) |
        (t.bishop_att(ksq, occ[enemy]) & (pc[enemy][BISHOP] | pc[enemy][QUEEN]));
    while (snipers) {
      int ssq = std::countr_zero(snipers);
      snipers &= snipers - 1;
      uint64_t b = t.between_bb[ksq][ssq] & occ[c];
      if (std::popcount(b) == 1) pinned |= b;
    }
    return pinned;
  }

  // Fast exact check: does STM have at least one strictly legal move? (Early-exits on first move found!)
  bool has_any_legal_move() const {
    const auto& t = T();
    const Color us = stm;
    const Color them = static_cast<Color>(us ^ 1);
    const int ksq = std::countr_zero(pc[us][KING]);
    const uint64_t our_occ = occ[us];
    const uint64_t their_occ = occ[them];
    const uint64_t all = all_occ;

    // 1. King moves first (fastest & most common check evasion!)
    uint64_t occ_no_k = all ^ (1ULL << ksq);
    uint64_t kmoves = t.king_att[ksq] & ~our_occ;
    while (kmoves) {
      int to = std::countr_zero(kmoves);
      kmoves &= kmoves - 1;
      if (!is_sq_attacked(to, them, occ_no_k)) return true;
    }

    // 2. Checkers & double check
    uint64_t checkers =
        (t.pawn_att[us][ksq] & pc[them][PAWN]) |
        (t.knight_att[ksq] & pc[them][KNIGHT]) |
        (t.bishop_att(ksq, all) & (pc[them][BISHOP] | pc[them][QUEEN])) |
        (t.rook_att(ksq, all) & (pc[them][ROOK] | pc[them][QUEEN]));
    if (checkers & (checkers - 1)) return false;

    uint64_t target_mask = ~our_occ;
    uint64_t check_mask = ~0ULL;
    if (checkers) {
      int csq = std::countr_zero(checkers);
      check_mask = checkers | t.between_bb[ksq][csq];
      target_mask &= check_mask;
    }

    // 3. Pinned pieces
    uint64_t pinned = 0;
    uint64_t snipers =
        (t.rook_att(ksq, their_occ) & (pc[them][ROOK] | pc[them][QUEEN])) |
        (t.bishop_att(ksq, their_occ) & (pc[them][BISHOP] | pc[them][QUEEN]));
    while (snipers) {
      int ssq = std::countr_zero(snipers);
      snipers &= snipers - 1;
      uint64_t b = t.between_bb[ksq][ssq] & our_occ;
      if (b && !(b & (b - 1))) pinned |= b;
    }

    // 4. Knights (unpinned only)
    uint64_t knights = pc[us][KNIGHT] & ~pinned;
    while (knights) {
      int sq = std::countr_zero(knights);
      knights &= knights - 1;
      if (t.knight_att[sq] & target_mask) return true;
    }

    // 5. Bishops & Queens (diagonal)
    uint64_t bishops = pc[us][BISHOP] | pc[us][QUEEN];
    while (bishops) {
      int sq = std::countr_zero(bishops);
      bishops &= bishops - 1;
      uint64_t m = t.bishop_att(sq, all) & target_mask;
      if (pinned & (1ULL << sq)) m &= t.line_bb[ksq][sq];
      if (m) return true;
    }

    // 6. Rooks & Queens (orthogonal)
    uint64_t rooks = pc[us][ROOK] | pc[us][QUEEN];
    while (rooks) {
      int sq = std::countr_zero(rooks);
      rooks &= rooks - 1;
      uint64_t m = t.rook_att(sq, all) & target_mask;
      if (pinned & (1ULL << sq)) m &= t.line_bb[ksq][sq];
      if (m) return true;
    }

    // 7. Pawns (pushes, captures, en passant)
    uint64_t pawns = pc[us][PAWN];
    const int up = (us == WHITE) ? 8 : -8;
    const uint64_t start_rank = (us == WHITE) ? 0x000000000000FF00ULL : 0x00FF000000000000ULL;
    const uint64_t empty = ~all;
    while (pawns) {
      int sq = std::countr_zero(pawns);
      pawns &= pawns - 1;
      uint64_t pin_ray = (pinned & (1ULL << sq)) ? t.line_bb[ksq][sq] : ~0ULL;
      int to1 = sq + up;
      if (empty & (1ULL << to1)) {
        if ((check_mask & pin_ray) & (1ULL << to1)) return true;
        if ((1ULL << sq) & start_rank) {
          int to2 = to1 + up;
          if ((empty & (1ULL << to2)) && ((check_mask & pin_ray) & (1ULL << to2))) return true;
        }
      }
      if (t.pawn_att[us][sq] & their_occ & check_mask & pin_ray) return true;
      if (ep_sq >= 0 && (t.pawn_att[us][sq] & (1ULL << ep_sq))) {
        int cap_sq = ep_sq - up;
        uint64_t new_occ = (all ^ (1ULL << sq) ^ (1ULL << cap_sq)) | (1ULL << ep_sq);
        uint64_t their_b = pc[them][BISHOP] | pc[them][QUEEN];
        uint64_t their_r = pc[them][ROOK] | pc[them][QUEEN];
        uint64_t their_p = pc[them][PAWN] ^ (1ULL << cap_sq);
        if (!(t.rook_att(ksq, new_occ) & their_r) &&
            !(t.bishop_att(ksq, new_occ) & their_b) &&
            !(t.knight_att[ksq] & pc[them][KNIGHT]) &&
            !(t.pawn_att[us][ksq] & their_p)) {
          return true;
        }
      }
    }
    return false;
  }

  // Fast pure-rules check: does move m deliver immediate checkmate?
  bool gives_checkmate(Move m) const {
    const auto& t = T();
    Color us = stm;
    Color them = static_cast<Color>(us ^ 1);
    int eksq = std::countr_zero(pc[them][KING]);
    int fr = m.from(), to = m.to();
    int mt = m.type();
    if (mt == MT_NORMAL) {
      int p = sq_piece[fr] - us * 6;
      uint64_t to_bb = 1ULL << to;
      uint64_t fr_bb = 1ULL << fr;
      bool may_check = false;
      if (p == PAWN) may_check = (t.pawn_att[them][eksq] & to_bb) != 0;
      else if (p == KNIGHT) may_check = (t.knight_att[eksq] & to_bb) != 0;
      else if (p == BISHOP) may_check = (t.bishop_att(eksq, all_occ ^ fr_bb) & to_bb) != 0;
      else if (p == ROOK)   may_check = (t.rook_att(eksq, all_occ ^ fr_bb) & to_bb) != 0;
      else if (p == QUEEN)  may_check = (t.queen_att(eksq, all_occ ^ fr_bb) & to_bb) != 0;
      if (!may_check) {
        // Could moving from fr uncover a discovered slider check onto eksq?
        if ((t.line_bb[eksq][fr] & fr_bb) == 0) return false;
      }
    }
    Board nb = *this;
    nb.make_move(m);
    if (!nb.in_check()) return false;
    return !nb.has_any_legal_move();
  }

  // Pack current board + prev board + optional 16 exact rules-only tactical bitboards into PackedBoard
  void pack_lc0(PackedBoard& out, const Board* prev, uint8_t rep0, uint8_t rep1, bool compute_tac = true) const {
    const auto& t = T();
    const Color us = stm;
    const Color them = static_cast<Color>(us ^ 1);
    const bool flip = (us == BLACK);
    for (int p = 0; p < 6; ++p) {
      out.bb[p]     = flip ? flip_vertical(pc[us][p])   : pc[us][p];
      out.bb[6 + p] = flip ? flip_vertical(pc[them][p]) : pc[them][p];
    }
    if (prev) {
      for (int p = 0; p < 6; ++p) {
        out.bb[12 + p] = flip ? flip_vertical(prev->pc[us][p])   : prev->pc[us][p];
        out.bb[18 + p] = flip ? flip_vertical(prev->pc[them][p]) : prev->pc[them][p];
      }
    } else {
      std::memset(&out.bb[12], 0, 12 * sizeof(uint64_t));
    }

    // 16 exact rules-only tactical bitboards (ZERO piece values / classical eval!)
    if (compute_tac) {
      uint64_t att_us[6], att_them[6];
      compute_attacks(us, att_us);
      compute_attacks(them, att_them);
      for (int p = 0; p < 6; ++p) {
        out.bb[24 + p] = flip ? flip_vertical(att_us[p])   : att_us[p];
        out.bb[30 + p] = flip ? flip_vertical(att_them[p]) : att_them[p];
      }
      int ksq = std::countr_zero(pc[us][KING]);
      uint64_t checkers =
          (t.pawn_att[us][ksq] & pc[them][PAWN]) |
          (t.knight_att[ksq] & pc[them][KNIGHT]) |
          (t.bishop_att(ksq, all_occ) & (pc[them][BISHOP] | pc[them][QUEEN])) |
          (t.rook_att(ksq, all_occ) & (pc[them][ROOK] | pc[them][QUEEN]));
      uint64_t pin_us = compute_pinned(us);
      uint64_t pin_them = compute_pinned(them);
      uint64_t ep_bb = (ep_sq >= 0) ? (1ULL << ep_sq) : 0ULL;
      out.bb[36] = flip ? flip_vertical(checkers) : checkers;
      out.bb[37] = flip ? flip_vertical(pin_us)   : pin_us;
      out.bb[38] = flip ? flip_vertical(pin_them) : pin_them;
      out.bb[39] = flip ? flip_vertical(ep_bb)    : ep_bb;
    }
    // Plane 104: we_000, 105: we_00, 106: they_000, 107: they_00
    if (us == WHITE) {
      out.meta[0] = (castle & W_OOO) ? 1 : 0;
      out.meta[1] = (castle & W_OO)  ? 1 : 0;
      out.meta[2] = (castle & B_OOO) ? 1 : 0;
      out.meta[3] = (castle & B_OO)  ? 1 : 0;
      out.meta[4] = 0;
    } else {
      out.meta[0] = (castle & B_OOO) ? 1 : 0;
      out.meta[1] = (castle & B_OO)  ? 1 : 0;
      out.meta[2] = (castle & W_OOO) ? 1 : 0;
      out.meta[3] = (castle & W_OO)  ? 1 : 0;
      out.meta[4] = 1;
    }
    out.meta[5] = rule50;
    out.meta[6] = rep0 ? 1 : 0;
    out.meta[7] = rep1 ? 1 : 0;
    std::memset(&out.meta[8], 0, 8);
  }

  // Export 64-byte future board occupancy in a given POV color (0=empty, 1..6=ours, 7..12=theirs)
  void export_squares_pov(Color pov, uint8_t out64[64]) const {
    const bool flip = (pov == BLACK);
    for (int sq = 0; sq < 64; ++sq) {
      int src = flip ? (sq ^ 56) : sq;
      uint8_t sp = sq_piece[src];
      if (sp == EMPTY) {
        out64[sq] = 0;
      } else {
        Color c = (sp < 6) ? WHITE : BLACK;
        int pt = sp % 6;
        out64[sq] = static_cast<uint8_t>((c == pov ? 1 : 7) + pt);
      }
    }
  }
};

} // namespace fast_rl
