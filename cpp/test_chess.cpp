#include <chrono>
#include <cstdio>
#include <cstdlib>
#include "chess.hpp"

using namespace fast_rl;

uint64_t perft(const Board& b, int depth) {
  if (depth == 0) return 1;
  Move moves[256];
  int n = b.gen_legal(moves);
  if (depth == 1) return n;
  uint64_t nodes = 0;
  for (int i = 0; i < n; ++i) {
    Board nb = b;
    nb.make_move(moves[i]);
    nodes += perft(nb, depth - 1);
  }
  return nodes;
}

int main() {
  struct Case { const char* name; const char* fen; int depth; uint64_t expected; };
  Case cases[] = {
    {"startpos d5", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 5, 4865609ULL},
    {"kiwipete d4", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 4, 4085603ULL},
    {"pos3 ep/pin d5", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 5, 674624ULL},
    {"pos4 promo/castle d4", "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 4, 422333ULL},
    {"pos5 d4", "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 4, 2103487ULL},
    {"pos6 d4", "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 4, 3894594ULL},
  };

  uint64_t total_nodes = 0;
  auto t0 = std::chrono::high_resolution_clock::now();
  for (auto& c : cases) {
    Board b;
    if (!b.set_fen(c.fen)) { std::printf("FAIL parse %s\n", c.name); return 1; }
    uint64_t got = perft(b, c.depth);
    total_nodes += got;
    bool ok = (got == c.expected);
    std::printf("[%s] %-22s: got=%llu exp=%llu\n", ok ? "PASS" : "FAIL", c.name,
                (unsigned long long)got, (unsigned long long)c.expected);
    if (!ok) return 1;
  }
  auto t1 = std::chrono::high_resolution_clock::now();
  double sec = std::chrono::duration<double>(t1 - t0).count();
  std::printf("All Perft PASSED! %.2f M nodes/sec (single thread)\n", total_nodes / 1e6 / sec);

  // Verify Lc0 policy index validity across all legal moves on Kiwipete + promo + black-to-move
  const char* test_fens[] = {
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 b kq - 0 1",
  };
  for (auto fen : test_fens) {
    Board b;
    b.set_fen(fen);
    Move moves[256];
    int n = b.gen_legal(moves);
    bool seen[1858]{};
    for (int i = 0; i < n; ++i) {
      int idx = moves[i].to_lc0_idx(b.stm);
      if (idx < 0 || idx >= 1858 || seen[idx]) {
        std::printf("FAIL lc0 idx: move=%s idx=%d seen=%d\n", moves[i].uci().c_str(), idx, (int)seen[idx]);
        return 1;
      }
      seen[idx] = true;
    }
  }
  std::printf("Lc0 1858 bijective move mapping PASSED!\n");
  return 0;
}
