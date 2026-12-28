// High-throughput wave-batched multi-game MCTS self-play engine for fast Lc0 RL.
// Supports both:
//   Mode 0: KataGo PUCT + Playout Cap Randomization + Forced Playouts + P6 Policy Deblundering
//   Mode 1: Gumbel MCTS (Sequential Halving + FPU-imputed completedQ P3b)
// Exports compact 208-byte PackedBoards, legal move indices, and dense rules-only aux targets.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <omp.h>
#include <string>
#include <sys/mman.h>
#include <type_traits>
#include <vector>

#include "chess.hpp"

namespace fast_rl {

// Hugepage-backed POD vector (eliminates 4KB TLB thrashing on large arenas/caches)
template <typename T>
class PodVec {
  static_assert(std::is_trivially_copyable_v<T>);
  T* data_ = nullptr;
  size_t size_ = 0;
  size_t cap_ = 0;

public:
  PodVec() = default;
  ~PodVec() { std::free(data_); }
  PodVec(const PodVec&) = delete;
  PodVec& operator=(const PodVec&) = delete;

  inline T* data() noexcept { return data_; }
  inline const T* data() const noexcept { return data_; }
  inline size_t size() const noexcept { return size_; }
  inline T& operator[](size_t i) noexcept { return data_[i]; }
  inline const T& operator[](size_t i) const noexcept { return data_[i]; }

  void resize_zero(size_t n) {
    if (n > cap_) {
      size_t bytes = n * sizeof(T);
      T* p = nullptr;
      if (bytes >= (2ULL << 20)) {
        void* vp = nullptr;
        if (posix_memalign(&vp, 2ULL << 20, bytes) == 0 && vp) {
          p = static_cast<T*>(vp);
          madvise(p, bytes, MADV_HUGEPAGE);
        }
      }
      if (!p) {
        p = static_cast<T*>(std::malloc(bytes));
        if (!p) std::abort();
      }
      std::free(data_);
      data_ = p;
      cap_ = n;
    }
    size_ = n;
    if (n > 0) std::memset(data_, 0, n * sizeof(T));
  }
};

static constexpr int MAX_LEGAL = 218;
static constexpr int MAX_POLICY_SPARSE = 64;
static constexpr int MAX_CHILD_Q = 16;
static constexpr int NODE_POOL_CAP = 32768;
static constexpr int MAX_GAME_PLIES = 400;

struct SelfPlayConfig {
  int mode;                 // 0 = PUCT+PCR, 1 = Gumbel MCTS
  int n_fast;               // fast playout cap (e.g. 24)
  int n_full;               // full playout cap (e.g. 128)
  float p_full;             // probability of full search (e.g. 0.25)
  float cpuct;              // PUCT exploration constant (e.g. 1.5)
  float cpuct_root;         // PUCT root constant (e.g. 1.8)
  float fpu_red;            // internal FPU reduction (e.g. 0.25)
  float fpu_red_root;       // root FPU reduction (e.g. 0.10)
  float dir_alpha;          // Dirichlet alpha (e.g. 0.30)
  float dir_eps;            // Dirichlet epsilon on full moves (e.g. 0.25)
  float forced_k;           // KataGo forced playouts k (e.g. 2.0, 0 to disable)
  float p6_blunder_tau;     // P6 policy blunder threshold (e.g. 0.15, <=0 to disable)
  int gumbel_m;             // Gumbel top-m actions (e.g. 16)
  float gumbel_c_visit;     // Gumbel c_visit (e.g. 50.0)
  float gumbel_c_scale;     // Gumbel c_scale (e.g. 1.0)
  float soft_beta;          // Post-hoc SoftTarget beta (e.g. 3.0)
  float deblunder_tau;      // Trajectory ApplyDeblunder threshold (e.g. 0.18)
  float q_blend;            // Target WDL blend: (1-q_blend)*z_td + q_blend*soft_wdl
  float td_lambda;          // TD(lambda) return decay (e.g. 0.90; 1.0 = pure MC)
  float temp_open;          // Move selection temp early (e.g. 1.0)
  int temp_plies;           // Plies of high temp from game start (e.g. 16)
  float temp_late;          // Move selection temp after temp_plies (e.g. 0.15)
  float resign_thresh;      // |Q| threshold for resignation (e.g. 0.96)
  int resign_plies;         // consecutive plies to resign (e.g. 4)
  float resign_disable_p;   // fraction of games with resignation disabled (e.g. 0.10)
  int max_plies;            // max plies before draw adjudication
  int detect_mate_in_1;     // 1 = detect immediate 1-ply checkmate at root (pure rules)
  int tree_reuse;           // 1 = reuse subtree across moves
  int compute_leaf_tac;     // 1 = compute 16 tactical bitboards on internal leaves (in_c==53), 0 = root only!
  int num_threads;          // OpenMP threads
  uint64_t seed;            // base RNG seed
  // Wave 1 opt-in ablations (default 0 / unchanged)
  int deblunder_visit_gate; // 1 = compute ApplyDeblunder best_q only over children with n >= max(3, max_n/4) or best_n_ci
  int soft_min_n;           // minimum child visits to include in soft_wdl softmax (default 1)
  float q_blend_swing_thresh; // >0: override q_blend to q_blend_swing_val when |z_wl - soft_wl| > thresh
  float q_blend_swing_val;  // override q_blend value on large tactical swings (default 0.10)
  int gumbel_backweight;    // 1 = allocate 15%/20%/25%/40% halving budget across stages instead of uniform
  // Phase B opt-in levers (default 1.0f / 0 -> bit-identical)
  float gumbel_tau;         // Gumbel regularized policy temperature (default 1.0f; >1.0 softens prior)
  int gumbel_fresh_max_n;   // 1 = count fresh visits since init_gumbel_root for halving & max_n (default 0)
};

// Exported training sample (compact fixed-size struct for zero-copy numpy view)
struct alignas(8) TrainSample {
  PackedBoard board;                      // 208 bytes
  uint16_t pol_idx[MAX_POLICY_SPARSE];    // 128 bytes: Lc0 move indices [0..1857]
  float    pol_prob[MAX_POLICY_SPARSE];   // 256 bytes: target probabilities
  uint16_t pol_count;                     // number of sparse policy entries
  uint8_t  has_policy;                    // 1 if full-search policy target, 0 if fast
  uint8_t  piece_bucket;                  // 0=end(<=8), 1=mid(9..22), 2=open(>=23)
  float    wdl_target[3];                 // 12 bytes: blended (W, D, L)
  float    soft_wdl[3];                   // 12 bytes: post-hoc SoftTarget (W, D, L)
  float    z_wdl[3];                      // 12 bytes: deblundered game outcome (W, D, L)
  float    mlh;                           // 4 bytes: remaining plies / 100.0
  uint8_t  future_board[64];              // 64 bytes: occupancy +6 plies ahead in STM POV
  uint16_t child_q_idx[MAX_CHILD_Q];      // 32 bytes: visited child Lc0 move indices
  float    child_q_val[MAX_CHILD_Q];      // 64 bytes: visited child Q_a from parent POV
  float    child_q_wt[MAX_CHILD_Q];       // 64 bytes: weight sqrt(N_a)
  uint8_t  child_q_count;                 // number of visited children recorded
  uint8_t  has_opp_move;                  // 1 if opponent reply move recorded
  uint16_t opp_move_flat;                 // 0..4095 (fr_pov*64 + to_pov) of opponent's reply on ply t+1
  uint64_t tac2[6];                       // 48 bytes: 6 pure-rules tactical bitboards in STM POV
  uint8_t  future_board_2[64];            // 64 bytes: occupancy +2 plies ahead in STM POV (0=empty, 1..6=ours, 7..12=theirs)
  uint8_t  has_fut2;                      // 1 if t + 2 < T, else 0
  uint8_t  has_pv2_move;                  // 1 if t + 2 < T, else 0
  uint16_t pv2_move_flat;                 // 0..4095 (fr_pov*64 + to_pov) of own played move at ply t+2 in ply t's STM POV
  uint8_t  has_opp3_move;                 // 1 if t + 3 < T, else 0
  uint8_t  pad_opp3;                      // explicit 2-byte alignment pad for opp3_move_flat
  uint16_t opp3_move_flat;                // 0..4095 (fr_pov*64 + to_pov) of opponent's reply at ply t+3 in ply t's STM POV
  uint8_t  st4_wdl_q[3];                  // quantized [0..255] +4-ply tactical WDL in ply t's STM POV
  uint8_t  st20_wdl_q[3];                 // quantized [0..255] +20-ply strategic WDL in ply t's STM POV
  uint8_t  val_weight_q;                  // quantized [0..255] per-ply value loss weight (255=1.0, 0=masked)
  uint8_t  pad0;
};
static_assert(sizeof(TrainSample) == 1120, "TrainSample size must be 1120 bytes");
static_assert(offsetof(TrainSample, pv2_move_flat) == offsetof(TrainSample, has_fut2) + 2, "TrainSample pv2_move_flat alignment");
static_assert(offsetof(TrainSample, opp3_move_flat) == offsetof(TrainSample, has_fut2) + 6, "TrainSample opp3_move_flat alignment");
static_assert(offsetof(TrainSample, st4_wdl_q) == offsetof(TrainSample, has_fut2) + 8, "TrainSample st4_wdl_q alignment");
static_assert(offsetof(TrainSample, st20_wdl_q) == offsetof(TrainSample, has_fut2) + 11, "TrainSample st20_wdl_q alignment");

struct alignas(8) SelfPlayStats {
  uint64_t total_evals;
  uint64_t total_moves;
  uint64_t total_games;
  uint64_t games_win;      // decisive (W or B win)
  uint64_t games_draw;
  uint64_t games_resign;
  uint64_t games_maxply;
  uint64_t games_mate;
  uint64_t total_plies;
  uint64_t full_moves;
  uint64_t samples_pushed;
  uint64_t samples_dropped;
  uint64_t games_draw_rep;
  uint64_t games_draw_50;
  uint64_t games_draw_insuf;
  uint64_t games_draw_stale;
  uint64_t games_fork;
  uint64_t games_alt_fork;
  uint64_t resign_cal_trig;
  uint64_t resign_cal_false;
  uint64_t cache_hits;
  uint64_t kl_count;
  double   kl_pi_p_sum;
  double   q_shift_sum;
  double   pol_ent_sum;
};

// Fast xoshiro256** RNG
struct Rng {
  uint64_t s[4];
  void seed(uint64_t x) {
    for (int i = 0; i < 4; ++i) {
      x += 0x9E3779B97F4A7C15ULL;
      uint64_t z = x;
      z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
      z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
      s[i] = z ^ (z >> 31);
    }
  }
  static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
  inline uint64_t next() {
    uint64_t res = rotl(s[1] * 5, 7) * 9;
    uint64_t t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
    s[2] ^= t; s[3] = rotl(s[3], 45);
    return res;
  }
  inline float uniform() { return (next() >> 40) * (1.0f / 16777216.0f); }
  inline float normal() {
    float u1 = std::max(uniform(), 1e-7f);
    float u2 = uniform();
    return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853f * u2);
  }
  // Marsaglia-Tsang Gamma(alpha, 1)
  float gamma(float alpha) {
    if (alpha < 1.0f) {
      float u = std::max(uniform(), 1e-7f);
      return gamma(alpha + 1.0f) * std::pow(u, 1.0f / alpha);
    }
    float d = alpha - 1.0f / 3.0f;
    float c = 1.0f / std::sqrt(9.0f * d);
    while (true) {
      float x = normal();
      float v = 1.0f + c * x;
      if (v <= 0.0f) continue;
      v = v * v * v;
      float u = uniform();
      if (u < 1.0f - 0.0331f * x * x * x * x) return d * v;
      if (std::log(std::max(u, 1e-7f)) < 0.5f * x * x + d * (1.0f - v + std::log(v))) return d * v;
    }
  }
  inline float gumbel() {
    float u = std::clamp(uniform(), 1e-7f, 1.0f - 1e-7f);
    return -std::log(-std::log(u));
  }
};

struct MNode {
  uint32_t first_child;
  uint16_t num_children;
  uint16_t move_data;
  int16_t  lc0_idx;
  int8_t   term_state; // 0=open, -1=loss_for_stm(mate), 2=draw, 1=win_for_stm
  uint8_t  expanded;
  uint8_t  mate_ply;   // plies to proven mate
  uint8_t  _pad[3];
  float    prior;
  uint32_t visits;
  float    wl_sum;
  float    d_sum;
  float    q_leaf;
};

struct PlyRecord {
  PackedBoard board;
  Board raw_board; // for future-board extraction
  Color stm;
  uint8_t piece_bucket;
  uint8_t has_policy;
  uint16_t pol_count;
  uint16_t pol_idx[MAX_POLICY_SPARSE];
  float    pol_prob[MAX_POLICY_SPARSE];
  float    soft_wdl[3];
  float    best_q;
  float    played_q;
  uint8_t  child_q_count;
  uint16_t child_q_idx[MAX_CHILD_Q];
  float    child_q_val[MAX_CHILD_Q];
  float    child_q_wt[MAX_CHILD_Q];
  uint16_t played_move_data;
};

struct SavedPos {
  Board board;
  Board prev_board;
  bool has_prev = false;
  float z_wdl[3]{};
  float st_wdl[3]{};
  uint8_t st4_wdl_q[3]{};
  uint8_t st20_wdl_q[3]{};
  float mlh = 0.5f;
  uint8_t future_board[64]{};
  uint8_t future_board_2[64]{};
  uint64_t tac2[6]{};
  uint8_t has_fut2 = 0;
  uint16_t opp_move_flat = 0;
  uint8_t has_opp_move = 0;
  uint16_t pv2_move_flat = 0;
  uint8_t has_pv2_move = 0;
  uint16_t opp3_move_flat = 0;
  uint8_t has_opp3_move = 0;
  uint8_t piece_bucket = 1;
};

// Pure-rules exact >=1 and >=2 piece-attack bitboards (ZERO piece values / SEE / handcrafted eval!)
static inline void compute_atk_ge12(const Board& b, Color c, uint64_t& ge1, uint64_t& ge2) {
  const auto& t = T();
  ge1 = 0ULL;
  ge2 = 0ULL;
  auto add_att = [&](uint64_t att) {
    ge2 |= (ge1 & att);
    ge1 |= att;
  };
  uint64_t p = b.pc[c][PAWN];
  if (c == WHITE) {
    add_att((p & ~0x0101010101010101ULL) << 7);
    add_att((p & ~0x8080808080808080ULL) << 9);
  } else {
    add_att((p & ~0x0101010101010101ULL) >> 9);
    add_att((p & ~0x8080808080808080ULL) >> 7);
  }
  uint64_t bb = b.pc[c][KNIGHT];
  while (bb) { int s = std::countr_zero(bb); bb &= bb - 1; add_att(t.knight_att[s]); }
  bb = b.pc[c][BISHOP];
  while (bb) { int s = std::countr_zero(bb); bb &= bb - 1; add_att(t.bishop_att(s, b.all_occ)); }
  bb = b.pc[c][ROOK];
  while (bb) { int s = std::countr_zero(bb); bb &= bb - 1; add_att(t.rook_att(s, b.all_occ)); }
  bb = b.pc[c][QUEEN];
  while (bb) { int s = std::countr_zero(bb); bb &= bb - 1; add_att(t.queen_att(s, b.all_occ)); }
  if (b.pc[c][KING]) {
    int ksq = std::countr_zero(b.pc[c][KING]);
    add_att(t.king_att[ksq]);
  }
}

// 6 pure-rules tactical planes in STM POV:
// 0: stm_atk_ge1, 1: stm_atk_ge2, 2: opp_atk_ge1, 3: opp_atk_ge2, 4: stm_hanging, 5: opp_hanging
static inline void compute_tac2_pov(const Board& b, uint64_t out[6]) {
  const Color us = b.stm;
  const Color them = static_cast<Color>(us ^ 1);
  uint64_t us_ge1 = 0, us_ge2 = 0, th_ge1 = 0, th_ge2 = 0;
  compute_atk_ge12(b, us, us_ge1, us_ge2);
  compute_atk_ge12(b, them, th_ge1, th_ge2);
  uint64_t us_nonk = b.occ[us] & ~b.pc[us][KING];
  uint64_t th_nonk = b.occ[them] & ~b.pc[them][KING];
  uint64_t stm_hanging = us_nonk & th_ge1 & ~us_ge1;
  uint64_t opp_hanging = th_nonk & us_ge1 & ~th_ge1;
  const bool flip = (us == BLACK);
  out[0] = flip ? flip_vertical(us_ge1)      : us_ge1;
  out[1] = flip ? flip_vertical(us_ge2)      : us_ge2;
  out[2] = flip ? flip_vertical(th_ge1)      : th_ge1;
  out[3] = flip ? flip_vertical(th_ge2)      : th_ge2;
  out[4] = flip ? flip_vertical(stm_hanging) : stm_hanging;
  out[5] = flip ? flip_vertical(opp_hanging) : opp_hanging;
}

struct AltForkPos {
  Board board;
  Board prev_board;
};

struct GameSlot {
  // Re-evaluation / buffer-fork state
  bool want_reeval = false;
  bool in_reeval = false;
  SavedPos reeval_src{};

  Board root_board;
  Board prev_board;
  bool has_prev = false;
  uint64_t hash_hist[MAX_GAME_PLIES + 64]{};
  int hist_len = 0;
  uint64_t hist_bloom[4]{};
  bool hist_has_dup = false;

  MNode* pool = nullptr;
  uint32_t root_idx = 0;
  uint32_t pool_used = 0;
  std::vector<MNode> compact_tmp;
  std::vector<uint32_t> compact_q;

  // Move search state
  bool move_active = false;
  bool is_full = false;
  int move_budget = 0;
  int sims_done = 0;
  bool root_noise_applied = false;
  int resign_streak = 0;
  int resign_side = 0; // +1 white winning, -1 black winning
  int cal_resign_side = 0; // first side triggering resign threshold on disable_resign calibration games
  int draw_adj_streak = 0;
  bool cal_draw_trig = false;
  bool disable_resign = false;
  bool is_forked = false;
  bool is_alt_fork = false;
  uint8_t start_bucket = 2;

  // Gumbel root state
  float gumbel_noise[MAX_LEGAL]{};
  float root_log_prior[MAX_LEGAL]{};
  uint32_t gumbel_init_visits[MAX_LEGAL]{};
  int gumbel_cands[MAX_LEGAL]{};
  int gumbel_num_cands = 0;
  int gumbel_phase = 0;
  int gumbel_total_phases = 1;
  int gumbel_phase_visits = 0;
  int gumbel_cand_cursor = 0;
  bool gumbel_init = false;

  // Current pending leaf traversal
  bool waiting_nn = false;
  uint32_t path[128]{};
  int path_len = 0;
  Board leaf_board;
  Board leaf_prev;
  bool leaf_has_prev = false;
  uint8_t leaf_r0 = 0;
  uint8_t leaf_r1 = 0;
  Move leaf_moves[MAX_LEGAL]{};
  uint16_t leaf_lc0[MAX_LEGAL]{};
  int leaf_num_moves = 0;

  // Game trajectory
  std::vector<PlyRecord> traj;
  Rng rng;

  GameSlot() {
    traj.reserve(MAX_GAME_PLIES);
  }

  inline void reset_hist(uint64_t h) {
    hist_len = 1;
    hash_hist[0] = h;
    hist_bloom[0] = hist_bloom[1] = hist_bloom[2] = hist_bloom[3] = 0ULL;
    hist_bloom[(h >> 6) & 3] |= (1ULL << (h & 63));
    hist_has_dup = false;
  }

  inline void push_hist(uint64_t h) {
    if (hist_len < MAX_GAME_PLIES + 60) {
      uint64_t bit = 1ULL << (h & 63);
      uint64_t& word = hist_bloom[(h >> 6) & 3];
      if (!hist_has_dup && (word & bit)) {
        for (int i = hist_len - 1; i >= 0; --i) {
          if (hash_hist[i] == h) { hist_has_dup = true; break; }
        }
      }
      word |= bit;
      hash_hist[hist_len++] = h;
    }
  }

  void clear_tree() {
    pool_used = 1;
    root_idx = 0;
    std::memset(&pool[0], 0, sizeof(MNode));
    root_noise_applied = false;
    gumbel_init = false;
  }

  inline int count_reps(uint64_t h, const uint64_t* tree_hashes, int tree_len) const {
    int c = 0;
    if (hist_bloom[(h >> 6) & 3] & (1ULL << (h & 63))) {
      for (int i = hist_len - 1; i >= 0; --i) {
        if (hash_hist[i] == h) ++c;
      }
    }
    for (int i = 0; i < tree_len; ++i) {
      if (tree_hashes[i] == h) ++c;
    }
    return c;
  }

  // Compact surviving subtree rooted at new_root whenever pool_used > 8192
  void reroot_compact(uint32_t new_root) {
    if (new_root == 0 || !pool[new_root].expanded || pool[new_root].term_state != 0 || pool[new_root].visits < 2) {
      clear_tree();
      return;
    }
    if (pool_used > 8192) {
      // Compact via BFS keeping ONLY visited nodes (plus direct children of visited nodes)
      compact_tmp.clear();
      compact_q.clear();
      if (compact_tmp.capacity() < 2048) compact_tmp.reserve(2048);
      if (compact_q.capacity() < 2048) compact_q.reserve(2048);
      compact_tmp.push_back(pool[new_root]);
      compact_tmp[0].first_child = 0;
      compact_tmp[0].expanded = 0;
      compact_tmp[0].num_children = 0;
      compact_q.push_back(new_root);
      size_t head = 0;
      while (head < compact_q.size()) {
        uint32_t old_u = compact_q[head];
        uint32_t new_u = static_cast<uint32_t>(head);
        ++head;
        const MNode& old_nd = pool[old_u];
        uint32_t fc = old_nd.first_child;
        uint16_t nc = old_nd.num_children;
        // Only expand children if this node was actually visited (>=2 or is root) and space permits
        if (old_nd.expanded && fc && nc && (new_u == 0 || old_nd.visits >= 2) &&
            compact_tmp.size() + nc < 8192) {
          compact_tmp[new_u].first_child = static_cast<uint32_t>(compact_tmp.size());
          compact_tmp[new_u].num_children = nc;
          compact_tmp[new_u].expanded = 1;
          for (uint16_t i = 0; i < nc; ++i) {
            MNode ch = pool[fc + i];
            ch.first_child = 0;
            ch.expanded = 0;
            ch.num_children = 0;
            compact_tmp.push_back(ch);
            compact_q.push_back(fc + i);
          }
        }
      }
      std::memcpy(pool, compact_tmp.data(), compact_tmp.size() * sizeof(MNode));
      pool_used = static_cast<uint32_t>(compact_tmp.size());
      root_idx = 0;
      root_noise_applied = false;
      gumbel_init = false;
      return;
    }
    // Fast O(1) lazy reroot when pool has plenty of headroom
    root_idx = new_root;
    root_noise_applied = false;
    gumbel_init = false;
  }
};

struct Engine {
  SelfPlayConfig cfg;
  std::vector<GameSlot> games;
  PodVec<MNode> pool_arena;

  // Curriculum FEN pools (strictly grouped by board piece_count — ZERO metadata!)
  std::vector<std::string> fens_end;  // <= 8 pieces
  std::vector<std::string> fens_mid;  // 9..22 pieces
  std::vector<std::string> fens_open; // >= 23 pieces
  float p_end = 0.0f, p_mid = 0.0f, p_open = 0.0f, p_start = 1.0f;

  // Sample output ring buffer (lock-free-ish batch append after OpenMP)
  PodVec<TrainSample> sample_queue;
  size_t sample_cap = 262144;
  size_t sq_head = 0, sq_tail = 0, sq_count = 0;
  std::vector<std::vector<TrainSample>> thread_samples;

  // Sharp position ring pools for Buffer-Forked Self-Play & Selective Deep Root Re-Evaluation
  static constexpr size_t SAVED_CAP = 65536;
  static constexpr size_t ALT_CAP = 32768;
  PodVec<SavedPos> saved_pool;
  size_t saved_write = 0, saved_size = 0;
  PodVec<AltForkPos> alt_pool;
  size_t alt_write = 0, alt_size = 0;
  std::vector<std::vector<SavedPos>> thread_saved;
  std::vector<std::vector<AltForkPos>> thread_alt;

  float fork_p = 0.0f;
  float alt_fork_p = 0.0f;
  float reeval_frac = 0.0f;
  int   reeval_sims = 96;
  float reeval_q_blend = 0.55f;

  // Per-bank lock-free Zobrist NNCache (read in step_select, written sequentially in step_backprop!)
  static constexpr size_t SP_CACHE_BITS = 18; // 262,144 entries (~70 MB)
  static constexpr size_t SP_CACHE_SIZE = 1ULL << SP_CACHE_BITS;
  static constexpr size_t SP_CACHE_MASK = SP_CACHE_SIZE - 1;
  struct SpCacheEntry {
    uint64_t hash = 0;
    uint32_t gen = 0;
    float wl = 0.0f;
    float d = 0.0f;
    uint16_t num_legal = 0;
    uint16_t q_probs[128]{};
  };
  PodVec<SpCacheEntry> nn_cache;
  uint32_t cache_gen = 1;

  // Pre-allocated wave scratch & reciprocal LUTs
  std::vector<uint8_t> needs_buf;
  std::vector<SelfPlayStats> thread_stats_buf;
  float inv_1p[1024]{};
  float inv_n[1024]{};

  // Bank over-provisioning cap (0 = unlimited G)
  int max_batch = 0;
  int select_cursor = 0;

  // Opt-in per-game value-overfitting de-correlation & calibrated draw adjudication (default OFF)
  int val_stride = 0;
  float val_game_norm_c = 0.0f;
  int val_info_weight = 0;
  float draw_adj_d = 0.0f;
  float draw_adj_q = 0.05f;
  int draw_adj_plies = 10;
  int draw_adj_min_ply = 70;
  struct DrawAdjCounters { uint64_t adj_games = 0, cal_trig = 0, cal_false = 0; };
  std::vector<DrawAdjCounters> thread_draw_adj;
  DrawAdjCounters draw_adj_stats{};

  // Stats
  SelfPlayStats stats{};

  Engine(int num_games, const SelfPlayConfig& c) : cfg(c), games(num_games) {
    T(); // force table init single-threaded
    int nt = std::max(1, cfg.num_threads);
    omp_set_num_threads(nt);
    for (int i = 0; i < 1024; ++i) {
      inv_1p[i] = 1.0f / (1.0f + (float)i);
      inv_n[i] = (i > 0) ? (1.0f / (float)i) : 0.0f;
    }
    pool_arena.resize_zero((size_t)num_games * NODE_POOL_CAP);
    thread_samples.resize(nt);
    thread_saved.resize(nt);
    thread_alt.resize(nt);
    needs_buf.resize(num_games, 0);
    thread_stats_buf.resize(nt);
    thread_draw_adj.resize(nt);
    sample_queue.resize_zero(sample_cap);
    saved_pool.resize_zero(SAVED_CAP);
    alt_pool.resize_zero(ALT_CAP);
    nn_cache.resize_zero(SP_CACHE_SIZE);
    for (int i = 0; i < num_games; ++i) {
      games[i].pool = pool_arena.data() + (size_t)i * NODE_POOL_CAP;
      games[i].rng.seed(cfg.seed ^ (uint64_t(i + 1) * 0x9E3779B97F4A7C15ULL));
      reset_game(games[i]);
    }
  }

  void clear_cache() {
    ++cache_gen;
    if (cache_gen == 0) {
      for (size_t i = 0; i < nn_cache.size(); ++i) nn_cache[i].gen = 0;
      cache_gen = 1;
    }
  }

  void set_max_batch(int max_b) {
    max_batch = (max_b > 0) ? max_b : 0;
    select_cursor = 0;
  }

  void set_val_weighting(int stride, float game_norm_c, int info_w) {
    val_stride = std::max(0, stride);
    val_game_norm_c = std::max(0.0f, game_norm_c);
    val_info_weight = info_w ? 1 : 0;
  }

  void set_draw_adj(float d_thresh, float q_thresh, int plies, int min_ply) {
    draw_adj_d = std::clamp(d_thresh, 0.0f, 1.0f);
    draw_adj_q = std::clamp(q_thresh, 0.0f, 1.0f);
    draw_adj_plies = std::max(1, plies);
    draw_adj_min_ply = std::max(0, min_ply);
  }

  void load_fens(const char* path) {
    fens_end.clear(); fens_mid.clear(); fens_open.clear();
    std::ifstream ifs(path);
    if (!ifs) return;
    std::string line;
    Board b;
    Move tmp[MAX_LEGAL];
    while (std::getline(ifs, line)) {
      if (line.empty() || line[0] == '#') continue;
      if (!b.set_fen(line)) continue;
      // Validate non-terminal & opponent not in check
      if (b.in_check(static_cast<Color>(b.stm ^ 1))) continue;
      if (b.is_insufficient_material()) continue;
      if (b.gen_legal(tmp) == 0) continue;
      int pc = b.piece_count();
      if (pc <= 8) fens_end.push_back(line);
      else if (pc <= 22) fens_mid.push_back(line);
      else fens_open.push_back(line);
    }
  }

  void set_reeval(float fp, float rf, int rsims, float rqb, float afp) {
    fork_p = std::clamp(fp, 0.0f, 0.90f);
    reeval_frac = std::clamp(rf, 0.0f, 1.0f);
    reeval_sims = std::max(8, rsims);
    reeval_q_blend = std::clamp(rqb, 0.0f, 1.0f);
    alt_fork_p = std::clamp(afp, 0.0f, 1.0f);
    int G = (int)games.size();
    int n_re = std::clamp((int)(G * reeval_frac + 0.5f), 0, G);
    for (int i = 0; i < G; ++i) {
      games[i].want_reeval = (i >= G - n_re);
    }
  }

  void reset_game(GameSlot& g) {
    g.in_reeval = false;
    g.is_forked = false;
    g.is_alt_fork = false;
    g.cal_resign_side = 0;
    g.draw_adj_streak = 0;
    g.cal_draw_trig = false;
    if (g.want_reeval && saved_size >= 2048) {
      const SavedPos& sp = saved_pool[g.rng.next() % saved_size];
      g.in_reeval = true;
      g.reeval_src = sp;
      g.root_board = sp.board;
      g.prev_board = sp.prev_board;
      g.has_prev = sp.has_prev;
      g.reset_hist(g.root_board.hash);
      g.clear_tree();
      g.move_active = false;
      g.waiting_nn = false;
      g.resign_streak = 0;
      g.resign_side = 0;
      g.disable_resign = true;
      g.start_bucket = sp.piece_bucket;
      g.traj.clear();
      return;
    }

    if (fork_p > 0.0f && saved_size >= 2048 && g.rng.uniform() < fork_p) {
      g.is_forked = true;
      if (alt_fork_p > 0.0f && alt_size >= 1024 && g.rng.uniform() < alt_fork_p) {
        const AltForkPos& ap = alt_pool[g.rng.next() % alt_size];
        g.root_board = ap.board;
        g.prev_board = ap.prev_board;
        g.has_prev = true;
        g.is_alt_fork = true;
      } else {
        const SavedPos& sp = saved_pool[g.rng.next() % saved_size];
        g.root_board = sp.board;
        g.prev_board = sp.prev_board;
        g.has_prev = sp.has_prev;
      }
      g.reset_hist(g.root_board.hash);
      g.clear_tree();
      g.move_active = false;
      g.waiting_nn = false;
      g.resign_streak = 0;
      g.resign_side = 0;
      g.disable_resign = (g.rng.uniform() < cfg.resign_disable_p);
      g.start_bucket = 1;
      g.traj.clear();
      return;
    }

    float r = g.rng.uniform();
    const std::string* chosen = nullptr;
    uint8_t bkt = 2;
    if (r < p_end && !fens_end.empty()) {
      chosen = &fens_end[g.rng.next() % fens_end.size()];
      bkt = 0;
    } else if (r < p_end + p_mid && !fens_mid.empty()) {
      chosen = &fens_mid[g.rng.next() % fens_mid.size()];
      bkt = 1;
    } else if (r < p_end + p_mid + p_open && !fens_open.empty()) {
      chosen = &fens_open[g.rng.next() % fens_open.size()];
      bkt = 2;
    }
    if (chosen) g.root_board.set_fen(*chosen);
    else g.root_board.set_startpos();

    g.has_prev = false;
    g.reset_hist(g.root_board.hash);
    g.clear_tree();
    g.move_active = false;
    g.waiting_nn = false;
    g.resign_streak = 0;
    g.resign_side = 0;
    g.disable_resign = (g.rng.uniform() < cfg.resign_disable_p);
    g.start_bucket = bkt;
    g.traj.clear();
  }

  void start_move(GameSlot& g) {
    g.move_active = true;
    if (g.in_reeval) {
      g.is_full = true;
      g.move_budget = reeval_sims;
    } else {
      g.is_full = (g.rng.uniform() < cfg.p_full);
      g.move_budget = g.is_full ? cfg.n_full : cfg.n_fast;
    }
    g.sims_done = 0;
    g.root_noise_applied = false;
    g.gumbel_init = false;
  }

  // Apply Dirichlet noise to root children (PUCT mode, full searches only)
  void apply_root_noise(GameSlot& g) {
    MNode& root = g.pool[g.root_idx];
    if (!root.expanded || root.num_children <= 1 || g.root_noise_applied) return;
    g.root_noise_applied = true;
    if (cfg.mode != 0 || !g.is_full || cfg.dir_eps <= 0.0f) return;
    int nc = root.num_children;
    float noise[MAX_LEGAL];
    float sum = 0.0f;
    for (int i = 0; i < nc; ++i) {
      noise[i] = g.rng.gamma(cfg.dir_alpha);
      sum += noise[i];
    }
    if (sum <= 1e-12f) return;
    float inv = 1.0f / sum;
    float eps = cfg.dir_eps;
    for (int i = 0; i < nc; ++i) {
      MNode& ch = g.pool[root.first_child + i];
      ch.prior = (1.0f - eps) * ch.prior + eps * (noise[i] * inv);
    }
  }

  inline int gumbel_phase_delta(int rem_budget, int phase, int total_phases, int m) const {
    if (m <= 1) return std::max(1, rem_budget);
    if (cfg.gumbel_backweight == 0) {
      int rem_phases = std::max(1, (int)std::ceil(std::log2((float)std::max(2, m))));
      return std::max(1, rem_budget / (rem_phases * m));
    }
    static constexpr float W1[1] = {1.0f};
    static constexpr float W2[2] = {0.35f, 0.65f};
    static constexpr float W3[3] = {0.20f, 0.30f, 0.50f};
    static constexpr float W4[4] = {0.15f, 0.20f, 0.25f, 0.40f};
    int tp = std::max(1, total_phases);
    int ph = std::clamp(phase, 0, tp - 1);
    float w_cur = 1.0f;
    float w_rem = 1.0f;
    if (tp <= 4) {
      const float* w = (tp == 1) ? W1 : (tp == 2 ? W2 : (tp == 3 ? W3 : W4));
      w_cur = w[ph];
      w_rem = 0.0f;
      for (int j = ph; j < tp; ++j) w_rem += w[j];
    } else {
      w_cur = (float)(ph + 1);
      w_rem = 0.0f;
      for (int j = ph; j < tp; ++j) w_rem += (float)(j + 1);
    }
    float frac = (w_rem > 0.0f) ? (w_cur / w_rem) : 1.0f;
    int phase_sims = (int)std::lround((float)rem_budget * frac);
    return std::max(1, phase_sims / m);
  }

  // Initialize Gumbel Sequential Halving at expanded root
  void init_gumbel_root(GameSlot& g) {
    MNode& root = g.pool[g.root_idx];
    if (!root.expanded || g.gumbel_init) return;
    g.gumbel_init = true;
    int nc = root.num_children;
    if (nc == 0) return;

    struct Cand { int idx; float score; };
    Cand arr[MAX_LEGAL];
    for (int i = 0; i < nc; ++i) {
      const MNode& ch = g.pool[root.first_child + i];
      g.gumbel_init_visits[i] = ch.visits;
      float p = std::max(ch.prior, 1e-7f);
      float lp = std::log(p);
      g.root_log_prior[i] = lp;
      // Zero exploration noise on fast playouts (exact KataGo PCR principle!)
      float gn = g.is_full ? g.rng.gumbel() : 0.0f;
      g.gumbel_noise[i] = gn;
      arr[i] = {i, lp + gn};
    }
    int target_m = cfg.gumbel_m;
    if (g.move_budget >= 64) target_m = std::max(target_m, 16);
    int m = std::min(nc, std::max(2, target_m));
    if (!g.is_full) m = std::min(nc, std::max(2, std::min(6, g.move_budget / 2)));
    std::partial_sort(arr, arr + m, arr + nc,
                      [](const Cand& a, const Cand& b) { return a.score > b.score; });
    g.gumbel_num_cands = m;
    for (int i = 0; i < m; ++i) g.gumbel_cands[i] = arr[i].idx;
    g.gumbel_phase = 0;
    g.gumbel_cand_cursor = 0;
    int num_phases = std::max(1, (int)std::ceil(std::log2((float)m)));
    g.gumbel_total_phases = num_phases;
    g.gumbel_phase_visits = gumbel_phase_delta(g.move_budget, 0, num_phases, m);
  }

  inline float gumbel_sigma(float q, uint32_t max_n) const {
    return (cfg.gumbel_c_visit + (float)max_n) * cfg.gumbel_c_scale * q;
  }

  // Pick next root child under Gumbel Sequential Halving
  int select_gumbel_root_child(GameSlot& g) {
    MNode& root = g.pool[g.root_idx];
    if (!g.gumbel_init) init_gumbel_root(g);
    int m = g.gumbel_num_cands;
    if (m <= 1) return g.gumbel_cands[0];

    auto fresh_v = [&](int ci) -> uint32_t {
      uint32_t v = g.pool[root.first_child + ci].visits;
      if (cfg.gumbel_fresh_max_n == 0) return v;
      uint32_t iv = g.gumbel_init_visits[ci];
      return (v > iv) ? (v - iv) : 0u;
    };

    // Check if current halving phase is complete
    bool all_done = true;
    int target_v = g.gumbel_phase_visits;
    for (int i = 0; i < m; ++i) {
      int ci = g.gumbel_cands[i];
      if ((int)fresh_v(ci) < target_v) {
        all_done = false;
        break;
      }
    }
    if (all_done && m > 1) {
      // Halve active candidates by g_a + log_p_a + sigma(Q_a)
      uint32_t max_n = 1;
      for (int i = 0; i < m; ++i) {
        max_n = std::max(max_n, fresh_v(g.gumbel_cands[i]));
      }
      float parent_q = root.visits > 0 ? (root.wl_sum / root.visits) : 0.0f;
      struct Scored { int ci; float s; };
      Scored sc[MAX_LEGAL];
      for (int i = 0; i < m; ++i) {
        int ci = g.gumbel_cands[i];
        const MNode& ch = g.pool[root.first_child + ci];
        float q = ch.visits > 0 ? (-ch.wl_sum / ch.visits) : (parent_q - 0.25f);
        sc[i] = {ci, g.gumbel_noise[ci] + g.root_log_prior[ci] + gumbel_sigma(q, max_n)};
      }
      int new_m = (m > 2) ? (m + 1) / 2 : 1;
      std::partial_sort(sc, sc + new_m, sc + m,
                        [](const Scored& a, const Scored& b) { return a.s > b.s; });
      for (int i = 0; i < new_m; ++i) g.gumbel_cands[i] = sc[i].ci;
      g.gumbel_num_cands = new_m;
      ++g.gumbel_phase;
      int rem_budget = std::max(1, g.move_budget - g.sims_done);
      g.gumbel_phase_visits = target_v + gumbel_phase_delta(rem_budget, g.gumbel_phase, g.gumbel_total_phases, new_m);
      m = new_m;
    }

    // Round-robin over candidates below target_v
    for (int k = 0; k < m; ++k) {
      int pos = (g.gumbel_cand_cursor + k) % m;
      int ci = g.gumbel_cands[pos];
      if ((int)fresh_v(ci) < g.gumbel_phase_visits) {
        g.gumbel_cand_cursor = (pos + 1) % m;
        return ci;
      }
    }
    int ci = g.gumbel_cands[g.gumbel_cand_cursor % m];
    g.gumbel_cand_cursor = (g.gumbel_cand_cursor + 1) % m;
    return ci;
  }

  // Standard PUCT child selection (with optional KataGo forced playouts at root)
  int select_puct_child(GameSlot& g, uint32_t u_idx, bool is_root) {
    const MNode& u = g.pool[u_idx];
    uint32_t fc = u.first_child;
    int nc = u.num_children;
    float total_n = (float)std::max<uint32_t>(1, u.visits);
    float sqrt_n = std::sqrt(total_n);
    float c = is_root ? cfg.cpuct_root : cfg.cpuct;

    // Compute visited policy mass for FPU
    float visited_p = 0.0f;
    for (int i = 0; i < nc; ++i) {
      if (g.pool[fc + i].visits > 0) visited_p += g.pool[fc + i].prior;
    }
    float parent_q = u.visits > 0 ? (u.wl_sum / u.visits) : 0.0f;
    float fpu_r = is_root ? cfg.fpu_red_root : cfg.fpu_red;
    float fpu = parent_q - fpu_r * std::sqrt(visited_p);

    // KataGo forced playouts at root on full searches
    bool do_forced = is_root && g.is_full && (cfg.mode == 0) && (cfg.forced_k > 0.0f) && (u.visits >= 2);
    if (do_forced) {
      int best_f = -1;
      float best_p = -1.0f;
      for (int i = 0; i < nc; ++i) {
        const MNode& ch = g.pool[fc + i];
        if (ch.visits > 0) {
          float n_forced = std::sqrt(cfg.forced_k * ch.prior * total_n);
          if ((float)ch.visits < n_forced && ch.prior > best_p) {
            best_p = ch.prior;
            best_f = i;
          }
        }
      }
      if (best_f >= 0) return best_f;
    }

    int best_i = 0;
    float best_s = -1e9f;
    float c_sqrt_n = c * sqrt_n;
    const MNode* __restrict children = g.pool + fc;
    for (int i = 0; i < nc; ++i) {
      const MNode& ch = children[i];
      uint32_t v = ch.visits;
      float q;
      if (__builtin_expect(ch.term_state == 0, 1)) {
        if (v > 0) {
          float inv_v = (v < 1024u) ? inv_n[v] : (1.0f / (float)v);
          q = -ch.wl_sum * inv_v;
        } else {
          q = fpu;
        }
      } else if (ch.term_state == -1) {
        q = 1.50f - 0.002f * (float)ch.mate_ply;
      } else if (ch.term_state == 1) {
        q = -1.50f + 0.001f * (float)ch.mate_ply;
      } else {
        q = (v > 0) ? (-ch.wl_sum * ((v < 1024u) ? inv_n[v] : (1.0f / (float)v))) : fpu;
      }
      float inv_d = (v < 1024u) ? inv_1p[v] : (1.0f / (1.0f + (float)v));
      float s = q + c_sqrt_n * ch.prior * inv_d;
      if (s > best_s) {
        best_s = s;
        best_i = i;
      }
    }
    return best_i;
  }

  void backprop_path(GameSlot& g, float leaf_wl, float leaf_d) {
    float v = leaf_wl;
    float d = leaf_d;
    for (int k = g.path_len - 1; k >= 0; --k) {
      MNode& nd = g.pool[g.path[k]];
      // Exact MCTS Proven Win/Loss Solver propagation up the self-play tree
      if (k < g.path_len - 1 && nd.expanded && nd.num_children > 0) {
        const MNode& ch = g.pool[g.path[k + 1]];
        if (ch.term_state == -1) {
          uint8_t cand = (uint8_t)std::min<int>(250, (int)ch.mate_ply + 1);
          if (nd.term_state != 1 || cand < nd.mate_ply) {
            nd.term_state = 1;
            nd.mate_ply = cand;
          }
          v = 1.0f;
          d = 0.0f;
        } else if (ch.term_state == 1 && nd.term_state == 0) {
          bool all_lose = true;
          int max_p = 0;
          uint32_t fc = nd.first_child;
          for (uint16_t i = 0; i < nd.num_children; ++i) {
            const MNode& sib = g.pool[fc + i];
            if (sib.term_state != 1) { all_lose = false; break; }
            if (sib.mate_ply > max_p) max_p = sib.mate_ply;
          }
          if (all_lose) {
            nd.term_state = -1;
            nd.mate_ply = (uint8_t)std::min<int>(250, max_p + 1);
            v = -1.0f;
            d = 0.0f;
          }
        }
      }
      nd.visits += 1;
      nd.wl_sum += v;
      nd.d_sum += d;
      v = -v;
    }
  }

  // Descend one simulation for game g; returns true if leaf needs NN evaluation
  bool select_one_leaf(GameSlot& g, uint64_t& loc_cache_hits) {
    if (!g.move_active) start_move(g);

    // Loop in case we hit cached/terminal/NNCache nodes (resolve immediately up to 12 retries)
    for (int retry = 0; retry < 12; ++retry) {
      if (g.sims_done >= g.move_budget) return false;

      uint32_t u = g.root_idx;
      Board b = g.root_board;
      Board prev = g.prev_board;
      bool has_prev = g.has_prev;
      uint64_t tree_hashes[128];
      int tree_h_len = 0;

      g.path_len = 0;
      g.path[g.path_len++] = u;

      while (true) {
        MNode& nd = g.pool[u];
        if (nd.term_state != 0) {
          float wl = (nd.term_state == 2) ? 0.0f : (float)nd.term_state;
          float d  = (nd.term_state == 2) ? 1.0f : 0.0f;
          backprop_path(g, wl, d);
          ++g.sims_done;
          break;
        }
        if (!nd.expanded) {
          // Check terminal before NN eval!
          bool is_perm_draw = (b.rule50 >= 100) || b.is_insufficient_material();
          bool is_rep_draw = (!is_perm_draw && g.path_len > 1 &&
                              g.count_reps(b.hash, tree_hashes, tree_h_len) >= 2);
          if (is_perm_draw || is_rep_draw) {
            if (is_perm_draw) nd.term_state = 2; // never permanently cache path-dependent 2-fold rep!
            backprop_path(g, 0.0f, 1.0f);
            ++g.sims_done;
            break;
          }
          int nm = b.gen_legal(g.leaf_moves);
          if (nm == 0) {
            if (b.in_check()) {
              nd.term_state = -1; // STM is checkmated
              backprop_path(g, -1.0f, 0.0f);
            } else {
              nd.term_state = 2;  // stalemate
              backprop_path(g, 0.0f, 1.0f);
            }
            ++g.sims_done;
            break;
          }
          // Forced single-move (nm == 1) zero-NN pass-through inside tree (pure rules of chess!)
          if (nm == 1 && g.path_len > 1 && g.path_len < 120 && (g.pool_used + 1 < NODE_POOL_CAP)) {
            uint32_t fc = g.pool_used;
            g.pool_used += 1;
            nd.first_child = fc;
            nd.num_children = 1;
            nd.expanded = 1;
            nd.q_leaf = 0.0f;
            MNode& ch = g.pool[fc];
            std::memset(&ch, 0, sizeof(MNode));
            ch.move_data = g.leaf_moves[0].data;
            ch.lc0_idx = (int16_t)g.leaf_moves[0].to_lc0_idx(b.stm);
            ch.prior = 1.0f;
            if (cfg.detect_mate_in_1 != 0 && b.gives_checkmate(g.leaf_moves[0])) {
              ch.term_state = -1;
              ch.mate_ply = 0;
              ch.visits = 1;
              ch.wl_sum = -1.0f;
              ch.d_sum = 0.0f;
              nd.term_state = 1;
              nd.mate_ply = 1;
              backprop_path(g, 1.0f, 0.0f);
              ++g.sims_done;
              break;
            }
            // Fall through directly into expanded-node descent without GPU eval!
          } else {
            // If path_len > 1, is_rep_draw already guaranteed count_reps(b.hash) < 2!
            uint8_t cur_r0 = (g.path_len == 1 && g.hist_has_dup && g.count_reps(b.hash, nullptr, 0) >= 2) ? 1 : 0;
            uint8_t cur_r1 = (has_prev && g.count_reps(prev.hash, tree_hashes, std::max(0, tree_h_len - 1)) >= 2) ? 1 : 0;
            // Probe per-bank Zobrist NNCache (read-only during OpenMP -> 100% thread-safe!)
            // Skip cache when repetition planes are active so rep-flagged evals never alias non-rep entries
            if (cur_r0 == 0 && cur_r1 == 0 && nm <= 128 && (g.pool_used + nm < NODE_POOL_CAP)) {
              const SpCacheEntry& ce = nn_cache[b.hash & SP_CACHE_MASK];
              if (ce.gen == cache_gen && ce.hash == b.hash && ce.num_legal == nm) {
                uint32_t fc = g.pool_used;
                g.pool_used += nm;
                nd.first_child = fc;
                nd.num_children = (uint16_t)nm;
                nd.expanded = 1;
                nd.q_leaf = ce.wl;
                Color stm = b.stm;
                constexpr float inv65535 = 1.0f / 65535.0f;
                bool check_m1 = (cfg.detect_mate_in_1 != 0);
                int mate_found = -1;
                for (int k = 0; k < nm; ++k) {
                  MNode& ch = g.pool[fc + k];
                  std::memset(&ch, 0, sizeof(MNode));
                  ch.move_data = g.leaf_moves[k].data;
                  ch.lc0_idx = (int16_t)g.leaf_moves[k].to_lc0_idx(stm);
                  ch.prior = ce.q_probs[k] * inv65535;
                  if (check_m1 && mate_found < 0 && b.gives_checkmate(g.leaf_moves[k])) {
                    ch.term_state = -1;
                    ch.mate_ply = 0;
                    ch.visits = 1;
                    ch.wl_sum = -1.0f;
                    ch.d_sum = 0.0f;
                    mate_found = k;
                  }
                }
                if (mate_found >= 0) {
                  nd.term_state = 1;
                  nd.mate_ply = 1;
                }
                float eff_wl = (mate_found >= 0) ? 1.0f : ce.wl;
                float eff_d  = (mate_found >= 0) ? 0.0f : ce.d;
                backprop_path(g, eff_wl, eff_d);
                ++g.sims_done;
                ++loc_cache_hits;
                break;
              }
            }
            // Need NN evaluation!
            g.leaf_board = b;
            g.leaf_prev = prev;
            g.leaf_has_prev = has_prev;
            g.leaf_r0 = cur_r0;
            g.leaf_r1 = cur_r1;
            g.leaf_num_moves = nm;
            g.waiting_nn = true;
            return true;
          }
        }

        // Expanded non-terminal node -> choose child
        bool is_root = (g.path_len == 1);
        if (is_root && cfg.mode == 0) apply_root_noise(g);
        int ci = (is_root && cfg.mode == 1) ? select_gumbel_root_child(g)
                                            : select_puct_child(g, u, is_root);
        uint32_t next_u = nd.first_child + ci;
        prev = b;
        has_prev = true;
        b.make_move(Move(g.pool[next_u].move_data));
        if (tree_h_len < 127) tree_hashes[tree_h_len++] = b.hash;
        u = next_u;
        if (g.path_len < 127) g.path[g.path_len++] = u;
        else {
          backprop_path(g, 0.0f, 1.0f);
          ++g.sims_done;
          break;
        }
      }
    }
    return false;
  }

  // Finish move for game g: extract policy/soft/childQ targets, play move, maybe finish game
  void finish_move(GameSlot& g, int tid, SelfPlayStats& loc) {
    MNode& root = g.pool[g.root_idx];
    if (!root.expanded || root.num_children == 0) {
      // Terminal at root (shouldn't happen unless startpos was terminal)
      reset_game(g);
      return;
    }

    int nc = root.num_children;
    uint32_t fc = root.first_child;
    float total_n = (float)std::max<uint32_t>(1, root.visits);
    float sqrt_n = std::sqrt(total_n);

    // 1. Find best child & compute Q_a, D_a for every child
    float q_arr[MAX_LEGAL], d_arr[MAX_LEGAL];
    uint32_t n_arr[MAX_LEGAL];
    uint32_t max_n = 0;
    int best_n_ci = 0;
    float best_q = -2.0f;
    float parent_q = root.visits > 0 ? (root.wl_sum / root.visits) : 0.0f;
    float visited_p = 0.0f;
    for (int i = 0; i < nc; ++i) {
      if (g.pool[fc + i].visits > 0) visited_p += g.pool[fc + i].prior;
    }
    float fpu_root = parent_q - cfg.fpu_red_root * std::sqrt(visited_p);

    for (int i = 0; i < nc; ++i) {
      const MNode& ch = g.pool[fc + i];
      n_arr[i] = ch.visits;
      if (ch.visits > 0) {
        q_arr[i] = -ch.wl_sum / ch.visits;
        d_arr[i] = ch.d_sum / ch.visits;
        if (q_arr[i] > best_q) best_q = q_arr[i];
      } else {
        q_arr[i] = fpu_root;
        d_arr[i] = 0.0f;
      }
      if (ch.visits > max_n) {
        max_n = ch.visits;
        best_n_ci = i;
      }
    }
    if (best_q < -1.5f) best_q = parent_q;

    // Optional visit-gated best_q for ApplyDeblunder (excludes noisy low-visit children)
    float deblunder_best_q = best_q;
    if (cfg.deblunder_visit_gate != 0) {
      uint32_t min_gate = std::max<uint32_t>(3u, max_n / 4u);
      float gated_q = -2.0f;
      for (int i = 0; i < nc; ++i) {
        if (n_arr[i] > 0 && (n_arr[i] >= min_gate || i == best_n_ci)) {
          if (q_arr[i] > gated_q) gated_q = q_arr[i];
        }
      }
      if (gated_q > -1.5f) deblunder_best_q = gated_q;
    }

    // 2. Post-hoc 1-ply SoftTarget(beta) value (Round 4 verified: beats root_q & best_q!)
    uint32_t min_soft_n = (uint32_t)std::max(1, cfg.soft_min_n);
    float soft_max_q = -2.0f;
    for (int i = 0; i < nc; ++i) {
      if (n_arr[i] >= min_soft_n && q_arr[i] > soft_max_q) soft_max_q = q_arr[i];
    }
    if (soft_max_q < -1.5f) {
      // Fallback to all visited children if none qualify
      min_soft_n = 1;
      soft_max_q = best_q;
    }
    float sw_sum = 0.0f, sw_wl = 0.0f, sw_d = 0.0f;
    for (int i = 0; i < nc; ++i) {
      if (n_arr[i] < min_soft_n) continue;
      float w = (float)n_arr[i] * std::exp(cfg.soft_beta * (q_arr[i] - soft_max_q));
      sw_sum += w;
      sw_wl += w * q_arr[i];
      sw_d  += w * d_arr[i];
    }
    float soft_wl = (sw_sum > 0.0f) ? (sw_wl / sw_sum) : parent_q;
    float soft_d  = (sw_sum > 0.0f) ? std::clamp(sw_d / sw_sum, 0.0f, 1.0f) : 0.0f;
    float soft_w  = std::clamp((1.0f + soft_wl - soft_d) * 0.5f, 0.0f, 1.0f);
    float soft_l  = std::clamp((1.0f - soft_wl - soft_d) * 0.5f, 0.0f, 1.0f);
    float s_norm  = soft_w + soft_d + soft_l;
    if (s_norm > 0.0f) { soft_w /= s_norm; soft_d /= s_norm; soft_l /= s_norm; }

    // 3. Extract Policy Target (only on full searches, or fast too if p_full==1)
    uint32_t gumbel_max_n = max_n;
    if (cfg.mode == 1 && cfg.gumbel_fresh_max_n != 0 && g.gumbel_init) {
      gumbel_max_n = 1;
      for (int i = 0; i < nc; ++i) {
        uint32_t v = n_arr[i];
        uint32_t iv = g.gumbel_init_visits[i];
        uint32_t fv = (v > iv) ? (v - iv) : 0u;
        if (fv > gumbel_max_n) gumbel_max_n = fv;
      }
    }

    float pi[MAX_LEGAL]{};
    if (g.is_full) {
      if (cfg.mode == 1) {
        // Gumbel FPU-EB completedQ target (P3b from Round 4 — avoids V_mix blunder bug!)
        float max_logit = -1e9f;
        float logits[MAX_LEGAL];
        float inv_tau = (cfg.gumbel_tau == 1.0f) ? 1.0f : (1.0f / std::max(0.1f, cfg.gumbel_tau));
        for (int i = 0; i < nc; ++i) {
          const MNode& ch = g.pool[fc + i];
          float p = std::max(ch.prior, 1e-7f);
          float q_comp = (n_arr[i] > 0) ? q_arr[i] : fpu_root;
          // Empirical-Bayes shrinkage toward fpu_root for low-visit moves (skip proven terminal children!)
          if (n_arr[i] > 0 && n_arr[i] < 4 && ch.term_state == 0) {
            float alpha = (float)n_arr[i] / ((float)n_arr[i] + 2.0f);
            q_comp = alpha * q_arr[i] + (1.0f - alpha) * fpu_root;
          }
          logits[i] = inv_tau * std::log(p) + gumbel_sigma(q_comp, std::max<uint32_t>(1, gumbel_max_n));
          if (logits[i] > max_logit) max_logit = logits[i];
        }
        float sum = 0.0f;
        for (int i = 0; i < nc; ++i) {
          pi[i] = std::exp(logits[i] - max_logit);
          sum += pi[i];
        }
        if (sum > 0.0f) { for (int i = 0; i < nc; ++i) pi[i] /= sum; }
      } else {
        // PUCT + KataGo Policy Target Pruning + P6 Blunder Deblundering
        float best_puct = q_arr[best_n_ci] +
            cfg.cpuct_root * g.pool[fc + best_n_ci].prior * sqrt_n / (1.0f + (float)max_n);
        float sum = 0.0f;
        for (int i = 0; i < nc; ++i) {
          float eff_n = (float)n_arr[i];
          if (eff_n <= 0.0f) { pi[i] = 0.0f; continue; }
          if (i != best_n_ci) {
            // KataGo forced playout pruning
            if (cfg.forced_k > 0.0f) {
              float n_forced = std::sqrt(cfg.forced_k * g.pool[fc + i].prior * total_n);
              float gap = best_puct - q_arr[i];
              if (gap > 1e-4f) {
                float min_n = std::max(0.0f, cfg.cpuct_root * g.pool[fc + i].prior * sqrt_n / gap - 1.0f);
                eff_n = std::max(eff_n - n_forced, std::min(eff_n, min_n));
              }
              if (eff_n <= 1.0f) eff_n = 0.0f;
            }
            // P6 Blunder Deblundering (Round 4: cuts blunder tail by >50%)
            if (cfg.p6_blunder_tau > 0.0f && n_arr[i] >= 3) {
              float dq = best_q - q_arr[i];
              if (dq > cfg.p6_blunder_tau) {
                // Smooth exponential suppression beyond tau
                eff_n *= std::exp(-8.0f * (dq - cfg.p6_blunder_tau));
              }
            }
          }
          pi[i] = eff_n;
          sum += eff_n;
        }
        if (sum > 1e-8f) {
          for (int i = 0; i < nc; ++i) pi[i] /= sum;
        } else {
          pi[best_n_ci] = 1.0f;
        }
      }
    }

    // 4. Choose move to play
    int chosen_ci = best_n_ci;
    // Check if an immediate proven mate child exists (prefer shortest mate_ply)!
    int mate_ci = -1;
    int best_mp = 999;
    for (int i = 0; i < nc; ++i) {
      if (g.pool[fc + i].term_state == -1 && g.pool[fc + i].mate_ply < best_mp) {
        best_mp = g.pool[fc + i].mate_ply;
        mate_ci = i;
      }
    }
    if (mate_ci >= 0) {
      chosen_ci = mate_ci;
    } else if (cfg.mode == 1 && g.gumbel_init && g.gumbel_num_cands >= 1) {
      // Gumbel selects top surviving candidate (or softmax in very early plies)
      if ((int)g.traj.size() < cfg.temp_plies && cfg.temp_open > 0.05f && g.is_full) {
        float u = g.rng.uniform();
        float acc = 0.0f;
        chosen_ci = g.gumbel_cands[0];
        for (int i = 0; i < nc; ++i) {
          acc += pi[i];
          if (u <= acc) { chosen_ci = i; break; }
        }
      } else {
        // Pick best among surviving candidates by gn_w*g + log_p + sigma(Q)
        // cfg.temp_late controls late-game play noise (1.0=standard Gumbel, 0.0-0.25=clean GM play!)
        float gn_w = std::clamp(cfg.temp_late, 0.0f, 1.0f);
        int best_c = g.gumbel_cands[0];
        float best_sc = -1e9f;
        for (int i = 0; i < g.gumbel_num_cands; ++i) {
          int ci = g.gumbel_cands[i];
          float sc = gn_w * g.gumbel_noise[ci] + g.root_log_prior[ci] + gumbel_sigma(q_arr[ci], std::max<uint32_t>(1, gumbel_max_n));
          if (sc > best_sc) { best_sc = sc; best_c = ci; }
        }
        chosen_ci = best_c;
      }
    } else {
      // PUCT temperature sampling
      float temp = ((int)g.traj.size() < cfg.temp_plies) ? cfg.temp_open : cfg.temp_late;
      if (temp <= 0.05f) {
        chosen_ci = best_n_ci;
      } else {
        float w[MAX_LEGAL];
        float sum = 0.0f;
        float inv_t = 1.0f / temp;
        float max_v = (float)std::max<uint32_t>(1, max_n);
        for (int i = 0; i < nc; ++i) {
          if (n_arr[i] == 0) { w[i] = 0.0f; continue; }
          w[i] = std::pow((float)n_arr[i] / max_v, inv_t);
          sum += w[i];
        }
        float u = g.rng.uniform() * sum;
        float acc = 0.0f;
        chosen_ci = best_n_ci;
        for (int i = 0; i < nc; ++i) {
          acc += w[i];
          if (u <= acc) { chosen_ci = i; break; }
        }
      }
    }

    // Fast path for Selective Deep Root Re-Evaluation (no full game rollout!)
    if (g.in_reeval) {
      TrainSample smp{};
      g.root_board.pack_lc0(smp.board, g.has_prev ? &g.prev_board : nullptr, 0, 0);
      smp.has_policy = 1;
      smp.piece_bucket = g.reeval_src.piece_bucket;

      struct PEnt { uint16_t idx; float p; };
      PEnt pe[MAX_LEGAL];
      int pn = 0;
      for (int i = 0; i < nc; ++i) {
        if (pi[i] > 1e-5f) pe[pn++] = {(uint16_t)g.pool[fc + i].lc0_idx, pi[i]};
      }
      if (pn > MAX_POLICY_SPARSE) {
        std::partial_sort(pe, pe + MAX_POLICY_SPARSE, pe + pn,
                          [](const PEnt& a, const PEnt& b) { return a.p > b.p; });
        pn = MAX_POLICY_SPARSE;
      }
      float renorm = 0.0f;
      for (int i = 0; i < pn; ++i) renorm += pe[i].p;
      float inv = (renorm > 0.0f) ? (1.0f / renorm) : 1.0f;
      smp.pol_count = (uint16_t)pn;
      for (int i = 0; i < pn; ++i) {
        smp.pol_idx[i] = pe[i].idx;
        smp.pol_prob[i] = pe[i].p * inv;
      }

      float fresh_soft[3] = {soft_w, soft_d, soft_l};
      float rqb = reeval_q_blend;
      for (int k = 0; k < 3; ++k) {
        smp.soft_wdl[k] = fresh_soft[k];
        smp.z_wdl[k] = g.reeval_src.st_wdl[k];
        smp.wdl_target[k] = (1.0f - rqb) * g.reeval_src.z_wdl[k] + rqb * fresh_soft[k];
      }
      smp.mlh = g.reeval_src.mlh;
      std::memcpy(smp.future_board, g.reeval_src.future_board, 64);
      std::memcpy(smp.future_board_2, g.reeval_src.future_board_2, 64);
      std::memcpy(smp.tac2, g.reeval_src.tac2, 6 * sizeof(uint64_t));
      smp.has_fut2 = g.reeval_src.has_fut2;
      smp.has_pv2_move = g.reeval_src.has_pv2_move;
      smp.pv2_move_flat = g.reeval_src.pv2_move_flat;
      smp.has_opp3_move = g.reeval_src.has_opp3_move;
      smp.opp3_move_flat = g.reeval_src.opp3_move_flat;
      std::memcpy(smp.st4_wdl_q, g.reeval_src.st4_wdl_q, 3);
      std::memcpy(smp.st20_wdl_q, g.reeval_src.st20_wdl_q, 3);
      smp.opp_move_flat = g.reeval_src.opp_move_flat;
      smp.has_opp_move = g.reeval_src.has_opp_move;
      smp.val_weight_q = 255;
      smp.pad0 = 0;

      struct QEnt { uint16_t idx; float q; uint32_t n; };
      QEnt qe[MAX_LEGAL];
      int qn = 0;
      for (int i = 0; i < nc; ++i) {
        if (n_arr[i] >= 2) qe[qn++] = {(uint16_t)g.pool[fc + i].lc0_idx, q_arr[i], n_arr[i]};
      }
      if (qn > MAX_CHILD_Q) {
        std::partial_sort(qe, qe + MAX_CHILD_Q, qe + qn,
                          [](const QEnt& a, const QEnt& b) { return a.n > b.n; });
        qn = MAX_CHILD_Q;
      }
      smp.child_q_count = (uint8_t)qn;
      for (int i = 0; i < qn; ++i) {
        smp.child_q_idx[i] = qe[i].idx;
        smp.child_q_val[i] = qe[i].q;
        smp.child_q_wt[i]  = std::sqrt((float)qe[i].n);
      }

      thread_samples[tid].push_back(smp);
      ++loc.total_moves;
      ++loc.full_moves;
      reset_game(g);
      return;
    }

    // Track zero-overhead search-vs-raw signal telemetry on full moves
    if (g.is_full && nc > 0) {
      double kl = 0.0, ent = 0.0;
      for (int i = 0; i < nc; ++i) {
        float p_t = pi[i];
        if (p_t > 1e-6f) {
          float p_raw = std::max(g.pool[fc + i].prior, 1e-6f);
          double lpt = std::log((double)p_t);
          ent -= (double)p_t * lpt;
          kl  += (double)p_t * (lpt - std::log((double)p_raw));
        }
      }
      loc.kl_pi_p_sum += std::max(0.0, kl);
      loc.pol_ent_sum += std::max(0.0, ent);
      loc.q_shift_sum += std::fabs((double)soft_wl - (double)root.q_leaf);
      ++loc.kl_count;
    }

    // Optional counterfactual 2nd-best move capture for Buffer-Forked Self-Play
    if (alt_fork_p > 0.0f && (int)g.traj.size() >= 6 && g.root_board.piece_count() >= 6 &&
        std::fabs(best_q) < 0.60f && nc >= 2) {
      int alt_ci = -1;
      float alt_q = -2.0f;
      for (int i = 0; i < nc; ++i) {
        if (i == chosen_ci || n_arr[i] < 2) continue;
        if (q_arr[i] > alt_q && q_arr[i] >= best_q - 0.14f) {
          alt_q = q_arr[i];
          alt_ci = i;
        }
      }
      if (alt_ci >= 0 && g.rng.uniform() < 0.15f) {
        Board ab = g.root_board;
        ab.make_move(Move(g.pool[fc + alt_ci].move_data));
        Move tmp_leg[MAX_LEGAL];
        if (!ab.is_insufficient_material() && ab.rule50 < 95 && ab.gen_legal(tmp_leg) > 0) {
          thread_alt[tid].push_back({ab, g.root_board});
        }
      }
    }

    // 5. Record ply into game trajectory
    PlyRecord rec{};
    uint8_t rep0 = (g.count_reps(g.root_board.hash, nullptr, 0) >= 2) ? 1 : 0;
    uint8_t rep1 = (g.has_prev && g.count_reps(g.prev_board.hash, nullptr, 0) >= 2) ? 1 : 0;
    g.root_board.pack_lc0(rec.board, g.has_prev ? &g.prev_board : nullptr, rep0, rep1);
    rec.raw_board = g.root_board;
    rec.stm = g.root_board.stm;
    int pcnt = g.root_board.piece_count();
    rec.piece_bucket = (pcnt <= 8) ? 0 : (pcnt <= 22 ? 1 : 2);
    rec.has_policy = g.is_full ? 1 : 0;
    rec.soft_wdl[0] = soft_w;
    rec.soft_wdl[1] = soft_d;
    rec.soft_wdl[2] = soft_l;
    rec.best_q = deblunder_best_q;
    rec.played_q = q_arr[chosen_ci];

    // Sparse policy target (top MAX_POLICY_SPARSE non-zero probabilities)
    if (g.is_full) {
      struct PEnt { uint16_t idx; float p; };
      PEnt pe[MAX_LEGAL];
      int pn = 0;
      for (int i = 0; i < nc; ++i) {
        if (pi[i] > 1e-5f) pe[pn++] = {(uint16_t)g.pool[fc + i].lc0_idx, pi[i]};
      }
      if (pn > MAX_POLICY_SPARSE) {
        std::partial_sort(pe, pe + MAX_POLICY_SPARSE, pe + pn,
                          [](const PEnt& a, const PEnt& b) { return a.p > b.p; });
        pn = MAX_POLICY_SPARSE;
      }
      float renorm = 0.0f;
      for (int i = 0; i < pn; ++i) renorm += pe[i].p;
      float inv = (renorm > 0.0f) ? (1.0f / renorm) : 1.0f;
      rec.pol_count = (uint16_t)pn;
      for (int i = 0; i < pn; ++i) {
        rec.pol_idx[i] = pe[i].idx;
        rec.pol_prob[i] = pe[i].p * inv;
      }
    }

    // Auxiliary visited child Q(s, a) targets (top MAX_CHILD_Q by visits >= 2)
    {
      struct QEnt { uint16_t idx; float q; uint32_t n; };
      QEnt qe[MAX_LEGAL];
      int qn = 0;
      for (int i = 0; i < nc; ++i) {
        if (n_arr[i] >= 2) qe[qn++] = {(uint16_t)g.pool[fc + i].lc0_idx, q_arr[i], n_arr[i]};
      }
      if (qn > MAX_CHILD_Q) {
        std::partial_sort(qe, qe + MAX_CHILD_Q, qe + qn,
                          [](const QEnt& a, const QEnt& b) { return a.n > b.n; });
        qn = MAX_CHILD_Q;
      }
      rec.child_q_count = (uint8_t)qn;
      for (int i = 0; i < qn; ++i) {
        rec.child_q_idx[i] = qe[i].idx;
        rec.child_q_val[i] = qe[i].q;
        rec.child_q_wt[i]  = std::sqrt((float)qe[i].n);
      }
    }

    rec.played_move_data = g.pool[fc + chosen_ci].move_data;
    g.traj.push_back(rec);
    ++loc.total_moves;
    if (g.is_full) ++loc.full_moves;

    // 6. Apply chosen move to game board
    Move chosen_mv(g.pool[fc + chosen_ci].move_data);
    uint32_t next_root = fc + chosen_ci;
    g.prev_board = g.root_board;
    g.has_prev = true;
    g.root_board.make_move(chosen_mv);
    g.push_hist(g.root_board.hash);

    // 7. Check game termination (mate, stalemate, 50-move, 3-fold, insuff mat, resign, max_plies)
    bool game_over = false;
    int result_white = 0; // +1 white win, -1 black win, 0 draw
    bool ended_mate = false, ended_resign = false, ended_maxply = false;
    bool ended_stale = false, ended_50 = false, ended_insuf = false, ended_rep = false;

    bool has_legal = (g.pool[next_root].expanded && g.pool[next_root].num_children > 0)
                     ? true
                     : g.root_board.has_any_legal_move();
    if (!has_legal) {
      game_over = true;
      if (g.root_board.in_check()) {
        // Side to move is checkmated -> previous side won!
        result_white = (g.root_board.stm == WHITE) ? -1 : +1;
        ended_mate = true;
      } else {
        result_white = 0;
        ended_stale = true;
      }
    } else if (g.root_board.rule50 >= 100) {
      game_over = true;
      result_white = 0;
      ended_50 = true;
    } else if (g.root_board.is_insufficient_material()) {
      game_over = true;
      result_white = 0;
      ended_insuf = true;
    } else if (g.count_reps(g.root_board.hash, nullptr, 0) >= 3) {
      game_over = true;
      result_white = 0;
      ended_rep = true;
    } else if ((int)g.traj.size() >= cfg.max_plies) {
      game_over = true;
      result_white = 0;
      ended_maxply = true;
    } else if (cfg.resign_thresh > 0.0f && cfg.resign_thresh < 1.0f) {
      // Track consistent White-POV advantage across consecutive plies (also on calibration games!)
      float wl_white = (rec.stm == WHITE) ? soft_wl : -soft_wl;
      int cur_side = (wl_white > cfg.resign_thresh) ? 1 : ((wl_white < -cfg.resign_thresh) ? -1 : 0);
      if (cur_side != 0 && cur_side == g.resign_side) {
        ++g.resign_streak;
        if (g.resign_streak >= cfg.resign_plies) {
          if (!g.disable_resign) {
            game_over = true;
            result_white = cur_side;
            ended_resign = true;
          } else if (g.cal_resign_side == 0) {
            g.cal_resign_side = cur_side;
          }
        }
      } else if (cur_side != 0) {
        g.resign_side = cur_side;
        g.resign_streak = 1;
      } else {
        g.resign_side = 0;
        g.resign_streak = 0;
      }
      // Optional calibrated self-play draw adjudication (uses disable_resign slice to log false-draw rate!)
      if (!game_over && draw_adj_d > 0.0f && (int)g.traj.size() >= draw_adj_min_ply) {
        if (rec.soft_wdl[1] >= draw_adj_d && std::fabs(soft_wl) <= draw_adj_q) {
          ++g.draw_adj_streak;
          if (g.draw_adj_streak >= draw_adj_plies) {
            if (!g.disable_resign) {
              game_over = true;
              result_white = 0;
              ++thread_draw_adj[tid].adj_games;
            } else if (!g.cal_draw_trig) {
              g.cal_draw_trig = true;
            }
          }
        } else {
          g.draw_adj_streak = 0;
        }
      }
    }

    if (game_over) {
      // Backwards pass: ApplyDeblunder + SoftTarget blend + future_board(+6) + emit samples!
      int T = (int)g.traj.size();
      ++loc.total_games;
      loc.total_plies += T;
      if (result_white != 0) ++loc.games_win; else ++loc.games_draw;
      if (ended_mate) ++loc.games_mate;
      if (ended_resign) ++loc.games_resign;
      if (ended_maxply) ++loc.games_maxply;
      if (ended_stale) ++loc.games_draw_stale;
      if (ended_50) ++loc.games_draw_50;
      if (ended_insuf) ++loc.games_draw_insuf;
      if (ended_rep) ++loc.games_draw_rep;
      if (g.is_forked) ++loc.games_fork;
      if (g.is_alt_fork) ++loc.games_alt_fork;
      if (g.disable_resign && g.cal_resign_side != 0) {
        ++loc.resign_cal_trig;
        if (result_white != g.cal_resign_side) ++loc.resign_cal_false;
      }
      if (g.disable_resign && g.cal_draw_trig) {
        ++thread_draw_adj[tid].cal_trig;
        if (result_white != 0) ++thread_draw_adj[tid].cal_false;
      }

      // Per-game value de-correlation parameters (val_stride random phase offset + length norm)
      int stride_off = (val_stride > 1) ? (int)(g.rng.next() % (uint64_t)val_stride) : 0;
      float game_norm_w = (val_game_norm_c > 0.0f && T > 0) ? std::min(1.0f, val_game_norm_c / (float)T) : 1.0f;

      // Running z_wdl from White's POV first, converted to ply t's STM POV
      // Better: maintain cur_wdl in ply t's STM POV directly!
      float cur_wdl[3]; // in perspective of ply T's STM (just after last ply)
      Color after_last = g.root_board.stm;
      int res_after = (after_last == WHITE) ? result_white : -result_white;
      cur_wdl[0] = (res_after > 0) ? 1.0f : 0.0f;
      cur_wdl[1] = (res_after == 0) ? 1.0f : 0.0f;
      cur_wdl[2] = (res_after < 0) ? 1.0f : 0.0f;

      auto& out_vec = thread_samples[tid];
      auto& sav_vec = thread_saved[tid];
      int saved_from_game = 0;
      for (int t = T - 1; t >= 0; --t) {
        // Flip cur_wdl from ply t+1 POV to ply t POV
        std::swap(cur_wdl[0], cur_wdl[2]);
        const PlyRecord& pr = g.traj[t];

        // Trajectory ApplyDeblunder + TD(lambda) smooth return
        float z_for_t[3] = {cur_wdl[0], cur_wdl[1], cur_wdl[2]};
        if (cfg.deblunder_tau > 0.0f && (pr.best_q - pr.played_q) > cfg.deblunder_tau) {
          z_for_t[0] = pr.soft_wdl[0];
          z_for_t[1] = pr.soft_wdl[1];
          z_for_t[2] = pr.soft_wdl[2];
          cur_wdl[0] = pr.soft_wdl[0];
          cur_wdl[1] = pr.soft_wdl[1];
          cur_wdl[2] = pr.soft_wdl[2];
        }
        // Step TD(lambda) backup for upstream plies (< t): reduces MC variance & 1-ply Bellman jitter!
        float lam = std::clamp(cfg.td_lambda, 0.0f, 1.0f);
        if (lam < 0.9999f) {
          for (int k = 0; k < 3; ++k) {
            cur_wdl[k] = lam * cur_wdl[k] + (1.0f - lam) * pr.soft_wdl[k];
          }
        }

        TrainSample smp{};
        smp.board = pr.board;
        smp.pol_count = pr.pol_count;
        smp.has_policy = pr.has_policy;
        smp.piece_bucket = pr.piece_bucket;
        if (pr.pol_count > 0) {
          std::memcpy(smp.pol_idx, pr.pol_idx, pr.pol_count * sizeof(uint16_t));
          std::memcpy(smp.pol_prob, pr.pol_prob, pr.pol_count * sizeof(float));
        }
        float qb = cfg.q_blend;
        if (cfg.q_blend_swing_thresh > 0.0f) {
          float z_wl = z_for_t[0] - z_for_t[2];
          float soft_wl_t = pr.soft_wdl[0] - pr.soft_wdl[2];
          if (std::fabs(z_wl - soft_wl_t) > cfg.q_blend_swing_thresh) {
            qb = std::clamp(cfg.q_blend_swing_val, 0.0f, 1.0f);
          }
        } else if (cfg.q_blend_swing_thresh < 0.0f) {
          // Asymmetric loss-direction blend: when true outcome z turns out significantly worse
          // than search soft_wl (missed refutation / slow slide into loss), trust z more!
          float z_wl = z_for_t[0] - z_for_t[2];
          float soft_wl_t = pr.soft_wdl[0] - pr.soft_wdl[2];
          if ((soft_wl_t - z_wl) > -cfg.q_blend_swing_thresh) {
            qb = std::clamp(cfg.q_blend_swing_val, 0.0f, 1.0f);
          }
        }
        // KataGo +10-ply short-term tactical value target stored in smp.z_wdl (same STM POV since +10 is even!)
        int st_t = t + 10;
        float st_w[3];
        if (st_t < T) {
          st_w[0] = g.traj[st_t].soft_wdl[0];
          st_w[1] = g.traj[st_t].soft_wdl[1];
          st_w[2] = g.traj[st_t].soft_wdl[2];
        } else {
          int res_t = (pr.stm == WHITE) ? result_white : -result_white;
          st_w[0] = (res_t > 0) ? 1.0f : 0.0f;
          st_w[1] = (res_t == 0) ? 1.0f : 0.0f;
          st_w[2] = (res_t < 0) ? 1.0f : 0.0f;
        }
        auto fill_st_wdl_q = [&](int horizon, uint8_t dst[3]) {
          int hk = t + horizon;
          float w[3];
          if (hk < T) {
            w[0] = g.traj[hk].soft_wdl[0];
            w[1] = g.traj[hk].soft_wdl[1];
            w[2] = g.traj[hk].soft_wdl[2];
          } else {
            int res_t = (pr.stm == WHITE) ? result_white : -result_white;
            w[0] = (res_t > 0) ? 1.0f : 0.0f;
            w[1] = (res_t == 0) ? 1.0f : 0.0f;
            w[2] = (res_t < 0) ? 1.0f : 0.0f;
          }
          for (int k = 0; k < 3; ++k) {
            dst[k] = (uint8_t)std::lround(std::clamp(w[k], 0.0f, 1.0f) * 255.0f);
          }
        };
        fill_st_wdl_q(4, smp.st4_wdl_q);
        fill_st_wdl_q(20, smp.st20_wdl_q);
        for (int k = 0; k < 3; ++k) {
          smp.soft_wdl[k] = pr.soft_wdl[k];
          smp.z_wdl[k] = st_w[k];
          smp.wdl_target[k] = (1.0f - qb) * z_for_t[k] + qb * pr.soft_wdl[k];
        }
        smp.mlh = std::min((float)(T - t) / 100.0f, 2.0f);

        // Future board (+6 plies ahead, or final board if near end) in ply t's STM POV!
        int fut_t = std::min(t + 6, T);
        const Board& fb = (fut_t < T) ? g.traj[fut_t].raw_board : g.root_board;
        fb.export_squares_pov(pr.stm, smp.future_board);

        // Short-horizon future board (+2 plies ahead in ply t's STM POV, masked by has_fut2)
        // +2-ply own-continuation move in ply t's STM POV (t+2 has same STM as t!)
        if (t + 2 < T) {
          g.traj[t + 2].raw_board.export_squares_pov(pr.stm, smp.future_board_2);
          smp.has_fut2 = 1;
          Move pm2(g.traj[t + 2].played_move_data);
          int pfr = (pr.stm == BLACK) ? (pm2.from() ^ 56) : pm2.from();
          int pto = (pr.stm == BLACK) ? (pm2.to() ^ 56) : pm2.to();
          smp.pv2_move_flat = (uint16_t)(pfr * 64 + pto);
          smp.has_pv2_move = 1;
        } else {
          std::memset(smp.future_board_2, 0, 64);
          smp.has_fut2 = 0;
          smp.pv2_move_flat = 0;
          smp.has_pv2_move = 0;
        }

        // +3-ply opponent counter-reply move in ply t's STM POV (same STM-POV flip as opp_move_flat at t+1)
        if (t + 3 < T) {
          Move om3(g.traj[t + 3].played_move_data);
          int o3fr = (pr.stm == BLACK) ? (om3.from() ^ 56) : om3.from();
          int o3to = (pr.stm == BLACK) ? (om3.to() ^ 56) : om3.to();
          smp.opp3_move_flat = (uint16_t)(o3fr * 64 + o3to);
          smp.has_opp3_move = 1;
        } else {
          smp.opp3_move_flat = 0;
          smp.has_opp3_move = 0;
        }

        // 6 pure-rules tactical planes (multi-attacker & hanging pieces, zero inference cost!)
        compute_tac2_pov(pr.raw_board, smp.tac2);

        smp.child_q_count = pr.child_q_count;
        if (pr.child_q_count > 0) {
          std::memcpy(smp.child_q_idx, pr.child_q_idx, pr.child_q_count * sizeof(uint16_t));
          std::memcpy(smp.child_q_val, pr.child_q_val, pr.child_q_count * sizeof(float));
          std::memcpy(smp.child_q_wt, pr.child_q_wt, pr.child_q_count * sizeof(float));
        }
        if (t + 1 < T) {
          Move om(g.traj[t + 1].played_move_data);
          int ofr = (pr.stm == BLACK) ? (om.from() ^ 56) : om.from();
          int oto = (pr.stm == BLACK) ? (om.to() ^ 56) : om.to();
          smp.opp_move_flat = (uint16_t)(ofr * 64 + oto);
          smp.has_opp_move = 1;
        } else {
          smp.opp_move_flat = 0;
          smp.has_opp_move = 0;
        }
        // Compute opt-in per-ply value loss weight (255 = 1.0f default -> bit-identical legacy)
        float vw = game_norm_w;
        if (val_stride > 1 && ((t % val_stride) != stride_off)) {
          vw = 0.0f;
        } else if (val_info_weight && vw > 0.0f) {
          float q_t = pr.soft_wdl[0] - pr.soft_wdl[2];
          bool is_transition = (t == 0);
          if (!is_transition) {
            if (pr.raw_board.piece_count() != g.traj[t - 1].raw_board.piece_count()) is_transition = true;
          }
          if (!is_transition && t >= 2) {
            float q_prev2 = g.traj[t - 2].soft_wdl[0] - g.traj[t - 2].soft_wdl[2];
            if (std::fabs(q_t - q_prev2) >= 0.04f) is_transition = true;
          }
          if (!is_transition && (std::fabs(q_t) > 0.85f || std::fabs(q_t) < 0.08f)) {
            vw *= 0.25f;
          }
        }
        smp.val_weight_q = (uint8_t)std::lround(std::clamp(vw, 0.0f, 1.0f) * 255.0f);
        smp.pad0 = 0;
        out_vec.push_back(smp);

        // Capture up to 4 sharp / high-surprise real middlegame-endgame positions per game into saved_pool
        if (saved_from_game < 4 && t >= 6 && t + 4 < T && pr.raw_board.piece_count() >= 6) {
          float q_soft_t = pr.soft_wdl[0] - pr.soft_wdl[2];
          float q_z_t = z_for_t[0] - z_for_t[2];
          bool sharp = (std::fabs(pr.best_q) < 0.65f) || (std::fabs(q_soft_t - q_z_t) > 0.35f);
          if (sharp && g.rng.uniform() < 0.25f) {
            SavedPos sp{};
            sp.board = pr.raw_board;
            if (t > 0) {
              sp.prev_board = g.traj[t - 1].raw_board;
              sp.has_prev = true;
            } else {
              sp.has_prev = false;
            }
            for (int k = 0; k < 3; ++k) {
              sp.z_wdl[k] = z_for_t[k];
              sp.st_wdl[k] = st_w[k];
            }
            sp.mlh = smp.mlh;
            std::memcpy(sp.future_board, smp.future_board, 64);
            std::memcpy(sp.future_board_2, smp.future_board_2, 64);
            std::memcpy(sp.tac2, smp.tac2, 6 * sizeof(uint64_t));
            sp.has_fut2 = smp.has_fut2;
            sp.has_pv2_move = smp.has_pv2_move;
            sp.pv2_move_flat = smp.pv2_move_flat;
            sp.has_opp3_move = smp.has_opp3_move;
            sp.opp3_move_flat = smp.opp3_move_flat;
            std::memcpy(sp.st4_wdl_q, smp.st4_wdl_q, 3);
            std::memcpy(sp.st20_wdl_q, smp.st20_wdl_q, 3);
            sp.opp_move_flat = smp.opp_move_flat;
            sp.has_opp_move = smp.has_opp_move;
            sp.piece_bucket = smp.piece_bucket;
            sav_vec.push_back(sp);
            ++saved_from_game;
          }
        }
      }
      reset_game(g);
    } else {
      // Advance to next move with optional tree reuse
      g.move_active = false;
      if (cfg.tree_reuse) g.reroot_compact(next_root);
      else g.clear_tree();
    }
  }

  // Wave Step 1: Select 1 leaf per game in parallel, pack boards & legal move indices
  int step_select(PackedBoard* out_boards, uint16_t* out_legal_idx, uint16_t* out_legal_cnt,
                  int32_t* out_game_ids) {
    int G = (int)games.size();
    std::memset(needs_buf.data(), 0, (size_t)G);

    uint64_t sum_cache_hits = 0;
    #pragma omp parallel for schedule(guided, 16) reduction(+:sum_cache_hits)
    for (int i = 0; i < G; ++i) {
      GameSlot& g = games[i];
      g.waiting_nn = false;
      if (select_one_leaf(g, sum_cache_hits)) {
        needs_buf[i] = 1;
      }
    }
    stats.total_evals += sum_cache_hits;
    stats.cache_hits += sum_cache_hits;

    // Compact batch indices (with optional rotating max_batch cap for bank over-provisioning)
    int cap = (max_batch > 0 && max_batch < G) ? max_batch : G;
    int B = 0;
    if (cap < G) {
      int start = select_cursor % G;
      int last_pos = start;
      for (int off = 0; off < G; ++off) {
        int idx = (start + off) % G;
        if (needs_buf[idx]) {
          if (B < cap) {
            out_game_ids[B++] = idx;
            last_pos = idx;
          } else {
            games[idx].waiting_nn = false;
          }
        }
      }
      select_cursor = (B > 0) ? ((last_pos + 1) % G) : ((start + cap) % G);
    } else {
      for (int i = 0; i < G; ++i) {
        if (needs_buf[i]) out_game_ids[B++] = i;
      }
    }

    // Parallel pack into contiguous batch arrays
    // Caller zero-initializes out_legal_idx once; all written entries are valid [0..1857] and masked by legal_cnt
    const bool leaf_tac = (cfg.compute_leaf_tac != 0);
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < B; ++b) {
      GameSlot& g = games[out_game_ids[b]];
      g.leaf_board.pack_lc0(out_boards[b], g.leaf_has_prev ? &g.leaf_prev : nullptr, g.leaf_r0, g.leaf_r1, leaf_tac);
      int nm = g.leaf_num_moves;
      out_legal_cnt[b] = (uint16_t)nm;
      uint16_t* dst = out_legal_idx + (size_t)b * MAX_LEGAL;
      Color stm = g.leaf_board.stm;
      for (int k = 0; k < nm; ++k) {
        uint16_t idx = (uint16_t)g.leaf_moves[k].to_lc0_idx(stm);
        dst[k] = idx;
        g.leaf_lc0[k] = idx;
      }
    }
    // Pad short batch tail safely (slot 0 guaranteed valid, rest already valid [0..1857] and masked)
    if (B > 0 && B < cap) {
      for (int b = B; b < cap; ++b) {
        out_legal_idx[(size_t)b * MAX_LEGAL] = 0;
        out_legal_cnt[b] = 1;
      }
    }
    return B;
  }

  // Wave Step 2: Scatter NN legal probabilities & WDL back to leaves, backprop, finish moves/games
  void step_backprop(int B, const int32_t* game_ids, const float* legal_probs, const float* wdl_3) {
    int nt = (int)thread_samples.size();
    for (int t = 0; t < nt; ++t) {
      thread_samples[t].clear();
      thread_saved[t].clear();
      thread_alt[t].clear();
    }

    std::memset(thread_stats_buf.data(), 0, (size_t)nt * sizeof(SelfPlayStats));

    // First expand & backprop all B NN-evaluated leaves
    #pragma omp parallel for schedule(guided, 16)
    for (int b = 0; b < B; ++b) {
      GameSlot& g = games[game_ids[b]];
      uint32_t leaf_u = g.path[g.path_len - 1];
      MNode& nd = g.pool[leaf_u];
      const float* p_row = legal_probs + (size_t)b * MAX_LEGAL;
      const float* wdl = wdl_3 + (size_t)b * 3;
      float wl = wdl[0] - wdl[2];
      float d  = wdl[1];

      int nm = g.leaf_num_moves;
      if (!nd.expanded && (g.pool_used + nm < NODE_POOL_CAP)) {
        uint32_t fc = g.pool_used;
        g.pool_used += nm;
        nd.first_child = fc;
        nd.num_children = (uint16_t)nm;
        nd.expanded = 1;
        nd.q_leaf = wl;

        bool check_m1 = (cfg.detect_mate_in_1 != 0);
        int mate_found = -1;
        MNode* __restrict children = g.pool + fc;
        for (int k = 0; k < nm; ++k) {
          MNode& ch = children[k];
          ch.first_child = 0;
          ch.num_children = 0;
          ch.move_data = g.leaf_moves[k].data;
          ch.lc0_idx = (int16_t)g.leaf_lc0[k];
          ch.term_state = 0;
          ch.expanded = 0;
          ch.mate_ply = 0;
          ch.prior = p_row[k];
          ch.visits = 0;
          ch.wl_sum = 0.0f;
          ch.d_sum = 0.0f;
          ch.q_leaf = 0.0f;
          if (check_m1 && mate_found < 0 && g.leaf_board.gives_checkmate(g.leaf_moves[k])) {
            ch.term_state = -1; // immediate checkmate!
            ch.mate_ply = 0;
            ch.visits = 1;
            ch.wl_sum = -1.0f;
            ch.d_sum = 0.0f;
            mate_found = k;
          }
        }
        if (mate_found >= 0) {
          nd.term_state = 1;
          nd.mate_ply = 1;
          wl = 1.0f;
          d = 0.0f;
        }
      }
      backprop_path(g, wl, d);
      ++g.sims_done;
      g.waiting_nn = false;
    }

    // Sequentially populate per-bank Zobrist NNCache (<0.01ms, 100% race-free!)
    for (int b = 0; b < B; ++b) {
      const GameSlot& g = games[game_ids[b]];
      int nm = g.leaf_num_moves;
      if (g.leaf_r0 == 0 && g.leaf_r1 == 0 && nm > 0 && nm <= 128) {
        const float* p_row = legal_probs + (size_t)b * MAX_LEGAL;
        const float* wdl = wdl_3 + (size_t)b * 3;
        SpCacheEntry& ce = nn_cache[g.leaf_board.hash & SP_CACHE_MASK];
        ce.hash = g.leaf_board.hash;
        ce.gen = cache_gen;
        ce.wl = wdl[0] - wdl[2];
        ce.d = wdl[1];
        ce.num_legal = (uint16_t)nm;
        for (int k = 0; k < nm; ++k) {
          ce.q_probs[k] = (uint16_t)std::clamp(p_row[k] * 65535.0f + 0.5f, 0.0f, 65535.0f);
        }
      }
    }

    // Second pass: finish any games that completed their move budget
    int G = (int)games.size();
    #pragma omp parallel
    {
      int tid = omp_get_thread_num();
      SelfPlayStats& loc = thread_stats_buf[tid];
      #pragma omp for schedule(guided, 16)
      for (int i = 0; i < G; ++i) {
        GameSlot& g = games[i];
        if (g.move_active && g.sims_done >= g.move_budget) {
          finish_move(g, tid, loc);
        }
      }
    }

    // Drain thread-local samples and stats
    for (int t = 0; t < nt; ++t) {
      draw_adj_stats.adj_games += thread_draw_adj[t].adj_games;
      draw_adj_stats.cal_trig += thread_draw_adj[t].cal_trig;
      draw_adj_stats.cal_false += thread_draw_adj[t].cal_false;
      thread_draw_adj[t] = DrawAdjCounters{};
      const SelfPlayStats& ts = thread_stats_buf[t];
      stats.total_moves += ts.total_moves;
      stats.full_moves  += ts.full_moves;
      stats.total_games += ts.total_games;
      stats.games_win   += ts.games_win;
      stats.games_draw  += ts.games_draw;
      stats.games_resign += ts.games_resign;
      stats.games_maxply += ts.games_maxply;
      stats.games_mate  += ts.games_mate;
      stats.total_plies += ts.total_plies;
      stats.games_draw_rep += ts.games_draw_rep;
      stats.games_draw_50 += ts.games_draw_50;
      stats.games_draw_insuf += ts.games_draw_insuf;
      stats.games_draw_stale += ts.games_draw_stale;
      stats.games_fork += ts.games_fork;
      stats.games_alt_fork += ts.games_alt_fork;
      stats.resign_cal_trig += ts.resign_cal_trig;
      stats.resign_cal_false += ts.resign_cal_false;
      stats.kl_count += ts.kl_count;
      stats.kl_pi_p_sum += ts.kl_pi_p_sum;
      stats.q_shift_sum += ts.q_shift_sum;
      stats.pol_ent_sum += ts.pol_ent_sum;
      for (const auto& s : thread_samples[t]) {
        if (sq_count == sample_cap) {
          // Overwrite oldest
          sq_head = (sq_head + 1) % sample_cap;
          --sq_count;
          ++stats.samples_dropped;
        }
        sample_queue[sq_tail] = s;
        sq_tail = (sq_tail + 1) % sample_cap;
        ++sq_count;
        ++stats.samples_pushed;
      }
      for (const auto& sp : thread_saved[t]) {
        saved_pool[saved_write] = sp;
        saved_write = (saved_write + 1) % SAVED_CAP;
        if (saved_size < SAVED_CAP) ++saved_size;
      }
      for (const auto& ap : thread_alt[t]) {
        alt_pool[alt_write] = ap;
        alt_write = (alt_write + 1) % ALT_CAP;
        if (alt_size < ALT_CAP) ++alt_size;
      }
    }

    stats.total_evals += (uint64_t)B;
  }

  int pop_samples(TrainSample* out_buf, int max_n) {
    int n = std::min<int>(max_n, (int)sq_count);
    for (int i = 0; i < n; ++i) {
      out_buf[i] = sample_queue[sq_head];
      sq_head = (sq_head + 1) % sample_cap;
      --sq_count;
    }
    return n;
  }
};

} // namespace fast_rl

extern "C" {

using namespace fast_rl;

int sp_sizeof_packed_board() { return (int)sizeof(PackedBoard); }
int sp_sizeof_train_sample() { return (int)sizeof(TrainSample); }
int sp_sizeof_config() { return (int)sizeof(SelfPlayConfig); }
int sp_max_legal() { return MAX_LEGAL; }

void* sp_create(int num_games, const SelfPlayConfig* cfg) {
  return new Engine(num_games, *cfg);
}

void sp_destroy(void* h) {
  delete static_cast<Engine*>(h);
}

void sp_load_fens(void* h, const char* path, int* out_counts) {
  auto* e = static_cast<Engine*>(h);
  e->load_fens(path);
  if (out_counts) {
    out_counts[0] = (int)e->fens_end.size();
    out_counts[1] = (int)e->fens_mid.size();
    out_counts[2] = (int)e->fens_open.size();
  }
}

void sp_set_curriculum(void* h, float p_end, float p_mid, float p_open, float p_start,
                       int max_plies, float resign_thresh, float q_blend,
                       int n_fast, int n_full, float p_full, int temp_plies, float td_lambda) {
  auto* e = static_cast<Engine*>(h);
  e->p_end = p_end;
  e->p_mid = p_mid;
  e->p_open = p_open;
  e->p_start = p_start;
  e->cfg.max_plies = max_plies;
  e->cfg.resign_thresh = resign_thresh;
  e->cfg.q_blend = q_blend;
  e->cfg.n_fast = n_fast;
  e->cfg.n_full = n_full;
  e->cfg.p_full = p_full;
  if (temp_plies >= 0) e->cfg.temp_plies = temp_plies;
  if (td_lambda >= 0.0f) e->cfg.td_lambda = td_lambda;
}

void sp_reset_all_games(void* h) {
  auto* e = static_cast<Engine*>(h);
  for (auto& g : e->games) e->reset_game(g);
}

int sp_step_select(void* h, PackedBoard* out_boards, uint16_t* out_legal_idx,
                   uint16_t* out_legal_cnt, int32_t* out_game_ids) {
  return static_cast<Engine*>(h)->step_select(out_boards, out_legal_idx, out_legal_cnt, out_game_ids);
}

void sp_step_backprop(void* h, int B, const int32_t* game_ids,
                      const float* legal_probs, const float* wdl_3) {
  static_cast<Engine*>(h)->step_backprop(B, game_ids, legal_probs, wdl_3);
}

int sp_pop_samples(void* h, TrainSample* out_buf, int max_n) {
  return static_cast<Engine*>(h)->pop_samples(out_buf, max_n);
}

void sp_get_stats(void* h, SelfPlayStats* out) {
  *out = static_cast<Engine*>(h)->stats;
}

void sp_clear_cache(void* h) {
  static_cast<Engine*>(h)->clear_cache();
}

void sp_set_reeval(void* h, float fork_p, float reeval_frac, int reeval_sims, float reeval_q_blend, float alt_fork_p) {
  static_cast<Engine*>(h)->set_reeval(fork_p, reeval_frac, reeval_sims, reeval_q_blend, alt_fork_p);
}

void sp_set_max_batch(void* h, int max_b) {
  static_cast<Engine*>(h)->set_max_batch(max_b);
}

void sp_set_val_weighting(void* h, int stride, float game_norm_c, int info_w) {
  static_cast<Engine*>(h)->set_val_weighting(stride, game_norm_c, info_w);
}

void sp_set_draw_adj(void* h, float d_thresh, float q_thresh, int plies, int min_ply) {
  static_cast<Engine*>(h)->set_draw_adj(d_thresh, q_thresh, plies, min_ply);
}

void sp_get_draw_adj_stats(void* h, uint64_t* out3) {
  const auto& d = static_cast<Engine*>(h)->draw_adj_stats;
  out3[0] = d.adj_games;
  out3[1] = d.cal_trig;
  out3[2] = d.cal_false;
}

} // extern "C"
