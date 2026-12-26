// Native C++20 DAG Batched PUCT MCTS Engine v4 for Ultra-Fast CUDA-Graph UCI Evaluation.
// Major v4 Upgrades (100% pure rules of chess, zero handcrafted eval):
//   1. True DAG Transposition-Shared LowNode Graph (dag_classic-style hash table):
//      Transposed paths share searched LowNode Q, visits, and proven mates instantly!
//   2. Forced Single-Move (nm == 1) Zero-NN Pass-Through:
//      Extends forced check evasions & recaptures 2-6 plies with 0 GPU evals!
//   3. Universal Check-Prefiltered 1-Ply Mate Detection + Exact Minimax Mate Solver propagation
//   4. 2-Slot Async CPU/GPU Double-Buffering + 1,048,576-entry Zobrist NNCache
//   5. Optional Visit-Weighted Boltzmann SoftBackup(beta) + Smooth Q_agg-LCB Root Readout
//      (OpenBench #1388 STC winner, cleanly gated via cfg.soft_beta / cfg.ro_q_weight!)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <omp.h>
#include <string>
#include <sys/mman.h>
#include <type_traits>
#include <vector>

#include "chess.hpp"

namespace fast_rl {

template <typename T>
class PodVec {
  static_assert(std::is_trivially_copyable_v<T>, "PodVec requires trivially copyable T");
  T* data_ = nullptr;
  size_t size_ = 0;
  size_t cap_ = 0;

 public:
  PodVec() = default;
  ~PodVec() { std::free(data_); }
  PodVec(const PodVec&) = delete;
  PodVec& operator=(const PodVec&) = delete;

  inline T* data() { return data_; }
  inline const T* data() const { return data_; }
  inline size_t size() const { return size_; }
  inline size_t capacity() const { return cap_; }
  inline bool empty() const { return size_ == 0; }
  inline void clear() { size_ = 0; }

  inline T& operator[](size_t i) { return data_[i]; }
  inline const T& operator[](size_t i) const { return data_[i]; }

  void reserve(size_t n) {
    if (n <= cap_) return;
    size_t new_cap = cap_ ? cap_ : 1024;
    while (new_cap < n) new_cap <<= 1;
    size_t bytes = new_cap * sizeof(T);
    T* p = nullptr;
    if (bytes >= (2ULL << 20)) {
      void* vp = nullptr;
      if (posix_memalign(&vp, 2ULL << 20, bytes) == 0 && vp) {
        p = static_cast<T*>(vp);
        madvise(p, bytes, MADV_HUGEPAGE);
        if (data_ && size_ > 0) std::memcpy(p, data_, size_ * sizeof(T));
        std::free(data_);
      }
    }
    if (!p) {
      p = static_cast<T*>(std::realloc(data_, bytes));
      if (!p) std::abort();
    }
    data_ = p;
    cap_ = new_cap;
  }

  void prefault() {
    if (!data_ || cap_ == 0) return;
    std::memset(data_, 0, cap_ * sizeof(T));
  }

  inline T* alloc_uninit(size_t n) {
    if (size_ + n > cap_) reserve(size_ + n);
    T* out = data_ + size_;
    size_ += n;
    return out;
  }

  inline void resize(size_t n) {
    if (n > cap_) reserve(n);
    size_ = n;
  }

  inline void push_back(const T& v) {
    if (size_ == cap_) reserve(cap_ ? (cap_ << 1) : 1024);
    data_[size_++] = v;
  }

  inline T& emplace_zero() {
    if (size_ == cap_) reserve(cap_ ? (cap_ << 1) : 1024);
    T& ref = data_[size_++];
    std::memset(&ref, 0, sizeof(T));
    return ref;
  }
};

static constexpr int UCI_MAX_LEGAL = 218;
static constexpr size_t NN_CACHE_BITS = 20;      // 1,048,576 entries (~280 MB)
static constexpr size_t NN_CACHE_SIZE = 1ULL << NN_CACHE_BITS;
static constexpr size_t NN_CACHE_MASK = NN_CACHE_SIZE - 1;
static constexpr size_t DAG_TT_BITS = 22;        // 4,194,304 slots (~64 MB)
static constexpr size_t DAG_TT_SIZE = 1ULL << DAG_TT_BITS;
static constexpr size_t DAG_TT_MASK = DAG_TT_SIZE - 1;
static constexpr size_t MAX_LOW_NODES = 6000000;
static constexpr size_t MAX_EDGES = 32000000;
static constexpr size_t MAX_COMPACT_NODES = 16384;    // <= 1.0 MB bounded compaction scratch
static constexpr size_t MAX_COMPACT_EDGES = 400000;   // <= 6.4 MB bounded compaction scratch

struct LowNode {
  uint64_t hash;
  uint32_t first_edge;
  uint16_t num_edges;
  int8_t   term_state;    // 0=open, -1=proven loss for STM, 1=proven win for STM, 2=perm draw
  uint8_t  expanded;      // 0=unexpanded, 1=expanded with edges, 2=capped leaf (no edge alloc)
  uint8_t  mate_ply;
  uint8_t  flags;         // bit 0: forced_single, bit 1: root_guarded, bit 2: root_retempered
  uint8_t  touched_edges; // prefix [0..touched_edges-1] may be visited/linked
  uint8_t  sorted_k;      // prefix [0..sorted_k-1] holds exact top-sorted_k edges by descending prior
  uint32_t visits;
  uint32_t in_flight;
  float    weight_sum; // sum of uncertainty*depth weights (equals visits when disabled)
  float    wl_sum;
  float    wl_sq_sum;
  float    d_sum;
  float    unc_sum;    // weighted sum of sigma_nn for F4b certainty-gated prior damping
  float    q_leaf;
  float    err_leaf;   // raw sigma_nn = sqrt(err_head)
  float    q_soft;     // Boltzmann soft-minimax Q from this node's STM POV
  float    mlh;

  inline bool forced_single() const { return (flags & 1u) != 0; }
  inline bool root_guarded() const { return (flags & 2u) != 0; }
  inline bool root_retempered() const { return (flags & 4u) != 0; }
  inline void set_forced_single() { flags |= 1u; }
  inline void set_root_guarded() { flags |= 2u; }
  inline void set_root_retempered() { flags |= 4u; }
};
static_assert(sizeof(LowNode) == 64, "LowNode must be 64 bytes");

struct Edge {
  uint32_t child_node;      // 0 = not yet created/linked; >0 = index in nodes[]
  uint32_t visits;          // edge-specific visits (for PUCT denominator & root counts)
  float    prior;           // policy prior
  uint16_t move_data;       // 16-bit Move::data
  uint16_t in_flight_flags; // bits 0..14: in_flight (max 32767), bit 15: rule50_reset

  inline uint32_t in_flight() const { return in_flight_flags & 0x7FFFu; }
  inline bool r50_reset() const { return (in_flight_flags & 0x8000u) != 0; }
  inline void inc_in_flight() {
    if ((in_flight_flags & 0x7FFFu) < 0x7FFFu) in_flight_flags += 1;
  }
  inline void dec_in_flight() {
    if (in_flight_flags & 0x7FFFu) in_flight_flags -= 1;
  }
  inline void clear_in_flight() { in_flight_flags &= 0x8000u; }
};
static_assert(sizeof(Edge) == 16, "Edge must be 16 bytes");

struct DagTTEntry {
  uint64_t hash;
  uint32_t node_idx;   // 0 = empty
  uint32_t gen;        // generation tag for O(1) clear!
};

struct CacheEntry {
  uint64_t hash = 0;
  float wl = 0.0f;
  float d = 0.0f;
  float mlh = 0.5f;
  float err_sig = 0.215f;
  uint16_t num_legal = 0;
  uint8_t valid = 0;
  uint16_t q_probs[128]{};
};

struct UciConfig {
  float cpuct;
  float cpuct_root;
  float cpuct_base;
  float cpuct_factor;
  float fpu_red;
  float fpu_red_root;
  float soft_beta;    // 0.0 = standard mean Q; e.g. 3.0-4.0 = Boltzmann soft-minimax backup
  float ro_q_weight;  // 0.0 = standard Q-verified visits; e.g. 10.0 = smooth Q-LCB root readout
  float ro_lcb_k;     // e.g. 0.7
  float spf;          // SmartPruningFactor (e.g. 1.33)
  int   minibatch;    // e.g. 128
  int   max_coll;     // e.g. 256
  int   use_cache;    // 1 = enable NNCache
  int   compute_tac;  // 1 = pack 16 tactical planes (in_c==53), 0 = skip (in_c==34)
  int   use_dag;      // 1 = enable DAG LowNode transposition sharing, 0 = pure tree
  // UCI v5 additions (appended at end for backward compatibility!)
  int   use_unc_weight; // 1 = PR #2412 uncertainty weighting
  float unc_mid;        // default 0.215f (median sigma_nn)
  float unc_slope;      // default 25.0f
  float unc_base;       // default 0.54f
  float unc_scale;      // default 0.65f
  float unc_cap;        // default 1.22f
  float depth_alpha;    // Track 2D sublinear relative-depth weight: 1 + alpha * sqrt(dd), default 0.35f
  float cert_beta;      // Track 3A F4b certainty-gated prior damping beta, default 0.70f
  // Wave 0.2/0.3 opt-in A/B additions (appended at end for ABI backward compatibility!)
  float vl_q;           // 0.0f = Lc0 visit-only virtual loss; >0 = Q virtual loss penalty
  float pst_root;       // 0.0f = unchanged (use pst); >0 = root policy softmax temperature
  float pst;            // GPU policy softmax temperature (used for pst/pst_root re-tempering)
  // Track 2 Part 1 (A1) Variance-Aware PUCT (appended at end for ABI backward compatibility!)
  float puct_v_scale;   // 0.0f = OFF; >0 = KataGo variance-scaled cpuct
  float puct_v_prior_w; // default 2.0f; prior weight for empirical variance regularization
  // Track 2 Part 2 (A4) Tilps/lc0 prior_damp_blunder (77a06c79)
  float prior_damp_beta;       // 0.0f = OFF; Lc0 default 8.0f
  float prior_damp_margin;     // default 0.08f
  int   prior_damp_min_visits; // default 8
  float prior_damp_ramp_k;     // default 24.0f
  float prior_damp_floor;      // default 0.05f
  // Track 2 Part 2 (A5) Tilps/lc0 fresh_visit_readout (b9845c5f)
  float fresh_ro_min_share;        // 0.0f = OFF; Lc0 default 0.65f
  float fresh_ro_max_leader_share; // default 0.10f
  float fresh_ro_min_q_margin;     // default 0.015f
  int   fresh_ro_min_nodes;        // default 64
  // Stage 1 SF13-Sprint opt-in levers (appended at end for ABI backward compatibility!)
  int   dyn_coll_min;              // 0 = OFF (use static max_coll); >0 = Lc0 MaxCollisionVisitsScaling min
  int   dyn_coll_max;              // default 384; max collisions at deep trees (N >= 16000)
  int   max_ooo_mult;              // 0 = OFF; >0 = cap resolved_cnt < max_ooo_mult * target_b
  float mlh_quad;                  // 0.0f = OFF; >0 = Lc0 MovesLeftQuadraticFactor (gated |Q|>mlh_thresh)
  float mlh_thresh;                // default 0.50f
  float mlh_max_eff;               // default 0.025f
  float mlh_slope;                 // default 0.15f
  float cq_fpu_alpha;              // 0.0f = OFF; >0 = action-specific child_q FPU tilt/penalty
  int   cq_fpu_mode;               // 0 = blend (1-a)*fpu + a*cq_i; 1 = penalty-only below (parent_q - 0.08)
};

struct PendingLeaf {
  uint32_t node_path[128];
  uint32_t edge_path[128]; // edge_path[k] connects node_path[k] -> node_path[k+1]
  int path_len;
  uint64_t cache_key;
  Board board;
  Board prev;
  bool has_prev;
  Move moves[UCI_MAX_LEGAL];
  int num_moves;
  uint8_t r0;
  uint8_t r1;
};

struct UciEngine {
  UciConfig cfg;
  PodVec<LowNode> nodes; // index 0 is dummy sentinel; valid nodes start at 1!
  PodVec<Edge> edges;
  PodVec<DagTTEntry> dag_tt;
  uint32_t tt_gen = 1;
  uint32_t root_idx = 1;

  Board root_board;
  Board prev_board;
  bool has_prev = false;
  uint64_t hash_hist[1024]{};
  int hist_len = 0;
  uint64_t hist_dup_hashes[64]{};
  int hist_dup_cnt = 0;
  bool hist_dup_overflow = false;

  // Per-search root path-dependent draw flags (cleared on set_position/clear_tree; never mutates shared DAG!)
  uint8_t root_edge_draw[UCI_MAX_LEGAL]{};

  // Snapshot of root child visits at set_position() for A5 fresh_visit_readout (0 bytes in LowNode/Edge!)
  uint32_t root_init_edge_visits[UCI_MAX_LEGAL]{};
  uint16_t root_init_edge_moves[UCI_MAX_LEGAL]{};
  int root_init_edge_cnt = 0;

  // L2-resident path-prefix Board cache (~224 KB) to avoid replaying 15-25 make_move()s from root
  static constexpr size_t PBC_SIZE = 1024;
  static constexpr size_t PBC_MASK = PBC_SIZE - 1;
  struct PathBoardEntry {
    uint64_t path_hash;
    uint32_t node_idx;
    uint32_t gen;
    Board board;
  };
  PathBoardEntry pbc[PBC_SIZE]{};
  uint32_t pbc_gen = 1;

  PodVec<CacheEntry> cache;
  std::vector<PendingLeaf> pending[2];
  std::vector<uint32_t> coll_nodes[2];
  std::vector<uint32_t> coll_edges[2];
  PodVec<LowNode> compact_nodes;
  PodVec<Edge> compact_edges;
  PodVec<int8_t> edge_cq;         // allocated ONLY when cfg.cq_fpu_alpha > 0
  PodVec<int8_t> compact_edge_cq; // allocated ONLY when cfg.cq_fpu_alpha > 0
  std::vector<int8_t> cache_cq;   // allocated ONLY when cfg.cq_fpu_alpha > 0 && cfg.use_cache
  std::vector<uint32_t> compact_queue;
  float sqrt_tbl[128]{};
  float depth_mult[128]{};
  float inv_1p[1024]{};
  float inv_cpuct_base = 1.0f;

  uint64_t cache_hits = 0;
  uint64_t cache_probes = 0;
  uint64_t dag_hits = 0;
  uint64_t forced_skips = 0;
  uint64_t batches_total = 0;
  uint64_t evals_total = 0;
  uint64_t coll_total = 0;
  uint64_t resolved_total = 0;
  uint64_t path_len_sum = 0;
  uint64_t path_cnt = 0;

  UciEngine(const UciConfig& c) : cfg(c) {
    T();
    inv_cpuct_base = 1.0f / std::max(1.0f, cfg.cpuct_base);
    for (int i = 0; i < 128; ++i) {
      sqrt_tbl[i] = std::sqrt((float)i);
      depth_mult[i] = (cfg.depth_alpha > 0.0f && i > 0) ? (1.0f + cfg.depth_alpha * sqrt_tbl[i]) : 1.0f;
    }
    for (int i = 0; i < 1024; ++i) inv_1p[i] = 1.0f / (1.0f + (float)i);
    nodes.reserve(1048576);
    nodes.prefault();
    edges.reserve(8388608);
    edges.prefault();
    if (cfg.use_dag) {
      dag_tt.reserve(DAG_TT_SIZE);
      dag_tt.resize(DAG_TT_SIZE);
      dag_tt.prefault();
    }
    if (cfg.use_cache) {
      cache.reserve(NN_CACHE_SIZE);
      cache.resize(NN_CACHE_SIZE);
      cache.prefault();
    }
    pending[0].reserve(256);
    pending[1].reserve(256);
    coll_nodes[0].reserve(16384);
    coll_nodes[1].reserve(16384);
    coll_edges[0].reserve(16384);
    coll_edges[1].reserve(16384);
    compact_nodes.reserve(MAX_COMPACT_NODES + 8);
    compact_nodes.prefault();
    compact_edges.reserve(MAX_COMPACT_EDGES + 256);
    compact_edges.prefault();
    if (cfg.cq_fpu_alpha > 0.0f) {
      edge_cq.reserve(8388608);
      edge_cq.prefault();
      compact_edge_cq.reserve(MAX_COMPACT_EDGES + 256);
      compact_edge_cq.prefault();
      if (cfg.use_cache) {
        cache_cq.assign((size_t)NN_CACHE_SIZE * 128u, (int8_t)0);
      }
    }
    compact_queue.reserve(MAX_COMPACT_NODES + 8);
    compact_queue.resize(MAX_COMPACT_NODES + 8);
    std::memset(compact_queue.data(), 0, compact_queue.size() * sizeof(uint32_t));
    compact_queue.clear();
    new_game();
  }

  inline void clear_pbc() {
    if (++pbc_gen == 0) {
      std::memset(pbc, 0, sizeof(pbc));
      pbc_gen = 1;
    }
  }

  inline void rebuild_hist_dups() {
    hist_dup_cnt = 0;
    hist_dup_overflow = false;
    for (int i = 0; i < hist_len; ++i) {
      int c = 0;
      for (int j = 0; j < i; ++j) {
        if (hash_hist[j] == hash_hist[i]) ++c;
      }
      if (c == 1) {
        if (hist_dup_cnt < 64) hist_dup_hashes[hist_dup_cnt++] = hash_hist[i];
        else hist_dup_overflow = true;
      }
    }
  }

  inline bool in_hist_dups(uint64_t h) const {
    if (__builtin_expect(hist_dup_cnt == 0 && !hist_dup_overflow, 1)) return false;
    if (__builtin_expect(hist_dup_overflow, 0)) {
      int hc = 0;
      for (int i = hist_len - 1; i >= 0; --i) {
        if (hash_hist[i] == h && ++hc >= 2) return true;
      }
      return false;
    }
    for (int i = 0; i < hist_dup_cnt; ++i) {
      if (hist_dup_hashes[i] == h) return true;
    }
    return false;
  }

  inline uint32_t alloc_node(uint64_t h) {
    uint32_t idx = (uint32_t)nodes.size();
    LowNode& nd = nodes.emplace_zero();
    nd.hash = h;
    return idx;
  }

  inline uint32_t dag_lookup(uint64_t h) const {
    if (!cfg.use_dag) return 0;
    const DagTTEntry& e = dag_tt[h & DAG_TT_MASK];
    if (e.gen == tt_gen && e.hash == h && e.node_idx > 0 && e.node_idx < nodes.size()) {
      return e.node_idx;
    }
    return 0;
  }

  inline void dag_insert(uint64_t h, uint32_t idx) {
    if (!cfg.use_dag) return;
    DagTTEntry& e = dag_tt[h & DAG_TT_MASK];
    e.hash = h;
    e.node_idx = idx;
    e.gen = tt_gen;
  }

  void clear_tree() {
    nodes.clear();
    edges.clear();
    nodes.emplace_zero(); // sentinel 0
    edges.emplace_zero(); // sentinel 0
    while (edges.size() & 3u) edges.emplace_zero(); // 64B cache-line align first_edge
    if (cfg.cq_fpu_alpha > 0.0f) {
      edge_cq.resize(edges.size());
      std::memset(edge_cq.data(), 0, edge_cq.size());
    }
    ++tt_gen;
    if (tt_gen == 0) {
      std::memset(dag_tt.data(), 0, dag_tt.size() * sizeof(DagTTEntry));
      tt_gen = 1;
    }
    root_idx = alloc_node(root_board.hash);
    dag_insert(root_board.hash, root_idx);
    std::memset(root_edge_draw, 0, sizeof(root_edge_draw));
    root_init_edge_cnt = 0;
    clear_pbc();
  }

  void new_game() {
    root_board.set_startpos();
    has_prev = false;
    hist_len = 1;
    hash_hist[0] = root_board.hash;
    hist_dup_cnt = 0;
    hist_dup_overflow = false;
    clear_tree();
    pending[0].clear();
    pending[1].clear();
    coll_nodes[0].clear();
    coll_nodes[1].clear();
    coll_edges[0].clear();
    coll_edges[1].clear();
    cache_hits = 0;
    cache_probes = 0;
    dag_hits = 0;
    forced_skips = 0;
    batches_total = 0;
    evals_total = 0;
    coll_total = 0;
    resolved_total = 0;
    path_len_sum = 0;
    path_cnt = 0;
  }

  static Move parse_uci_move(const Board& b, const std::string& s) {
    if (s.size() < 4) return Move();
    int fr = (s[1] - '1') * 8 + (s[0] - 'a');
    int to = (s[3] - '1') * 8 + (s[2] - 'a');
    int pr = -1;
    if (s.size() >= 5) {
      char c = s[4];
      if (c == 'n' || c == 'N') pr = 0;
      else if (c == 'b' || c == 'B') pr = 1;
      else if (c == 'r' || c == 'R') pr = 2;
      else if (c == 'q' || c == 'Q') pr = 3;
    }
    Move legal[UCI_MAX_LEGAL];
    int n = b.gen_legal(legal);
    for (int i = 0; i < n; ++i) {
      if (legal[i].from() == fr && legal[i].to() == to) {
        if (legal[i].type() == MT_PROMO) {
          if (legal[i].promo_idx() == pr) return legal[i];
        } else if (pr == -1) {
          return legal[i];
        }
      }
    }
    return Move();
  }

  uint32_t set_position(const char* fen, const char* moves_str) {
    Board b;
    if (!fen || std::strlen(fen) == 0 || std::strcmp(fen, "startpos") == 0) {
      b.set_startpos();
    } else {
      b.set_fen(fen);
    }
    uint64_t new_hist[1024];
    int new_hlen = 0;
    new_hist[new_hlen++] = b.hash;

    Board prev = b;
    bool hp = false;
    std::vector<Move> mv_list;
    if (moves_str && std::strlen(moves_str) > 0) {
      const char* p = moves_str;
      while (*p) {
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
        if (!*p) break;
        const char* q = p;
        while (*q && *q != ' ' && *q != '\t' && *q != '\r' && *q != '\n') ++q;
        std::string tok(p, q - p);
        p = q;
        Move m = parse_uci_move(b, tok);
        if (m.is_null()) break;
        prev = b;
        hp = true;
        b.make_move(m);
        mv_list.push_back(m);
        if (new_hlen < 1020) new_hist[new_hlen++] = b.hash;
      }
    }

    // Attempt exact tree/DAG reuse from previous root_board!
    uint32_t reused = 0;
    if (root_idx > 0 && root_idx < nodes.size() && nodes[root_idx].expanded == 1 && new_hlen >= hist_len) {
      int diff = new_hlen - hist_len;
      if (diff == 0 && b.hash == root_board.hash) {
        reused = root_idx;
      } else if ((diff == 1 || diff == 2) && (int)mv_list.size() >= diff &&
                 new_hist[hist_len - 1] == root_board.hash) {
        uint32_t cur = root_idx;
        bool ok = true;
        for (int step = diff; step >= 1; --step) {
          Move target_m = mv_list[mv_list.size() - step];
          const LowNode& u = nodes[cur];
          if (u.expanded != 1 || !u.first_edge) { ok = false; break; }
          uint32_t found = 0;
          for (uint16_t i = 0; i < u.num_edges; ++i) {
            const Edge& e = edges[u.first_edge + i];
            if (e.move_data == target_m.data && e.child_node > 0) {
              found = e.child_node;
              break;
            }
          }
          if (!found) { ok = false; break; }
          cur = found;
        }
        if (ok) reused = cur;
      }
    }
    // Also check DAG TT directly if direct edge walk missed a transposition!
    if (reused == 0 && cfg.use_dag && new_hlen >= hist_len && new_hlen - hist_len <= 2) {
      uint32_t tt_n = dag_lookup(b.hash);
      if (tt_n > 0 && nodes[tt_n].expanded == 1 && nodes[tt_n].term_state == 0 && nodes[tt_n].visits >= 2) {
        reused = tt_n;
      }
    }

    root_board = b;
    prev_board = prev;
    has_prev = hp;
    hist_len = new_hlen;
    std::memcpy(hash_hist, new_hist, new_hlen * sizeof(uint64_t));
    rebuild_hist_dups();
    clear_pbc();
    bool had_pending = !pending[0].empty() || !pending[1].empty() ||
                       !coll_nodes[0].empty() || !coll_nodes[1].empty();
    pending[0].clear();
    pending[1].clear();
    coll_nodes[0].clear();
    coll_nodes[1].clear();
    coll_edges[0].clear();
    coll_edges[1].clear();
    std::memset(root_edge_draw, 0, sizeof(root_edge_draw));

    if (!had_pending && reused > 0 && nodes[reused].expanded == 1 && nodes[reused].term_state == 0 &&
        nodes[reused].visits >= 2) {
      root_idx = reused;
      if (edges.size() >= 20000000 || nodes.size() >= 4500000) {
        compact_tree();
      }
      if (nodes[root_idx].expanded == 1) {
        nodes[root_idx].touched_edges = (uint8_t)nodes[root_idx].num_edges;
        nodes[root_idx].sorted_k = (uint8_t)nodes[root_idx].num_edges;
        run_root_tactical_guard(root_idx, root_board);
        maybe_retemper_root(root_idx);
        // Populate per-search root path-dependent draw flags without mutating shared DAG edges
        const LowNode& r = nodes[root_idx];
        uint32_t fe = r.first_edge;
        int cnt = std::min((int)r.num_edges, UCI_MAX_LEGAL);
        for (int i = 0; i < cnt; ++i) {
          Board nb = root_board;
          nb.make_move(Move(edges[fe + i].move_data));
          bool hit_rep = (count_reps(nb.hash, nullptr, 0) >= 2);
          bool hit_r50 = false;
          if (!hit_rep && nb.rule50 >= 100) {
            if (!nb.in_check()) {
              hit_r50 = true;
            } else {
              Move tmp_m[UCI_MAX_LEGAL];
              if (nb.gen_legal(tmp_m) > 0) hit_r50 = true;
            }
          }
          if (hit_rep || hit_r50) root_edge_draw[i] = 1;
        }
      }
    } else {
      clear_tree();
    }

    // Snapshot initial root child visits for A5 fresh_visit_readout (abandoned tree-reuse leader override)
    root_init_edge_cnt = 0;
    if (root_idx > 0 && root_idx < nodes.size() && nodes[root_idx].expanded == 1 && nodes[root_idx].visits > 0) {
      const LowNode& r = nodes[root_idx];
      uint32_t fe = r.first_edge;
      int cnt = std::min((int)r.num_edges, UCI_MAX_LEGAL);
      bool any_nonzero = false;
      for (int i = 0; i < cnt; ++i) {
        root_init_edge_visits[i] = edges[fe + i].visits;
        root_init_edge_moves[i] = edges[fe + i].move_data;
        if (edges[fe + i].visits > 0) any_nonzero = true;
      }
      if (any_nonzero) root_init_edge_cnt = cnt;
    }
    return nodes[root_idx].visits;
  }

  void compact_tree() {
    if (root_idx == 0 || root_idx >= nodes.size() || nodes[root_idx].in_flight != 0) {
      clear_tree();
      return;
    }
    compact_nodes.clear();
    compact_edges.clear();
    if (cfg.cq_fpu_alpha > 0.0f) compact_edge_cq.clear();
    compact_queue.clear();

    compact_nodes.emplace_zero(); // sentinel 0
    compact_edges.emplace_zero(); // sentinel 0
    if (cfg.cq_fpu_alpha > 0.0f) compact_edge_cq.emplace_zero();

    // Use nodes[old_u].in_flight (guaranteed 0 between searches) as zero-alloc remap table!
    compact_nodes.push_back(nodes[root_idx]);
    compact_nodes[1].in_flight = 0;
    nodes[root_idx].in_flight = 1;
    compact_queue.push_back(root_idx);

    for (size_t qi = 0; qi < compact_queue.size(); ++qi) {
      uint32_t old_u = compact_queue[qi];
      uint32_t new_u = nodes[old_u].in_flight;
      const LowNode& old_nd = nodes[old_u];

      if (old_nd.expanded == 1 && old_nd.num_edges > 0 && old_nd.first_edge > 0 &&
          (size_t)old_nd.first_edge + old_nd.num_edges <= edges.size()) {
        size_t new_ch_cnt = 0;
        for (uint16_t i = 0; i < old_nd.num_edges; ++i) {
          uint32_t old_ch = edges[old_nd.first_edge + i].child_node;
          if (old_ch > 0 && old_ch < nodes.size() && nodes[old_ch].in_flight == 0) {
            ++new_ch_cnt;
          }
        }
        bool fits = (compact_edges.size() + old_nd.num_edges <= MAX_COMPACT_EDGES) &&
                    (compact_nodes.size() + new_ch_cnt <= MAX_COMPACT_NODES);
        if (fits) {
          uint32_t new_fe = (uint32_t)compact_edges.size();
          compact_nodes[new_u].first_edge = new_fe;
          Edge* dst_e = compact_edges.alloc_uninit(old_nd.num_edges);
          int8_t* dst_cq = (cfg.cq_fpu_alpha > 0.0f) ? compact_edge_cq.alloc_uninit(old_nd.num_edges) : nullptr;
          for (uint16_t i = 0; i < old_nd.num_edges; ++i) {
            Edge e = edges[old_nd.first_edge + i];
            if (dst_cq) dst_cq[i] = edge_cq[old_nd.first_edge + i];
            e.clear_in_flight();
            uint32_t old_ch = e.child_node;
            if (old_ch > 0 && old_ch < nodes.size()) {
              uint32_t new_ch = nodes[old_ch].in_flight;
              if (new_ch == 0) {
                new_ch = (uint32_t)compact_nodes.size();
                nodes[old_ch].in_flight = new_ch;
                compact_nodes.push_back(nodes[old_ch]);
                compact_nodes[new_ch].in_flight = 0;
                compact_queue.push_back(old_ch);
              }
              e.child_node = new_ch;
            } else {
              e.child_node = 0;
            }
            dst_e[i] = e;
          }
        } else {
          // Bounded frontier truncation: preserve exact visits/wl_sum on leaf;
          // mark unexpanded so it re-expands cleanly from NNCache if revisited.
          compact_nodes[new_u].expanded = 0;
          compact_nodes[new_u].first_edge = 0;
          compact_nodes[new_u].num_edges = 0;
          compact_nodes[new_u].flags = 0;
          compact_nodes[new_u].touched_edges = 0;
          compact_nodes[new_u].sorted_k = 0;
          compact_nodes[new_u].q_soft = (compact_nodes[new_u].weight_sum > 0.0f)
                                            ? (compact_nodes[new_u].wl_sum / compact_nodes[new_u].weight_sum)
                                            : compact_nodes[new_u].q_leaf;
        }
      } else {
        compact_nodes[new_u].first_edge = 0;
        compact_nodes[new_u].num_edges = 0;
      }
    }

    // Copy back in-place WITHOUT swap(): preserves nodes/edges capacity -> ZERO munmap / page faults!
    nodes.resize(compact_nodes.size());
    std::memcpy(nodes.data(), compact_nodes.data(), compact_nodes.size() * sizeof(LowNode));
    edges.resize(compact_edges.size());
    std::memcpy(edges.data(), compact_edges.data(), compact_edges.size() * sizeof(Edge));
    if (cfg.cq_fpu_alpha > 0.0f) {
      edge_cq.resize(compact_edge_cq.size());
      std::memcpy(edge_cq.data(), compact_edge_cq.data(), compact_edge_cq.size());
    }
    root_idx = 1;
    clear_pbc();

    if (cfg.use_dag) {
      ++tt_gen;
      if (tt_gen == 0) {
        std::memset(dag_tt.data(), 0, dag_tt.size() * sizeof(DagTTEntry));
        tt_gen = 1;
      }
      for (uint32_t i = 1; i < (uint32_t)nodes.size(); ++i) {
        if (nodes[i].term_state != 2) {
          dag_insert(nodes[i].hash, i);
        }
      }
    }
  }

  int count_reps(uint64_t h, const uint64_t* tree_h, int tree_len) const {
    int c = 0;
    for (int i = hist_len - 1; i >= 0; --i) {
      if (hash_hist[i] == h) ++c;
    }
    for (int i = 0; i < tree_len; ++i) {
      if (tree_h[i] == h) ++c;
    }
    return c;
  }

  inline bool is_tree_rep_fast(uint64_t h, const uint64_t* tree_h, int tree_len, int r50) const {
    if (r50 < 4) return false;
    const int min_i = std::max(0, tree_len - r50);
    for (int i = tree_len - 2; i >= min_i; i -= 2) {
      if (tree_h[i] == h) return true;
    }
    return in_hist_dups(h);
  }

  static inline float fast_logf(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    int32_t e = (int32_t)((bits - 0x3f3504f3u) >> 23);
    uint32_t mbits = bits - ((uint32_t)e << 23);
    float m;
    std::memcpy(&m, &mbits, 4);
    float mp1 = m + 1.0f;
    float r = _mm_cvtss_f32(_mm_rcp_ss(_mm_set_ss(mp1)));
    r = r * (2.0f - mp1 * r); // 24-bit full float32 reciprocal without vdivss
    float z = (m - 1.0f) * r;
    float z2 = z * z;
    float p = z * (2.0f + z2 * (0.66666667f + z2 * (0.4f + z2 * 0.28571429f)));
    return (float)e * 0.69314718056f + p;
  }

  inline float calc_unc_weight(float sig) const {
    if (!cfg.use_unc_weight) return 1.0f;
    float e = std::clamp(sig, 0.02f, 0.90f);
    float ex = cfg.unc_slope * (e - cfg.unc_mid);
    float sc = (ex < -20.0f) ? cfg.unc_scale : ((ex > 20.0f) ? 0.0f : cfg.unc_scale / (1.0f + std::exp(ex)));
    return std::min(cfg.unc_cap, cfg.unc_base + sc);
  }

  inline float get_cpuct(uint32_t parent_n, bool is_root) const {
    float base_c = is_root ? cfg.cpuct_root : cfg.cpuct;
    float x = ((float)parent_n + 1.0f) * inv_cpuct_base;
    float lg = (x < 0.04f) ? (x * (1.0f - 0.5f * x)) : fast_logf(1.0f + x);
    return base_c + cfg.cpuct_factor * lg;
  }

  inline float calc_puct_v_mult(const LowNode& nd) const {
    float q_mean = nd.wl_sum / nd.weight_sum;
    float emp_var = std::max(0.0f, nd.wl_sq_sum / nd.weight_sum - q_mean * q_mean);
    float pw = std::max(0.1f, cfg.puct_v_prior_w);
    float reg_var = (nd.weight_sum * emp_var + pw * 0.16f) / (nd.weight_sum + pw);
    float stdev = std::sqrt(reg_var);
    return std::clamp(1.0f + cfg.puct_v_scale * (stdev / 0.40f - 1.0f), 0.60f, 1.80f);
  }

  inline float node_q(const LowNode& nd) const {
    return nd.q_soft;
  }

  inline float node_unc(const LowNode& nd) const {
    return (nd.weight_sum > 0.0f) ? (nd.unc_sum / nd.weight_sum) : (nd.err_leaf > 0.0f ? nd.err_leaf : 0.215f);
  }

  inline float apply_mlh_quad(float q, float parent_q, float parent_mlh, float child_mlh) const {
    float sign_q = (parent_q > 0.0f) ? 1.0f : -1.0f;
    float d_mlh = child_mlh - parent_mlh;
    float eff = std::clamp(cfg.mlh_slope * d_mlh, -cfg.mlh_max_eff, cfg.mlh_max_eff);
    return q - sign_q * cfg.mlh_quad * (parent_q * parent_q) * eff;
  }

  inline int effective_max_coll(uint32_t root_n) const {
    if (cfg.dyn_coll_min <= 0) return cfg.max_coll;
    int cmin = cfg.dyn_coll_min;
    int cmax = std::max(cmin, cfg.dyn_coll_max);
    if (root_n <= 64u) return cmin;
    if (root_n >= 16000u) return cmax;
    float t = (float)(root_n - 64u) / (16000.0f - 64.0f);
    return cmin + (int)std::lround((float)(cmax - cmin) * std::pow(t, 0.7f));
  }

  inline int select_edge_nonroot_fast(uint32_t u_idx) const {
    const LowNode& u = nodes[u_idx];
    const int ne = u.num_edges;
    if (ne <= 1) return 0;
    const int te = std::min<int>((int)u.touched_edges, ne);
    if (te == 0) return 0;

    const Edge* __restrict ep = edges.data() + u.first_edge;
    const LowNode* __restrict np = nodes.data();

    // Specialized te == 1 fast path (most common visited internal node: 1 child vs top unvisited prior!)
    if (te == 1) {
      const Edge& e0 = ep[0];
      const uint32_t ch0 = e0.child_node;
      if (ch0 > 0) __builtin_prefetch(np + ch0, 0, 1);
      const uint32_t ns0 = e0.visits + e0.in_flight();
      const uint32_t local_n = 1u + ns0;
      const float visited_p = (ns0 > 0) ? e0.prior : 0.0f;
      float cpuct = get_cpuct(local_n, false);
      if (__builtin_expect(cfg.puct_v_scale > 0.0f && u.weight_sum > 1e-4f, 0)) {
        cpuct *= calc_puct_v_mult(u);
      }
      const float c_sqrt = cpuct * std::sqrt((float)local_n);
      const float fpu = u.q_soft - cfg.fpu_red * std::sqrt(visited_p);
      float q0 = fpu;
      if (ch0 > 0) {
        const LowNode& ch = np[ch0];
        if (__builtin_expect(ch.term_state == 0, 1)) {
          if (ch.visits > 0) {
            q0 = -ch.q_soft;
            if (__builtin_expect(cfg.mlh_quad > 0.0f && std::fabs(u.q_soft) > cfg.mlh_thresh, 0)) {
              q0 = apply_mlh_quad(q0, u.q_soft, u.mlh, ch.mlh);
            }
            if (__builtin_expect(cfg.vl_q > 0.0f, 0)) {
              uint32_t inf_u = e0.in_flight();
              if (inf_u > 0) {
                float w = (ch.weight_sum > 0.0f) ? ch.weight_sum : (float)ch.visits;
                float inf = (float)inf_u;
                q0 = (q0 * w - cfg.vl_q * inf) / (w + inf);
              }
            }
          }
        } else if (ch.term_state == -1) {
          q0 = 1.50f - 0.002f * (float)ch.mate_ply;
        } else if (ch.term_state == 1) {
          q0 = -1.50f + 0.001f * (float)ch.mate_ply;
        } else if (ch.visits > 0) {
          q0 = -ch.q_soft;
        }
      }
      const float inv0 = (ns0 < 1024u) ? inv_1p[ns0] : (1.0f / (1.0f + (float)ns0));
      const float s0 = q0 + (c_sqrt * e0.prior) * inv0;
      const float s1 = fpu + c_sqrt * ep[1].prior;
      return (s1 > s0) ? 1 : 0;
    }

    uint32_t local_n = 1;
    float visited_p = 0.0f;
    for (int i = 0; i < te; ++i) {
      const Edge& e = ep[i];
      uint32_t en = e.visits + e.in_flight();
      local_n += en;
      if (en > 0) visited_p += e.prior;
      if (e.child_node > 0) __builtin_prefetch(np + e.child_node, 0, 1);
    }
    float cpuct = get_cpuct(local_n, false);
    if (__builtin_expect(cfg.puct_v_scale > 0.0f && u.weight_sum > 1e-4f, 0)) {
      cpuct *= calc_puct_v_mult(u);
    }
    const float c_sqrt = cpuct * std::sqrt((float)local_n);
    const float fpu = u.q_soft - cfg.fpu_red * std::sqrt(visited_p);

    int best_i = 0;
    float best_s = -1e9f;
    const float vl_q = cfg.vl_q;
    const bool do_mlh = (cfg.mlh_quad > 0.0f && std::fabs(u.q_soft) > cfg.mlh_thresh);
    if (__builtin_expect(vl_q <= 0.0f, 1)) {
      for (int i = 0; i < te; ++i) {
        const Edge& e = ep[i];
        float q = fpu;
        const uint32_t ch_idx = e.child_node;
        if (ch_idx > 0) {
          const LowNode& ch = np[ch_idx];
          if (__builtin_expect(ch.term_state == 0, 1)) {
            if (ch.visits > 0) {
              q = -ch.q_soft;
              if (__builtin_expect(do_mlh, 0)) q = apply_mlh_quad(q, u.q_soft, u.mlh, ch.mlh);
            }
          } else if (ch.term_state == -1) {
            q = 1.50f - 0.002f * (float)ch.mate_ply;
          } else if (ch.term_state == 1) {
            q = -1.50f + 0.001f * (float)ch.mate_ply;
          } else if (ch.visits > 0) {
            q = -ch.q_soft;
          }
        }
        const uint32_t ns = e.visits + e.in_flight();
        const float inv = (ns < 1024u) ? inv_1p[ns] : (1.0f / (1.0f + (float)ns));
        const float s = q + (c_sqrt * e.prior) * inv;
        if (s > best_s) {
          best_s = s;
          best_i = i;
        }
      }
    } else {
      for (int i = 0; i < te; ++i) {
        const Edge& e = ep[i];
        float q = fpu;
        const uint32_t ch_idx = e.child_node;
        const uint32_t inf_u = e.in_flight();
        if (ch_idx > 0) {
          const LowNode& ch = np[ch_idx];
          if (ch.term_state == -1) q = 1.50f - 0.002f * (float)ch.mate_ply;
          else if (ch.term_state == 1) q = -1.50f + 0.001f * (float)ch.mate_ply;
          else if (ch.visits > 0) {
            q = -ch.q_soft;
            if (__builtin_expect(do_mlh && ch.term_state == 0, 0)) q = apply_mlh_quad(q, u.q_soft, u.mlh, ch.mlh);
            if (inf_u > 0) {
              float w = (ch.weight_sum > 0.0f) ? ch.weight_sum : (float)ch.visits;
              float inf = (float)inf_u;
              q = (q * w - vl_q * inf) / (w + inf);
            }
          }
        }
        const uint32_t ns = e.visits + inf_u;
        const float inv = (ns < 1024u) ? inv_1p[ns] : (1.0f / (1.0f + (float)ns));
        const float s = q + (c_sqrt * e.prior) * inv;
        if (s > best_s) {
          best_s = s;
          best_i = i;
        }
      }
    }
    if (te < ne) {
      const float su = fpu + c_sqrt * ep[te].prior;
      if (su > best_s) best_i = te;
    }
    return best_i;
  }

  [[gnu::noinline]] int select_edge_root_fast(uint32_t u_idx) const {
    const LowNode& u = nodes[u_idx];
    const int ne = u.num_edges;
    if (ne <= 1) return 0;
    const Edge* __restrict ep = edges.data() + u.first_edge;
    const LowNode* __restrict np = nodes.data();

    uint32_t local_n = 1;
    float visited_p = 0.0f;
    int best_unvis_i = -1;
    float best_unvis_p = -1.0f;
    int active_idx[UCI_MAX_LEGAL];
    int n_act = 0;
    for (int i = 0; i < ne; ++i) {
      const Edge& e = ep[i];
      uint32_t en = e.visits + e.in_flight();
      uint32_t ch = e.child_node;
      uint8_t rd = root_edge_draw[i];
      if ((en | ch | rd) == 0) {
        if (e.prior > best_unvis_p) {
          best_unvis_p = e.prior;
          best_unvis_i = i;
        }
      } else {
        local_n += en;
        if (en > 0) visited_p += e.prior;
        if (ch > 0 && !rd) __builtin_prefetch(np + ch, 0, 1);
        active_idx[n_act++] = i;
      }
    }
    float cpuct = get_cpuct(local_n, true);
    if (cfg.puct_v_scale > 0.0f && u.weight_sum > 1e-4f) {
      cpuct *= calc_puct_v_mult(u);
    }
    const float c_sqrt = cpuct * std::sqrt((float)local_n);
    const float fpu = u.q_soft - cfg.fpu_red_root * std::sqrt(visited_p);

    int best_i = (best_unvis_i >= 0) ? best_unvis_i : 0;
    float best_s = (best_unvis_i >= 0) ? (fpu + c_sqrt * best_unvis_p) : -1e9f;
    const float vl_q = cfg.vl_q;
    const bool do_mlh = (cfg.mlh_quad > 0.0f && std::fabs(u.q_soft) > cfg.mlh_thresh);

    for (int k = 0; k < n_act; ++k) {
      int i = active_idx[k];
      const Edge& e = ep[i];
      float q = fpu;
      const uint32_t inf_u = e.in_flight();
      if (root_edge_draw[i]) {
        q = 0.0f;
      } else if (e.child_node > 0) {
        const LowNode& ch = np[e.child_node];
        if (ch.term_state == -1) q = 1.50f - 0.002f * (float)ch.mate_ply;
        else if (ch.term_state == 1) q = -1.50f + 0.001f * (float)ch.mate_ply;
        else if (ch.visits > 0) {
          q = -ch.q_soft;
          if (__builtin_expect(do_mlh && ch.term_state == 0, 0)) q = apply_mlh_quad(q, u.q_soft, u.mlh, ch.mlh);
          if (vl_q > 0.0f && inf_u > 0) {
            float w = (ch.weight_sum > 0.0f) ? ch.weight_sum : (float)ch.visits;
            float inf = (float)inf_u;
            q = (q * w - vl_q * inf) / (w + inf);
          }
        }
      }
      const uint32_t ns = e.visits + inf_u;
      const float inv = (ns < 1024u) ? inv_1p[ns] : (1.0f / (1.0f + (float)ns));
      const float s = q + (c_sqrt * e.prior) * inv;
      if (s > best_s || (s == best_s && i < best_i)) {
        best_s = s;
        best_i = i;
      }
    }
    return best_i;
  }

  [[gnu::noinline]] int select_edge_slow(uint32_t u_idx, bool is_root) const {
    const LowNode& u = nodes[u_idx];
    int ne = u.num_edges;
    if (ne <= 1) return 0;
    if (!is_root && u.touched_edges == 0) return 0;
    const Edge* __restrict ep = edges.data() + u.first_edge;
    const LowNode* __restrict np = nodes.data();
    const int scan_n = (is_root || cfg.cq_fpu_alpha > 0.0f) ? ne : std::min<int>(ne, (int)u.touched_edges + 1);
    uint32_t local_n = 1;
    float visited_p = 0.0f;
    float q_max_vis = -2.0f;
    uint32_t leader_n = 0;
    float leader_q = -2.0f;
    float cq_arr[UCI_MAX_LEGAL];
    float p_scale[UCI_MAX_LEGAL];
    for (int i = 0; i < scan_n; ++i) {
      if (ep[i].child_node > 0) __builtin_prefetch(np + ep[i].child_node, 0, 1);
    }
    for (int i = 0; i < scan_n; ++i) {
      const Edge& e = ep[i];
      uint32_t en = e.visits + e.in_flight();
      local_n += en;
      if (en > 0) visited_p += e.prior;
      p_scale[i] = 1.0f;
      cq_arr[i] = -2.0f;
      if (is_root && root_edge_draw[i]) {
        cq_arr[i] = 0.0f;
        if (e.visits >= 4 && 0.0f > q_max_vis) q_max_vis = 0.0f;
        if (e.visits > leader_n) { leader_n = e.visits; leader_q = 0.0f; }
      } else if (e.child_node > 0) {
        const LowNode& ch = np[e.child_node];
        if (ch.term_state == -1) {
          cq_arr[i] = 1.50f - 0.002f * (float)ch.mate_ply;
          if (e.visits > leader_n) { leader_n = e.visits; leader_q = 1.0f; }
        } else if (ch.term_state == 1) {
          cq_arr[i] = -1.50f + 0.001f * (float)ch.mate_ply;
          if (e.visits > leader_n) { leader_n = e.visits; leader_q = -1.0f; }
        } else if (ch.visits > 0) {
          float qv = -node_q(ch);
          cq_arr[i] = qv;
          if (e.visits >= 4 && qv > q_max_vis) q_max_vis = qv;
          if (e.visits > leader_n) { leader_n = e.visits; leader_q = qv; }
        }
      }
    }

    // F4b Certainty-Gated Prior Damping (c7_dag_cert_damp_f4b.patch, +17.4 Elo, +0.33 ply!)
    if (cfg.cert_beta > 0.0f && local_n >= 16 && q_max_vis > -1.5f) {
      float damped_mass = 0.0f;
      for (int i = 0; i < scan_n; ++i) {
        const Edge& e = ep[i];
        bool is_rd = is_root && root_edge_draw[i];
        if (e.visits >= 4 && (e.child_node > 0 || is_rd) && cq_arr[i] > -1.4f) {
          float dq_eff = (q_max_vis - cq_arr[i]) - 0.02f;
          if (dq_eff > 0.0f) {
            float unc = is_rd ? 0.02f : std::clamp(node_unc(np[e.child_node]), 0.02f, 0.90f);
            float sig_eff = std::sqrt((0.22f * 0.22f) / (float)e.visits + unc * unc);
            float z = dq_eff / std::max(1e-4f, sig_eff);
            float sc = 0.05f + 0.95f * std::exp(-cfg.cert_beta * z);
            p_scale[i] = sc;
            damped_mass += e.prior * (1.0f - sc);
          }
        }
      }
      float ren = std::min(2.50f, 1.0f / std::max(1e-6f, 1.0f - damped_mass));
      if (ren > 1.0001f) {
        for (int i = 0; i < scan_n; ++i) {
          if (ep[i].visits >= 4) p_scale[i] *= ren;
        }
      }
    }

    // A4: Tilps/lc0 prior_damp_blunder (77a06c79): exponential prior damping for confirmed suboptimal moves
    if (cfg.prior_damp_beta > 0.0f) {
      const uint32_t damp_min_n = (uint32_t)std::max(1, cfg.prior_damp_min_visits);
      if (local_n >= 2 * damp_min_n && leader_n >= damp_min_n) {
        const float damp_margin = cfg.prior_damp_margin;
        const float damp_ramp_k = cfg.prior_damp_ramp_k;
        const float damp_floor = std::clamp(cfg.prior_damp_floor, 0.0f, 1.0f);
        float damped_mass = 0.0f;
        for (int i = 0; i < scan_n; ++i) {
          const Edge& e = ep[i];
          bool is_rd = is_root && root_edge_draw[i];
          if (e.visits <= damp_min_n || (!is_rd && e.child_node == 0)) continue;
          float cq = 0.0f;
          if (!is_rd) {
            const LowNode& ch = np[e.child_node];
            if (ch.term_state == 0 && ch.visits == 0) continue;
            cq = (ch.term_state == -1) ? 1.0f : ((ch.term_state == 1) ? -1.0f : cq_arr[i]);
          }
          const float dq_eff = (leader_q - cq) - damp_margin;
          if (dq_eff > 0.0f) {
            const float n_ex = (float)(e.visits - damp_min_n);
            const float ramp = (damp_ramp_k > 0.0f) ? (n_ex / (n_ex + damp_ramp_k)) : 1.0f;
            const float mult =
                damp_floor +
                (1.0f - damp_floor) * std::exp(std::max(-20.0f, -cfg.prior_damp_beta * ramp * dq_eff));
            p_scale[i] *= mult;
            damped_mass += e.prior * (1.0f - mult);
          }
        }
        if (damped_mass > 1e-4f) {
          const float ren = std::min(2.5f, 1.0f / std::max(1e-6f, 1.0f - damped_mass));
          for (int i = 0; i < scan_n; ++i) {
            if (ep[i].visits >= damp_min_n) {
              p_scale[i] *= ren;
            }
          }
        }
      }
    }

    float sqrt_n = std::sqrt((float)local_n);
    float c = get_cpuct(local_n, is_root);
    if (cfg.puct_v_scale > 0.0f && u.weight_sum > 1e-4f) {
      c *= calc_puct_v_mult(u);
    }
    float parent_q = node_q(u);
    float fpu = parent_q - (is_root ? cfg.fpu_red_root : cfg.fpu_red) * std::sqrt(visited_p);

    int best_i = 0;
    float best_s = -1e9f;
    const float vl_q = cfg.vl_q;
    const bool do_mlh = (cfg.mlh_quad > 0.0f && std::fabs(parent_q) > cfg.mlh_thresh);
    const bool do_cq_fpu = (cfg.cq_fpu_alpha > 0.0f && (size_t)u.first_edge + (size_t)ne <= edge_cq.size());
    const int8_t* cq_ep = do_cq_fpu ? (edge_cq.data() + u.first_edge) : nullptr;
    constexpr float inv127 = 1.0f / 127.0f;
    for (int i = 0; i < scan_n; ++i) {
      const Edge& e = ep[i];
      float q;
      if (cq_arr[i] > -1.9f) {
        q = cq_arr[i];
        if (__builtin_expect(do_mlh && !(is_root && root_edge_draw[i]) && e.child_node > 0, 0)) {
          const LowNode& ch = np[e.child_node];
          if (ch.term_state == 0 && ch.visits > 0) q = apply_mlh_quad(q, parent_q, u.mlh, ch.mlh);
        }
      } else if (do_cq_fpu) {
        float cqi = (float)cq_ep[i] * inv127;
        if (cfg.cq_fpu_mode == 1) {
          float pen = std::max(0.0f, (parent_q - 0.08f) - cqi);
          q = fpu - cfg.cq_fpu_alpha * pen;
        } else {
          q = (1.0f - cfg.cq_fpu_alpha) * fpu + cfg.cq_fpu_alpha * cqi;
        }
      } else {
        q = fpu;
      }
      uint32_t inf_u = e.in_flight();
      if (vl_q > 0.0f && inf_u > 0 && !(is_root && root_edge_draw[i]) && e.child_node > 0) {
        const LowNode& ch = np[e.child_node];
        if (ch.term_state == 0 && ch.visits > 0) {
          float w = (ch.weight_sum > 0.0f) ? ch.weight_sum : (float)ch.visits;
          float inf = (float)inf_u;
          q = (q * w - vl_q * inf) / (w + inf);
        }
      }
      uint32_t ns = e.visits + inf_u;
      float ucb = c * (e.prior * p_scale[i]) * sqrt_n / (1.0f + (float)ns);
      float s = q + ucb;
      if (s > best_s) {
        best_s = s;
        best_i = i;
      }
    }
    return best_i;
  }

  inline void update_soft_q(LowNode& nd) {
    if (cfg.soft_beta <= 0.0f || nd.expanded != 1 || nd.num_edges == 0) return;
    uint32_t fe = nd.first_edge;
    float best_q = -2.0f;
    float cq[UCI_MAX_LEGAL];
    uint32_t cn[UCI_MAX_LEGAL];
    int ne = nd.num_edges;
    bool any = false;
    for (int i = 0; i < ne; ++i) {
      const Edge& e = edges[fe + i];
      if (e.child_node > 0 && nodes[e.child_node].visits > 0 && e.visits > 0) {
        const LowNode& ch = nodes[e.child_node];
        float q = (ch.term_state == -1) ? 1.0f : ((ch.term_state == 1) ? -1.0f : -node_q(ch));
        cq[i] = q;
        cn[i] = e.visits;
        if (q > best_q) best_q = q;
        any = true;
      } else {
        cn[i] = 0;
        cq[i] = 0.0f;
      }
    }
    if (!any) {
      nd.q_soft = nd.q_leaf;
      return;
    }
    float w_sum = 0.0f, wq_sum = 0.0f;
    const float beta = cfg.soft_beta;
    for (int i = 0; i < ne; ++i) {
      if (cn[i] == 0) continue;
      float w = (float)cn[i] * std::exp(beta * (cq[i] - best_q));
      w_sum += w;
      wq_sum += w * cq[i];
    }
    nd.q_soft = (nd.q_leaf + wq_sum) / (1.0f + w_sum);
  }

  void backprop(const uint32_t* node_path, const uint32_t* edge_path, int path_len,
                float wl, float d, float w_unc, float leaf_sig, bool clear_vl) {
    float v = wl;
    for (int k = path_len - 1; k >= 0; --k) {
      LowNode& nd = nodes[node_path[k]];
      if (clear_vl && nd.in_flight > 0) nd.in_flight -= 1;

      if (k < path_len - 1) {
        Edge& e = edges[edge_path[k]];
        if (clear_vl) e.dec_in_flight();
        e.visits += 1;

        // Exact MCTS Proven Win/Loss Solver propagation
        if (nd.expanded == 1 && nd.num_edges > 0) {
          const LowNode& ch = nodes[node_path[k + 1]];
          if (ch.term_state == -1) {
            uint8_t cand_ply = (uint8_t)std::min<int>(250, (int)ch.mate_ply + 1);
            if (nd.term_state != 1 || cand_ply < nd.mate_ply) {
              nd.term_state = 1;
              nd.mate_ply = cand_ply;
            }
            v = 1.0f;
            d = 0.0f;
            w_unc = cfg.use_unc_weight ? cfg.unc_cap : 1.0f;
            leaf_sig = 0.02f;
          } else if (ch.term_state == 1 && nd.term_state == 0) {
            bool all_lose = true;
            int max_ply = 0;
            uint32_t fe = nd.first_edge;
            for (uint16_t i = 0; i < nd.num_edges; ++i) {
              uint32_t cn = edges[fe + i].child_node;
              if (cn == 0 || nodes[cn].term_state != 1) { all_lose = false; break; }
              if (nodes[cn].mate_ply > max_ply) max_ply = nodes[cn].mate_ply;
            }
            if (all_lose) {
              nd.term_state = -1;
              nd.mate_ply = (uint8_t)std::min<int>(250, max_ply + 1);
              v = -1.0f;
              d = 0.0f;
              w_unc = cfg.use_unc_weight ? cfg.unc_cap : 1.0f;
              leaf_sig = 0.02f;
            }
          }
        }
      }

      int dd = (path_len - 1) - k;
      float wk = w_unc * depth_mult[dd];
      nd.visits += 1;
      nd.weight_sum += wk;
      nd.wl_sum += wk * v;
      nd.wl_sq_sum += wk * v * v;
      nd.d_sum += wk * d;
      nd.unc_sum += wk * leaf_sig;
      if (__builtin_expect(cfg.soft_beta > 0.0f, 0)) {
        if (k < path_len - 1 && nd.visits > 1 && nd.expanded == 1 && !nd.forced_single()) {
          update_soft_q(nd);
        } else {
          nd.q_soft = nd.wl_sum / nd.weight_sum;
        }
      } else {
        nd.q_soft = nd.wl_sum / nd.weight_sum;
      }
      v = -v;
    }
  }

  // Exact pure-rules leaf Mate-in-1 check: precomputes enemy-king attack & discovered-check masks ONCE per leaf
  static bool has_mate_in_1_fast(const Board& b, const Move* moves, int nm) {
    const auto& t = T();
    const Color us = b.stm;
    const Color them = static_cast<Color>(us ^ 1);
    const int eksq = std::countr_zero(b.pc[them][KING]);
    const uint64_t all = b.all_occ;

    const uint64_t chk_p = t.pawn_att[them][eksq];
    const uint64_t chk_n = t.knight_att[eksq];
    const uint64_t chk_b = t.bishop_att(eksq, all);
    const uint64_t chk_r = t.rook_att(eksq, all);
    const uint64_t chk_q = chk_b | chk_r;

    uint64_t dc_blockers = 0;
    const uint64_t our_occ = b.occ[us];
    const uint64_t their_occ = b.occ[them];
    uint64_t snipers =
        (t.rook_att(eksq, their_occ) & (b.pc[us][ROOK] | b.pc[us][QUEEN])) |
        (t.bishop_att(eksq, their_occ) & (b.pc[us][BISHOP] | b.pc[us][QUEEN]));
    while (snipers) {
      int ssq = std::countr_zero(snipers);
      snipers &= snipers - 1;
      uint64_t mid = t.between_bb[eksq][ssq] & our_occ;
      if (std::popcount(mid) == 1) dc_blockers |= mid;
    }

    const uint64_t chk_mask[6] = {chk_p, chk_n, chk_b, chk_r, chk_q, 0ULL};
    const int us_off = (int)us * 6;
    const bool has_dc = (dc_blockers != 0);
    for (int k = 0; k < nm; ++k) {
      const Move m = moves[k];
      const MoveType mt = m.type();
      bool may_check = (mt != MT_NORMAL);
      if (__builtin_expect(!may_check, 1)) {
        const int fr = m.from();
        const int to = m.to();
        const int p = (int)b.sq_piece[fr] - us_off;
        may_check = ((chk_mask[p] >> to) & 1ULL) != 0;
        if (__builtin_expect(!may_check && has_dc, 0)) {
          if (dc_blockers & (1ULL << fr)) {
            may_check = (t.line_bb[eksq][fr] & (1ULL << to)) == 0;
          }
        }
      }
      if (!may_check) continue;
      Board nb = b;
      nb.make_move(m);
      if (!nb.in_check()) continue;
      if (!nb.has_any_legal_move()) return true;
    }
    return false;
  }

  static bool has_mate_in_1(const Board& b) {
    Move ms[UCI_MAX_LEGAL];
    int n = b.gen_legal(ms);
    return has_mate_in_1_fast(b, ms, n);
  }

  void maybe_retemper_root(uint32_t u_idx) {
    if (cfg.pst_root <= 0.0f || cfg.pst <= 0.0f) return;
    if (u_idx == 0 || u_idx >= nodes.size()) return;
    LowNode& nd = nodes[u_idx];
    if (nd.expanded != 1 || nd.num_edges <= 1 || nd.root_retempered()) return;
    nd.set_root_retempered();
    float gamma = cfg.pst / cfg.pst_root;
    if (std::fabs(gamma - 1.0f) <= 1e-4f) return;

    uint32_t fe = nd.first_edge;
    int ne = nd.num_edges;
    float lp[UCI_MAX_LEGAL];
    float max_lp = -1e30f;
    for (int i = 0; i < ne; ++i) {
      float p = std::max(1e-7f, edges[fe + i].prior);
      lp[i] = gamma * std::log(p);
      if (lp[i] > max_lp) max_lp = lp[i];
    }
    float sum = 0.0f;
    for (int i = 0; i < ne; ++i) {
      lp[i] = std::exp(lp[i] - max_lp);
      sum += lp[i];
    }
    if (sum > 0.0f) {
      float inv_s = 1.0f / sum;
      for (int i = 0; i < ne; ++i) edges[fe + i].prior = lp[i] * inv_s;
    }
  }

  // Pure-rules root tactical guard (<0.15ms, 0 NN evals):
  // Runs once per root (both freshly expanded AND reused already-expanded roots):
  // 1. Immediate root Mate-in-1 detection
  // 2. Mark root moves allowing opponent Mate-in-1 as proven losses (avoid blunders!)
  // 3. Detect forced check Mate-in-2 (checks with <=10 replies where every reply allows Mate-in-1!)
  void run_root_tactical_guard(uint32_t u_idx, const Board& b) {
    if (u_idx == 0 || u_idx >= nodes.size()) return;
    if (nodes[u_idx].expanded != 1 || nodes[u_idx].num_edges == 0) return;
    if (nodes[u_idx].root_guarded()) return;
    nodes[u_idx].set_root_guarded();
    if (nodes[u_idx].term_state != 0) return;

    uint32_t fe = nodes[u_idx].first_edge;
    int nm = nodes[u_idx].num_edges;
    float tw = cfg.use_unc_weight ? cfg.unc_cap : 1.0f;

    // 1. Check immediate root Mate-in-1
    for (int k = 0; k < nm; ++k) {
      uint32_t existing_cn = edges[fe + k].child_node;
      if (existing_cn > 0 && nodes[existing_cn].term_state == -1 && nodes[existing_cn].mate_ply == 0) {
        nodes[u_idx].term_state = 1;
        nodes[u_idx].mate_ply = 1;
        nodes[u_idx].q_soft = 1.0f;
        if (edges[fe + k].visits == 0) edges[fe + k].visits = 1;
        return;
      }
      Move mv(edges[fe + k].move_data);
      if (b.gives_checkmate(mv)) {
        Board nb = b;
        nb.make_move(mv);
        uint32_t cn = existing_cn;
        if (cn == 0) {
          cn = dag_lookup(nb.hash);
          if (cn == 0) {
            if (nodes.size() + 2 >= MAX_LOW_NODES) return;
            cn = alloc_node(nb.hash);
            dag_insert(nb.hash, cn);
          }
          edges[fe + k].child_node = cn;
        }
        nodes[cn].term_state = -1;
        nodes[cn].mate_ply = 0;
        nodes[cn].q_soft = -1.0f;
        if (nodes[cn].visits == 0) {
          nodes[cn].visits = 1;
          nodes[cn].weight_sum = tw;
          nodes[cn].wl_sum = -tw;
          nodes[cn].wl_sq_sum = tw;
          nodes[cn].unc_sum = 0.02f * tw;
          nodes[cn].q_leaf = -1.0f;
          nodes[cn].err_leaf = 0.02f;
        }
        if (edges[fe + k].visits == 0) edges[fe + k].visits = 1;
        nodes[u_idx].term_state = 1;
        nodes[u_idx].mate_ply = 1;
        nodes[u_idx].q_soft = 1.0f;
        return;
      }
    }

    // 2. Opp-M1 blunder filter & forced-check M2 solver
    for (int k = 0; k < nm; ++k) {
      uint32_t existing_cn = edges[fe + k].child_node;
      if (existing_cn > 0 && nodes[existing_cn].term_state != 0) {
        if (nodes[existing_cn].term_state == -1) {
          uint8_t cand_ply = (uint8_t)std::min<int>(250, (int)nodes[existing_cn].mate_ply + 1);
          if (nodes[u_idx].term_state != 1 || cand_ply < nodes[u_idx].mate_ply) {
            nodes[u_idx].term_state = 1;
            nodes[u_idx].mate_ply = cand_ply;
            nodes[u_idx].q_soft = 1.0f;
          }
        }
        continue;
      }
      Board nb = b;
      nb.make_move(Move(edges[fe + k].move_data));
      // Do not classify path-dependent immediate draws (50-move or 3-fold rep) as opp-M1/M2
      if (nb.rule50 >= 100 || count_reps(nb.hash, nullptr, 0) >= 2) continue;

      Move om[UCI_MAX_LEGAL];
      int onm = nb.gen_legal(om);
      if (onm == 0) continue; // stalemate handled naturally

      bool opp_has_m1 = false;
      for (int j = 0; j < onm; ++j) {
        if (nb.gives_checkmate(om[j])) { opp_has_m1 = true; break; }
      }
      if (opp_has_m1) {
        uint32_t cn = existing_cn;
        if (cn == 0) {
          cn = dag_lookup(nb.hash);
          if (cn == 0) {
            if (nodes.size() + 2 >= MAX_LOW_NODES) continue;
            cn = alloc_node(nb.hash);
            dag_insert(nb.hash, cn);
          }
          edges[fe + k].child_node = cn;
        }
        // Intrinsic board property of nb: STM in nb has immediate Mate-in-1
        nodes[cn].term_state = 1;
        nodes[cn].mate_ply = 1;
        nodes[cn].q_soft = 1.0f;
        if (nodes[cn].visits == 0) {
          nodes[cn].visits = 1;
          nodes[cn].weight_sum = tw;
          nodes[cn].wl_sum = tw;
          nodes[cn].wl_sq_sum = tw;
          nodes[cn].unc_sum = 0.02f * tw;
          nodes[cn].q_leaf = 1.0f;
          nodes[cn].err_leaf = 0.02f;
        }
        continue;
      }

      if (nb.in_check() && onm <= 10) {
        bool all_m1 = true;
        for (int j = 0; j < onm; ++j) {
          Board nb2 = nb;
          nb2.make_move(om[j]);
          if (nb2.rule50 >= 100 || count_reps(nb2.hash, &nb.hash, 1) >= 2 || !has_mate_in_1(nb2)) {
            all_m1 = false;
            break;
          }
        }
        if (all_m1) {
          uint32_t cn = existing_cn;
          if (cn == 0) {
            cn = dag_lookup(nb.hash);
            if (cn == 0) {
              if (nodes.size() + 2 >= MAX_LOW_NODES) return;
              cn = alloc_node(nb.hash);
              if (nb.rule50 < 98) dag_insert(nb.hash, cn);
            }
            edges[fe + k].child_node = cn;
          }
          nodes[cn].term_state = -1;
          nodes[cn].mate_ply = 2;
          nodes[cn].q_soft = -1.0f;
          if (nodes[cn].visits == 0) {
            nodes[cn].visits = 1;
            nodes[cn].weight_sum = tw;
            nodes[cn].wl_sum = -tw;
            nodes[cn].wl_sq_sum = tw;
            nodes[cn].unc_sum = 0.02f * tw;
            nodes[cn].q_leaf = -1.0f;
            nodes[cn].err_leaf = 0.02f;
          }
          if (edges[fe + k].visits == 0) edges[fe + k].visits = 1;
          nodes[u_idx].term_state = 1;
          nodes[u_idx].mate_ply = 3;
          nodes[u_idx].q_soft = 1.0f;
          return;
        }
      }
    }
  }

  void expand_node(uint32_t u_idx, const Board& b, const Move* moves, int nm,
                   const float* probs, float wl, float mlh, float err_sig, bool check_m1,
                   const int8_t* cq_i8 = nullptr) {
    if (nodes[u_idx].expanded != 0) return;
    if (edges.size() + (size_t)nm + 4 >= MAX_EDGES || nodes.size() + 2 >= MAX_LOW_NODES) {
      // Capped leaf: mark expanded=2 so gather_batch never re-queues in an infinite GPU loop
      nodes[u_idx].expanded = 2;
      nodes[u_idx].q_leaf = wl;
      nodes[u_idx].err_leaf = err_sig;
      nodes[u_idx].q_soft = wl;
      nodes[u_idx].mlh = mlh;
      return;
    }

    // Align first_edge to 4-edge (64B) cache line so ep[0..3] ALWAYS fit in 1 cache line!
    size_t pad = (4u - (edges.size() & 3u)) & 3u;
    if (pad) {
      edges.alloc_uninit(pad);
      if (cfg.cq_fpu_alpha > 0.0f) {
        int8_t* p_cq = edge_cq.alloc_uninit(pad);
        std::memset(p_cq, 0, pad);
      }
    }
    uint32_t fe = (uint32_t)edges.size();
    Edge* dst_e = edges.alloc_uninit((size_t)nm);
    int8_t* dst_cq = (cfg.cq_fpu_alpha > 0.0f) ? edge_cq.alloc_uninit((size_t)nm) : nullptr;
    if (dst_cq) {
      if (cq_i8) std::memcpy(dst_cq, cq_i8, (size_t)nm);
      else std::memset(dst_cq, (int8_t)std::clamp((int)std::lround(wl * 127.0f), -127, 127), (size_t)nm);
    }
    nodes[u_idx].first_edge = fe;
    nodes[u_idx].num_edges = (uint16_t)nm;
    nodes[u_idx].expanded = 1;
    nodes[u_idx].q_leaf = wl;
    nodes[u_idx].err_leaf = err_sig;
    nodes[u_idx].q_soft = wl;
    nodes[u_idx].mlh = mlh;

    const uint64_t our_pawns = b.pc[b.stm][PAWN];
    const uint64_t occ_all = b.all_occ;
    int best0 = 0, best1 = -1;
    float p0 = -1e30f, p1 = -1e30f;
    for (int k = 0; k < nm; ++k) {
      if ((k & 3) == 0 && k + 8 < nm) __builtin_prefetch(dst_e + k + 8, 1, 0);
      const Move m = moves[k];
      const uint64_t r50_bit = ((our_pawns >> m.from()) | (occ_all >> m.to())) & 1ULL;
      const float pr = probs[k];
      Edge& e = dst_e[k];
      e.child_node = 0;
      e.visits = 0;
      e.prior = pr;
      e.move_data = m.data;
      e.in_flight_flags = (uint16_t)(r50_bit << 15);
      if (pr > p1) {
        if (pr > p0) {
          p1 = p0; best1 = best0;
          p0 = pr; best0 = k;
        } else {
          p1 = pr; best1 = k;
        }
      }
    }
    // Place top-2 highest-prior edges at [0, 1] in O(1) swaps (skip if cq_fpu_alpha > 0 to keep edge_cq aligned!)
    if (cfg.cq_fpu_alpha > 0.0f) {
      nodes[u_idx].sorted_k = (uint8_t)nm;
      nodes[u_idx].touched_edges = (uint8_t)nm;
    } else if (nm >= 2) {
      if (best0 != 0) {
        std::swap(dst_e[0], dst_e[best0]);
        if (best1 == 0) best1 = best0;
      }
      if (best1 > 1) {
        std::swap(dst_e[1], dst_e[best1]);
      }
      nodes[u_idx].sorted_k = 2;
    } else {
      nodes[u_idx].sorted_k = (uint8_t)nm;
    }
    if (u_idx == root_idx) {
      nodes[u_idx].touched_edges = (uint8_t)nm;
      nodes[u_idx].sorted_k = (uint8_t)nm;
    } else {
      nodes[u_idx].touched_edges = 0u;
    }

    bool found_mate = false;
    float tw = cfg.use_unc_weight ? cfg.unc_cap : 1.0f;
    const bool inline_m1 = check_m1 && (u_idx != root_idx);
    if (inline_m1) {
      for (int k = 0; k < nm; ++k) {
        Move m(edges[fe + k].move_data);
        if (b.gives_checkmate(m)) {
          Board nb = b;
          nb.make_move(m);
          uint32_t cn = alloc_node(nb.hash);
          nodes[cn].term_state = -1;
          nodes[cn].mate_ply = 0;
          nodes[cn].visits = 1;
          nodes[cn].weight_sum = tw;
          nodes[cn].wl_sum = -tw;
          nodes[cn].wl_sq_sum = tw;
          nodes[cn].unc_sum = 0.02f * tw;
          nodes[cn].q_leaf = -1.0f;
          nodes[cn].err_leaf = 0.02f;
          nodes[cn].q_soft = -1.0f;
          edges[fe + k].child_node = cn;
          edges[fe + k].visits = 1;
          nodes[u_idx].touched_edges = (uint8_t)nm;
          nodes[u_idx].sorted_k = (uint8_t)nm;
          found_mate = true;
          break;
        }
      }
    }
    if (found_mate) {
      nodes[u_idx].term_state = 1;
      nodes[u_idx].mate_ply = 1;
      nodes[u_idx].q_soft = 1.0f;
      return;
    }

    if (u_idx == root_idx) {
      if (check_m1) run_root_tactical_guard(u_idx, b);
      maybe_retemper_root(u_idx);
    }
  }

  int gather_batch(int slot, int max_nodes_rem, PackedBoard* out_boards, uint16_t* out_legal_idx,
                   uint16_t* out_legal_cnt) {
    const int s_idx = slot & 1;
    auto& pend = pending[s_idx];
    auto& cn_vec = coll_nodes[s_idx];
    auto& ce_vec = coll_edges[s_idx];
    pend.clear();
    cn_vec.clear();
    ce_vec.clear();
    if (pend.capacity() < 256) pend.reserve(256);

    // Instant exit once root is expanded & guarded on forced single move or non-draw proven root mate
    if (root_idx > 0 && root_idx < nodes.size() && nodes[root_idx].expanded == 1) {
      if (nodes[root_idx].num_edges <= 1) return 0;
      if (nodes[root_idx].term_state == 1) {
        const LowNode& r = nodes[root_idx];
        uint32_t fe = r.first_edge;
        for (uint16_t i = 0; i < r.num_edges; ++i) {
          if (root_edge_draw[i]) continue;
          uint32_t ch = edges[fe + i].child_node;
          if (ch > 0 && nodes[ch].term_state == -1) return 0;
        }
      }
    }

    int target_b = std::min(cfg.minibatch, std::max(1, max_nodes_rem));
    int eval_cnt = 0;
    int coll_cnt = 0;
    int resolved_cnt = 0;
    int catchup_cnt = 0;
    int max_catchup = target_b * 2;
    const float tw = cfg.use_unc_weight ? cfg.unc_cap : 1.0f;

    uint32_t node_path[128];
    uint32_t edge_path[128];
    uint64_t tree_h[128];
    Move tmp_moves[UCI_MAX_LEGAL];

    const int eff_max_coll = effective_max_coll(nodes[root_idx].visits);
    const int max_ooo = (cfg.max_ooo_mult > 0) ? (cfg.max_ooo_mult * target_b) : 0x7FFFFFFF;

    while (eval_cnt < target_b && coll_cnt < eff_max_coll && resolved_cnt < max_ooo &&
           (eval_cnt + resolved_cnt) < max_nodes_rem) {
      uint32_t u = root_idx;
      int cur_rule50 = (int)root_board.rule50;
      int tree_hlen = 0;
      int path_len = 0;
      node_path[path_len++] = u;

      bool board_ready = false;
      Board b;
      Board prev;
      bool hp = false;

      auto ensure_board = [&](int n_edges) {
        if (board_ready) return;
        if (n_edges == 0) {
          b = root_board;
          prev = prev_board;
          hp = has_prev;
          board_ready = true;
          return;
        }
        uint64_t ph[128];
        uint64_t h = root_board.hash ^ ((uint64_t)root_idx * 0x9E3779B97F4A7C15ULL);
        ph[0] = h;
        for (int k = 0; k < n_edges; ++k) {
          h = (h ^ ((uint64_t)edge_path[k] + 0x9E3779B97F4A7C15ULL)) * 0xBF58476D1CE4E5B9ULL;
          h ^= (h >> 27);
          ph[k + 1] = h;
        }
        int start_k = 0;
        for (int d = n_edges - 1; d >= 1; --d) {
          const PathBoardEntry& pe = pbc[ph[d] & PBC_MASK];
          if (pe.gen == pbc_gen && pe.path_hash == ph[d] && pe.node_idx == node_path[d]) {
            b = pe.board;
            start_k = d;
            break;
          }
        }
        if (start_k == 0) {
          b = root_board;
        }
        for (int k = start_k; k < n_edges; ++k) {
          if (k == n_edges - 1) {
            prev = b;
            hp = true;
          }
          b.make_move(Move(edges[edge_path[k]].move_data));
          PathBoardEntry& pe = pbc[ph[k + 1] & PBC_MASK];
          pe.path_hash = ph[k + 1];
          pe.node_idx = node_path[k + 1];
          pe.gen = pbc_gen;
          pe.board = b;
        }
        board_ready = true;
      };

      bool done_sim = false;
      while (!done_sim) {
        LowNode& nd = nodes[u];
        if (nd.term_state != 0) {
          float wl = (nd.term_state == 2) ? 0.0f : (float)nd.term_state;
          float d  = (nd.term_state == 2) ? 1.0f : 0.0f;
          backprop(node_path, edge_path, path_len, wl, d, tw, 0.02f, false);
          ++resolved_cnt;
          done_sim = true;
          break;
        }
        if (nd.expanded == 2 || (nd.expanded == 1 && nd.num_edges == 0)) {
          float l_d = (nd.weight_sum > 0.0f) ? (nd.d_sum / nd.weight_sum) : 0.0f;
          float l_sig = (nd.err_leaf > 0.0f) ? nd.err_leaf : 0.215f;
          backprop(node_path, edge_path, path_len, nd.q_leaf, l_d, calc_unc_weight(l_sig), l_sig, false);
          ++resolved_cnt;
          done_sim = true;
          break;
        }
        if (nd.expanded == 0) {
          if (nd.in_flight > 0) {
            // Collision on already-in-flight unexpanded leaf: ZERO Board copy / make_move!
            for (int k = 0; k < path_len; ++k) {
              uint32_t ni = node_path[k];
              nodes[ni].in_flight += 1;
              cn_vec.push_back(ni);
            }
            for (int k = 0; k < path_len - 1; ++k) {
              uint32_t ei_p = edge_path[k];
              edges[ei_p].inc_in_flight();
              ce_vec.push_back(ei_p);
            }
            ++coll_cnt;
            done_sim = true;
            break;
          }

          ensure_board(path_len - 1);

          // Prefetch NNCache BEFORE gen_legal() & M1 check so the 60ns DRAM fetch is 100% hidden!
          const uint64_t cache_key =
              b.hash
              ^ (hp ? (prev.hash * 0x9E3779B97F4A7C15ULL) : 0xD1B54A32D192ED03ULL)
              ^ ((uint64_t)(b.rule50 >> 3) * 0xBF58476D1CE4E5B9ULL);
          if (cfg.use_cache) {
            __builtin_prefetch(&cache[cache_key & NN_CACHE_MASK], 0, 1);
          }

          if (b.is_insufficient_material()) {
            nd.term_state = 2;
            backprop(node_path, edge_path, path_len, 0.0f, 1.0f, tw, 0.02f, false);
            ++resolved_cnt;
            done_sim = true;
            break;
          }
          int nm = b.gen_legal(tmp_moves);
          if (nm == 0) {
            if (b.in_check()) {
              nd.term_state = -1;
              nd.mate_ply = 0;
              backprop(node_path, edge_path, path_len, -1.0f, 0.0f, tw, 0.02f, false);
            } else {
              nd.term_state = 2;
              backprop(node_path, edge_path, path_len, 0.0f, 1.0f, tw, 0.02f, false);
            }
            ++resolved_cnt;
            done_sim = true;
            break;
          }
          if (b.rule50 >= 100 && path_len > 1) {
            // Path-dependent 50-move draw: never poison shared DAG LowNode with permanent term_state = 2
            backprop(node_path, edge_path, path_len, 0.0f, 1.0f, tw, 0.02f, false);
            ++resolved_cnt;
            done_sim = true;
            break;
          }

          // Compute exact rep0/rep1 & check cache eligibility
          const uint8_t cur_r0 =
              (path_len > 1 && b.rule50 < 4) ? 0
                                             : ((count_reps(b.hash, tree_h, tree_hlen) >= 2) ? 1 : 0);
          const uint8_t cur_r1 =
              (!hp || (path_len > 2 && prev.rule50 < 4))
                  ? 0
                  : ((count_reps(prev.hash, tree_h, std::max(0, tree_hlen - 1)) >= 2) ? 1 : 0);
          const bool cache_eligible = (cfg.use_cache && nm <= 128 && cur_r0 == 0 && cur_r1 == 0);

          // Universal check-prefiltered Mate-in-1 resolution BEFORE GPU eval (0 GPU evals + 0 wasted edges!)
          if (path_len > 1 && has_mate_in_1_fast(b, tmp_moves, nm)) {
            nd.term_state = 1;
            nd.mate_ply = 1;
            nd.q_leaf = 1.0f;
            nd.q_soft = 1.0f;
            backprop(node_path, edge_path, path_len, 1.0f, 0.0f, tw, 0.02f, false);
            ++resolved_cnt;
            done_sim = true;
            break;
          }

          // Forced single-move (nm == 1) zero-NN pass-through inside tree (pure rules of chess!)
          if (nm == 1 && path_len > 1 && path_len < 120 &&
              edges.size() + 2 < MAX_EDGES && nodes.size() + 2 < MAX_LOW_NODES) {
            float p1 = 1.0f;
            expand_node(u, b, tmp_moves, 1, &p1, 0.0f, 0.5f, 0.215f, true);
            nodes[u].set_forced_single();
            ++forced_skips;
            if (nodes[u].term_state == 1) {
              backprop(node_path, edge_path, path_len, 1.0f, 0.0f, tw, 0.02f, false);
              ++resolved_cnt;
              done_sim = true;
              break;
            }
            // Fall through directly into expanded-node descent without GPU eval!
          } else {
            // Probe 1M-entry history- & repetition-safe NNCache
            if (cache_eligible) {
              ++cache_probes;
              const CacheEntry& ce = cache[cache_key & NN_CACHE_MASK];
              if (ce.valid && ce.hash == cache_key && ce.num_legal == nm) {
                ++cache_hits;
                float probs[128];
                constexpr float inv65535 = 1.0f / 65535.0f;
                for (int k = 0; k < nm; ++k) probs[k] = ce.q_probs[k] * inv65535;
                const int8_t* ce_cq = (cfg.cq_fpu_alpha > 0.0f && !cache_cq.empty())
                                          ? (cache_cq.data() + (size_t)(cache_key & NN_CACHE_MASK) * 128u)
                                          : nullptr;
                expand_node(u, b, tmp_moves, nm, probs, ce.wl, ce.mlh, ce.err_sig, path_len == 1, ce_cq);
                float eff_wl = (nodes[u].term_state == 1) ? 1.0f : ce.wl;
                float eff_d  = (nodes[u].term_state == 1) ? 0.0f : ce.d;
                float eff_sig = (nodes[u].term_state == 1) ? 0.02f : ce.err_sig;
                float eff_w  = (nodes[u].term_state == 1) ? tw : calc_unc_weight(eff_sig);
                backprop(node_path, edge_path, path_len, eff_wl, eff_d, eff_w, eff_sig, false);
                ++resolved_cnt;
                done_sim = true;
                break;
              }
            }
            // Queue for GPU evaluation
            for (int k = 0; k < path_len; ++k) nodes[node_path[k]].in_flight += 1;
            for (int k = 0; k < path_len - 1; ++k) edges[edge_path[k]].inc_in_flight();

            pend.emplace_back();
            PendingLeaf& pl = pend.back();
            std::memcpy(pl.node_path, node_path, (size_t)path_len * sizeof(uint32_t));
            if (path_len > 1) {
              std::memcpy(pl.edge_path, edge_path, (size_t)(path_len - 1) * sizeof(uint32_t));
            }
            pl.path_len = path_len;
            pl.cache_key = cache_key;
            pl.board = b;
            pl.prev = prev;
            pl.has_prev = hp;
            std::memcpy(pl.moves, tmp_moves, (size_t)nm * sizeof(Move));
            pl.num_moves = nm;
            pl.r0 = cur_r0;
            pl.r1 = cur_r1;

            path_len_sum += (uint64_t)path_len;
            ++path_cnt;
            ++eval_cnt;
            done_sim = true;
            break;
          }
        }

        // Expanded internal node -> select edge & descend (lazy hash-only on already-linked edges!)
        const bool is_root_ply = (path_len == 1);
        const int ei =
            __builtin_expect(cfg.cert_beta <= 0.0f && cfg.prior_damp_beta <= 0.0f && cfg.cq_fpu_alpha <= 0.0f, 1)
                ? (is_root_ply ? select_edge_root_fast(u) : select_edge_nonroot_fast(u))
                : select_edge_slow(u, is_root_ply);
        if (ei >= (int)nodes[u].touched_edges) {
          nodes[u].touched_edges = (uint8_t)(ei + 1);
          uint8_t sk = nodes[u].sorted_k;
          const uint16_t ne_u = nodes[u].num_edges;
          if (nodes[u].touched_edges >= sk && sk < ne_u) {
            Edge* ep_sort = edges.data() + nodes[u].first_edge;
            if (sk < 8 && (int)ne_u - (int)sk > 4) {
              // O(N) lazy top-2 selection instead of eager O(N log N) std::sort!
              int b0 = sk, b1 = -1;
              float v0 = ep_sort[sk].prior, v1 = -1e30f;
              for (int k = (int)sk + 1; k < (int)ne_u; ++k) {
                float pr = ep_sort[k].prior;
                if (pr > v1) {
                  if (pr > v0) {
                    v1 = v0; b1 = b0;
                    v0 = pr; b0 = k;
                  } else {
                    v1 = pr; b1 = k;
                  }
                }
              }
              if (b0 != (int)sk) {
                std::swap(ep_sort[sk], ep_sort[b0]);
                if (b1 == (int)sk) b1 = b0;
              }
              if (b1 > (int)sk + 1) {
                std::swap(ep_sort[sk + 1], ep_sort[b1]);
              }
              nodes[u].sorted_k = (uint8_t)(sk + 2);
            } else {
              std::sort(ep_sort + sk, ep_sort + ne_u,
                        [](const Edge& a, const Edge& b) { return a.prior > b.prior; });
              nodes[u].sorted_k = (uint8_t)ne_u;
            }
          }
        }
        const uint32_t e_idx = nodes[u].first_edge + (uint32_t)ei;
        edge_path[path_len - 1] = e_idx;
        const Edge sel_e = edges[e_idx];
        uint32_t next_u = sel_e.child_node;

        if (next_u > 0 && !board_ready) {
          // Fast hash-only interior descent: ZERO Board copy / make_move!
          const LowNode& next_nd = nodes[next_u];
          if (next_nd.expanded == 1 && next_nd.num_edges > 0) {
            __builtin_prefetch(&edges[next_nd.first_edge], 0, 1);
            if (next_nd.touched_edges > 4) {
              __builtin_prefetch(&edges[next_nd.first_edge + 4], 0, 1);
            }
          }
          const uint64_t next_h = next_nd.hash;
          const int next_r50 = sel_e.r50_reset() ? 0 : (cur_rule50 + 1);
          const bool hit_rep = is_root_ply
                                   ? in_hist_dups(next_h)
                                   : is_tree_rep_fast(next_h, tree_h, tree_hlen, next_r50);
          bool hit_r50 = false;
          if (__builtin_expect(!hit_rep && next_r50 >= 100, 0)) {
            // Checkmate overrides 50-move rule in FIDE chess -> reconstruct board for this rare corner case
            ensure_board(path_len);
            if (!b.in_check() || b.has_any_legal_move()) hit_r50 = true;
          }
          if (__builtin_expect(hit_rep || hit_r50, 0)) {
            if (is_root_ply) root_edge_draw[ei] = 1;
            edges[e_idx].visits += 1;
            backprop(node_path, edge_path, path_len, 0.0f, 1.0f, tw, 0.02f, false);
            ++resolved_cnt;
            done_sim = true;
            break;
          }
          cur_rule50 = next_r50;
          if (tree_hlen < 127) tree_h[tree_hlen++] = next_h;
        } else {
          // First-time edge link (next_u == 0) or board already materialized
          if (!board_ready) ensure_board(path_len - 1);
          prev = b;
          hp = true;
          b.make_move(Move(sel_e.move_data));
          cur_rule50 = (int)b.rule50;
          if (next_u == 0 && cfg.use_dag) {
            __builtin_prefetch(&dag_tt[b.hash & DAG_TT_MASK], 0, 1);
          }

          const bool hit_rep = is_root_ply
                                   ? in_hist_dups(b.hash)
                                   : is_tree_rep_fast(b.hash, tree_h, tree_hlen, cur_rule50);
          bool hit_r50 = false;
          if (__builtin_expect(!hit_rep && b.rule50 >= 100, 0)) {
            if (!b.in_check() || b.has_any_legal_move()) hit_r50 = true;
          }
          if (__builtin_expect(hit_rep || hit_r50, 0)) {
            if (is_root_ply) root_edge_draw[ei] = 1;
            edges[e_idx].visits += 1;
            backprop(node_path, edge_path, path_len, 0.0f, 1.0f, tw, 0.02f, false);
            ++resolved_cnt;
            done_sim = true;
            break;
          }
          if (tree_hlen < 127) tree_h[tree_hlen++] = b.hash;

          if (next_u == 0) {
            // Check DAG transposition table first (share existing LowNode if non-cyclic!)
            uint32_t tt_u = dag_lookup(b.hash);
            if (tt_u > 0) {
              bool on_path = false;
              for (int k = 0; k < path_len; ++k) {
                if (node_path[k] == tt_u) { on_path = true; break; }
              }
              if (!on_path) {
                next_u = tt_u;
                edges[e_idx].child_node = next_u;
                ++dag_hits;
                if (nodes[next_u].expanded == 1 && nodes[next_u].num_edges > 0) {
                  __builtin_prefetch(&edges[nodes[next_u].first_edge], 0, 1);
                }
              }
            }
            if (next_u == 0) {
              if (nodes.size() + 2 >= MAX_LOW_NODES) {
                edges[e_idx].visits += 1;
                float u_q = node_q(nodes[u]);
                float u_d = (nodes[u].weight_sum > 0.0f) ? (nodes[u].d_sum / nodes[u].weight_sum) : 0.0f;
                backprop(node_path, edge_path, path_len, u_q, u_d, 1.0f, 0.215f, false);
                ++resolved_cnt;
                done_sim = true;
                break;
              }
              next_u = alloc_node(b.hash);
              edges[e_idx].child_node = next_u;
              dag_insert(b.hash, next_u);
            }
          }
        }

        // dag_classic Transposition Catch-Up Backup (enabled when cfg.use_dag >= 2):
        if (__builtin_expect(cfg.use_dag >= 2 && catchup_cnt < max_catchup, 0)) {
          const LowNode& ch = nodes[next_u];
          if (ch.expanded == 1 && ch.term_state == 0 && ch.in_flight == 0 &&
              ch.visits > edges[e_idx].visits + 4) {
            float c_wl = -node_q(ch);
            float c_d  = (ch.weight_sum > 0.0f) ? (ch.d_sum / ch.weight_sum) : 0.0f;
            float c_sig = node_unc(ch);
            float c_w = calc_unc_weight(c_sig);
            edges[e_idx].visits += 1;
            backprop(node_path, edge_path, path_len, c_wl, c_d, c_w, c_sig, false);
            ++resolved_cnt;
            ++catchup_cnt;
            done_sim = true;
            break;
          }
        }

        u = next_u;
        if (path_len < 127) {
          node_path[path_len++] = u;
        } else {
          backprop(node_path, edge_path, path_len, 0.0f, 1.0f, 1.0f, 0.215f, false);
          ++resolved_cnt;
          done_sim = true;
        }
      }
    }

    if (eval_cnt > 0) {
      const bool do_tac = (cfg.compute_tac != 0);
      #pragma omp parallel for num_threads(4) schedule(static) if (do_tac && eval_cnt >= 32)
      for (int ei = 0; ei < eval_cnt; ++ei) {
        const PendingLeaf& p = pend[ei];
        p.board.pack_lc0(out_boards[ei], p.has_prev ? &p.prev : nullptr, p.r0, p.r1, do_tac);
        out_legal_cnt[ei] = (uint16_t)p.num_moves;
        uint16_t* dst = out_legal_idx + (size_t)ei * UCI_MAX_LEGAL;
        Color stm = p.board.stm;
        for (int k = 0; k < p.num_moves; ++k) dst[k] = (uint16_t)p.moves[k].to_lc0_idx(stm);
      }
    }
    ++batches_total;
    evals_total += (uint64_t)eval_cnt;
    coll_total += (uint64_t)coll_cnt;
    resolved_total += (uint64_t)resolved_cnt;
    return eval_cnt;
  }

  void scatter_batch(int slot, int B, const float* legal_probs, const float* wdl_3,
                     const float* mlh_1, const float* err_1, const int8_t* cq_i8 = nullptr) {
    const int s_idx = slot & 1;
    auto& cn_vec = coll_nodes[s_idx];
    auto& ce_vec = coll_edges[s_idx];
    for (uint32_t ni : cn_vec) {
      if (nodes[ni].in_flight > 0) nodes[ni].in_flight -= 1;
    }
    for (uint32_t ei : ce_vec) {
      edges[ei].dec_in_flight();
    }
    cn_vec.clear();
    ce_vec.clear();

    auto& pend = pending[s_idx];
    const int n_eval = std::min<int>(B, (int)pend.size());
    const float tw = cfg.use_unc_weight ? cfg.unc_cap : 1.0f;
    for (int b_idx = 0; b_idx < n_eval; ++b_idx) {
      const PendingLeaf& pl = pend[b_idx];
      if (cfg.use_cache && b_idx + 2 < n_eval) {
        const PendingLeaf& nxt = pend[b_idx + 2];
        if (nxt.num_moves <= 128 && nxt.r0 == 0 && nxt.r1 == 0) {
          __builtin_prefetch(&cache[nxt.cache_key & NN_CACHE_MASK], 1, 1);
        }
      }
      uint32_t leaf_u = pl.node_path[pl.path_len - 1];
      const float* p_row = legal_probs + (size_t)b_idx * UCI_MAX_LEGAL;
      const float* wdl = wdl_3 + (size_t)b_idx * 3;
      float wl = wdl[0] - wdl[2];
      float d  = wdl[1];
      float mlh = mlh_1 ? mlh_1[b_idx] : 0.5f;
      float err_sig = err_1 ? std::clamp(err_1[b_idx], 0.02f, 0.90f) : 0.215f;

      bool is_root_leaf = (pl.path_len == 1);
      const int8_t* cq_row = cq_i8 ? (cq_i8 + (size_t)b_idx * UCI_MAX_LEGAL) : nullptr;
      expand_node(leaf_u, pl.board, pl.moves, pl.num_moves, p_row, wl, mlh, err_sig, is_root_leaf, cq_row);
      float eff_w = calc_unc_weight(err_sig);
      if (nodes[leaf_u].term_state == 1) { wl = 1.0f; d = 0.0f; err_sig = 0.02f; eff_w = tw; }
      backprop(pl.node_path, pl.edge_path, pl.path_len, wl, d, eff_w, err_sig, true);

      if (cfg.use_cache && pl.num_moves <= 128 && pl.r0 == 0 && pl.r1 == 0) {
        size_t cslot = (size_t)(pl.cache_key & NN_CACHE_MASK);
        CacheEntry& ce = cache[cslot];
        ce.hash = pl.cache_key;
        ce.wl = wl;
        ce.d = d;
        ce.mlh = mlh;
        ce.err_sig = err_sig;
        ce.num_legal = (uint16_t)pl.num_moves;
        ce.valid = 1;
        for (int k = 0; k < pl.num_moves; ++k) {
          ce.q_probs[k] = (uint16_t)std::clamp(p_row[k] * 65535.0f + 0.5f, 0.0f, 65535.0f);
        }
        if (cq_row && !cache_cq.empty()) {
          std::memcpy(cache_cq.data() + cslot * 128u, cq_row, (size_t)pl.num_moves);
        }
      }
    }
    pend.clear();
  }

  struct RootSummary {
    uint32_t root_visits;
    uint32_t n1;
    uint32_t n2;
    float q1;
    float q2;
    float d1;
    float mlh;
    int best_move_data;
    int num_children;
    int mate_move_data;
  };

  RootSummary get_root_summary() const {
    RootSummary s{};
    if (root_idx == 0 || root_idx >= nodes.size()) return s;
    const LowNode& r = nodes[root_idx];
    s.root_visits = r.visits;
    s.mlh = r.mlh;
    s.num_children = (r.expanded == 1) ? r.num_edges : 0;
    if (r.expanded != 1 || r.num_edges == 0) return s;

    uint32_t fe = r.first_edge;
    auto edge_ts = [&](int i) -> int8_t {
      if (root_edge_draw[i]) return 2;
      uint32_t cn = edges[fe + i].child_node;
      return cn > 0 ? nodes[cn].term_state : 0;
    };
    auto edge_has_q = [&](int i) -> bool {
      if (root_edge_draw[i]) return edges[fe + i].visits > 0;
      uint32_t cn = edges[fe + i].child_node;
      return cn > 0 && nodes[cn].visits > 0;
    };
    auto edge_q = [&](int i) -> float {
      if (root_edge_draw[i]) return 0.0f;
      uint32_t cn = edges[fe + i].child_node;
      return (cn > 0 && nodes[cn].visits > 0) ? -node_q(nodes[cn]) : -2.0f;
    };

    int mate_i = -1;
    int best_mate_ply = 999;
    bool has_non_loss = false;
    for (int i = 0; i < r.num_edges; ++i) {
      int8_t ts = edge_ts(i);
      if (ts == -1) {
        uint32_t cn = edges[fe + i].child_node;
        if (nodes[cn].mate_ply < best_mate_ply) {
          best_mate_ply = nodes[cn].mate_ply;
          mate_i = i;
        }
      }
      if (ts != 1) has_non_loss = true;
    }
    if (mate_i >= 0) {
      s.mate_move_data = edges[fe + mate_i].move_data;
    }

    // Best move by root edge visits
    int best1 = -1;
    for (int i = 0; i < r.num_edges; ++i) {
      const Edge& e = edges[fe + i];
      int8_t ts = edge_ts(i);
      if (has_non_loss && ts == 1) continue;
      if (best1 < 0) { best1 = i; continue; }
      const Edge& b1 = edges[fe + best1];
      bool better = false;
      if (!has_non_loss) {
        uint8_t mp_c = (!root_edge_draw[i] && e.child_node > 0) ? nodes[e.child_node].mate_ply : 0;
        uint8_t mp_b = (!root_edge_draw[best1] && b1.child_node > 0) ? nodes[b1.child_node].mate_ply : 0;
        better = (mp_c > mp_b) || (mp_c == mp_b && e.visits > b1.visits);
      } else {
        float qc = edge_q(i);
        float qb = edge_q(best1);
        better = (e.visits > b1.visits) ||
                 (e.visits == b1.visits && e.visits > 0 && qc > qb) ||
                 (e.visits == 0 && b1.visits == 0 && e.prior > b1.prior);
      }
      if (better) best1 = i;
    }
    if (best1 < 0) best1 = 0;

    int chosen = (mate_i >= 0) ? mate_i : best1;
    if (mate_i < 0 && has_non_loss && edges[fe + best1].visits >= 16) {
      if (cfg.ro_q_weight > 0.0f) {
        // Smooth Q_agg-LCB root readout (OpenBench #1388 winner!)
        float best_sc = -1e9f;
        for (int i = 0; i < r.num_edges; ++i) {
          const Edge& e = edges[fe + i];
          if (e.visits == 0 || !edge_has_q(i)) continue;
          int8_t ts = edge_ts(i);
          if (ts == 1) continue;
          float q = edge_q(i);
          float se = 0.0f;
          if (!root_edge_draw[i]) {
            const LowNode& ch = nodes[e.child_node];
            float wsum = std::max(1e-6f, ch.weight_sum);
            float mean_w = ch.wl_sum / wsum;
            float var = std::max(0.0f, ch.wl_sq_sum / wsum - mean_w * mean_w);
            se = std::sqrt(var / (float)std::max<uint32_t>(1, ch.visits));
          }
          float sc = std::log((float)e.visits + 0.5f) + cfg.ro_q_weight * (q - cfg.ro_lcb_k * se);
          if (sc > best_sc) { best_sc = sc; chosen = i; }
        }
      } else if (edges[fe + best1].visits >= 32) {
        // Order-independent Q-verification override against best1's fixed q_best1
        const Edge& b1 = edges[fe + best1];
        float q_best1 = edge_has_q(best1) ? edge_q(best1) : 0.0f;
        float chosen_q = q_best1;
        uint32_t chosen_n = b1.visits;
        uint32_t n_max = b1.visits;
        for (int i = 0; i < r.num_edges; ++i) {
          if (i == best1) continue;
          const Edge& e = edges[fe + i];
          if (e.visits == 0 || !edge_has_q(i) || edge_ts(i) == 1) continue;
          float q_ch = edge_q(i);
          bool eligible = (e.visits >= (uint32_t)(0.80f * n_max) && q_ch > q_best1 + 0.005f) ||
                          (e.visits >= (uint32_t)(0.60f * n_max) && q_ch > q_best1 + 0.025f);
          if (eligible && (q_ch > chosen_q || (q_ch == chosen_q && e.visits > chosen_n))) {
            chosen_q = q_ch;
            chosen_n = e.visits;
            chosen = i;
          }
        }
      }
    }

    // A5: Tilps/lc0 fresh_visit_readout (b9845c5f): surgical abandoned-leader root readout override
    if (mate_i < 0 && has_non_loss && chosen == best1 && cfg.fresh_ro_min_share > 0.0f &&
        root_init_edge_cnt > 0 && r.num_edges >= 2) {
      const Edge& lead_e = edges[fe + best1];
      if (!root_edge_draw[best1] && lead_e.visits > 0 && lead_e.child_node > 0 &&
          nodes[lead_e.child_node].term_state == 0 && nodes[lead_e.child_node].visits > 0) {
        auto get_init_n = [this](int idx, uint16_t mv) -> uint32_t {
          if (idx < root_init_edge_cnt && root_init_edge_moves[idx] == mv) {
            return root_init_edge_visits[idx];
          }
          for (int k = 0; k < root_init_edge_cnt; ++k) {
            if (root_init_edge_moves[k] == mv) return root_init_edge_visits[k];
          }
          return 0;
        };
        const uint32_t min_fresh = (uint32_t)std::max(1, cfg.fresh_ro_min_nodes);
        uint64_t sum_fresh = 0;
        for (int i = 0; i < r.num_edges; ++i) {
          const Edge& e = edges[fe + i];
          const uint32_t n_init = get_init_n(i, e.move_data);
          if (e.visits > n_init) sum_fresh += (uint64_t)(e.visits - n_init);
        }
        if (sum_fresh >= min_fresh) {
          const uint32_t lead_init = get_init_n(best1, lead_e.move_data);
          const uint32_t lead_fresh = (lead_e.visits > lead_init) ? (lead_e.visits - lead_init) : 0;
          const double lead_share = (double)lead_fresh / (double)sum_fresh;
          if (lead_share <= (double)cfg.fresh_ro_max_leader_share) {
            const float lead_q = -node_q(nodes[lead_e.child_node]);
            const float min_q_margin = cfg.fresh_ro_min_q_margin;
            const double min_share = (double)cfg.fresh_ro_min_share;
            int best_f_idx = -1;
            uint32_t best_fresh = 0;
            for (int i = 0; i < r.num_edges; ++i) {
              if (i == best1 || root_edge_draw[i]) continue;
              const Edge& cand = edges[fe + i];
              if (cand.visits == 0 || cand.child_node == 0) continue;
              const LowNode& ch = nodes[cand.child_node];
              if (ch.term_state != 0 || ch.visits == 0) continue;
              const uint32_t c_init = get_init_n(i, cand.move_data);
              const uint32_t c_fresh = (cand.visits > c_init) ? (cand.visits - c_init) : 0;
              if (c_fresh < min_fresh) continue;
              const double c_share = (double)c_fresh / (double)sum_fresh;
              const float c_q = -node_q(ch);
              if (c_share >= min_share && (c_q - lead_q) >= min_q_margin && c_fresh > best_fresh) {
                best_fresh = c_fresh;
                best_f_idx = i;
              }
            }
            if (best_f_idx >= 0) {
              chosen = best_f_idx;
            }
          }
        }
      }
    }

    // Export consistent (n1, q1) for chosen and (n2, q2) for strongest other move (i != chosen)
    const Edge& c1 = edges[fe + chosen];
    s.best_move_data = (mate_i >= 0) ? s.mate_move_data : c1.move_data;
    s.n1 = c1.visits;
    if (mate_i >= 0) {
      s.q1 = 0.999f;
      s.d1 = 0.0f;
    } else if (root_edge_draw[chosen]) {
      s.q1 = 0.0f;
      s.d1 = 1.0f;
    } else if (c1.child_node > 0 && nodes[c1.child_node].visits > 0) {
      s.q1 = -node_q(nodes[c1.child_node]);
      s.d1 = nodes[c1.child_node].d_sum / std::max(1e-6f, nodes[c1.child_node].weight_sum);
    } else {
      s.q1 = node_q(r);
      s.d1 = (r.weight_sum > 0.0f) ? (r.d_sum / r.weight_sum) : 0.0f;
    }

    int other = -1;
    for (int i = 0; i < r.num_edges; ++i) {
      if (i == chosen) continue;
      const Edge& e = edges[fe + i];
      int8_t ts = edge_ts(i);
      if (has_non_loss && ts == 1) continue;
      if (other < 0) { other = i; continue; }
      const Edge& o = edges[fe + other];
      float qc = edge_q(i);
      float qo = edge_q(other);
      bool better = (e.visits > o.visits) ||
                    (e.visits == o.visits && e.visits > 0 && qc > qo) ||
                    (e.visits == 0 && o.visits == 0 && e.prior > o.prior);
      if (better) other = i;
    }
    if (other >= 0) {
      const Edge& c2 = edges[fe + other];
      s.n2 = c2.visits;
      s.q2 = edge_has_q(other) ? edge_q(other) : (s.q1 - 0.1f);
    } else {
      s.n2 = 0;
      s.q2 = s.q1 - 0.5f;
    }
    return s;
  }

  int get_root_visits(uint32_t* out_n, int max_n) const {
    if (root_idx == 0 || root_idx >= nodes.size()) return 0;
    const LowNode& r = nodes[root_idx];
    if (r.expanded != 1 || r.num_edges == 0) return 0;
    int nc = std::min((int)r.num_edges, std::max(0, max_n));
    if (!out_n || nc <= 0) return 0;
    uint32_t fe = r.first_edge;
    for (int i = 0; i < nc; ++i) {
      out_n[i] = edges[fe + i].visits;
    }
    return nc;
  }

  int get_root_conflict() const {
    if (root_idx == 0 || root_idx >= nodes.size()) return 0;
    const LowNode& r = nodes[root_idx];
    if (r.expanded != 1 || r.num_edges <= 1 || r.term_state == 1) return 0;
    uint32_t fe = r.first_edge;
    int best_n_idx = -1;
    uint32_t max_n = 0;
    float q_best_n = -2.0f;
    for (int i = 0; i < r.num_edges; ++i) {
      const Edge& e = edges[fe + i];
      if (e.visits == 0) continue;
      float q = 0.0f;
      if (!root_edge_draw[i]) {
        if (e.child_node == 0) continue;
        const LowNode& ch = nodes[e.child_node];
        if (ch.term_state == -1) return 0;
        if (ch.term_state == 1 || ch.visits == 0) continue;
        q = -node_q(ch);
      }
      if (best_n_idx < 0 || e.visits > max_n || (e.visits == max_n && q > q_best_n)) {
        best_n_idx = i;
        max_n = e.visits;
        q_best_n = q;
      }
    }
    if (best_n_idx < 0 || max_n < 32) return 0;
    const float min_n = 0.15f * (float)max_n;
    for (int i = 0; i < r.num_edges; ++i) {
      if (i == best_n_idx) continue;
      const Edge& e = edges[fe + i];
      if ((float)e.visits < min_n) continue;
      float q = 0.0f;
      if (!root_edge_draw[i]) {
        if (e.child_node == 0) continue;
        const LowNode& ch = nodes[e.child_node];
        if (ch.term_state == 1 || ch.visits == 0) continue;
        q = -node_q(ch);
      }
      if (q > q_best_n + 0.015f) return 1;
    }
    return 0;
  }

  void get_best_uci(char* out_str, int* out_cp, int* out_depth) const {
    auto s = get_root_summary();
    Move m((uint16_t)s.best_move_data);
    std::string uci = m.uci();
    std::strcpy(out_str, uci.c_str());
    float q = std::clamp(s.q1, -0.999f, 0.999f);
    *out_cp = (int)std::round(111.714640912 * std::tan(1.5620688421 * q));
    *out_depth = (int)std::max(1.0, std::round(std::log2((double)std::max<uint32_t>(2, s.root_visits))));
  }
};

} // namespace fast_rl

extern "C" {

using namespace fast_rl;

void* uci_create(const UciConfig* cfg) { return new UciEngine(*cfg); }
void uci_destroy(void* h) { delete static_cast<UciEngine*>(h); }
void uci_newgame(void* h) { static_cast<UciEngine*>(h)->new_game(); }

uint32_t uci_set_position(void* h, const char* fen, const char* moves_str) {
  return static_cast<UciEngine*>(h)->set_position(fen, moves_str);
}

int uci_gather_batch(void* h, int slot, int max_nodes_rem, PackedBoard* out_boards,
                     uint16_t* out_legal_idx, uint16_t* out_legal_cnt) {
  return static_cast<UciEngine*>(h)->gather_batch(slot, max_nodes_rem, out_boards, out_legal_idx, out_legal_cnt);
}

void uci_scatter_batch(void* h, int slot, int B, const float* legal_probs, const float* wdl_3,
                       const float* mlh_1, const float* err_1) {
  static_cast<UciEngine*>(h)->scatter_batch(slot, B, legal_probs, wdl_3, mlh_1, err_1, nullptr);
}

void uci_scatter_batch_cq(void* h, int slot, int B, const float* legal_probs, const float* wdl_3,
                          const float* mlh_1, const float* err_1, const int8_t* cq_i8) {
  static_cast<UciEngine*>(h)->scatter_batch(slot, B, legal_probs, wdl_3, mlh_1, err_1, cq_i8);
}

void uci_get_summary(void* h, uint32_t* out_u32, float* out_f32, int* out_i32) {
  auto s = static_cast<UciEngine*>(h)->get_root_summary();
  out_u32[0] = s.root_visits; out_u32[1] = s.n1; out_u32[2] = s.n2;
  out_f32[0] = s.q1; out_f32[1] = s.q2; out_f32[2] = s.d1; out_f32[3] = s.mlh;
  out_i32[0] = s.best_move_data; out_i32[1] = s.num_children; out_i32[2] = s.mate_move_data;
}

void uci_get_root_meta(void* h, int* out_pc, float* out_mlh) {
  const auto* e = static_cast<const UciEngine*>(h);
  if (out_pc) *out_pc = e->root_board.piece_count();
  if (out_mlh) {
    if (e->root_idx > 0 && e->root_idx < e->nodes.size() && e->nodes[e->root_idx].expanded != 0) {
      *out_mlh = e->nodes[e->root_idx].mlh;
    } else {
      *out_mlh = -1.0f;
    }
  }
}

void uci_get_best(void* h, char* out_uci, int* out_cp, int* out_depth) {
  static_cast<UciEngine*>(h)->get_best_uci(out_uci, out_cp, out_depth);
}

int uci_get_root_visits(void* h, uint32_t* out_n, int max_n) {
  return static_cast<const UciEngine*>(h)->get_root_visits(out_n, max_n);
}

int uci_get_root_conflict(void* h) {
  return static_cast<const UciEngine*>(h)->get_root_conflict();
}

void uci_get_stats(void* h, uint64_t* out_u64) {
  auto* e = static_cast<UciEngine*>(h);
  out_u64[0] = e->cache_hits;
  out_u64[1] = e->cache_probes;
  out_u64[2] = e->dag_hits;
  out_u64[3] = e->forced_skips;
}

void uci_get_stats_ex(void* h, uint64_t* out_u64) {
  auto* e = static_cast<UciEngine*>(h);
  out_u64[0] = e->cache_hits;
  out_u64[1] = e->cache_probes;
  out_u64[2] = e->dag_hits;
  out_u64[3] = e->forced_skips;
  out_u64[4] = e->batches_total;
  out_u64[5] = e->evals_total;
  out_u64[6] = e->coll_total;
  out_u64[7] = e->resolved_total;
  out_u64[8] = e->path_len_sum;
  out_u64[9] = e->path_cnt;
}

} // extern "C"
