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
#include <cstring>
#include <omp.h>
#include <string>
#include <vector>

#include "chess.hpp"

namespace fast_rl {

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
  int8_t   term_state;      // 0=open, -1=proven loss for STM, 1=proven win for STM, 2=perm draw
  uint8_t  expanded;        // 0=unexpanded, 1=expanded with edges, 2=capped leaf (no edge alloc)
  uint8_t  mate_ply;
  uint8_t  forced_single;
  uint8_t  root_guarded;    // 1=root tactical guard already executed for this node
  uint8_t  root_retempered; // 1=root priors already re-tempered by pst/pst_root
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
};

struct Edge {
  uint32_t child_node; // 0 = not yet created/linked; >0 = index in nodes[]
  uint32_t visits;     // edge-specific visits (for PUCT denominator & root counts)
  uint32_t in_flight;  // edge-specific virtual loss
  uint16_t move_data;
  int16_t  lc0_idx;
  float    prior;
};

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
};

struct PendingLeaf {
  uint32_t node_path[128];
  uint32_t edge_path[128]; // edge_path[k] connects node_path[k] -> node_path[k+1]
  int path_len;
  Board board;
  Board prev;
  bool has_prev;
  Move moves[UCI_MAX_LEGAL];
  int num_moves;
  int eval_slot;
  uint8_t r0;
  bool is_collision;
};

struct UciEngine {
  UciConfig cfg;
  std::vector<LowNode> nodes; // index 0 is dummy sentinel; valid nodes start at 1!
  std::vector<Edge> edges;
  std::vector<DagTTEntry> dag_tt;
  uint32_t tt_gen = 1;
  uint32_t root_idx = 1;

  Board root_board;
  Board prev_board;
  bool has_prev = false;
  uint64_t hash_hist[1024]{};
  int hist_len = 0;

  // Snapshot of root child visits at set_position() for A5 fresh_visit_readout (0 bytes in LowNode/Edge!)
  uint32_t root_init_edge_visits[UCI_MAX_LEGAL]{};
  uint16_t root_init_edge_moves[UCI_MAX_LEGAL]{};
  int root_init_edge_cnt = 0;

  std::vector<CacheEntry> cache;
  std::vector<PendingLeaf> pending[2];
  std::vector<LowNode> compact_nodes;
  std::vector<Edge> compact_edges;
  std::vector<uint32_t> compact_queue;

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
    nodes.reserve(524288);
    edges.reserve(2097152);
    if (cfg.use_dag) dag_tt.resize(DAG_TT_SIZE);
    if (cfg.use_cache) cache.resize(NN_CACHE_SIZE);
    pending[0].reserve(512);
    pending[1].reserve(512);
    compact_nodes.reserve(MAX_COMPACT_NODES + 8);
    compact_edges.reserve(MAX_COMPACT_EDGES + 256);
    compact_queue.reserve(MAX_COMPACT_NODES + 8);
    // Pre-fault compact scratch once during init (isready), never during game clock!
    compact_nodes.resize(MAX_COMPACT_NODES + 8);
    std::memset(compact_nodes.data(), 0, compact_nodes.size() * sizeof(LowNode));
    compact_nodes.clear();
    compact_edges.resize(MAX_COMPACT_EDGES + 256);
    std::memset(compact_edges.data(), 0, compact_edges.size() * sizeof(Edge));
    compact_edges.clear();
    compact_queue.resize(MAX_COMPACT_NODES + 8);
    std::memset(compact_queue.data(), 0, compact_queue.size() * sizeof(uint32_t));
    compact_queue.clear();
    new_game();
  }

  inline uint32_t alloc_node(uint64_t h) {
    uint32_t idx = (uint32_t)nodes.size();
    nodes.emplace_back();
    std::memset(&nodes[idx], 0, sizeof(LowNode));
    nodes[idx].hash = h;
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
    nodes.emplace_back(); // sentinel 0
    std::memset(&nodes[0], 0, sizeof(LowNode));
    edges.emplace_back(); // sentinel 0
    std::memset(&edges[0], 0, sizeof(Edge));
    ++tt_gen;
    if (tt_gen == 0) {
      std::memset(dag_tt.data(), 0, dag_tt.size() * sizeof(DagTTEntry));
      tt_gen = 1;
    }
    root_idx = alloc_node(root_board.hash);
    dag_insert(root_board.hash, root_idx);
    root_init_edge_cnt = 0;
  }

  void new_game() {
    root_board.set_startpos();
    has_prev = false;
    hist_len = 1;
    hash_hist[0] = root_board.hash;
    clear_tree();
    pending[0].clear();
    pending[1].clear();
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
    bool had_pending = !pending[0].empty() || !pending[1].empty();
    pending[0].clear();
    pending[1].clear();

    if (!had_pending && reused > 0 && nodes[reused].expanded == 1 && nodes[reused].term_state == 0 &&
        nodes[reused].visits >= 2) {
      root_idx = reused;
      if (edges.size() >= 20000000 || nodes.size() >= 4500000) {
        compact_tree();
      }
      if (nodes[root_idx].expanded == 1) {
        run_root_tactical_guard(root_idx, root_board);
        maybe_retemper_root(root_idx);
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
    compact_queue.clear();

    compact_nodes.emplace_back(); // sentinel 0
    std::memset(&compact_nodes[0], 0, sizeof(LowNode));
    compact_edges.emplace_back(); // sentinel 0
    std::memset(&compact_edges[0], 0, sizeof(Edge));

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
          compact_edges.resize(new_fe + old_nd.num_edges);
          for (uint16_t i = 0; i < old_nd.num_edges; ++i) {
            Edge e = edges[old_nd.first_edge + i];
            e.in_flight = 0;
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
            compact_edges[new_fe + i] = e;
          }
        } else {
          // Bounded frontier truncation: preserve exact visits/wl_sum on leaf;
          // mark unexpanded so it re-expands cleanly from NNCache if revisited.
          compact_nodes[new_u].expanded = 0;
          compact_nodes[new_u].first_edge = 0;
          compact_nodes[new_u].num_edges = 0;
          compact_nodes[new_u].root_guarded = 0;
          compact_nodes[new_u].root_retempered = 0;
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
    root_idx = 1;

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

  bool is_tree_rep(uint64_t h, const uint64_t* tree_h, int tree_len) const {
    // 2-fold inside the search tree OR 3-fold including game history = draw!
    for (int i = 0; i < tree_len; ++i) {
      if (tree_h[i] == h) return true;
    }
    int hc = 0;
    for (int i = hist_len - 1; i >= 0; --i) {
      if (hash_hist[i] == h) {
        if (++hc >= 2) return true;
      }
    }
    return false;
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
    float x = ((float)parent_n + 1.0f) / cfg.cpuct_base;
    float lg = (x < 0.04f) ? (x * (1.0f - 0.5f * x)) : std::log(1.0f + x);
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
    if (cfg.soft_beta > 0.0f && nd.visits > 1 && nd.expanded == 1 && !nd.forced_single) {
      return nd.q_soft;
    }
    return (nd.weight_sum > 0.0f) ? (nd.wl_sum / nd.weight_sum) : nd.q_leaf;
  }

  inline float node_unc(const LowNode& nd) const {
    return (nd.weight_sum > 0.0f) ? (nd.unc_sum / nd.weight_sum) : (nd.err_leaf > 0.0f ? nd.err_leaf : 0.215f);
  }

  int select_edge(uint32_t u_idx, bool is_root) const {
    const LowNode& u = nodes[u_idx];
    uint32_t fe = u.first_edge;
    int ne = u.num_edges;
    if (ne <= 1) return 0;

    // Fast path when both F4b cert_beta == 0 and prior_damp_beta == 0 (zero stack arrays, zero extra branch/exp overhead!)
    if (cfg.cert_beta <= 0.0f && cfg.prior_damp_beta <= 0.0f) {
      uint32_t local_n = 1;
      float visited_p = 0.0f;
      for (int i = 0; i < ne; ++i) {
        const Edge& e = edges[fe + i];
        uint32_t en = e.visits + e.in_flight;
        local_n += en;
        if (en > 0) visited_p += e.prior;
      }
      float sqrt_n = std::sqrt((float)local_n);
      float cpuct = get_cpuct(local_n, is_root);
      if (cfg.puct_v_scale > 0.0f && u.weight_sum > 1e-4f) {
        cpuct *= calc_puct_v_mult(u);
      }
      float c_sqrt = cpuct * sqrt_n;
      float parent_q = node_q(u);
      float fpu = parent_q - (is_root ? cfg.fpu_red_root : cfg.fpu_red) * std::sqrt(visited_p);
      int best_i = 0;
      float best_s = -1e9f;
      const float vl_q = cfg.vl_q;
      for (int i = 0; i < ne; ++i) {
        const Edge& e = edges[fe + i];
        float q = fpu;
        if (e.child_node > 0) {
          const LowNode& ch = nodes[e.child_node];
          if (ch.term_state == -1) q = 1.50f - 0.002f * (float)ch.mate_ply;
          else if (ch.term_state == 1) q = -1.50f + 0.001f * (float)ch.mate_ply;
          else if (ch.visits > 0) {
            q = -node_q(ch);
            if (vl_q > 0.0f && e.in_flight > 0) {
              float w = (ch.weight_sum > 0.0f) ? ch.weight_sum : (float)ch.visits;
              float inf = (float)e.in_flight;
              q = (q * w - vl_q * inf) / (w + inf);
            }
          }
        }
        uint32_t ns = e.visits + e.in_flight;
        float s = q + c_sqrt * e.prior / (1.0f + (float)ns);
        if (s > best_s) { best_s = s; best_i = i; }
      }
      return best_i;
    }

    // Sum edge visits + in_flight for exact local parent N (important in DAGs!)
    uint32_t local_n = 1;
    float visited_p = 0.0f;
    float q_max_vis = -2.0f;
    uint32_t leader_n = 0;
    float leader_q = -2.0f;
    float cq_arr[UCI_MAX_LEGAL];
    float p_scale[UCI_MAX_LEGAL];
    for (int i = 0; i < ne; ++i) {
      const Edge& e = edges[fe + i];
      uint32_t en = e.visits + e.in_flight;
      local_n += en;
      if (en > 0) visited_p += e.prior;
      p_scale[i] = 1.0f;
      cq_arr[i] = -2.0f;
      if (e.child_node > 0) {
        const LowNode& ch = nodes[e.child_node];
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
      for (int i = 0; i < ne; ++i) {
        const Edge& e = edges[fe + i];
        if (e.visits >= 4 && e.child_node > 0 && cq_arr[i] > -1.4f) {
          float dq_eff = (q_max_vis - cq_arr[i]) - 0.02f;
          if (dq_eff > 0.0f) {
            float unc = std::clamp(node_unc(nodes[e.child_node]), 0.02f, 0.90f);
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
        for (int i = 0; i < ne; ++i) {
          if (edges[fe + i].visits >= 4) p_scale[i] *= ren;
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
        for (int i = 0; i < ne; ++i) {
          const Edge& e = edges[fe + i];
          if (e.visits <= damp_min_n || e.child_node == 0) continue;
          const LowNode& ch = nodes[e.child_node];
          if (ch.term_state == 0 && ch.visits == 0) continue;
          const float cq = (ch.term_state == -1) ? 1.0f : ((ch.term_state == 1) ? -1.0f : cq_arr[i]);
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
          for (int i = 0; i < ne; ++i) {
            if (edges[fe + i].visits >= damp_min_n) {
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
    for (int i = 0; i < ne; ++i) {
      const Edge& e = edges[fe + i];
      float q = (cq_arr[i] > -1.9f) ? cq_arr[i] : fpu;
      if (vl_q > 0.0f && e.in_flight > 0 && e.child_node > 0) {
        const LowNode& ch = nodes[e.child_node];
        if (ch.term_state == 0 && ch.visits > 0) {
          float w = (ch.weight_sum > 0.0f) ? ch.weight_sum : (float)ch.visits;
          float inf = (float)e.in_flight;
          q = (q * w - vl_q * inf) / (w + inf);
        }
      }
      uint32_t ns = e.visits + e.in_flight;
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
        if (clear_vl && e.in_flight > 0) e.in_flight -= 1;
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
      float wk = (cfg.depth_alpha > 0.0f && dd > 0)
                     ? (w_unc * (1.0f + cfg.depth_alpha * std::sqrt((float)dd)))
                     : w_unc;
      nd.visits += 1;
      nd.weight_sum += wk;
      nd.wl_sum += wk * v;
      nd.wl_sq_sum += wk * v * v;
      nd.d_sum += wk * d;
      nd.unc_sum += wk * leaf_sig;
      if (cfg.soft_beta > 0.0f && k < path_len - 1) {
        update_soft_q(nd);
      } else if (nd.visits == 1) {
        nd.q_soft = v;
      }
      v = -v;
    }
  }

  static bool has_mate_in_1(const Board& b) {
    Move ms[UCI_MAX_LEGAL];
    int n = b.gen_legal(ms);
    for (int i = 0; i < n; ++i) {
      if (b.gives_checkmate(ms[i])) return true;
    }
    return false;
  }

  void maybe_retemper_root(uint32_t u_idx) {
    if (cfg.pst_root <= 0.0f || cfg.pst <= 0.0f) return;
    if (u_idx == 0 || u_idx >= nodes.size()) return;
    LowNode& nd = nodes[u_idx];
    if (nd.expanded != 1 || nd.num_edges <= 1 || nd.root_retempered) return;
    nd.root_retempered = 1;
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
    if (nodes[u_idx].root_guarded) return;
    nodes[u_idx].root_guarded = 1;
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
                   const float* probs, float wl, float mlh, float err_sig, bool check_m1) {
    if (nodes[u_idx].expanded != 0) return;
    if (edges.size() + (size_t)nm >= MAX_EDGES || nodes.size() + 2 >= MAX_LOW_NODES) {
      // Capped leaf: mark expanded=2 so gather_batch never re-queues in an infinite GPU loop
      nodes[u_idx].expanded = 2;
      nodes[u_idx].q_leaf = wl;
      nodes[u_idx].err_leaf = err_sig;
      nodes[u_idx].q_soft = wl;
      nodes[u_idx].mlh = mlh;
      return;
    }

    uint32_t fe = (uint32_t)edges.size();
    edges.resize(fe + nm);
    nodes[u_idx].first_edge = fe;
    nodes[u_idx].num_edges = (uint16_t)nm;
    nodes[u_idx].expanded = 1;
    nodes[u_idx].q_leaf = wl;
    nodes[u_idx].err_leaf = err_sig;
    nodes[u_idx].q_soft = wl;
    nodes[u_idx].mlh = mlh;

    Color stm = b.stm;
    bool found_mate = false;
    float tw = cfg.use_unc_weight ? cfg.unc_cap : 1.0f;
    const bool inline_m1 = check_m1 && (u_idx != root_idx);
    for (int k = 0; k < nm; ++k) {
      Edge& e = edges[fe + k];
      e.child_node = 0;
      e.visits = 0;
      e.in_flight = 0;
      e.move_data = moves[k].data;
      e.lc0_idx = (int16_t)moves[k].to_lc0_idx(stm);
      e.prior = probs[k];
      if (inline_m1 && !found_mate && b.gives_checkmate(moves[k])) {
        Board nb = b;
        nb.make_move(moves[k]);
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
        found_mate = true;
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
    auto& pend = pending[slot & 1];
    pend.clear();
    if (pend.capacity() < 512) pend.reserve(512);
    // Instant exit once root is expanded & guarded on forced single move or proven root mate
    if (root_idx > 0 && root_idx < nodes.size() && nodes[root_idx].expanded == 1 &&
        (nodes[root_idx].num_edges <= 1 || nodes[root_idx].term_state == 1)) {
      return 0;
    }
    int target_b = std::min(cfg.minibatch, std::max(1, max_nodes_rem));
    int eval_cnt = 0;
    int coll_cnt = 0;
    int resolved_cnt = 0;
    int catchup_cnt = 0;
    int max_catchup = target_b * 2;

    while (eval_cnt < target_b && coll_cnt < cfg.max_coll && (eval_cnt + resolved_cnt) < max_nodes_rem) {
      uint32_t u = root_idx;
      Board b = root_board;
      Board prev = prev_board;
      bool hp = has_prev;
      uint64_t tree_h[128];
      int tree_hlen = 0;

      pend.emplace_back();
      PendingLeaf& pl = pend.back();
      pl.path_len = 0;
      pl.node_path[pl.path_len++] = u;
      bool keep_pl = false;

      float tw = cfg.use_unc_weight ? cfg.unc_cap : 1.0f;
      bool done_sim = false;
      while (!done_sim) {
        LowNode& nd = nodes[u];
        if (nd.term_state != 0) {
          float wl = (nd.term_state == 2) ? 0.0f : (float)nd.term_state;
          float d  = (nd.term_state == 2) ? 1.0f : 0.0f;
          backprop(pl.node_path, pl.edge_path, pl.path_len, wl, d, tw, 0.02f, false);
          ++resolved_cnt;
          done_sim = true;
          break;
        }
        if (nd.expanded == 2 || (nd.expanded == 1 && nd.num_edges == 0)) {
          float l_d = (nd.weight_sum > 0.0f) ? (nd.d_sum / nd.weight_sum) : 0.0f;
          float l_sig = (nd.err_leaf > 0.0f) ? nd.err_leaf : 0.215f;
          backprop(pl.node_path, pl.edge_path, pl.path_len, nd.q_leaf, l_d, calc_unc_weight(l_sig), l_sig, false);
          ++resolved_cnt;
          done_sim = true;
          break;
        }
        if (nd.expanded == 0) {
          if (nd.in_flight > 0) {
            for (int k = 0; k < pl.path_len; ++k) nodes[pl.node_path[k]].in_flight += 1;
            for (int k = 0; k < pl.path_len - 1; ++k) edges[pl.edge_path[k]].in_flight += 1;
            pl.is_collision = true;
            keep_pl = true;
            ++coll_cnt;
            done_sim = true;
            break;
          }
          if (b.is_insufficient_material()) {
            nd.term_state = 2;
            backprop(pl.node_path, pl.edge_path, pl.path_len, 0.0f, 1.0f, tw, 0.02f, false);
            ++resolved_cnt;
            done_sim = true;
            break;
          }
          int nm = b.gen_legal(pl.moves);
          if (nm == 0) {
            if (b.in_check()) {
              nd.term_state = -1;
              nd.mate_ply = 0;
              backprop(pl.node_path, pl.edge_path, pl.path_len, -1.0f, 0.0f, tw, 0.02f, false);
            } else {
              nd.term_state = 2;
              backprop(pl.node_path, pl.edge_path, pl.path_len, 0.0f, 1.0f, tw, 0.02f, false);
            }
            ++resolved_cnt;
            done_sim = true;
            break;
          }
          if (b.rule50 >= 100 && pl.path_len > 1) {
            // Path-dependent 50-move draw: never poison shared DAG LowNode with permanent term_state = 2
            backprop(pl.node_path, pl.edge_path, pl.path_len, 0.0f, 1.0f, tw, 0.02f, false);
            ++resolved_cnt;
            done_sim = true;
            break;
          }
          // Universal check-prefiltered Mate-in-1 resolution BEFORE GPU eval (0 GPU evals + 0 wasted edges!)
          if (pl.path_len > 1) {
            bool found_m1 = false;
            for (int k = 0; k < nm; ++k) {
              if (b.gives_checkmate(pl.moves[k])) { found_m1 = true; break; }
            }
            if (found_m1) {
              nd.term_state = 1;
              nd.mate_ply = 1;
              nd.q_leaf = 1.0f;
              nd.q_soft = 1.0f;
              backprop(pl.node_path, pl.edge_path, pl.path_len, 1.0f, 0.0f, tw, 0.02f, false);
              ++resolved_cnt;
              done_sim = true;
              break;
            }
          }
          // Forced single-move (nm == 1) zero-NN pass-through inside tree (pure rules of chess!)
          if (nm == 1 && pl.path_len > 1 && pl.path_len < 120 &&
              edges.size() + 2 < MAX_EDGES && nodes.size() + 2 < MAX_LOW_NODES) {
            float p1 = 1.0f;
            expand_node(u, b, pl.moves, 1, &p1, 0.0f, 0.5f, 0.215f, true);
            nodes[u].forced_single = 1;
            ++forced_skips;
            if (nodes[u].term_state == 1) {
              backprop(pl.node_path, pl.edge_path, pl.path_len, 1.0f, 0.0f, tw, 0.02f, false);
              ++resolved_cnt;
              done_sim = true;
              break;
            }
            // Fall through directly into expanded-node descent without GPU eval!
          } else {
            // Probe 1M-entry NNCache
            if (cfg.use_cache && nm <= 128) {
              ++cache_probes;
              const CacheEntry& ce = cache[b.hash & NN_CACHE_MASK];
              if (ce.valid && ce.hash == b.hash && ce.num_legal == nm) {
                ++cache_hits;
                float probs[128];
                constexpr float inv65535 = 1.0f / 65535.0f;
                for (int k = 0; k < nm; ++k) probs[k] = ce.q_probs[k] * inv65535;
                expand_node(u, b, pl.moves, nm, probs, ce.wl, ce.mlh, ce.err_sig, pl.path_len == 1);
                float eff_wl = (nodes[u].term_state == 1) ? 1.0f : ce.wl;
                float eff_d  = (nodes[u].term_state == 1) ? 0.0f : ce.d;
                float eff_sig = (nodes[u].term_state == 1) ? 0.02f : ce.err_sig;
                float eff_w  = (nodes[u].term_state == 1) ? tw : calc_unc_weight(eff_sig);
                backprop(pl.node_path, pl.edge_path, pl.path_len, eff_wl, eff_d, eff_w, eff_sig, false);
                ++resolved_cnt;
                done_sim = true;
                break;
              }
            }
            // Queue for GPU evaluation
            for (int k = 0; k < pl.path_len; ++k) nodes[pl.node_path[k]].in_flight += 1;
            for (int k = 0; k < pl.path_len - 1; ++k) edges[pl.edge_path[k]].in_flight += 1;
            pl.board = b;
            pl.prev = prev;
            pl.has_prev = hp;
            pl.num_moves = nm;
            pl.eval_slot = eval_cnt;
            pl.r0 = (count_reps(b.hash, tree_h, tree_hlen) >= 2) ? 1 : 0;
            pl.is_collision = false;

            keep_pl = true;
            path_len_sum += (uint64_t)pl.path_len;
            ++path_cnt;
            ++eval_cnt;
            done_sim = true;
            break;
          }
        }

        // Expanded internal node -> select edge & descend (linking DAG LowNode on demand!)
        int ei = select_edge(u, pl.path_len == 1);
        uint32_t e_idx = nodes[u].first_edge + ei;
        Move mv(edges[e_idx].move_data);
        prev = b;
        hp = true;
        b.make_move(mv);

        // Dynamic repetition & 50-move draw check BEFORE linking/descending (prevents DAG cycles & rule50 poisoning!)
        // At root (path_len==1), only 3-fold (count_reps>=2) is an immediate draw; link non-TT draw leaf!
        // Inside tree (path_len>1), 2-fold within tree OR 3-fold overall is a draw!
        bool hit_rep = (pl.path_len == 1)
                           ? (count_reps(b.hash, tree_h, tree_hlen) >= 2)
                           : is_tree_rep(b.hash, tree_h, tree_hlen);
        bool hit_r50 = false;
        if (!hit_rep && b.rule50 >= 100) {
          // Checkmate overrides 50-move rule in FIDE chess
          if (!b.in_check()) {
            hit_r50 = true;
          } else {
            Move tmp_m[UCI_MAX_LEGAL];
            if (b.gen_legal(tmp_m) > 0) hit_r50 = true;
          }
        }
        if (hit_rep || hit_r50) {
          if (pl.path_len == 1 && edges[e_idx].child_node == 0 && nodes.size() + 2 < MAX_LOW_NODES) {
            uint32_t dn = alloc_node(b.hash);
            nodes[dn].term_state = 2;
            nodes[dn].visits = 1;
            nodes[dn].weight_sum = tw;
            nodes[dn].d_sum = tw;
            nodes[dn].unc_sum = 0.02f * tw;
            nodes[dn].err_leaf = 0.02f;
            edges[e_idx].child_node = dn; // Non-TT root draw leaf so select_edge sees exact Q=0.0!
          }
          pl.edge_path[pl.path_len - 1] = e_idx;
          edges[e_idx].visits += 1;
          backprop(pl.node_path, pl.edge_path, pl.path_len, 0.0f, 1.0f, tw, 0.02f, false);
          ++resolved_cnt;
          done_sim = true;
          break;
        }
        if (tree_hlen < 127) tree_h[tree_hlen++] = b.hash;

        uint32_t next_u = edges[e_idx].child_node;
        if (next_u == 0) {
          // Check DAG transposition table first (share existing LowNode if non-cyclic!)
          uint32_t tt_u = dag_lookup(b.hash);
          if (tt_u > 0) {
            bool on_path = false;
            for (int k = 0; k < pl.path_len; ++k) {
              if (pl.node_path[k] == tt_u) { on_path = true; break; }
            }
            if (!on_path) {
              next_u = tt_u;
              edges[e_idx].child_node = next_u;
              ++dag_hits;
            }
          }
          if (next_u == 0) {
            if (nodes.size() + 2 >= MAX_LOW_NODES) {
              edges[e_idx].visits += 1;
              float u_q = node_q(nodes[u]);
              float u_d = (nodes[u].weight_sum > 0.0f) ? (nodes[u].d_sum / nodes[u].weight_sum) : 0.0f;
              backprop(pl.node_path, pl.edge_path, pl.path_len, u_q, u_d, 1.0f, 0.215f, false);
              ++resolved_cnt;
              done_sim = true;
              break;
            }
            next_u = alloc_node(b.hash);
            edges[e_idx].child_node = next_u;
            dag_insert(b.hash, next_u);
          }
        }

        pl.edge_path[pl.path_len - 1] = e_idx;
        // dag_classic Transposition Catch-Up Backup (enabled when cfg.use_dag >= 2):
        // If edge e_idx points to an already-searched transposed LowNode with more visits than e_idx,
        // propagate its converged Q immediately with 0 GPU evals instead of re-descending!
        if (cfg.use_dag >= 2 && catchup_cnt < max_catchup) {
          const LowNode& ch = nodes[next_u];
          if (ch.expanded == 1 && ch.term_state == 0 && ch.in_flight == 0 &&
              ch.visits > edges[e_idx].visits + 4) {
            float c_wl = -node_q(ch);
            float c_d  = (ch.weight_sum > 0.0f) ? (ch.d_sum / ch.weight_sum) : 0.0f;
            float c_sig = node_unc(ch);
            float c_w = calc_unc_weight(c_sig);
            edges[e_idx].visits += 1;
            backprop(pl.node_path, pl.edge_path, pl.path_len, c_wl, c_d, c_w, c_sig, false);
            ++resolved_cnt;
            ++catchup_cnt;
            done_sim = true;
            break;
          }
        }
        u = next_u;
        if (pl.path_len < 127) {
          pl.node_path[pl.path_len++] = u;
        } else {
          backprop(pl.node_path, pl.edge_path, pl.path_len, 0.0f, 1.0f, 1.0f, 0.215f, false);
          ++resolved_cnt;
          done_sim = true;
        }
      }
      if (!keep_pl) pend.pop_back();
    }
    if (eval_cnt > 0) {
      const int n_pend = (int)pend.size();
      const bool do_tac = (cfg.compute_tac != 0);
      #pragma omp parallel for num_threads(4) schedule(static) if (eval_cnt >= 32)
      for (int idx = 0; idx < n_pend; ++idx) {
        const PendingLeaf& p = pend[idx];
        if (p.is_collision) continue;
        int ei = p.eval_slot;
        p.board.pack_lc0(out_boards[ei], p.has_prev ? &p.prev : nullptr, p.r0, 0, do_tac);
        out_legal_cnt[ei] = (uint16_t)p.num_moves;
        uint16_t* dst = out_legal_idx + (size_t)ei * UCI_MAX_LEGAL;
        Color stm = p.board.stm;
        for (int k = 0; k < p.num_moves; ++k) dst[k] = (uint16_t)p.moves[k].to_lc0_idx(stm);
        uint16_t pv = (p.num_moves > 0) ? dst[0] : 0;
        for (int k = p.num_moves; k < UCI_MAX_LEGAL; ++k) dst[k] = pv;
      }
      if (eval_cnt < cfg.minibatch) {
        for (int ei = eval_cnt; ei < cfg.minibatch; ++ei) {
          out_boards[ei] = out_boards[0];
          out_legal_cnt[ei] = out_legal_cnt[0];
          std::memcpy(out_legal_idx + (size_t)ei * UCI_MAX_LEGAL, out_legal_idx,
                      UCI_MAX_LEGAL * sizeof(uint16_t));
        }
      }
    }
    ++batches_total;
    evals_total += (uint64_t)eval_cnt;
    coll_total += (uint64_t)coll_cnt;
    resolved_total += (uint64_t)resolved_cnt;
    return eval_cnt;
  }

  void scatter_batch(int slot, int B, const float* legal_probs, const float* wdl_3,
                     const float* mlh_1, const float* err_1) {
    auto& pend = pending[slot & 1];
    int b_idx = 0;
    float tw = cfg.use_unc_weight ? cfg.unc_cap : 1.0f;
    for (const auto& pl : pend) {
      if (pl.is_collision) {
        for (int k = 0; k < pl.path_len; ++k) {
          if (nodes[pl.node_path[k]].in_flight > 0) nodes[pl.node_path[k]].in_flight -= 1;
        }
        for (int k = 0; k < pl.path_len - 1; ++k) {
          if (edges[pl.edge_path[k]].in_flight > 0) edges[pl.edge_path[k]].in_flight -= 1;
        }
        continue;
      }
      if (b_idx >= B) break;
      uint32_t leaf_u = pl.node_path[pl.path_len - 1];
      const float* p_row = legal_probs + (size_t)b_idx * UCI_MAX_LEGAL;
      const float* wdl = wdl_3 + (size_t)b_idx * 3;
      float wl = wdl[0] - wdl[2];
      float d  = wdl[1];
      float mlh = mlh_1 ? mlh_1[b_idx] : 0.5f;
      float err_sig = err_1 ? std::clamp(err_1[b_idx], 0.02f, 0.90f) : 0.215f;

      bool is_root_leaf = (pl.path_len == 1);
      expand_node(leaf_u, pl.board, pl.moves, pl.num_moves, p_row, wl, mlh, err_sig, is_root_leaf);
      float eff_w = calc_unc_weight(err_sig);
      if (nodes[leaf_u].term_state == 1) { wl = 1.0f; d = 0.0f; err_sig = 0.02f; eff_w = tw; }
      backprop(pl.node_path, pl.edge_path, pl.path_len, wl, d, eff_w, err_sig, true);

      if (cfg.use_cache && pl.num_moves <= 128) {
        CacheEntry& ce = cache[pl.board.hash & NN_CACHE_MASK];
        ce.hash = pl.board.hash;
        ce.wl = wl;
        ce.d = d;
        ce.mlh = mlh;
        ce.err_sig = err_sig;
        ce.num_legal = (uint16_t)pl.num_moves;
        ce.valid = 1;
        for (int k = 0; k < pl.num_moves; ++k) {
          ce.q_probs[k] = (uint16_t)std::clamp(p_row[k] * 65535.0f + 0.5f, 0.0f, 65535.0f);
        }
      }
      ++b_idx;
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
    int mate_i = -1;
    int best_mate_ply = 999;
    bool has_non_loss = false;
    for (int i = 0; i < r.num_edges; ++i) {
      uint32_t cn = edges[fe + i].child_node;
      int8_t ts = cn > 0 ? nodes[cn].term_state : 0;
      if (ts == -1 && nodes[cn].mate_ply < best_mate_ply) {
        best_mate_ply = nodes[cn].mate_ply;
        mate_i = i;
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
      int8_t ts = e.child_node > 0 ? nodes[e.child_node].term_state : 0;
      if (has_non_loss && ts == 1) continue;
      if (best1 < 0) { best1 = i; continue; }
      const Edge& b1 = edges[fe + best1];
      bool better = false;
      if (!has_non_loss) {
        uint8_t mp_c = e.child_node > 0 ? nodes[e.child_node].mate_ply : 0;
        uint8_t mp_b = b1.child_node > 0 ? nodes[b1.child_node].mate_ply : 0;
        better = (mp_c > mp_b) || (mp_c == mp_b && e.visits > b1.visits);
      } else {
        float qc = (e.child_node > 0 && nodes[e.child_node].visits > 0) ? -node_q(nodes[e.child_node]) : -2.0f;
        float qb = (b1.child_node > 0 && nodes[b1.child_node].visits > 0) ? -node_q(nodes[b1.child_node]) : -2.0f;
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
          if (e.visits == 0 || e.child_node == 0) continue;
          const LowNode& ch = nodes[e.child_node];
          if (ch.term_state == 1 || ch.visits == 0) continue;
          float q = -node_q(ch);
          float wsum = std::max(1e-6f, ch.weight_sum);
          float mean_w = ch.wl_sum / wsum;
          float var = std::max(0.0f, ch.wl_sq_sum / wsum - mean_w * mean_w);
          float se = std::sqrt(var / (float)std::max<uint32_t>(1, ch.visits));
          float sc = std::log((float)e.visits + 0.5f) + cfg.ro_q_weight * (q - cfg.ro_lcb_k * se);
          if (sc > best_sc) { best_sc = sc; chosen = i; }
        }
      } else if (edges[fe + best1].visits >= 32) {
        // Order-independent Q-verification override against best1's fixed q_best1
        const Edge& b1 = edges[fe + best1];
        float q_best1 = (b1.child_node > 0 && nodes[b1.child_node].visits > 0) ? -node_q(nodes[b1.child_node]) : 0.0f;
        float chosen_q = q_best1;
        uint32_t chosen_n = b1.visits;
        uint32_t n_max = b1.visits;
        for (int i = 0; i < r.num_edges; ++i) {
          if (i == best1) continue;
          const Edge& e = edges[fe + i];
          if (e.visits == 0 || e.child_node == 0) continue;
          const LowNode& ch = nodes[e.child_node];
          if (ch.term_state == 1 || ch.visits == 0) continue;
          float q_ch = -node_q(ch);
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
      if (lead_e.visits > 0 && lead_e.child_node > 0 &&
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
              if (i == best1) continue;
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
      int8_t ts = e.child_node > 0 ? nodes[e.child_node].term_state : 0;
      if (has_non_loss && ts == 1) continue;
      if (other < 0) { other = i; continue; }
      const Edge& o = edges[fe + other];
      float qc = (e.child_node > 0 && nodes[e.child_node].visits > 0) ? -node_q(nodes[e.child_node]) : -2.0f;
      float qo = (o.child_node > 0 && nodes[o.child_node].visits > 0) ? -node_q(nodes[o.child_node]) : -2.0f;
      bool better = (e.visits > o.visits) ||
                    (e.visits == o.visits && e.visits > 0 && qc > qo) ||
                    (e.visits == 0 && o.visits == 0 && e.prior > o.prior);
      if (better) other = i;
    }
    if (other >= 0) {
      const Edge& c2 = edges[fe + other];
      s.n2 = c2.visits;
      s.q2 = (c2.child_node > 0 && nodes[c2.child_node].visits > 0) ? -node_q(nodes[c2.child_node]) : (s.q1 - 0.1f);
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
      if (e.visits == 0 || e.child_node == 0) continue;
      const LowNode& ch = nodes[e.child_node];
      if (ch.term_state == -1) return 0;
      if (ch.term_state == 1 || ch.visits == 0) continue;
      float q = -node_q(ch);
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
      if ((float)e.visits < min_n || e.child_node == 0) continue;
      const LowNode& ch = nodes[e.child_node];
      if (ch.term_state == 1 || ch.visits == 0) continue;
      float q = -node_q(ch);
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
  static_cast<UciEngine*>(h)->scatter_batch(slot, B, legal_probs, wdl_3, mlh_1, err_1);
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
