// fast_pbqp.cpp — Zero-dependency C++20 Exact-Reduction + Anytime LNS PBQP Solver
// Solves Partitioned Boolean Quadratic Programming (PBQP):
//   min_x  sum_i c_i[x_i] + sum_{(i,j) in E} C_{ij}[x_i, x_j]
//   s.t.   x_i in {0..d_i-1}, Cost(x) < INF
//
// Architecture:
//   1. Exact Kernelization: Edge min-margin normalization + zero-edge pruning +
//      AC-3 domain pruning + R0 (deg 0) + R1 (deg 1) + R2 (deg 2, fill-in prioritized).
//   2. Exact-Reduction Branch-and-Bound: exact optimality proofs on small/medium kernels
//      and exact subproblem solver inside LNS neighborhoods.
//   3. Multi-Start Regret-Guided RN + Exact 1-Opt (ICM) & 2-Opt (edge pairs) warm-start.
//   4. Iterated Exact-Reduction LNS: selects connected high-cost/broken-coalescing clusters,
//      folds boundary costs, and solves each induced sub-PBQP via Exact R0/R1/R2 + B&B.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace fast_pbqp {

static constexpr double INF = 1e20;
static constexpr double INF_THRESH = 1e18;
static constexpr double EPS = 1e-9;

inline bool is_inf(double v) { return v >= INF_THRESH; }

struct EdgeInput {
    int u, v;
    int du, dv;
    std::vector<double> mat; // row-major [a * dv + b]
};

struct PBQPInstance {
    int n = 0;
    std::vector<int> deg_opt;              // domain size d_i per node
    std::vector<std::vector<double>> unary; // unary[i][a]
    std::vector<EdgeInput> edges;

    double evaluate(const std::vector<int>& assign) const {
        if ((int)assign.size() != n) return INF;
        double total = 0.0;
        for (int i = 0; i < n; ++i) {
            int a = assign[i];
            if (a < 0 || a >= deg_opt[i]) return INF;
            double c = unary[i][a];
            if (is_inf(c)) return INF;
            total += c;
        }
        for (const auto& e : edges) {
            double c = e.mat[assign[e.u] * e.dv + assign[e.v]];
            if (is_inf(c)) return INF;
            total += c;
        }
        return total;
    }
};

// Reconstruction frame for R0, R1, R2, or Fixed (RN/Branching)
struct ReconFrame {
    enum Type : uint8_t { R0, R1, R2, FIXED } type;
    int node;
    int n1 = -1;
    int n2 = -1;
    int dn1 = 0;
    int dn2 = 0;
    int fixed_val = -1;
    std::vector<int> best_map; // R1: [b], R2: [b * dn2 + c]
};

struct EdgeData {
    int u = -1, v = -1; // canonical u < v
    int du = 0, dv = 0;
    bool alive = false;
    std::vector<double> mat; // [a * dv + b]

    inline double at(int a, int b) const { return mat[a * dv + b]; }
    inline double& at(int a, int b) { return mat[a * dv + b]; }
};

struct GraphState {
    int n = 0;
    double const_cost = 0.0;
    bool infeasible = false;
    std::vector<bool> alive;
    std::vector<int> d;
    std::vector<std::vector<double>> unary;
    std::vector<EdgeData> edges;
    std::vector<std::vector<std::pair<int, int>>> adj; // node -> list of (neighbor, edge_id)
    std::vector<ReconFrame> stack;

    void init_from(const PBQPInstance& inst) {
        n = inst.n;
        const_cost = 0.0;
        infeasible = false;
        alive.assign(n, true);
        d = inst.deg_opt;
        unary = inst.unary;
        adj.assign(n, {});
        edges.clear();
        stack.clear();
        edges.reserve(inst.edges.size() * 2 + 16);

        for (const auto& e : inst.edges) {
            if (e.u == e.v) {
                // Self-loop folds directly into unary
                for (int a = 0; a < d[e.u]; ++a) {
                    double v = e.mat[a * e.dv + a];
                    if (is_inf(v) || is_inf(unary[e.u][a])) unary[e.u][a] = INF;
                    else unary[e.u][a] += v;
                }
                continue;
            }
            add_or_merge_edge(e.u, e.v, e.mat, e.u > e.v);
        }
    }

    int find_edge(int u, int v) const {
        for (const auto& [nb, eid] : adj[u]) {
            if (nb == v && edges[eid].alive) return eid;
        }
        return -1;
    }

    void add_or_merge_edge(int u, int v, const std::vector<double>& mat_in, bool transpose) {
        int a_node = u, b_node = v;
        if (a_node > b_node) {
            std::swap(a_node, b_node);
            transpose = !transpose;
        }
        int da = d[a_node], db = d[b_node];
        int eid = find_edge(a_node, b_node);
        if (eid != -1) {
            auto& E = edges[eid];
            for (int a = 0; a < da; ++a) {
                for (int b = 0; b < db; ++b) {
                    double val = transpose ? mat_in[b * da + a] : mat_in[a * db + b];
                    double& dst = E.mat[a * db + b];
                    if (is_inf(val) || is_inf(dst)) dst = INF;
                    else dst += val;
                }
            }
        } else {
            eid = (int)edges.size();
            EdgeData E;
            E.u = a_node;
            E.v = b_node;
            E.du = da;
            E.dv = db;
            E.alive = true;
            E.mat.resize(da * db);
            for (int a = 0; a < da; ++a) {
                for (int b = 0; b < db; ++b) {
                    E.mat[a * db + b] = transpose ? mat_in[b * da + a] : mat_in[a * db + b];
                }
            }
            edges.push_back(std::move(E));
            adj[a_node].push_back({b_node, eid});
            adj[b_node].push_back({a_node, eid});
        }
    }

    void remove_edge(int eid) {
        if (!edges[eid].alive) return;
        edges[eid].alive = false;
        int u = edges[eid].u, v = edges[eid].v;
        auto& au = adj[u];
        for (size_t i = 0; i < au.size(); ++i) {
            if (au[i].second == eid) {
                au[i] = au.back();
                au.pop_back();
                break;
            }
        }
        auto& av = adj[v];
        for (size_t i = 0; i < av.size(); ++i) {
            if (av[i].second == eid) {
                av[i] = av.back();
                av.pop_back();
                break;
            }
        }
    }

    inline double edge_cost(int eid, int node_a, int opt_a, int opt_b) const {
        const auto& E = edges[eid];
        if (E.u == node_a) return E.mat[opt_a * E.dv + opt_b];
        return E.mat[opt_b * E.dv + opt_a];
    }

    // Normalize node u's unary vector (shift min into const_cost). Returns false if infeasible.
    bool normalize_unary(int u) {
        double mn = INF;
        for (double c : unary[u]) {
            if (c < mn) mn = c;
        }
        if (is_inf(mn)) {
            infeasible = true;
            return false;
        }
        if (mn > EPS) {
            const_cost += mn;
            for (double& c : unary[u]) {
                if (!is_inf(c)) c -= mn;
            }
        }
        return true;
    }

    // Normalize edge eid: shift row mins into u, col mins into v.
    // Returns true if edge was deleted (all zeros) or pruned domains.
    bool normalize_edge(int eid) {
        auto& E = edges[eid];
        if (!E.alive) return false;
        int u = E.u, v = E.v;
        int du = E.du, dv = E.dv;

        // Propagate unary INFs into edge matrix
        bool changed = false;
        // Row mins -> unary[u]
        for (int a = 0; a < du; ++a) {
            if (is_inf(unary[u][a])) continue;
            double rmin = INF;
            for (int b = 0; b < dv; ++b) {
                if (is_inf(unary[v][b])) continue;
                double val = E.mat[a * dv + b];
                if (val < rmin) rmin = val;
            }
            if (is_inf(rmin)) {
                unary[u][a] = INF;
                changed = true;
            } else if (rmin > EPS) {
                unary[u][a] += rmin;
                for (int b = 0; b < dv; ++b) {
                    double& cell = E.mat[a * dv + b];
                    if (!is_inf(cell)) cell -= rmin;
                }
                changed = true;
            }
        }
        // Col mins -> unary[v]
        for (int b = 0; b < dv; ++b) {
            if (is_inf(unary[v][b])) continue;
            double cmin = INF;
            for (int a = 0; a < du; ++a) {
                if (is_inf(unary[u][a])) continue;
                double val = E.mat[a * dv + b];
                if (val < cmin) cmin = val;
            }
            if (is_inf(cmin)) {
                unary[v][b] = INF;
                changed = true;
            } else if (cmin > EPS) {
                unary[v][b] += cmin;
                for (int a = 0; a < du; ++a) {
                    double& cell = E.mat[a * dv + b];
                    if (!is_inf(cell)) cell -= cmin;
                }
                changed = true;
            }
        }

        if (!normalize_unary(u) || !normalize_unary(v)) return true;

        // Check if edge is identically zero on all live (a, b) pairs
        bool all_zero = true;
        for (int a = 0; a < du && all_zero; ++a) {
            if (is_inf(unary[u][a])) continue;
            for (int b = 0; b < dv; ++b) {
                if (is_inf(unary[v][b])) continue;
                if (E.mat[a * dv + b] > EPS) {
                    all_zero = false;
                    break;
                }
            }
        }
        if (all_zero) {
            remove_edge(eid);
            return true;
        }
        return changed;
    }

    // Eliminate degree-0 node
    void apply_R0(int u) {
        int best_a = -1;
        double best_c = INF;
        for (int a = 0; a < d[u]; ++a) {
            if (unary[u][a] < best_c) {
                best_c = unary[u][a];
                best_a = a;
            }
        }
        if (best_a < 0 || is_inf(best_c)) {
            infeasible = true;
            return;
        }
        const_cost += best_c;
        alive[u] = false;
        ReconFrame f;
        f.type = ReconFrame::R0;
        f.node = u;
        f.fixed_val = best_a;
        stack.push_back(std::move(f));
    }

    // Eliminate degree-1 node u with neighbor v
    void apply_R1(int u) {
        int v = adj[u][0].first;
        int eid = adj[u][0].second;
        int du = d[u], dv = d[v];

        ReconFrame f;
        f.type = ReconFrame::R1;
        f.node = u;
        f.n1 = v;
        f.dn1 = dv;
        f.best_map.assign(dv, 0);

        for (int b = 0; b < dv; ++b) {
            if (is_inf(unary[v][b])) {
                f.best_map[b] = 0;
                continue;
            }
            double best_c = INF;
            int best_a = 0;
            for (int a = 0; a < du; ++a) {
                double cu = unary[u][a];
                if (is_inf(cu)) continue;
                double ce = edge_cost(eid, u, a, b);
                if (is_inf(ce)) continue;
                double tot = cu + ce;
                if (tot < best_c) {
                    best_c = tot;
                    best_a = a;
                }
            }
            f.best_map[b] = best_a;
            if (is_inf(best_c)) unary[v][b] = INF;
            else unary[v][b] += best_c;
        }

        remove_edge(eid);
        alive[u] = false;
        stack.push_back(std::move(f));
        normalize_unary(v);
    }

    // Eliminate degree-2 node u with neighbors v, w
    void apply_R2(int u) {
        int v = adj[u][0].first;
        int eid1 = adj[u][0].second;
        int w = adj[u][1].first;
        int eid2 = adj[u][1].second;
        if (v > w) {
            std::swap(v, w);
            std::swap(eid1, eid2);
        }
        int du = d[u], dv = d[v], dw = d[w];

        ReconFrame f;
        f.type = ReconFrame::R2;
        f.node = u;
        f.n1 = v;
        f.n2 = w;
        f.dn1 = dv;
        f.dn2 = dw;
        f.best_map.assign(dv * dw, 0);

        std::vector<double> delta(dv * dw, INF);
        for (int b = 0; b < dv; ++b) {
            if (is_inf(unary[v][b])) continue;
            for (int c = 0; c < dw; ++c) {
                if (is_inf(unary[w][c])) continue;
                double best_c = INF;
                int best_a = 0;
                for (int a = 0; a < du; ++a) {
                    double cu = unary[u][a];
                    if (is_inf(cu)) continue;
                    double c1 = edge_cost(eid1, u, a, b);
                    if (is_inf(c1)) continue;
                    double c2 = edge_cost(eid2, u, a, c);
                    if (is_inf(c2)) continue;
                    double tot = cu + c1 + c2;
                    if (tot < best_c) {
                        best_c = tot;
                        best_a = a;
                    }
                }
                f.best_map[b * dw + c] = best_a;
                delta[b * dw + c] = best_c;
            }
        }

        remove_edge(eid1);
        remove_edge(eid2);
        alive[u] = false;
        stack.push_back(std::move(f));

        add_or_merge_edge(v, w, delta, false);
        int new_eid = find_edge(v, w);
        if (new_eid != -1) normalize_edge(new_eid);
    }

    // Fix node u to value val, folding incident edges into neighbors
    void fix_node(int u, int val) {
        if (is_inf(unary[u][val])) {
            infeasible = true;
            return;
        }
        const_cost += unary[u][val];
        // Copy incident edges before modifying
        auto inc = adj[u];
        for (const auto& [v, eid] : inc) {
            int dv = d[v];
            for (int b = 0; b < dv; ++b) {
                if (is_inf(unary[v][b])) continue;
                double ce = edge_cost(eid, u, val, b);
                if (is_inf(ce)) unary[v][b] = INF;
                else unary[v][b] += ce;
            }
            remove_edge(eid);
            if (!normalize_unary(v)) {
                alive[u] = false;
                return;
            }
        }
        alive[u] = false;
        ReconFrame f;
        f.type = ReconFrame::FIXED;
        f.node = u;
        f.fixed_val = val;
        stack.push_back(std::move(f));
    }

    // Check if node u has only 1 valid option -> fix it immediately (exact!)
    bool try_unit_fix(int u) {
        int cnt = 0, last_a = -1;
        for (int a = 0; a < d[u]; ++a) {
            if (!is_inf(unary[u][a])) {
                ++cnt;
                last_a = a;
                if (cnt > 1) return false;
            }
        }
        if (cnt == 0) {
            infeasible = true;
            return true;
        }
        fix_node(u, last_a);
        return true;
    }

    // Run exact reductions (Normalization + Unit-Propagation + R0 + R1 + R2) to fixed point
    void reduce_exact(bool do_norm = true) {
        if (infeasible) return;
        for (int u = 0; u < n; ++u) {
            if (alive[u] && !normalize_unary(u)) return;
        }
        if (do_norm) {
            for (int eid = 0; eid < (int)edges.size(); ++eid) {
                if (edges[eid].alive) {
                    normalize_edge(eid);
                    if (infeasible) return;
                }
            }
        }

        bool progress = true;
        while (progress && !infeasible) {
            progress = false;

            // Pass 1: Unit fixes, R0, R1
            for (int u = 0; u < n; ++u) {
                if (!alive[u]) continue;
                if (try_unit_fix(u)) {
                    progress = true;
                    if (infeasible) return;
                    continue;
                }
                int deg = (int)adj[u].size();
                if (deg == 0) {
                    apply_R0(u);
                    progress = true;
                    if (infeasible) return;
                } else if (deg == 1) {
                    apply_R1(u);
                    progress = true;
                    if (infeasible) return;
                }
            }
            if (progress) continue;

            // Pass 2: R2 (prioritize 0-fill-in triangles, then smallest d[v]*d[w])
            int best_u = -1;
            int best_score = std::numeric_limits<int>::max();
            for (int u = 0; u < n; ++u) {
                if (!alive[u] || adj[u].size() != 2) continue;
                int v = adj[u][0].first;
                int w = adj[u][1].first;
                bool exists = (find_edge(v, w) != -1);
                int score = (exists ? 0 : 1000000) + d[v] * d[w];
                if (score < best_score) {
                    best_score = score;
                    best_u = u;
                }
            }
            if (best_u != -1) {
                apply_R2(best_u);
                progress = true;
                if (infeasible) return;
                continue;
            }

            // Pass 3: Re-normalize edges if any unary changed, potentially deleting 0-edges
            if (do_norm) {
                for (int eid = 0; eid < (int)edges.size(); ++eid) {
                    if (edges[eid].alive) {
                        if (normalize_edge(eid)) {
                            progress = true;
                            if (infeasible) return;
                        }
                    }
                }
            }
        }
    }

    int count_alive() const {
        int c = 0;
        for (int i = 0; i < n; ++i) if (alive[i]) ++c;
        return c;
    }

    int count_alive_edges() const {
        int c = 0;
        for (const auto& e : edges) if (e.alive) ++c;
        return c;
    }

    // Reconstruct full assignment given partial assignment on remaining alive nodes
    void reconstruct(std::vector<int>& assign) const {
        for (int idx = (int)stack.size() - 1; idx >= 0; --idx) {
            const auto& f = stack[idx];
            if (f.type == ReconFrame::R0 || f.type == ReconFrame::FIXED) {
                assign[f.node] = f.fixed_val;
            } else if (f.type == ReconFrame::R1) {
                int b = assign[f.n1];
                assign[f.node] = f.best_map[b];
            } else if (f.type == ReconFrame::R2) {
                int b = assign[f.n1];
                int c = assign[f.n2];
                assign[f.node] = f.best_map[b * f.dn2 + c];
            }
        }
    }
};

// Score option a of node u with 1-step neighbor lookahead
inline double lookahead_score(const GraphState& G, int u, int a) {
    double cu = G.unary[u][a];
    if (is_inf(cu)) return INF;
    double tot = cu;
    for (const auto& [v, eid] : G.adj[u]) {
        double best_nb = INF;
        int dv = G.d[v];
        for (int b = 0; b < dv; ++b) {
            double cv = G.unary[v][b];
            if (is_inf(cv)) continue;
            double ce = G.edge_cost(eid, u, a, b);
            if (is_inf(ce)) continue;
            double val = cv + ce;
            if (val < best_nb) best_nb = val;
        }
        if (is_inf(best_nb)) return INF;
        tot += best_nb;
    }
    return tot;
}

// Classic LLVM-style RN heuristic (exact R0/R1/R2 + max-degree greedy RN)
std::pair<double, std::vector<int>> solve_rn_llvm(GraphState G) {
    G.reduce_exact(false);
    while (!G.infeasible) {
        int pick = -1;
        int max_deg = -1;
        for (int u = 0; u < G.n; ++u) {
            if (!G.alive[u]) continue;
            int deg = (int)G.adj[u].size();
            if (deg > max_deg) {
                max_deg = deg;
                pick = u;
            }
        }
        if (pick == -1) break;
        // LLVM RN picks min unary cost on max-degree node
        int best_a = -1;
        double best_c = INF;
        for (int a = 0; a < G.d[pick]; ++a) {
            if (G.unary[pick][a] < best_c) {
                best_c = G.unary[pick][a];
                best_a = a;
            }
        }
        if (best_a < 0 || is_inf(best_c)) {
            G.infeasible = true;
            break;
        }
        G.fix_node(pick, best_a);
        G.reduce_exact(false);
    }
    if (G.infeasible) return {INF, {}};
    std::vector<int> assign(G.n, 0);
    G.reconstruct(assign);
    return {G.const_cost, assign};
}

// Regret-guided Lookahead RN (deterministic or randomized, deadline-aware)
std::pair<double, std::vector<int>> solve_rn_regret(
    GraphState G,
    std::mt19937_64& rng,
    double noise,
    std::chrono::steady_clock::time_point deadline = std::chrono::steady_clock::time_point::max()
) {
    bool use_norm = (G.count_alive() <= 80);
    G.reduce_exact(use_norm);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    int step = 0;
    while (!G.infeasible) {
        if ((++step & 7) == 0 && std::chrono::steady_clock::now() >= deadline) {
            return {INF, {}};
        }
        int pick = -1;
        int best_a = -1;
        double best_priority = -1e30;

        for (int u = 0; u < G.n; ++u) {
            if (!G.alive[u]) continue;
            double s1 = INF, s2 = INF;
            int a1 = -1;
            int valid_cnt = 0;
            for (int a = 0; a < G.d[u]; ++a) {
                double sc = lookahead_score(G, u, a);
                if (is_inf(sc)) continue;
                ++valid_cnt;
                if (noise > 0.0) sc += noise * u01(rng);
                if (sc < s1) {
                    s2 = s1;
                    s1 = sc;
                    a1 = a;
                } else if (sc < s2) {
                    s2 = sc;
                }
            }
            if (valid_cnt == 0) {
                G.infeasible = true;
                break;
            }
            double regret = is_inf(s2) ? 1e9 : (s2 - s1);
            double prio = regret * 2.0 + (double)G.adj[u].size() * 0.5 - (double)valid_cnt * 0.1;
            if (noise > 0.0) prio += noise * u01(rng);
            if (prio > best_priority) {
                best_priority = prio;
                pick = u;
                best_a = a1;
            }
        }
        if (G.infeasible || pick == -1) break;
        G.fix_node(pick, best_a);
        G.reduce_exact(use_norm);
    }
    if (G.infeasible) return {INF, {}};
    std::vector<int> assign(G.n, 0);
    G.reconstruct(assign);
    return {G.const_cost, assign};
}

// Compact Kernel representation for ultra-fast Local Search & LNS
struct Kernel {
    int n = 0; // number of kernel nodes
    double const_cost = 0.0;
    std::vector<int> orig_id;                  // kernel node -> GraphState node
    std::vector<int> d;                        // domain size
    std::vector<std::vector<double>> unary;
    struct KEdge {
        int u, v;
        int du, dv;
        std::vector<double> mat;
    };
    std::vector<KEdge> edges;
    std::vector<std::vector<std::pair<int, int>>> adj; // k_node -> (nb, edge_idx)

    double eval(const std::vector<int>& x) const {
        double tot = const_cost;
        for (int i = 0; i < n; ++i) {
            double c = unary[i][x[i]];
            if (is_inf(c)) return INF;
            tot += c;
        }
        for (const auto& e : edges) {
            double c = e.mat[x[e.u] * e.dv + x[e.v]];
            if (is_inf(c)) return INF;
            tot += c;
        }
        return tot;
    }

    inline double edge_at(int eid, int u, int a, int b) const {
        const auto& e = edges[eid];
        return (e.u == u) ? e.mat[a * e.dv + b] : e.mat[b * e.dv + a];
    }

    // 1-opt (ICM) coordinate descent until local optimum
    double local_search_1opt(std::vector<int>& x, double cur_cost) const {
        if (n == 0 || is_inf(cur_cost)) return cur_cost;
        bool improved = true;
        while (improved) {
            improved = false;
            for (int u = 0; u < n; ++u) {
                int old_a = x[u];
                double old_c = unary[u][old_a];
                for (const auto& [v, eid] : adj[u]) {
                    old_c += edge_at(eid, u, old_a, x[v]);
                }
                int best_a = old_a;
                double best_c = old_c;
                for (int a = 0; a < d[u]; ++a) {
                    if (a == old_a || is_inf(unary[u][a])) continue;
                    double c = unary[u][a];
                    for (const auto& [v, eid] : adj[u]) {
                        double ec = edge_at(eid, u, a, x[v]);
                        if (is_inf(ec)) { c = INF; break; }
                        c += ec;
                    }
                    if (c + EPS < best_c) {
                        best_c = c;
                        best_a = a;
                    }
                }
                if (best_a != old_a) {
                    x[u] = best_a;
                    cur_cost -= (old_c - best_c);
                    improved = true;
                }
            }
        }
        return cur_cost;
    }

    // Exact 2-opt over all edges (simultaneous optimization of (x[u], x[v])), time-bounded
    double local_search_2opt(
        std::vector<int>& x,
        double cur_cost,
        std::chrono::steady_clock::time_point deadline = std::chrono::steady_clock::time_point::max()
    ) const {
        if (n == 0 || is_inf(cur_cost)) return cur_cost;
        std::vector<double> bu, bv;
        bool improved = true;
        while (improved) {
            improved = false;
            for (int eid = 0; eid < (int)edges.size(); ++eid) {
                if ((eid & 63) == 0 && std::chrono::steady_clock::now() >= deadline) {
                    return cur_cost;
                }
                const auto& e = edges[eid];
                int u = e.u, v = e.v;
                int du = e.du, dv = e.dv;

                // Precompute boundary costs for u (excluding edge eid) and v (excluding edge eid)
                bu.assign(du, 0.0);
                bv.assign(dv, 0.0);
                for (int a = 0; a < du; ++a) {
                    double c = unary[u][a];
                    if (is_inf(c)) { bu[a] = INF; continue; }
                    for (const auto& [nb, neid] : adj[u]) {
                        if (neid == eid) continue;
                        double ec = edge_at(neid, u, a, x[nb]);
                        if (is_inf(ec)) { c = INF; break; }
                        c += ec;
                    }
                    bu[a] = c;
                }
                for (int b = 0; b < dv; ++b) {
                    double c = unary[v][b];
                    if (is_inf(c)) { bv[b] = INF; continue; }
                    for (const auto& [nb, neid] : adj[v]) {
                        if (neid == eid) continue;
                        double ec = edge_at(neid, v, b, x[nb]);
                        if (is_inf(ec)) { c = INF; break; }
                        c += ec;
                    }
                    bv[b] = c;
                }

                double old_pair = bu[x[u]] + bv[x[v]] + e.mat[x[u] * dv + x[v]];
                double best_pair = old_pair;
                int best_a = x[u], best_b = x[v];

                for (int a = 0; a < du; ++a) {
                    if (is_inf(bu[a])) continue;
                    for (int b = 0; b < dv; ++b) {
                        if (is_inf(bv[b])) continue;
                        double ec = e.mat[a * dv + b];
                        if (is_inf(ec)) continue;
                        double tot = bu[a] + bv[b] + ec;
                        if (tot + EPS < best_pair) {
                            best_pair = tot;
                            best_a = a;
                            best_b = b;
                        }
                    }
                }
                if (best_a != x[u] || best_b != x[v]) {
                    x[u] = best_a;
                    x[v] = best_b;
                    cur_cost -= (old_pair - best_pair);
                    improved = true;
                }
            }
            if (improved) cur_cost = local_search_1opt(x, cur_cost);
        }
        return cur_cost;
    }
};

Kernel extract_kernel(const GraphState& G) {
    Kernel K;
    K.const_cost = G.const_cost;
    std::vector<int> g2k(G.n, -1);
    for (int i = 0; i < G.n; ++i) {
        if (G.alive[i]) {
            g2k[i] = K.n++;
            K.orig_id.push_back(i);
            K.d.push_back(G.d[i]);
            K.unary.push_back(G.unary[i]);
        }
    }
    K.adj.assign(K.n, {});
    for (const auto& e : G.edges) {
        if (!e.alive) continue;
        int ku = g2k[e.u], kv = g2k[e.v];
        if (ku < 0 || kv < 0) continue;
        int keid = (int)K.edges.size();
        Kernel::KEdge ke;
        ke.u = ku;
        ke.v = kv;
        ke.du = e.du;
        ke.dv = e.dv;
        ke.mat = e.mat;
        K.edges.push_back(std::move(ke));
        K.adj[ku].push_back({kv, keid});
        K.adj[kv].push_back({ku, keid});
    }
    return K;
}

// Exact-Reduction Branch-and-Bound solver on a GraphState
struct ExactBnB {
    double best_cost = INF;
    std::vector<int> best_assign;
    int64_t node_limit = 50000;
    int64_t nodes_visited = 0;
    bool hit_limit = false;
    std::chrono::steady_clock::time_point deadline;

    void dfs(GraphState& G) {
        if (hit_limit) return;
        if (++nodes_visited > node_limit) {
            hit_limit = true;
            return;
        }
        if ((nodes_visited & 63) == 0 && std::chrono::steady_clock::now() >= deadline) {
            hit_limit = true;
            return;
        }

        G.reduce_exact(true);
        if (G.infeasible) return;
        if (G.const_cost >= best_cost - EPS) return;

        // Find branching node: highest degree, break ties by smallest active domain
        int pick = -1;
        int best_deg = -1;
        int best_dom = std::numeric_limits<int>::max();
        for (int u = 0; u < G.n; ++u) {
            if (!G.alive[u]) continue;
            int deg = (int)G.adj[u].size();
            int dom = 0;
            for (int a = 0; a < G.d[u]; ++a) if (!is_inf(G.unary[u][a])) ++dom;
            if (dom == 0) return;
            if (deg > best_deg || (deg == best_deg && dom < best_dom)) {
                best_deg = deg;
                best_dom = dom;
                pick = u;
            }
        }

        if (pick == -1) {
            // Solved!
            if (G.const_cost + EPS < best_cost) {
                best_cost = G.const_cost;
                best_assign.assign(G.n, 0);
                G.reconstruct(best_assign);
            }
            return;
        }

        // Order branching options by 1-step lookahead score
        std::vector<std::pair<double, int>> opts;
        opts.reserve(G.d[pick]);
        for (int a = 0; a < G.d[pick]; ++a) {
            double sc = lookahead_score(G, pick, a);
            if (!is_inf(sc) && G.const_cost + G.unary[pick][a] < best_cost - EPS) {
                opts.push_back({sc, a});
            }
        }
        std::sort(opts.begin(), opts.end());

        for (const auto& [sc, a] : opts) {
            if (hit_limit) return;
            if (G.const_cost + G.unary[pick][a] >= best_cost - EPS) continue;
            GraphState child = G;
            child.fix_node(pick, a);
            dfs(child);
        }
    }
};

// Solve an induced sub-PBQP on cluster S subset of Kernel K, with V\S fixed to incumbent x
bool solve_lns_cluster(
    const Kernel& K,
    const std::vector<int>& S,
    std::vector<int>& x,
    double& cur_cost,
    int64_t bnb_node_limit,
    std::chrono::steady_clock::time_point deadline,
    bool allow_equal
) {
    int ksz = (int)S.size();
    if (ksz == 0) return false;

    std::vector<int> k2s(K.n, -1);
    for (int i = 0; i < ksz; ++i) k2s[S[i]] = i;

    PBQPInstance sub;
    sub.n = ksz;
    sub.deg_opt.resize(ksz);
    sub.unary.resize(ksz);

    double old_sub_cost = 0.0;
    for (int i = 0; i < ksz; ++i) {
        int ku = S[i];
        sub.deg_opt[i] = K.d[ku];
        sub.unary[i] = K.unary[ku];
        // Fold boundary edges from neighbors outside S
        for (const auto& [kv, eid] : K.adj[ku]) {
            if (k2s[kv] == -1) {
                int bv = x[kv];
                for (int a = 0; a < K.d[ku]; ++a) {
                    if (is_inf(sub.unary[i][a])) continue;
                    double ec = K.edge_at(eid, ku, a, bv);
                    if (is_inf(ec)) sub.unary[i][a] = INF;
                    else sub.unary[i][a] += ec;
                }
            }
        }
        old_sub_cost += sub.unary[i][x[ku]];
    }

    for (int i = 0; i < ksz; ++i) {
        int ku = S[i];
        for (const auto& [kv, eid] : K.adj[ku]) {
            int j = k2s[kv];
            if (j > i) {
                const auto& ke = K.edges[eid];
                EdgeInput se;
                se.u = i;
                se.v = j;
                se.du = K.d[ku];
                se.dv = K.d[kv];
                se.mat.resize(se.du * se.dv);
                if (ke.u == ku) {
                    se.mat = ke.mat;
                } else {
                    for (int a = 0; a < se.du; ++a)
                        for (int b = 0; b < se.dv; ++b)
                            se.mat[a * se.dv + b] = ke.mat[b * se.du + a];
                }
                old_sub_cost += se.mat[x[ku] * se.dv + x[kv]];
                sub.edges.push_back(std::move(se));
            }
        }
    }

    GraphState SG;
    SG.init_from(sub);
    ExactBnB bnb;
    bnb.best_cost = allow_equal ? (old_sub_cost + EPS) : old_sub_cost;
    bnb.best_assign.resize(ksz);
    for (int i = 0; i < ksz; ++i) bnb.best_assign[i] = x[S[i]];
    bnb.node_limit = bnb_node_limit;
    bnb.deadline = deadline;

    bnb.dfs(SG);

    if (bnb.best_cost + EPS < old_sub_cost) {
        for (int i = 0; i < ksz; ++i) x[S[i]] = bnb.best_assign[i];
        cur_cost -= (old_sub_cost - bnb.best_cost);
        return true;
    }
    return false;
}

struct SolveResult {
    std::string status = "INFEASIBLE";
    double cost = INF;
    bool proven_optimal = false;
    int kernel_nodes = 0;
    int kernel_edges = 0;
    int reduced_nodes = 0;
    int lns_iters = 0;
    double time_ms = 0.0;
    std::vector<int> assignment;
};

SolveResult solve_fast_pbqp(const PBQPInstance& inst, int time_ms, uint64_t seed, const std::string& mode) {
    auto t0 = std::chrono::steady_clock::now();
    auto deadline = t0 + std::chrono::milliseconds(time_ms);
    SolveResult res;

    GraphState G;
    G.init_from(inst);

    if (mode == "rn") {
        auto [cost, assign] = solve_rn_llvm(G);
        auto t1 = std::chrono::steady_clock::now();
        res.time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (!is_inf(cost)) {
            res.status = "FEASIBLE";
            res.cost = inst.evaluate(assign);
            res.assignment = std::move(assign);
        }
        return res;
    }

    // Phase 1: Exact Kernelization (R0 + R1 + R2 + Edge Normalization + Zero-Edge Pruning)
    G.reduce_exact(true);
    res.kernel_nodes = G.count_alive();
    res.kernel_edges = G.count_alive_edges();
    res.reduced_nodes = inst.n - res.kernel_nodes;

    if (G.infeasible) {
        auto t1 = std::chrono::steady_clock::now();
        res.time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        res.status = "INFEASIBLE";
        res.proven_optimal = true;
        return res;
    }

    if (res.kernel_nodes == 0) {
        std::vector<int> assign(inst.n, 0);
        G.reconstruct(assign);
        auto t1 = std::chrono::steady_clock::now();
        res.time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        res.status = "OPTIMAL";
        res.proven_optimal = true;
        res.cost = inst.evaluate(assign);
        res.assignment = std::move(assign);
        return res;
    }

    // Extract compact kernel
    Kernel K = extract_kernel(G);
    std::mt19937_64 rng(seed);

    // Phase 2: Multi-Start Regret-RN + LLVM-RN Warm-Start + 1-opt/2-opt (capped at 25% of budget)
    auto warm_deadline = std::min(deadline, t0 + std::chrono::milliseconds(std::max(15, time_ms / 4)));
    double best_k_cost = INF;
    std::vector<int> best_k_x(K.n, 0);

    auto try_candidate = [&](const std::vector<int>& full_assign) {
        if ((int)full_assign.size() != inst.n) return;
        std::vector<int> kx(K.n);
        for (int i = 0; i < K.n; ++i) kx[i] = full_assign[K.orig_id[i]];
        double c = K.eval(kx);
        if (is_inf(c)) return;
        c = K.local_search_1opt(kx, c);
        if (c + EPS < best_k_cost) {
            best_k_cost = c;
            best_k_x = std::move(kx);
        }
    };

    // Classic LLVM RN first (fast O(ms) guaranteed warm-start even on large dense kernels)
    {
        auto [c, a] = solve_rn_llvm(G);
        if (!is_inf(c)) try_candidate(a);
    }
    // Deterministic Regret-RN (bounded by warm_deadline)
    if (std::chrono::steady_clock::now() < warm_deadline) {
        auto [c, a] = solve_rn_regret(G, rng, 0.0, warm_deadline);
        if (!is_inf(c)) try_candidate(a);
    }
    // Randomized Regret-RN starts within warm-start budget
    int num_starts = (K.n <= 60) ? 12 : 6;
    for (int s = 0; s < num_starts && std::chrono::steady_clock::now() < warm_deadline; ++s) {
        double noise = (s % 3 == 0) ? 0.5 : ((s % 3 == 1) ? 2.0 : 10.0);
        auto [c, a] = solve_rn_regret(G, rng, noise, warm_deadline);
        if (!is_inf(c)) try_candidate(a);
    }
    // Polish best warm-start with time-bounded 2-opt
    if (!is_inf(best_k_cost) && std::chrono::steady_clock::now() < warm_deadline) {
        best_k_cost = K.local_search_2opt(best_k_x, best_k_cost, warm_deadline);
    }

    // Phase 3: Direct Exact-Reduction Branch-and-Bound attempt on small/medium kernels
    if (K.n <= 45 || mode == "exact") {
        auto bnb_deadline = (mode == "exact")
            ? deadline
            : std::min(deadline, t0 + std::chrono::milliseconds(std::max(50, time_ms / 3)));
        ExactBnB bnb;
        bnb.best_cost = best_k_cost;
        if (!is_inf(best_k_cost)) {
            bnb.best_assign.assign(G.n, 0);
            for (int i = 0; i < K.n; ++i) bnb.best_assign[K.orig_id[i]] = best_k_x[i];
            G.reconstruct(bnb.best_assign);
        }
        bnb.node_limit = (mode == "exact") ? 5000000LL : 40000LL;
        bnb.deadline = bnb_deadline;

        GraphState Gcopy = G;
        bnb.dfs(Gcopy);

        if (!is_inf(bnb.best_cost) && bnb.best_cost + EPS < best_k_cost) {
            best_k_cost = bnb.best_cost;
            for (int i = 0; i < K.n; ++i) best_k_x[i] = bnb.best_assign[K.orig_id[i]];
        }
        if (!bnb.hit_limit) {
            // Proved global optimality (or global infeasibility)!
            auto t1 = std::chrono::steady_clock::now();
            res.time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            res.proven_optimal = true;
            if (is_inf(best_k_cost)) {
                res.status = "INFEASIBLE";
            } else {
                std::vector<int> full_assign(inst.n, 0);
                for (int i = 0; i < K.n; ++i) full_assign[K.orig_id[i]] = best_k_x[i];
                G.reconstruct(full_assign);
                res.status = "OPTIMAL";
                res.cost = inst.evaluate(full_assign);
                res.assignment = std::move(full_assign);
            }
            return res;
        }
    }

    // If still infeasible after warm-starts, try a feasibility-focused B&B
    if (is_inf(best_k_cost)) {
        ExactBnB bnb;
        bnb.best_cost = INF;
        bnb.node_limit = 200000;
        bnb.deadline = deadline;
        GraphState Gcopy = G;
        bnb.dfs(Gcopy);
        if (!is_inf(bnb.best_cost)) {
            best_k_cost = bnb.best_cost;
            for (int i = 0; i < K.n; ++i) best_k_x[i] = bnb.best_assign[K.orig_id[i]];
        } else {
            auto t1 = std::chrono::steady_clock::now();
            res.time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            res.status = "INFEASIBLE";
            res.proven_optimal = !bnb.hit_limit;
            return res;
        }
    }

    // Phase 4: Iterated Exact-Reduction LNS + Guided Perturbation
    std::vector<int> cur_x = best_k_x;
    double cur_cost = best_k_cost;
    int stall_iters = 0;
    std::vector<int> visited_mark(K.n, 0);
    int mark_epoch = 0;

    while (std::chrono::steady_clock::now() < deadline) {
        ++res.lns_iters;

        // Check if lower bound already matched
        if (best_k_cost <= K.const_cost + EPS) {
            res.proven_optimal = true;
            break;
        }

        // Choose seed node: 60% high-cost / broken-edge biased, 40% uniform random
        int seed_node = (int)(rng() % K.n);
        if ((rng() % 100) < 65) {
            // Compute node local excess cost
            double best_excess = -1.0;
            int cand_trials = std::min(K.n, 16);
            for (int t = 0; t < cand_trials; ++t) {
                int u = (int)(rng() % K.n);
                double ex = K.unary[u][cur_x[u]];
                for (const auto& [v, eid] : K.adj[u]) {
                    ex += K.edge_at(eid, u, cur_x[u], cur_x[v]);
                }
                if (ex > best_excess) {
                    best_excess = ex;
                    seed_node = u;
                }
            }
        }

        // Grow connected neighborhood S of size target_sz adapted to kernel density
        double avg_deg = (K.n > 0) ? (2.0 * (double)K.edges.size() / (double)K.n) : 0.0;
        int max_sz = std::min(K.n, (avg_deg >= 12.0) ? 10 : ((K.n <= 40) ? 18 : 16));
        int min_sz = std::min(K.n, (avg_deg >= 12.0) ? 4 : 6);
        int target_sz = min_sz + (int)(rng() % std::max(1, max_sz - min_sz + 1));

        std::vector<int> S;
        S.reserve(target_sz);
        ++mark_epoch;
        visited_mark[seed_node] = mark_epoch;
        S.push_back(seed_node);

        std::vector<int> frontier;
        for (const auto& [nb, eid] : K.adj[seed_node]) {
            if (visited_mark[nb] != mark_epoch) {
                visited_mark[nb] = mark_epoch;
                frontier.push_back(nb);
            }
        }

        while ((int)S.size() < target_sz && !frontier.empty()) {
            size_t idx = rng() % frontier.size();
            int u = frontier[idx];
            frontier[idx] = frontier.back();
            frontier.pop_back();
            S.push_back(u);
            for (const auto& [nb, eid] : K.adj[u]) {
                if (visited_mark[nb] != mark_epoch) {
                    visited_mark[nb] = mark_epoch;
                    frontier.push_back(nb);
                }
            }
        }

        int64_t sub_nodes = (target_sz <= 12) ? 1500 : 800;
        bool imp = solve_lns_cluster(K, S, cur_x, cur_cost, sub_nodes, deadline, false);
        if (imp) {
            cur_cost = K.local_search_1opt(cur_x, cur_cost);
            if (cur_cost + EPS < best_k_cost) {
                if ((int)K.edges.size() <= 800) {
                    cur_cost = K.local_search_2opt(cur_x, cur_cost, deadline);
                }
                if (cur_cost + EPS < best_k_cost) {
                    best_k_cost = cur_cost;
                    best_k_x = cur_x;
                    stall_iters = 0;
                    continue;
                }
            }
        }
        ++stall_iters;

        // Guided Perturbation (ILS) when stalled
        int stall_limit = std::max(25, K.n / 2);
        if (stall_iters >= stall_limit && std::chrono::steady_clock::now() < deadline) {
            stall_iters = 0;
            // Start from best_k_x, perturb a random connected patch of 10-20% nodes
            cur_x = best_k_x;
            int p_sz = std::max(3, std::min(K.n / 4, 15));
            int p_seed = (int)(rng() % K.n);
            std::vector<int> patch = {p_seed};
            ++mark_epoch;
            visited_mark[p_seed] = mark_epoch;
            for (size_t qi = 0; qi < patch.size() && (int)patch.size() < p_sz; ++qi) {
                int u = patch[qi];
                for (const auto& [nb, eid] : K.adj[u]) {
                    if (visited_mark[nb] != mark_epoch && (int)patch.size() < p_sz) {
                        visited_mark[nb] = mark_epoch;
                        patch.push_back(nb);
                    }
                }
            }
            for (int u : patch) {
                // Pick a random feasible option different from cur_x[u] if possible
                std::vector<int> valid_opts;
                for (int a = 0; a < K.d[u]; ++a) {
                    if (is_inf(K.unary[u][a])) continue;
                    bool ok = true;
                    for (const auto& [v, eid] : K.adj[u]) {
                        if (is_inf(K.edge_at(eid, u, a, cur_x[v]))) { ok = false; break; }
                    }
                    if (ok) valid_opts.push_back(a);
                }
                if (valid_opts.size() > 1) {
                    int chosen = valid_opts[rng() % valid_opts.size()];
                    cur_x[u] = chosen;
                }
            }
            cur_cost = K.eval(cur_x);
            if (is_inf(cur_cost)) {
                cur_x = best_k_x;
                cur_cost = best_k_cost;
            } else {
                cur_cost = K.local_search_1opt(cur_x, cur_cost);
                if (cur_cost + EPS < best_k_cost) {
                    best_k_cost = cur_cost;
                    best_k_x = cur_x;
                }
            }
        }
    }

    // Reconstruct full solution and verify on original instance
    std::vector<int> full_assign(inst.n, 0);
    for (int i = 0; i < K.n; ++i) full_assign[K.orig_id[i]] = best_k_x[i];
    G.reconstruct(full_assign);

    auto t1 = std::chrono::steady_clock::now();
    res.time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.cost = inst.evaluate(full_assign);
    res.status = res.proven_optimal ? "OPTIMAL" : "FEASIBLE";
    res.assignment = std::move(full_assign);
    return res;
}

bool parse_pbqp(const std::string& path, PBQPInstance& inst) {
    std::ifstream in(path);
    if (!in) return false;
    auto next_tok = [&](std::string& tok) -> bool {
        while (in >> tok) {
            if (!tok.empty() && tok[0] == '#') {
                std::string dummy;
                std::getline(in, dummy);
                continue;
            }
            return true;
        }
        return false;
    };
    auto parse_num = [](const std::string& s) -> double {
        if (s == "INF" || s == "inf" || s == "Inf" || s == "infinity") return INF;
        double v = std::stod(s);
        return (v >= INF_THRESH) ? INF : v;
    };

    std::string tok;
    if (!next_tok(tok)) return false;
    inst.n = std::stoi(tok);
    if (!next_tok(tok)) return false;
    int m = std::stoi(tok);

    inst.deg_opt.resize(inst.n);
    inst.unary.resize(inst.n);
    for (int i = 0; i < inst.n; ++i) {
        if (!next_tok(tok)) return false;
        int di = std::stoi(tok);
        inst.deg_opt[i] = di;
        inst.unary[i].resize(di);
        for (int a = 0; a < di; ++a) {
            if (!next_tok(tok)) return false;
            inst.unary[i][a] = parse_num(tok);
        }
    }

    inst.edges.resize(m);
    for (int e = 0; e < m; ++e) {
        if (!next_tok(tok)) return false;
        int u = std::stoi(tok);
        if (!next_tok(tok)) return false;
        int v = std::stoi(tok);
        int du = inst.deg_opt[u], dv = inst.deg_opt[v];
        inst.edges[e].u = u;
        inst.edges[e].v = v;
        inst.edges[e].du = du;
        inst.edges[e].dv = dv;
        inst.edges[e].mat.resize(du * dv);
        for (int idx = 0; idx < du * dv; ++idx) {
            if (!next_tok(tok)) return false;
            inst.edges[e].mat[idx] = parse_num(tok);
        }
    }
    return true;
}

} // namespace fast_pbqp

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: fast_pbqp <input.pbqp> [--time-ms 500] [--mode fast|rn|exact] [--seed 42]\n";
        return 1;
    }
    std::string path = argv[1];
    int time_ms = 500;
    std::string mode = "fast";
    uint64_t seed = 42;

    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--time-ms" && i + 1 < argc) time_ms = std::stoi(argv[++i]);
        else if (arg == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (arg == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
    }

    fast_pbqp::PBQPInstance inst;
    if (!fast_pbqp::parse_pbqp(path, inst)) {
        std::cerr << "Failed to parse PBQP file: " << path << "\n";
        return 2;
    }

    auto res = fast_pbqp::solve_fast_pbqp(inst, time_ms, seed, mode);

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "{";
    std::cout << "\"status\":\"" << res.status << "\",";
    if (fast_pbqp::is_inf(res.cost)) std::cout << "\"cost\":null,";
    else std::cout << "\"cost\":" << res.cost << ",";
    std::cout << "\"proven_optimal\":" << (res.proven_optimal ? "true" : "false") << ",";
    std::cout << "\"kernel_nodes\":" << res.kernel_nodes << ",";
    std::cout << "\"kernel_edges\":" << res.kernel_edges << ",";
    std::cout << "\"reduced_nodes\":" << res.reduced_nodes << ",";
    std::cout << "\"lns_iters\":" << res.lns_iters << ",";
    std::cout << "\"time_ms\":" << res.time_ms << ",";
    std::cout << "\"assignment\":[";
    for (size_t i = 0; i < res.assignment.size(); ++i) {
        if (i) std::cout << ",";
        std::cout << res.assignment[i];
    }
    std::cout << "]}\n";
    return 0;
}
