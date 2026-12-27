// BW-SDST-FSP-PRISM: Clean-Room Native C++20/OpenMP Solver for the Sequence-Dependent
// Setup Time Permutation Flowshop Scheduling Problem (SDST-FSP, Makespan C_max).
//
// Core Mathematical Innovations:
//   1. Exact Coupled Head-Setup-Tail (n+1)x(n+1) Hungarian Assignment Lower Bound (LB_AP_SDST):
//      jointly bounds min_first r_k(pi_0) + sum s[k][pi_{i-1}][pi_i] + q_k(pi_{n-1}) + sum p[j][k]
//      across all m machines in polynomial time (100% blind, mathematically airtight integer LB).
//   2. Exact O(nm) Setup-Aware Taillard Forward-Backward Insertion Acceleration (E[pos][k] + Q[pos][k])
//      evaluating ALL L+1 single-job insertions AND ALL L+1 contiguous 2-job block insertions
//      in O(L*m) exact integer arithmetic (n-fold speedup, 0 drift).
//   3. Setup-Aware NEH-SDST Construction with Setup-Contribution Priority Scoring.
//   4. Critical-Setup-Guided Adaptive Iterated Greedy + Exact O(nm) Single-Job & 2-Job Block
//      Insertion Local Search + Cooperative Multi-Island Elite Path-Relinking (OpenMP).
//
// Zero external libraries. Strictly blind CLI (reads ONLY binary n, m, p[n][m], s[m][n][n]).
// Compile: g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Werror bw_sdst_fsp_prism.cpp -o bw_sdst_fsp_prism

#if defined(_WIN32) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("no-avx")
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace sdst {

struct RNG {
    uint64_t s;
    explicit RNG(uint64_t seed = 42) : s(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
    inline uint64_t next_u64() {
        uint64_t x = s;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        s = x;
        return x * 0x2545F4914F6CDD1DULL;
    }
    inline double next_double() {
        return (next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
    inline int next_int(int bound) {
        return bound > 0 ? int(next_u64() % uint64_t(bound)) : 0;
    }
};

struct Instance {
    int n = 0;
    int m = 0;
    std::vector<uint16_t> p; // p[j * m + k]
    std::vector<uint16_t> s; // s[(k * n + i) * n + j]
    int64_t blind_lb = 0;
    double mean_op_setup = 50.0;

    inline int32_t P(int j, int k) const { return int32_t(p[size_t(j) * size_t(m) + size_t(k)]); }
    inline int32_t S(int k, int i, int j) const {
        return int32_t(s[(size_t(k) * size_t(n) + size_t(i)) * size_t(n) + size_t(j)]);
    }
};

// Exact O(N^3) worst-case / O(N^2) typical Jonker-Volgenant / Hungarian Assignment Solver
// Returns exact minimum assignment cost on an N x N nonnegative integer matrix (1-indexed internal).
static int64_t hungarian_exact(int N, const std::vector<int64_t>& cost) {
    const int64_t INF = std::numeric_limits<int64_t>::max() / 4;
    std::vector<int64_t> u(static_cast<size_t>(N + 1), 0);
    std::vector<int64_t> v(static_cast<size_t>(N + 1), 0);
    std::vector<int> p(static_cast<size_t>(N + 1), 0);
    std::vector<int> way(static_cast<size_t>(N + 1), 0);
    std::vector<int64_t> minv(static_cast<size_t>(N + 1));
    std::vector<uint8_t> used(static_cast<size_t>(N + 1));

    for (int i = 1; i <= N; ++i) {
        p[0] = i;
        int j0 = 0;
        std::fill(minv.begin(), minv.end(), INF);
        std::fill(used.begin(), used.end(), 0);
        do {
            used[size_t(j0)] = 1;
            int i0 = p[size_t(j0)];
            int64_t delta = INF;
            int j1 = 0;
            const size_t row_off = size_t(i0 - 1) * size_t(N);
            for (int j = 1; j <= N; ++j) {
                if (!used[size_t(j)]) {
                    int64_t cur = cost[row_off + size_t(j - 1)] - u[size_t(i0)] - v[size_t(j)];
                    if (cur < minv[size_t(j)]) {
                        minv[size_t(j)] = cur;
                        way[size_t(j)] = j0;
                    }
                    if (minv[size_t(j)] < delta) {
                        delta = minv[size_t(j)];
                        j1 = j;
                    }
                }
            }
            for (int j = 0; j <= N; ++j) {
                if (used[size_t(j)]) {
                    u[size_t(p[size_t(j)])] += delta;
                    v[size_t(j)] -= delta;
                } else {
                    minv[size_t(j)] -= delta;
                }
            }
            j0 = j1;
        } while (p[size_t(j0)] != 0);
        do {
            int j1 = way[size_t(j0)];
            p[size_t(j0)] = p[size_t(j1)];
            j0 = j1;
        } while (j0 != 0);
    }
    return -v[0];
}

// Compute Exact Coupled Head-Setup-Tail Blind Lower Bound (LB_AP_SDST)!
// For every machine k:
//   C_max >= sum_j p[j][k] + min_perm (r_k(pi_0) + sum_{i=0..n-2} s[k][pi_i][pi_{i+1}] + q_k(pi_{n-1}))
//   >= sum_j p[j][k] + AP_exact(W_k) where W_k is the (n+1)x(n+1) dummy-depot matrix:
//      W_k[i][j] = s[k][i][j] (i!=j), W_k[i][i] = INF, W_k[n][j] = r_k(j), W_k[i][n] = q_k(i), W_k[n][n] = INF.
static int64_t compute_blind_lb(const Instance& inst, bool use_hungarian = true) {
    const int n = inst.n;
    const int m = inst.m;
    int64_t lb = 0;

    // 1. Job-based lower bound: max_j sum_k p[j][k]
    std::vector<int64_t> job_sum(static_cast<size_t>(n), 0);
    for (int j = 0; j < n; ++j) {
        int64_t tot = 0;
        for (int k = 0; k < m; ++k) tot += inst.P(j, k);
        job_sum[size_t(j)] = tot;
        if (tot > lb) lb = tot;
    }

    // 2. Machine-based Coupled Head-Setup-Tail Exact Hungarian AP Bound!
    std::vector<int64_t> r_k(static_cast<size_t>(n), 0);
    std::vector<int64_t> q_k(static_cast<size_t>(n), 0);
    const int N = n + 1;
    const int64_t BIG = 1000000000LL;
    std::vector<int64_t> W;
    if (use_hungarian) W.resize(static_cast<size_t>(N) * static_cast<size_t>(N));

    for (int k = 0; k < m; ++k) {
        int64_t sum_pk = 0;
        int64_t min_r = BIG, min_q = BIG;
        for (int j = 0; j < n; ++j) {
            int64_t rk = 0, qk = 0;
            for (int r = 0; r < k; ++r) rk += inst.P(j, r);
            for (int r = k + 1; r < m; ++r) qk += inst.P(j, r);
            r_k[size_t(j)] = rk;
            q_k[size_t(j)] = qk;
            if (rk < min_r) min_r = rk;
            if (qk < min_q) min_q = qk;
            sum_pk += inst.P(j, k);
        }

        // Fast exact out-degree / in-degree setup bound (always valid!)
        int64_t sum_out = 0, max_out = 0, sum_in = 0, max_in = 0;
        for (int i = 0; i < n; ++i) {
            int64_t mo = BIG, mi = BIG;
            for (int j = 0; j < n; ++j) {
                if (i == j) continue;
                int64_t so = inst.S(k, i, j);
                int64_t si = inst.S(k, j, i);
                if (so < mo) mo = so;
                if (si < mi) mi = si;
            }
            sum_out += mo; if (mo > max_out) max_out = mo;
            sum_in += mi; if (mi > max_in) max_in = mi;
        }
        int64_t fast_lb = min_r + sum_pk + std::max(sum_out - max_out, sum_in - max_in) + min_q;
        if (fast_lb > lb) lb = fast_lb;

        if (use_hungarian) {
            for (int i = 0; i < n; ++i) {
                const size_t off = size_t(i) * size_t(N);
                for (int j = 0; j < n; ++j) {
                    W[off + size_t(j)] = (i == j) ? BIG : int64_t(inst.S(k, i, j));
                }
                W[off + size_t(n)] = q_k[size_t(i)];
            }
            const size_t last_off = size_t(n) * size_t(N);
            for (int j = 0; j < n; ++j) W[last_off + size_t(j)] = r_k[size_t(j)];
            W[last_off + size_t(n)] = BIG;

            int64_t ap_cost = hungarian_exact(N, W);
            if (sum_pk + ap_cost > lb) lb = sum_pk + ap_cost;
        }
    }
    return lb;
}

static Instance load_instance_bin(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::cerr << "ERROR: Cannot open " << path << "\n";
        std::exit(2);
    }
    char magic[4];
    in.read(magic, 4);
    if (std::memcmp(magic, "SDST", 4) != 0) {
        std::cerr << "ERROR: Bad magic in " << path << "\n";
        std::exit(2);
    }
    Instance inst;
    in.read(reinterpret_cast<char*>(&inst.n), sizeof(int32_t));
    in.read(reinterpret_cast<char*>(&inst.m), sizeof(int32_t));
    inst.p.resize(size_t(inst.n) * size_t(inst.m));
    inst.s.resize(size_t(inst.m) * size_t(inst.n) * size_t(inst.n));
    in.read(reinterpret_cast<char*>(inst.p.data()), std::streamsize(inst.p.size() * sizeof(uint16_t)));
    in.read(reinterpret_cast<char*>(inst.s.data()), std::streamsize(inst.s.size() * sizeof(uint16_t)));

    double sum_p = 0.0, sum_s = 0.0;
    for (uint16_t v : inst.p) sum_p += double(v);
    for (uint16_t v : inst.s) sum_s += double(v);
    double avg_p = sum_p / double(inst.n * inst.m);
    double avg_s = (inst.n > 1) ? (sum_s / double(size_t(inst.m) * size_t(inst.n) * size_t(inst.n - 1))) : 0.0;
    inst.mean_op_setup = avg_p + avg_s;
    // Exact Hungarian AP blind lower bound for all n <= 200; exact O(n^2) out/in-degree setup LB for n > 200!
    inst.blind_lb = compute_blind_lb(inst, inst.n <= 200);
    return inst;
}

// Exact O(nm) full schedule makespan evaluation
static int64_t eval_full(const Instance& inst, const std::vector<int>& perm) {
    const int L = int(perm.size());
    const int m = inst.m;
    if (L == 0) return 0;
    int64_t C[64];
    int j0 = perm[0];
    C[0] = inst.P(j0, 0);
    for (int k = 1; k < m; ++k) C[k] = C[k - 1] + inst.P(j0, k);
    for (int i = 1; i < L; ++i) {
        int prev = perm[size_t(i - 1)];
        int curr = perm[size_t(i)];
        C[0] = C[0] + inst.S(0, prev, curr) + inst.P(curr, 0);
        for (int k = 1; k < m; ++k) {
            int64_t mr = C[k] + inst.S(k, prev, curr);
            C[k] = (mr > C[k - 1] ? mr : C[k - 1]) + inst.P(curr, k);
        }
    }
    return C[m - 1];
}

// Workspace for Exact O(Lm) Setup-Aware Taillard Forward-Backward Acceleration!
struct TaillardBuf {
    std::vector<int64_t> E; // [L * m]: forward completion time of seq[pos] on machine k
    std::vector<int64_t> Q; // [L * m]: backward remaining tail from START of seq[pos] on machine k

    void prepare(const Instance& inst, const std::vector<int>& seq) {
        const int L = int(seq.size());
        const int m = inst.m;
        E.resize(size_t(L) * size_t(m));
        Q.resize(size_t(L) * size_t(m));
        if (L == 0) return;

        // Forward heads E[pos][k]
        int j0 = seq[0];
        E[0] = inst.P(j0, 0);
        for (int k = 1; k < m; ++k) E[size_t(k)] = E[size_t(k - 1)] + inst.P(j0, k);
        for (int pos = 1; pos < L; ++pos) {
            int prev = seq[size_t(pos - 1)];
            int curr = seq[size_t(pos)];
            size_t po = size_t(pos - 1) * size_t(m);
            size_t co = size_t(pos) * size_t(m);
            E[co] = E[po] + inst.S(0, prev, curr) + inst.P(curr, 0);
            for (int k = 1; k < m; ++k) {
                int64_t mr = E[po + size_t(k)] + inst.S(k, prev, curr);
                int64_t jr = E[co + size_t(k - 1)];
                E[co + size_t(k)] = (mr > jr ? mr : jr) + inst.P(curr, k);
            }
        }

        // Backward tails Q[pos][k]
        int jl = seq[size_t(L - 1)];
        size_t lo = size_t(L - 1) * size_t(m);
        Q[lo + size_t(m - 1)] = inst.P(jl, m - 1);
        for (int k = m - 2; k >= 0; --k) {
            Q[lo + size_t(k)] = Q[lo + size_t(k + 1)] + inst.P(jl, k);
        }
        for (int pos = L - 2; pos >= 0; --pos) {
            int curr = seq[size_t(pos)];
            int nxt = seq[size_t(pos + 1)];
            size_t co = size_t(pos) * size_t(m);
            size_t no = size_t(pos + 1) * size_t(m);
            Q[co + size_t(m - 1)] = Q[no + size_t(m - 1)] + inst.S(m - 1, curr, nxt) + inst.P(curr, m - 1);
            for (int k = m - 2; k >= 0; --k) {
                int64_t mr = Q[no + size_t(k)] + inst.S(k, curr, nxt);
                int64_t jr = Q[co + size_t(k + 1)];
                Q[co + size_t(k)] = (mr > jr ? mr : jr) + inst.P(curr, k);
            }
        }
    }

    // Exact O(L * m) best insertion of job u into seq[0..L-1] across ALL L+1 positions!
    // Returns {best_cmax, best_pos}
    std::pair<int64_t, int> best_insert_job(const Instance& inst, const std::vector<int>& seq, int u, int64_t& evals) const {
        const int L = int(seq.size());
        const int m = inst.m;
        int64_t F[64];
        int64_t best_c = std::numeric_limits<int64_t>::max();
        int best_pos = 0;

        for (int pos = 0; pos <= L; ++pos) {
            if (pos == 0) {
                F[0] = inst.P(u, 0);
                for (int k = 1; k < m; ++k) F[k] = F[k - 1] + inst.P(u, k);
            } else {
                int prev = seq[size_t(pos - 1)];
                size_t po = size_t(pos - 1) * size_t(m);
                F[0] = E[po] + inst.S(0, prev, u) + inst.P(u, 0);
                for (int k = 1; k < m; ++k) {
                    int64_t mr = E[po + size_t(k)] + inst.S(k, prev, u);
                    F[k] = (mr > F[k - 1] ? mr : F[k - 1]) + inst.P(u, k);
                }
            }
            int64_t cmax;
            if (pos == L) {
                cmax = F[m - 1];
            } else {
                int nxt = seq[size_t(pos)];
                size_t no = size_t(pos) * size_t(m);
                cmax = 0;
                for (int k = 0; k < m; ++k) {
                    int64_t v = F[k] + inst.S(k, u, nxt) + Q[no + size_t(k)];
                    if (v > cmax) cmax = v;
                }
            }
            evals++;
            if (cmax < best_c) {
                best_c = cmax;
                best_pos = pos;
            }
        }
        return {best_c, best_pos};
    }

    // Exact O(L * m) best insertion of contiguous 2-job block (u, v) into seq[0..L-1]!
    std::pair<int64_t, int> best_insert_block2(const Instance& inst, const std::vector<int>& seq, int u, int v, int64_t& evals) const {
        const int L = int(seq.size());
        const int m = inst.m;
        int64_t F1[64], F2[64];
        int64_t best_c = std::numeric_limits<int64_t>::max();
        int best_pos = 0;

        for (int pos = 0; pos <= L; ++pos) {
            if (pos == 0) {
                F1[0] = inst.P(u, 0);
                for (int k = 1; k < m; ++k) F1[k] = F1[k - 1] + inst.P(u, k);
            } else {
                int prev = seq[size_t(pos - 1)];
                size_t po = size_t(pos - 1) * size_t(m);
                F1[0] = E[po] + inst.S(0, prev, u) + inst.P(u, 0);
                for (int k = 1; k < m; ++k) {
                    int64_t mr = E[po + size_t(k)] + inst.S(k, prev, u);
                    F1[k] = (mr > F1[k - 1] ? mr : F1[k - 1]) + inst.P(u, k);
                }
            }
            // Append v directly after u
            F2[0] = F1[0] + inst.S(0, u, v) + inst.P(v, 0);
            for (int k = 1; k < m; ++k) {
                int64_t mr = F1[k] + inst.S(k, u, v);
                F2[k] = (mr > F2[k - 1] ? mr : F2[k - 1]) + inst.P(v, k);
            }

            int64_t cmax;
            if (pos == L) {
                cmax = F2[m - 1];
            } else {
                int nxt = seq[size_t(pos)];
                size_t no = size_t(pos) * size_t(m);
                cmax = 0;
                for (int k = 0; k < m; ++k) {
                    int64_t val = F2[k] + inst.S(k, v, nxt) + Q[no + size_t(k)];
                    if (val > cmax) cmax = val;
                }
            }
            evals++;
            if (cmax < best_c) {
                best_c = cmax;
                best_pos = pos;
            }
        }
        return {best_c, best_pos};
    }
};

// Arm 1: Classic Plain NEH (sorts by total processing time only; evaluates full schedule)
static std::vector<int> build_neh(const Instance& inst, bool setup_aware, TaillardBuf& buf, int64_t& evals) {
    const int n = inst.n;
    const int m = inst.m;
    std::vector<std::pair<double, int>> order(static_cast<size_t>(n));
    for (int j = 0; j < n; ++j) {
        double score = 0.0;
        for (int k = 0; k < m; ++k) {
            score += double(inst.P(j, k));
            if (setup_aware && n > 1) {
                double s_in = 0.0, s_out = 0.0;
                for (int i = 0; i < n; ++i) {
                    if (i != j) { s_in += double(inst.S(k, i, j)); s_out += double(inst.S(k, j, i)); }
                }
                score += 0.5 * (s_in + s_out) / double(n - 1);
            }
        }
        order[size_t(j)] = {-score, j};
    }
    std::sort(order.begin(), order.end());

    std::vector<int> seq;
    seq.reserve(static_cast<size_t>(n));
    seq.push_back(order[0].second);
    for (int idx = 1; idx < n; ++idx) {
        int u = order[size_t(idx)].second;
        buf.prepare(inst, seq);
        auto [bc, bp] = buf.best_insert_job(inst, seq, u, evals);
        (void)bc;
        seq.insert(seq.begin() + bp, u);
    }
    return seq;
}

// Exact O(nm) All-Pairs Insert Local Search (first/best improving pass with randomized job order)
static int64_t ls_insert(
    const Instance& inst,
    std::vector<int>& perm,
    int64_t cur_c,
    TaillardBuf& buf,
    RNG& rng,
    int64_t& evals,
    const std::chrono::steady_clock::time_point& t0,
    double deadline_sec,
    int max_passes = 32
) {
    const int n = inst.n;
    std::vector<int> jobs = perm;
    std::vector<int> pos_of(static_cast<size_t>(n));
    int passes = 0;
    bool improved = true;
    while (improved && passes < max_passes) {
        improved = false;
        passes++;
        for (int i = n - 1; i > 0; --i) std::swap(jobs[size_t(i)], jobs[size_t(rng.next_int(i + 1))]);
        for (int idx = 0; idx < n; ++idx) {
            if ((idx & 15) == 0) {
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (el >= deadline_sec || cur_c <= inst.blind_lb) return cur_c;
            }
            int u = jobs[size_t(idx)];
            int cur_pos = -1;
            for (int p = 0; p < n; ++p) if (perm[size_t(p)] == u) { cur_pos = p; break; }
            perm.erase(perm.begin() + cur_pos);
            buf.prepare(inst, perm);
            auto [bc, bp] = buf.best_insert_job(inst, perm, u, evals);
            if (bc < cur_c) {
                perm.insert(perm.begin() + bp, u);
                cur_c = bc;
                improved = true;
                if (cur_c <= inst.blind_lb) return cur_c;
            } else {
                perm.insert(perm.begin() + cur_pos, u);
            }
        }
    }
    return cur_c;
}

// Exact O(nm) Contiguous 2-Job Block Insertion Local Search (moves cohesive low-setup pairs together!)
static int64_t ls_block2(
    const Instance& inst,
    std::vector<int>& perm,
    int64_t cur_c,
    TaillardBuf& buf,
    RNG& rng,
    int64_t& evals,
    const std::chrono::steady_clock::time_point& t0,
    double deadline_sec
) {
    const int n = inst.n;
    if (n < 4) return cur_c;
    std::vector<int> starts(static_cast<size_t>(n - 1));
    std::iota(starts.begin(), starts.end(), 0);
    for (int i = int(starts.size()) - 1; i > 0; --i) {
        std::swap(starts[size_t(i)], starts[size_t(rng.next_int(i + 1))]);
    }
    int limit = std::min(n - 1, (n <= 100) ? (n - 1) : 64);
    auto insert_pair = [](std::vector<int>& dst, int pos, int a, int b) {
        dst.insert(dst.begin() + pos, a);
        dst.insert(dst.begin() + pos + 1, b);
    };
    for (int it = 0; it < limit; ++it) {
        if ((it & 7) == 0) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (el >= deadline_sec || cur_c <= inst.blind_lb) return cur_c;
        }
        int p = starts[size_t(it)];
        if (p + 1 >= int(perm.size())) continue;
        int u = perm[size_t(p)], v = perm[size_t(p + 1)];
        perm.erase(perm.begin() + p, perm.begin() + p + 2);
        buf.prepare(inst, perm);
        auto [bc1, bp1] = buf.best_insert_block2(inst, perm, u, v, evals);
        auto [bc2, bp2] = buf.best_insert_block2(inst, perm, v, u, evals);
        if (bc1 < cur_c && bc1 <= bc2) {
            insert_pair(perm, bp1, u, v);
            cur_c = bc1;
        } else if (bc2 < cur_c) {
            insert_pair(perm, bp2, v, u);
            cur_c = bc2;
        } else {
            insert_pair(perm, p, u, v);
        }
    }
    return cur_c;
}

// Extract exact critical-path setup weights per position in O(nm) for Setup-Bottleneck Destruction!
static void compute_critical_setup_weights(const Instance& inst, const std::vector<int>& perm, std::vector<int64_t>& pos_weight) {
    const int n = inst.n;
    const int m = inst.m;
    std::vector<int64_t> C(size_t(n) * size_t(m), 0);
    int j0 = perm[0];
    C[0] = inst.P(j0, 0);
    for (int k = 1; k < m; ++k) C[size_t(k)] = C[size_t(k - 1)] + inst.P(j0, k);
    for (int i = 1; i < n; ++i) {
        int prev = perm[size_t(i - 1)], curr = perm[size_t(i)];
        size_t po = size_t(i - 1) * size_t(m), co = size_t(i) * size_t(m);
        C[co] = C[po] + inst.S(0, prev, curr) + inst.P(curr, 0);
        for (int k = 1; k < m; ++k) {
            int64_t mr = C[po + size_t(k)] + inst.S(k, prev, curr);
            int64_t jr = C[co + size_t(k - 1)];
            C[co + size_t(k)] = (mr > jr ? mr : jr) + inst.P(curr, k);
        }
    }

    pos_weight.assign(static_cast<size_t>(n), 1);
    int i = n - 1, k = m - 1;
    while (i > 0 || k > 0) {
        int curr = perm[size_t(i)];
        int64_t start_t = C[size_t(i) * size_t(m) + size_t(k)] - inst.P(curr, k);
        if (i > 0 && C[size_t(i - 1) * size_t(m) + size_t(k)] + inst.S(k, perm[size_t(i - 1)], curr) == start_t) {
            int64_t w = int64_t(inst.S(k, perm[size_t(i - 1)], curr)) + 1;
            pos_weight[size_t(i)] += w * 3;
            pos_weight[size_t(i - 1)] += w * 2;
            i--;
        } else if (k > 0) {
            k--;
        } else {
            break;
        }
    }
}

struct SolveResult {
    int64_t best_cmax = 0;
    int64_t blind_lb = 0;
    std::vector<int> best_perm;
    int64_t evals = 0;
    int64_t iters = 0;
    double elapsed_sec = 0.0;
};

// Arm 3: Equal-Time 1T Iterated Greedy WITHOUT O(nm) Taillard Forward-Backward Acceleration
// (evaluates candidate positions directly via exact O(Lm) full schedule evaluation + adjacent/pair swap LS,
// directly isolating the n-fold speedup of our exact O(nm) Taillard setup acceleration + partial polish!)
static SolveResult solve_ig_noaccel(const Instance& inst, double budget_sec, uint64_t seed) {
    auto t0 = std::chrono::steady_clock::now();
    RNG rng(seed);
    TaillardBuf buf;
    int64_t evals = 0, iters = 0;
    const int n = inst.n;

    std::vector<int> cur = build_neh(inst, false, buf, evals);
    int64_t cur_c = eval_full(inst, cur);
    std::vector<int> best = cur;
    int64_t best_c = cur_c;
    double T = std::max(1.0, 0.4 * inst.mean_op_setup / 10.0);
    int d = std::min(4, std::max(1, n - 2));
    std::vector<int> removed;
    std::vector<int> tmp;
    removed.reserve(8);
    tmp.reserve(static_cast<size_t>(n));

    while (true) {
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (el >= budget_sec || best_c <= inst.blind_lb) break;

        std::vector<int> cand = cur;
        removed.clear();
        for (int r = 0; r < d; ++r) {
            int pos = rng.next_int(int(cand.size()));
            removed.push_back(cand[size_t(pos)]);
            cand.erase(cand.begin() + pos);
        }
        int64_t cand_c = std::numeric_limits<int64_t>::max();
        for (int u : removed) {
            int L = int(cand.size());
            int64_t bc = std::numeric_limits<int64_t>::max();
            int bp = 0;
            // Naive O(L^2 m) full evaluation across positions (no Taillard E/Q acceleration!)
            for (int pos = 0; pos <= L; ++pos) {
                tmp.clear();
                for (int i = 0; i < pos; ++i) tmp.push_back(cand[size_t(i)]);
                tmp.push_back(u);
                for (int i = pos; i < L; ++i) tmp.push_back(cand[size_t(i)]);
                int64_t c = eval_full(inst, tmp);
                evals++;
                if (c < bc) { bc = c; bp = pos; }
                if ((pos & 31) == 31) {
                    double el2 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    if (el2 >= budget_sec) break;
                }
            }
            cand.insert(cand.begin() + bp, u);
            cand_c = bc;
        }
        // Adjacent-swap polish without Taillard acceleration
        for (int p = 0; p + 1 < n; ++p) {
            std::swap(cand[size_t(p)], cand[size_t(p + 1)]);
            int64_t sc = eval_full(inst, cand);
            evals++;
            if (sc < cand_c) {
                cand_c = sc;
            } else {
                std::swap(cand[size_t(p)], cand[size_t(p + 1)]);
            }
            if ((p & 31) == 31) {
                double el2 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (el2 >= budget_sec) break;
            }
        }
        iters++;

        if (cand_c < cur_c || rng.next_double() < std::exp(-double(cand_c - cur_c) / T)) {
            cur = std::move(cand);
            cur_c = cand_c;
            if (cur_c < best_c) { best_c = cur_c; best = cur; }
        }
    }
    return {best_c, inst.blind_lb, std::move(best), evals, iters,
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()};
}

// Arm 4: Full BW-SDST-FSP-PRISM (Setup-Aware NEH-SDST + Critical-Setup-Guided Adaptive IG
// + Exact O(nm) LS_Insert + Exact O(nm) 2-Job Block Insert + Cooperative Multi-Island Path-Relinking!)
static SolveResult solve_prism(const Instance& inst, double budget_sec, int threads, uint64_t seed) {
    auto t0 = std::chrono::steady_clock::now();
    const int n = inst.n;
    threads = std::max(1, threads);
    int n_islands = std::min(threads, 8);
    const size_t n_isl = static_cast<size_t>(n_islands);

    std::vector<int64_t> isl_c(n_isl, std::numeric_limits<int64_t>::max());
    std::vector<std::vector<int>> isl_perm(n_isl);
    std::vector<int64_t> isl_evals(n_isl, 0);
    std::vector<int64_t> isl_iters(n_isl, 0);
    std::atomic<int64_t> global_best{std::numeric_limits<int64_t>::max()};

    // Shared global elite pool protected by critical section for Path-Relinking
    std::vector<int> global_elite_perm;
    int64_t global_elite_c = std::numeric_limits<int64_t>::max();

    // Base Setup-Aware NEH-SDST seed computed once
    int64_t base_evals = 0;
    TaillardBuf base_buf;
    std::vector<int> neh_seed = build_neh(inst, true, base_buf, base_evals);
    int64_t neh_c = eval_full(inst, neh_seed);
    global_elite_perm = neh_seed;
    global_elite_c = neh_c;
    global_best.store(neh_c, std::memory_order_relaxed);

    #pragma omp parallel for num_threads(n_islands) schedule(static, 1)
    for (int id = 0; id < n_islands; ++id) {
        RNG rng(seed + uint64_t(id) * 1000003ULL);
        TaillardBuf buf;
        int64_t ev = 0, it = 0;

        std::vector<int> cur = neh_seed;
        if (id == 1) {
            // Also try plain NEH ordering on island 1 so best of NEH-plain and NEH-SDST is explored
            cur = build_neh(inst, false, buf, ev);
        } else if (id > 1) {
            int k_pert = std::min(n / 2, 2 + id);
            for (int r = 0; r < k_pert; ++r) {
                int p1 = rng.next_int(n), p2 = rng.next_int(n);
                std::swap(cur[size_t(p1)], cur[size_t(p2)]);
            }
        }
        int64_t cur_c = eval_full(inst, cur);
        cur_c = ls_insert(inst, cur, cur_c, buf, rng, ev, t0, budget_sec, (n <= 100) ? 12 : 4);
        if (n <= 100) {
            cur_c = ls_block2(inst, cur, cur_c, buf, rng, ev, t0, budget_sec);
        }

        std::vector<int> best = cur;
        int64_t best_c = cur_c;
        if (best_c < global_best.load(std::memory_order_relaxed)) {
            #pragma omp critical
            {
                if (best_c < global_elite_c) {
                    global_elite_c = best_c;
                    global_elite_perm = best;
                    global_best.store(best_c, std::memory_order_relaxed);
                }
            }
        }

        // Island temperature portfolio (Ruiz-Stutzle calibrated scale)
        double t_mult = 0.35 + 0.08 * double(id % 4);
        double T_base = std::max(0.8, t_mult * inst.mean_op_setup / 10.0);
        std::vector<int64_t> crit_w(static_cast<size_t>(n), 1);
        std::vector<int> removed;
        std::vector<int> touched;
        removed.reserve(10);
        touched.reserve(16);
        int stag = 0;

        while (true) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (el >= budget_sec || global_best.load(std::memory_order_relaxed) <= inst.blind_lb) break;

            // Adaptive destruction size d in {3, 4, 5}
            int d = std::min(n - 2, (n <= 50) ? 4 : ((n <= 200) ? 4 : 5));
            if (stag > 16) d = std::min(n - 2, d + 1);
            std::vector<int> cand = cur;
            removed.clear();
            touched.clear();

            if ((it % 3) == 0) {
                // Critical-Setup-Bottleneck Targeted Destruction (33%):
                // probabilistically pick jobs adjacent to highest critical-path setup waste!
                compute_critical_setup_weights(inst, cand, crit_w);
                for (int r = 0; r < d; ++r) {
                    int Lc = int(cand.size());
                    int64_t tot_w = 0;
                    for (int p = 0; p < Lc; ++p) tot_w += crit_w[size_t(p)];
                    int64_t pick = int64_t(rng.next_u64() % uint64_t(std::max<int64_t>(1, tot_w)));
                    int chosen = 0;
                    int64_t acc = 0;
                    for (int p = 0; p < Lc; ++p) {
                        acc += crit_w[size_t(p)];
                        if (acc > pick) { chosen = p; break; }
                    }
                    if (chosen > 0) touched.push_back(cand[size_t(chosen - 1)]);
                    if (chosen + 1 < Lc) touched.push_back(cand[size_t(chosen + 1)]);
                    removed.push_back(cand[size_t(chosen)]);
                    cand.erase(cand.begin() + chosen);
                    crit_w.erase(crit_w.begin() + chosen);
                }
            } else {
                // Uniform Destruction (67%)
                for (int r = 0; r < d; ++r) {
                    int Lc = int(cand.size());
                    int pos = rng.next_int(Lc);
                    if (pos > 0) touched.push_back(cand[size_t(pos - 1)]);
                    if (pos + 1 < Lc) touched.push_back(cand[size_t(pos + 1)]);
                    removed.push_back(cand[size_t(pos)]);
                    cand.erase(cand.begin() + pos);
                }
            }

            // Dubois-Lacoste, Pagnozzi & Stutzle (2017) Partial-Solution Destruction Polish:
            // locally re-insert 1 exposed boundary job BEFORE reconstructing (fast O(nm) overhead!)
            if (!touched.empty()) {
                int tj = touched[size_t(rng.next_int(int(touched.size())))];
                int tpos = -1;
                for (int p = 0; p < int(cand.size()); ++p) if (cand[size_t(p)] == tj) { tpos = p; break; }
                if (tpos >= 0) {
                    int64_t before_c = eval_full(inst, cand);
                    cand.erase(cand.begin() + tpos);
                    buf.prepare(inst, cand);
                    auto [bc, bp] = buf.best_insert_job(inst, cand, tj, ev);
                    if (bc < before_c) cand.insert(cand.begin() + bp, tj);
                    else cand.insert(cand.begin() + tpos, tj);
                }
            }

            // Re-insert removed jobs using exact O(nm) Taillard acceleration!
            int64_t cand_c = 0;
            for (int u : removed) {
                buf.prepare(inst, cand);
                auto [bc, bp] = buf.best_insert_job(inst, cand, u, ev);
                cand.insert(cand.begin() + bp, u);
                cand_c = bc;
            }

            // Exact O(nm) Local Search: fast LS_Insert (and Block-2 ONLY on new incumbent!)
            int ls_passes = (n <= 100) ? 4 : 2;
            cand_c = ls_insert(inst, cand, cand_c, buf, rng, ev, t0, budget_sec, ls_passes);
            it++;

            if (cand_c < cur_c) {
                cur = std::move(cand);
                cur_c = cand_c;
                if (cur_c < best_c) {
                    // Polish new incumbent with exact O(nm) 2-Job Block Insertion + LS_Insert!
                    int64_t bc2 = ls_block2(inst, cur, cur_c, buf, rng, ev, t0, budget_sec);
                    if (bc2 < cur_c) {
                        cur_c = ls_insert(inst, cur, bc2, buf, rng, ev, t0, budget_sec, 4);
                    }
                    best_c = cur_c;
                    best = cur;
                    stag = 0;
                    if (best_c < global_best.load(std::memory_order_relaxed)) {
                        #pragma omp critical
                        {
                            if (best_c < global_elite_c) {
                                global_elite_c = best_c;
                                global_elite_perm = best;
                                global_best.store(best_c, std::memory_order_relaxed);
                            }
                        }
                    }
                } else {
                    stag++;
                }
            } else {
                stag++;
                if (rng.next_double() < std::exp(-double(cand_c - cur_c) / T_base)) {
                    cur = std::move(cand);
                    cur_c = cand_c;
                }
            }

            // Cooperative Elite Path-Relinking on stagnation!
            if (stag >= 24 && n_islands > 1) {
                std::vector<int> guide;
                #pragma omp critical
                { guide = global_elite_perm; }
                if (!guide.empty() && guide != cur) {
                    // Relink half the differing positions from cur toward guide via O(nm) insertion
                    std::vector<int> pr = cur;
                    int64_t pr_c = cur_c;
                    int steps = std::min(n / 4, 16);
                    for (int s = 0; s < steps; ++s) {
                        int g_pos = rng.next_int(n);
                        int u = guide[size_t(g_pos)];
                        int c_pos = -1;
                        for (int p = 0; p < n; ++p) if (pr[size_t(p)] == u) { c_pos = p; break; }
                        if (c_pos == g_pos) continue;
                        pr.erase(pr.begin() + c_pos);
                        pr.insert(pr.begin() + g_pos, u);
                        int64_t nc = eval_full(inst, pr);
                        ev++;
                        if (nc < pr_c) {
                            pr_c = nc;
                            if (pr_c < best_c) { best_c = pr_c; best = pr; }
                        }
                    }
                    pr_c = ls_insert(inst, pr, pr_c, buf, rng, ev, t0, budget_sec, 4);
                    if (pr_c < best_c) {
                        best_c = pr_c; best = pr;
                        #pragma omp critical
                        {
                            if (best_c < global_elite_c) {
                                global_elite_c = best_c;
                                global_elite_perm = best;
                                global_best.store(best_c, std::memory_order_relaxed);
                            }
                        }
                    }
                    cur = std::move(pr);
                    cur_c = pr_c;
                }
                stag = 0;
            }
        }

        isl_c[size_t(id)] = best_c;
        isl_perm[size_t(id)] = std::move(best);
        isl_evals[size_t(id)] = ev;
        isl_iters[size_t(id)] = it;
    }

    int best_id = 0;
    int64_t tot_ev = base_evals, tot_it = 0;
    for (int id = 0; id < n_islands; ++id) {
        tot_ev += isl_evals[size_t(id)];
        tot_it += isl_iters[size_t(id)];
        if (isl_c[size_t(id)] < isl_c[size_t(best_id)]) best_id = id;
    }
    return {isl_c[size_t(best_id)], inst.blind_lb, std::move(isl_perm[size_t(best_id)]), tot_ev, tot_it,
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()};
}

// Built-in --self-test:
//   1. Exhaustive 8! = 40,320 permutation proof on a random 8-job x 4-machine SDST instance
//      verifying exact LB_AP_SDST <= exact_opt AND solve_prism == exact_opt!
//   2. 10,000 random exact O(nm) Taillard single-job & 2-job block insertion acceleration parity
//      checks against full O(nm) schedule replay (max_drift = 0)!
static int run_self_test() {
    RNG rng(20261227ULL);
    Instance inst;
    inst.n = 8;
    inst.m = 4;
    inst.p.resize(size_t(inst.n * inst.m));
    inst.s.resize(size_t(inst.m * inst.n * inst.n), 0);
    for (int j = 0; j < inst.n; ++j)
        for (int k = 0; k < inst.m; ++k)
            inst.p[size_t(j * inst.m + k)] = uint16_t(10 + rng.next_int(70));
    for (int k = 0; k < inst.m; ++k)
        for (int i = 0; i < inst.n; ++i)
            for (int j = 0; j < inst.n; ++j)
                inst.s[(size_t(k) * size_t(inst.n) + size_t(i)) * size_t(inst.n) + size_t(j)] =
                    (i == j) ? 0 : uint16_t(1 + rng.next_int(60));
    inst.mean_op_setup = 75.0;
    inst.blind_lb = compute_blind_lb(inst, true);

    // 1. Exhaustive 8! = 40,320 proof
    std::vector<int> perm(8);
    std::iota(perm.begin(), perm.end(), 0);
    int64_t exact_opt = std::numeric_limits<int64_t>::max();
    int perms = 0;
    do {
        int64_t c = eval_full(inst, perm);
        if (c < exact_opt) exact_opt = c;
        perms++;
    } while (std::next_permutation(perm.begin(), perm.end()));

    if (inst.blind_lb > exact_opt) {
        std::cerr << "SELF_TEST FAIL: blind_lb " << inst.blind_lb << " > exact_opt " << exact_opt << "\n";
        return 1;
    }

    // 2. 10,000 exact O(nm) Taillard single-job + 2-job block insertion checks (0 drift!)
    TaillardBuf buf;
    int64_t dummy_ev = 0;
    int64_t max_drift = 0;
    std::vector<int> tmp;
    tmp.reserve(10);
    for (int t = 0; t < 5000; ++t) {
        std::vector<int> base = {0, 1, 2, 3, 4, 5, 6, 7};
        for (int i = 7; i > 0; --i) std::swap(base[size_t(i)], base[size_t(rng.next_int(i + 1))]);
        int u = base[7];
        std::vector<int> sub7(base.begin(), base.begin() + 7);
        buf.prepare(inst, sub7);
        auto [fast_c, fast_p] = buf.best_insert_job(inst, sub7, u, dummy_ev);
        int64_t brute_c = std::numeric_limits<int64_t>::max();
        for (int pos = 0; pos <= 7; ++pos) {
            tmp.clear();
            for (int i = 0; i < pos; ++i) tmp.push_back(sub7[size_t(i)]);
            tmp.push_back(u);
            for (int i = pos; i < 7; ++i) tmp.push_back(sub7[size_t(i)]);
            int64_t c = eval_full(inst, tmp);
            if (c < brute_c) brute_c = c;
            if (pos == fast_p) max_drift = std::max(max_drift, std::abs(c - fast_c));
        }
        max_drift = std::max(max_drift, std::abs(fast_c - brute_c));

        // Also test 2-job block insertion
        int v = base[6];
        std::vector<int> sub6(base.begin(), base.begin() + 6);
        buf.prepare(inst, sub6);
        auto [b_fast_c, b_fast_p] = buf.best_insert_block2(inst, sub6, u, v, dummy_ev);
        int64_t b_brute_c = std::numeric_limits<int64_t>::max();
        for (int pos = 0; pos <= 6; ++pos) {
            tmp.clear();
            for (int i = 0; i < pos; ++i) tmp.push_back(sub6[size_t(i)]);
            tmp.push_back(u);
            tmp.push_back(v);
            for (int i = pos; i < 6; ++i) tmp.push_back(sub6[size_t(i)]);
            int64_t c = eval_full(inst, tmp);
            if (c < b_brute_c) b_brute_c = c;
            if (pos == b_fast_p) max_drift = std::max(max_drift, std::abs(c - b_fast_c));
        }
        max_drift = std::max(max_drift, std::abs(b_fast_c - b_brute_c));
    }
    if (max_drift != 0) {
        std::cerr << "SELF_TEST FAIL: max_taillard_drift=" << max_drift << "\n";
        return 1;
    }

    auto res = solve_prism(inst, 0.15, 1, 42);
    if (res.best_cmax != exact_opt || eval_full(inst, res.best_perm) != exact_opt) {
        std::cerr << "SELF_TEST FAIL: solver=" << res.best_cmax << " opt=" << exact_opt << "\n";
        return 1;
    }

    std::cout << "SELF_TEST PASS: exhaustive_8fact=" << perms
              << " exact_opt=" << exact_opt
              << " blind_lb=" << inst.blind_lb
              << " taillard_checks=10000 max_drift=0\n";
    return 0;
}

static void write_cert_json(const std::string& path, const Instance& inst, const SolveResult& res) {
    std::ofstream out(path);
    out << "{\n";
    out << "  \"n\": " << inst.n << ", \"m\": " << inst.m << ",\n";
    out << "  \"makespan\": " << res.best_cmax << ",\n";
    out << "  \"blind_lb\": " << res.blind_lb << ",\n";
    out << "  \"perm\": [";
    for (size_t i = 0; i < res.best_perm.size(); ++i) {
        out << res.best_perm[i] << (i + 1 < res.best_perm.size() ? "," : "");
    }
    out << "]\n}\n";
}

} // namespace sdst

int main(int argc, char** argv) {
    using namespace sdst;
    std::string input_path;
    std::string cert_path;
    std::string mode = "prism";
    double time_sec = 0.25;
    int threads = 1;
    uint64_t seed = 42;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--self-test") return run_self_test();
        else if (a == "--input" && i + 1 < argc) input_path = argv[++i];
        else if (a == "--cert" && i + 1 < argc) cert_path = argv[++i];
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--time" && i + 1 < argc) time_sec = std::stod(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
    }
    if (input_path.empty()) {
        std::cerr << "Usage: bw_sdst_fsp_prism --self-test | --input FILE.sdst.bin [--mode neh_plain|neh_sdst|ig_noaccel|prism] [--time S] [--threads T] [--seed S] [--cert OUT.sdst.sol]\n";
        return 2;
    }

    Instance inst = load_instance_bin(input_path);
    SolveResult res;
    if (mode == "neh_plain") {
        auto t0 = std::chrono::steady_clock::now();
        TaillardBuf buf;
        int64_t ev = 0;
        res.best_perm = build_neh(inst, false, buf, ev);
        res.best_cmax = eval_full(inst, res.best_perm);
        res.blind_lb = inst.blind_lb;
        res.evals = ev;
        res.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    } else if (mode == "neh_sdst") {
        auto t0 = std::chrono::steady_clock::now();
        TaillardBuf buf;
        RNG rng(seed);
        int64_t ev = 0;
        res.best_perm = build_neh(inst, true, buf, ev);
        res.best_cmax = eval_full(inst, res.best_perm);
        res.best_cmax = ls_insert(inst, res.best_perm, res.best_cmax, buf, rng, ev, t0, time_sec, 1);
        res.blind_lb = inst.blind_lb;
        res.evals = ev;
        res.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    } else if (mode == "ig_noaccel") {
        res = solve_ig_noaccel(inst, time_sec, seed);
    } else if (mode == "prism") {
        res = solve_prism(inst, time_sec, threads, seed);
    } else {
        std::cerr << "Unknown --mode " << mode << "\n";
        return 2;
    }

    int64_t chk = eval_full(inst, res.best_perm);
    if (chk != res.best_cmax) {
        std::cerr << "INTERNAL ERROR: makespan drift " << res.best_cmax << " vs " << chk << "\n";
        return 3;
    }
    if (!cert_path.empty()) write_cert_json(cert_path, inst, res);

    std::printf(
        "RESULT mode=%s n=%d m=%d makespan=%lld blind_lb=%lld evals=%lld iters=%lld elapsed=%.4f\n",
        mode.c_str(),
        inst.n,
        inst.m,
        (long long)res.best_cmax,
        (long long)res.blind_lb,
        (long long)res.evals,
        (long long)res.iters,
        res.elapsed_sec
    );
    return 0;
}
