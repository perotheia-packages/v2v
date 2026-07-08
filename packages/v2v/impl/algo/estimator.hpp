// Relative-topology estimator over a sliding window of beacons.
// 1:1 port of mesh_topo/estimator/estimator.py -- see HANDOFF_CPP_V2V.md for
// the stage-by-stage spec. Pipeline per window:
//   association -> odometry shapes -> multi-restart LM offset solve ->
//   global reflection resolution -> full per-frame factor graph (Huber LM) ->
//   refinement guard.
// KNOWN LIMITATION (accepted, HANDOFF section 6): residual LOCAL mirroring of a
// weakly-constrained sub-group is a fundamental property of range+heading data.
// Only the GLOBAL flip is resolved here; do not add local-mirror heuristics.
#pragma once
#include <algorithm>
#include <cmath>
#include <map>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "association.hpp"
#include "beacons.hpp"
#include "graph.hpp"
#include "linalg.hpp"

namespace meshtopo {

struct EstConfig {
    double A = -40.0;               // path-loss intercept (dBm at 1 m)
    double n = 2.8;                 // path-loss exponent
    double sigma_rssi = 4.5;        // RSSI noise (dB)
    double sigma_odom = 1.5;        // per-step odometry trust (m)
    double anchor_sigma = 0.5;      // translation anchor strength (m)
    double weak_prior_sigma = 1e3;  // weak prior on every var (numerical)
    double huber_delta = 6.0;       // robust cap on all residuals
};

struct RangeObs { int ti, tj, f; double rssi; };

struct EstimateResult {
    std::map<int, Vec2> positions;                    // per track, latest frame
    std::map<int, Vec2> velocities;
    std::map<VarKey, Vec2> full;                      // per (track, frame)
    std::map<int, std::vector<int>> present;          // track -> frames seen
    std::vector<std::unordered_map<std::string, int>> assoc;  // per-frame eid->track
    double cost = 0.0;
};

class TopologyEstimator {
  public:
    explicit TopologyEstimator(EstConfig cfg = {}) : cfg_(cfg) {}

    // Optional externally-supplied Stage-3 restart starts (2D per track per
    // restart, indexed by track id). Used by the parity harness to feed the
    // exact numpy-generated draws; when empty, restarts come from a seeded
    // std::mt19937 (deterministic across runs, but a different stream than
    // numpy -- results may differ on multi-basin cases).
    std::vector<std::vector<Vec2>> restart_starts;

    EstimateResult estimate(const std::vector<std::vector<Beacon>>& frames,
                            const std::vector<double>& times) {
        const auto& cfg = cfg_;
        EstimateResult res;

        // ---- 1) association + kinematics ------------------------------ //
        std::map<VarKey, Vec2> vel;                    // (track, f) -> velocity
        auto& present = res.present;
        for (int f = 0; f < static_cast<int>(frames.size()); ++f) {
            auto m = tracker_.update(times[f], frames[f]);
            for (const Beacon& b : frames[f]) {
                const int tr = m.at(b.eid);
                vel[{tr, f}] = beacon_vel(b);
                present[tr].push_back(f);
            }
            res.assoc.push_back(std::move(m));
        }

        // ---- 2) odometry shapes + range observations ------------------ //
        auto shape = odom_shapes(present, vel, times);
        auto range_obs = collect_ranges(frames, res.assoc, vel);
        auto offsets = solve_offsets(present, shape, range_obs);

        // 2b) global reflection resolution
        offsets = resolve_reflection(present, shape, offsets, range_obs);

        // ---- 3) full per-frame factor graph --------------------------- //
        FactorGraph g;
        for (const auto& [tr, fs] : present)
            for (int f : fs) {
                const Vec2 init = offsets[tr] + shape[tr][f];
                g.add_variable({tr, f}, init);
                g.add_factor(Factor::prior({tr, f}, init, cfg.weak_prior_sigma));
            }
        for (const auto& [tr, fs] : present)
            for (size_t k = 0; k + 1 < fs.size(); ++k) {
                const int a = fs[k], b = fs[k + 1];
                const double dt = times[b] - times[a];
                const Vec2 v = (vel[{tr, a}] + vel[{tr, b}]) * 0.5;
                g.add_factor(Factor::odom({tr, a}, {tr, b}, v * dt,
                                          cfg.sigma_odom * std::max(dt, 1.0)));
            }
        for (int f = 0; f < static_cast<int>(frames.size()); ++f)
            for (const Beacon& b : frames[f]) {
                const auto& m = res.assoc[f];
                const int ti = m.at(b.eid);
                for (const NeighborObs& ob : b.neighbors) {
                    auto itj = m.find(ob.neighbor_eid);
                    if (itj == m.end()) continue;
                    const int tj = itj->second;
                    if (ti == tj || !vel.count({ti, f}) || !vel.count({tj, f}))
                        continue;
                    g.add_factor(Factor::range({ti, f}, {tj, f}, ob.rssi,
                                               cfg.A, cfg.n, cfg.sigma_rssi));
                }
            }
        const int anchor = anchor_track(present);
        const int af = present[anchor].front();
        g.add_factor(Factor::prior({anchor, af}, {0.0, 0.0}, cfg.anchor_sigma));

        // ---- 4) solve + refinement guard ------------------------------ //
        auto sol = g.solve(cfg.huber_delta, res.cost);
        auto rc_full = [&](int ti, int tj, int f) {
            return std::pair<Vec2, Vec2>{sol.at({ti, f}), sol.at({tj, f})};
        };
        auto rc_init = [&](int ti, int tj, int f) {
            return std::pair<Vec2, Vec2>{offsets[ti] + shape[ti][f],
                                         offsets[tj] + shape[tj][f]};
        };
        if (range_cost(range_obs, rc_full) > range_cost(range_obs, rc_init) * 1.05)
            for (const auto& [tr, fs] : present)
                for (int f : fs) sol[{tr, f}] = offsets[tr] + shape[tr][f];

        // ---- 5) latest-frame outputs ---------------------------------- //
        for (const auto& [tr, fs] : present) {
            const int lf = fs.back();
            res.positions[tr] = sol.at({tr, lf});
            res.velocities[tr] = vel.at({tr, lf});
        }
        res.full = std::move(sol);
        return res;
    }

  private:
    EstConfig cfg_;
    TrackManager tracker_;

    // Python: max(present, key=len) -- first strictly-greatest in iteration
    // (insertion == ascending track id for a fresh-per-window tracker).
    static int anchor_track(const std::map<int, std::vector<int>>& present) {
        int best = -1; size_t best_n = 0;
        for (const auto& [tr, fs] : present)
            if (fs.size() > best_n) { best_n = fs.size(); best = tr; }
        return best;
    }

    std::map<int, std::map<int, Vec2>> odom_shapes(
            const std::map<int, std::vector<int>>& present,
            std::map<VarKey, Vec2>& vel, const std::vector<double>& times) {
        std::map<int, std::map<int, Vec2>> shape;
        for (const auto& [tr, fs] : present) {
            shape[tr][fs.front()] = {0.0, 0.0};
            for (size_t k = 0; k + 1 < fs.size(); ++k) {
                const int a = fs[k], b = fs[k + 1];
                const double dt = times[b] - times[a];
                const Vec2 v = (vel[{tr, a}] + vel[{tr, b}]) * 0.5;
                shape[tr][b] = shape[tr][a] + v * dt;
            }
        }
        return shape;
    }

    std::vector<RangeObs> collect_ranges(
            const std::vector<std::vector<Beacon>>& frames,
            const std::vector<std::unordered_map<std::string, int>>& assoc,
            const std::map<VarKey, Vec2>& vel) {
        std::vector<RangeObs> obs;
        for (int f = 0; f < static_cast<int>(frames.size()); ++f)
            for (const Beacon& b : frames[f]) {
                const int ti = assoc[f].at(b.eid);
                for (const NeighborObs& ob : b.neighbors) {
                    auto itj = assoc[f].find(ob.neighbor_eid);
                    if (itj == assoc[f].end()) continue;
                    const int tj = itj->second;
                    if (ti != tj && vel.count({ti, f}) && vel.count({tj, f}))
                        obs.push_back({ti, tj, f, ob.rssi});
                }
            }
        return obs;
    }

    template <class PosAt>
    double range_cost(const std::vector<RangeObs>& obs, PosAt pos_at) const {
        double c = 0.0;
        for (const RangeObs& o : obs) {
            const auto [pi, pj] = pos_at(o.ti, o.tj, o.f);
            const double d = std::max((pi - pj).norm(), 1.0);
            const double r = (cfg_.A - 10.0 * cfg_.n * std::log10(d) - o.rssi)
                             / cfg_.sigma_rssi;
            c += std::min(r * r, cfg_.huber_delta * cfg_.huber_delta);
        }
        return c;
    }

    // Stage 3 -- reduced LM over one 2D offset per track, multi-restart.
    std::map<int, Vec2> solve_offsets(
            const std::map<int, std::vector<int>>& present,
            std::map<int, std::map<int, Vec2>>& shape,
            const std::vector<RangeObs>& range_obs) {
        const auto& cfg = cfg_;
        std::vector<int> tracks;
        for (const auto& [tr, _] : present) tracks.push_back(tr);
        std::map<int, int> idx;
        for (int i = 0; i < static_cast<int>(tracks.size()); ++i)
            idx[tracks[i]] = i;
        const int N = static_cast<int>(tracks.size());
        const int ai = idx[anchor_track(present)];

        auto cost_of = [&](const std::vector<Vec2>& off) {
            return range_cost(range_obs, [&](int ti, int tj, int f) {
                return std::pair<Vec2, Vec2>{off[idx[ti]] + shape[ti][f],
                                             off[idx[tj]] + shape[tj][f]};
            });
        };

        auto run = [&](std::vector<Vec2> off) {
            double lam = 1e-2;
            double c_cur = cost_of(off);
            for (int it = 0; it < 40; ++it) {
                Mat H(2 * N);
                std::vector<double> g(2 * N, 0.0);
                for (const RangeObs& o : range_obs) {
                    const Vec2 diff = (off[idx[o.ti]] + shape[o.ti][o.f]) -
                                      (off[idx[o.tj]] + shape[o.tj][o.f]);
                    const double d = std::max(diff.norm(), 1.0);
                    const double r = (cfg.A - 10.0 * cfg.n * std::log10(d) -
                                      o.rssi) / cfg.sigma_rssi;
                    const double w = (std::fabs(r) <= cfg.huber_delta)
                        ? 1.0 : std::sqrt(cfg.huber_delta / std::fabs(r));
                    const double cJ = (-10.0 * cfg.n / std::log(10.0)) / (d * d)
                                      / cfg.sigma_rssi;
                    const double J[2] = {cJ * diff.x, cJ * diff.y};
                    const int ii = idx[o.ti], jj = idx[o.tj];
                    const std::pair<int, double> parts[2] = {{ii, 1.0}, {jj, -1.0}};
                    for (const auto& [a, sgn] : parts) {
                        g[2 * a]     += w * sgn * J[0] * r;
                        g[2 * a + 1] += w * sgn * J[1] * r;
                        for (const auto& [b, sgn2] : parts)
                            for (int c1 = 0; c1 < 2; ++c1)
                                for (int c2 = 0; c2 < 2; ++c2)
                                    H(2 * a + c1, 2 * b + c2) +=
                                        (w * w) * sgn * sgn2 * J[c1] * J[c2];
                    }
                }
                const double aw = 1.0 / (cfg.anchor_sigma * cfg.anchor_sigma);
                H(2 * ai, 2 * ai) += aw;
                H(2 * ai + 1, 2 * ai + 1) += aw;
                g[2 * ai]     += off[ai].x * aw;
                g[2 * ai + 1] += off[ai].y * aw;

                bool improved = false;
                for (int tries = 0; tries < 8; ++tries) {
                    Mat Hd = H;
                    for (int i = 0; i < 2 * N; ++i)
                        Hd(i, i) += lam * (H(i, i) + 1e-6);
                    std::vector<double> ng(2 * N), dx;
                    for (int i = 0; i < 2 * N; ++i) ng[i] = -g[i];
                    if (!solve_dense(Hd, ng, dx)) { lam *= 10; continue; }
                    std::vector<Vec2> cand(N);
                    for (int i = 0; i < N; ++i)
                        cand[i] = {off[i].x + dx[2 * i], off[i].y + dx[2 * i + 1]};
                    const double c_new = cost_of(cand);
                    if (c_new < c_cur) {
                        off = cand; c_cur = c_new;
                        lam = std::max(lam * 0.5, 1e-9);
                        improved = true; break;
                    }
                    lam *= 10;
                }
                if (!improved) break;
            }
            return std::pair<std::vector<Vec2>, double>{off, c_cur};
        };

        // 1 zero start + 5 Gaussian starts (sigma 120), each anchored to
        // origin; keep the lowest-cost result. Starts come from the parity
        // fixture when provided, else a fixed-seed mt19937.
        std::vector<std::vector<Vec2>> starts{std::vector<Vec2>(N)};
        if (!restart_starts.empty()) {
            starts.insert(starts.end(), restart_starts.begin(),
                          restart_starts.end());
        } else {
            std::mt19937 rng(0);
            std::normal_distribution<double> nd(0.0, 120.0);
            for (int s = 0; s < 5; ++s) {
                std::vector<Vec2> st(N);
                for (int i = 0; i < N; ++i) st[i] = {nd(rng), nd(rng)};
                starts.push_back(std::move(st));
            }
        }
        std::vector<Vec2> best_off;
        double best_c = 1e300;
        for (auto s0 : starts) {
            const Vec2 a0 = s0[ai];
            for (Vec2& p : s0) p = p - a0;                 // anchor at origin
            auto [off, c] = run(std::move(s0));
            if (c < best_c) { best_off = std::move(off); best_c = c; }
        }
        std::map<int, Vec2> out;
        for (int i = 0; i < N; ++i) out[tracks[i]] = best_off[i];
        return out;
    }

    // Stage 4 -- global reflection resolution: mirror all offsets about the
    // anchor's x-axis, keep whichever of {layout, mirror} has lower range cost.
    std::map<int, Vec2> resolve_reflection(
            const std::map<int, std::vector<int>>& present,
            std::map<int, std::map<int, Vec2>>& shape,
            std::map<int, Vec2> offsets, const std::vector<RangeObs>& obs) {
        const double ay = offsets[anchor_track(present)].y;
        std::map<int, Vec2> mirror;
        for (const auto& [tr, off] : offsets)
            mirror[tr] = {off.x, 2.0 * ay - off.y};
        auto cost = [&](std::map<int, Vec2>& off) {
            return range_cost(obs, [&](int ti, int tj, int f) {
                return std::pair<Vec2, Vec2>{off[ti] + shape[ti][f],
                                             off[tj] + shape[tj][f]};
            });
        };
        return cost(mirror) < cost(offsets) ? mirror : offsets;
    }
};

}  // namespace meshtopo
