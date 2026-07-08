// Dense Gauss-Newton / Levenberg-Marquardt solver with a Huber robust kernel,
// plus the three factor types of the relative-topology graph.
// 1:1 port of mesh_topo/estimator/{factors.py, graph.py}: variables are 2D
// points keyed by (track, frame); each factor supplies a whitened residual
// and its Jacobian blocks; we assemble the normal equations with per-residual
// Huber weights and take damped steps, accepting only on cost decrease.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <vector>

#include "linalg.hpp"

namespace meshtopo {

using VarKey = std::pair<int, int>;   // (track, frame)

// One factor: up to two connected variables, whitened residual of dim 1 or 2.
// Mirrors factors.py (PriorFactor / OdometryFactor / RangeRSSIFactor) as one
// tagged struct -- the three residual shapes are tiny and fixed.
struct Factor {
    enum Kind { PRIOR, ODOM, RANGE } kind;
    VarKey a, b{};        // PRIOR uses only `a`
    Vec2 target{};        // PRIOR: target; ODOM: delta
    double rssi = 0.0;    // RANGE
    double A = 0.0, n = 0.0;
    double w = 1.0;       // 1/sigma whitening

    static Factor prior(VarKey k, Vec2 target, double sigma) {
        Factor f; f.kind = PRIOR; f.a = k; f.target = target; f.w = 1.0 / sigma;
        return f;
    }
    static Factor odom(VarKey ka, VarKey kb, Vec2 delta, double sigma) {
        Factor f; f.kind = ODOM; f.a = ka; f.b = kb; f.target = delta;
        f.w = 1.0 / sigma; return f;
    }
    static Factor range(VarKey ki, VarKey kj, double rssi, double A, double n,
                        double sigma_rssi) {
        Factor f; f.kind = RANGE; f.a = ki; f.b = kj; f.rssi = rssi; f.A = A;
        f.n = n; f.w = 1.0 / sigma_rssi; return f;
    }

    int dim() const { return kind == RANGE ? 1 : 2; }

    // residual r (whitened) given current positions of a and b.
    void residual(const Vec2& xa, const Vec2& xb, double r[2]) const {
        switch (kind) {
            case PRIOR:
                r[0] = (xa.x - target.x) * w; r[1] = (xa.y - target.y) * w; break;
            case ODOM:
                r[0] = ((xb.x - xa.x) - target.x) * w;
                r[1] = ((xb.y - xa.y) - target.y) * w; break;
            case RANGE: {
                const double d = std::max((xa - xb).norm(), 1.0);
                r[0] = (A - 10.0 * n * std::log10(d) - rssi) * w; r[1] = 0.0;
            }
        }
    }
    // Jacobian block w.r.t. `a` -- rows = dim(). PRIOR: +wI. ODOM: -wI.
    // RANGE: g = (-10n/ln10) * (xa-xb)/d^2 * w. Block for `b` is the negation
    // (ODOM: +wI; RANGE: -g); PRIOR has no `b`.
    void jac_a(const Vec2& xa, const Vec2& xb, double Ja[2][2]) const {
        Ja[0][0] = Ja[0][1] = Ja[1][0] = Ja[1][1] = 0.0;
        switch (kind) {
            case PRIOR: Ja[0][0] = w; Ja[1][1] = w; break;
            case ODOM:  Ja[0][0] = -w; Ja[1][1] = -w; break;
            case RANGE: {
                const Vec2 diff = xa - xb;
                const double d = std::max(diff.norm(), 1.0);
                const double c = (-10.0 * n / std::log(10.0)) / (d * d) * w;
                Ja[0][0] = c * diff.x; Ja[0][1] = c * diff.y;
            }
        }
    }
};

inline double huber_weight(double r_norm, double delta) {
    if (r_norm <= delta || r_norm == 0.0) return 1.0;
    return std::sqrt(delta / r_norm);
}

class FactorGraph {
  public:
    // std::map keeps ascending (track, frame) order; variables are added in
    // that order by the estimator, matching the Python insertion order.
    void add_variable(VarKey k, Vec2 init) {
        auto it = index_.find(k);
        if (it == index_.end()) {
            index_[k] = static_cast<int>(keys_.size());
            keys_.push_back(k);
        }
        init_[k] = init;
    }
    void add_factor(const Factor& f) {
        for (VarKey k : {f.a, f.b}) {
            if (f.kind == Factor::PRIOR && !(k == f.a)) continue;
            if (!index_.count(k)) add_variable(k, {0.0, 0.0});
        }
        factors_.push_back(f);
    }

    // LM solve; mirrors graph.py::FactorGraph.solve (iters, damping schedule,
    // Huber weighting of both H and g by w -- exactly as the reference).
    std::map<VarKey, Vec2> solve(double huber_delta, double& cost_out,
                                 int iters = 30) const {
        const int N = static_cast<int>(keys_.size());
        std::vector<Vec2> x(N);
        for (const auto& [k, i] : index_) x[i] = init_.at(k);

        double lam = 1e-3;
        double cost = robust_cost(x, huber_delta);
        for (int it = 0; it < iters; ++it) {
            Mat H(2 * N);
            std::vector<double> g(2 * N, 0.0);
            for (const Factor& f : factors_) {
                const int ia = index_.at(f.a);
                const int ib = (f.kind == Factor::PRIOR) ? -1 : index_.at(f.b);
                const Vec2 xa = x[ia], xb = (ib >= 0) ? x[ib] : Vec2{};
                double r[2] = {0, 0}, Ja[2][2];
                f.residual(xa, xb, r);
                const int dim = f.dim();
                double rn = (dim == 2) ? std::sqrt(r[0]*r[0] + r[1]*r[1])
                                       : std::fabs(r[0]);
                const double w = huber_weight(rn, huber_delta);
                f.jac_a(xa, xb, Ja);
                // blocks: (ia, Ja) and, for two-var factors, (ib, -Ja)
                const int blocks[2] = {ia, ib};
                for (int p = 0; p < 2; ++p) {
                    if (blocks[p] < 0) continue;
                    const double sp = (p == 0) ? 1.0 : -1.0;
                    for (int c = 0; c < 2; ++c) {
                        double acc = 0.0;
                        for (int rr = 0; rr < dim; ++rr) acc += Ja[rr][c] * r[rr];
                        g[2 * blocks[p] + c] += w * sp * acc;
                    }
                    for (int q = 0; q < 2; ++q) {
                        if (blocks[q] < 0) continue;
                        const double sq = (q == 0) ? 1.0 : -1.0;
                        for (int c1 = 0; c1 < 2; ++c1)
                            for (int c2 = 0; c2 < 2; ++c2) {
                                double acc = 0.0;
                                for (int rr = 0; rr < dim; ++rr)
                                    acc += Ja[rr][c1] * Ja[rr][c2];
                                H(2 * blocks[p] + c1, 2 * blocks[q] + c2) +=
                                    w * sp * sq * acc;
                            }
                    }
                }
            }

            bool improved = false;
            for (int tries = 0; tries < 10; ++tries) {
                Mat Hd = H;
                for (int i = 0; i < 2 * N; ++i)
                    Hd(i, i) += lam * (H(i, i) + 1e-9);
                std::vector<double> ng(2 * N), dx;
                for (int i = 0; i < 2 * N; ++i) ng[i] = -g[i];
                if (!solve_dense(Hd, ng, dx)) { lam *= 10; continue; }
                std::vector<Vec2> xc(N);
                for (int i = 0; i < N; ++i)
                    xc[i] = {x[i].x + dx[2 * i], x[i].y + dx[2 * i + 1]};
                const double cc = robust_cost(xc, huber_delta);
                if (cc < cost) {
                    x = xc; cost = cc; lam = std::max(lam * 0.5, 1e-12);
                    improved = true; break;
                }
                lam *= 10;
            }
            if (!improved) break;
        }

        std::map<VarKey, Vec2> sol;
        for (const auto& [k, i] : index_) sol[k] = x[i];
        cost_out = cost;
        return sol;
    }

  private:
    double robust_cost(const std::vector<Vec2>& x, double delta) const {
        double c = 0.0;
        for (const Factor& f : factors_) {
            const Vec2 xa = x[index_.at(f.a)];
            const Vec2 xb = (f.kind == Factor::PRIOR) ? Vec2{} : x[index_.at(f.b)];
            double r[2] = {0, 0};
            f.residual(xa, xb, r);
            const double rn = (f.dim() == 2)
                ? std::sqrt(r[0]*r[0] + r[1]*r[1]) : std::fabs(r[0]);
            c += (rn <= delta) ? 0.5 * rn * rn : delta * (rn - 0.5 * delta);
        }
        return c;
    }

    std::vector<VarKey> keys_;
    std::map<VarKey, int> index_;
    std::map<VarKey, Vec2> init_;
    std::vector<Factor> factors_;
};

}  // namespace meshtopo
