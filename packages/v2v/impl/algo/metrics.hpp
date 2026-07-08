// Evaluation / telemetry: Umeyama alignment, rigid & reflection-allowed RMSE,
// neighbour-ranking overlap. 1:1 port of mesh_topo/estimator/metrics.py.
// The rigid-vs-reflect gap is the runtime MIRROR DETECTOR the handoff (§6)
// says to wire into telemetry: a large rigid->reflect drop means the estimate
// is (partly) mirrored, not merely noisy.
#pragma once
#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <vector>

#include "linalg.hpp"

namespace meshtopo {

struct Mat2 {
    double a = 0, b = 0, c = 0, d = 0;   // [[a, b], [c, d]]
    Vec2 mul(const Vec2& v) const { return {a * v.x + b * v.y, c * v.x + d * v.y}; }
    Mat2 mul(const Mat2& o) const {
        return {a * o.a + b * o.c, a * o.b + b * o.d,
                c * o.a + d * o.c, c * o.b + d * o.d};
    }
    double det() const { return a * d - b * c; }
    static Mat2 rot(double t) {
        return {std::cos(t), -std::sin(t), std::sin(t), std::cos(t)};
    }
};

// Closed-form 2x2 SVD: M = U * diag(s1, s2) * V^T with s1 >= s2 >= 0 and
// U, V proper rotations except that a reflection in M lands in sign flips
// folded into U's second column (keeping V a rotation).
inline void svd2x2(const Mat2& M, Mat2& U, double& s1, double& s2, Mat2& Vt) {
    const double E = (M.a + M.d) / 2, F = (M.a - M.d) / 2;
    const double G = (M.c + M.b) / 2, H = (M.c - M.b) / 2;
    const double Q = std::sqrt(E * E + H * H), R = std::sqrt(F * F + G * G);
    s1 = Q + R;
    s2 = Q - R;                       // may be negative if M has a reflection
    const double a1 = std::atan2(G, F), a2 = std::atan2(H, E);
    const double theta = (a2 - a1) / 2, phi = (a2 + a1) / 2;
    U = Mat2::rot(phi);
    Vt = Mat2::rot(theta);            // this is V^T for row convention below
    if (s2 < 0) {                     // fold the sign into U's second column
        s2 = -s2;
        U.b = -U.b; U.d = -U.d;
    }
}

// Best similarity/rigid transform mapping src -> dst: dst ~ s*(R@src) + t.
// with_scale=false pins s=1 (rigid). Mirrors metrics.py::umeyama, including
// the det(U)det(V)<0 handedness fix that FORBIDS reflections.
inline void umeyama(const std::vector<Vec2>& src, const std::vector<Vec2>& dst,
                    bool with_scale, double& s, Mat2& R, Vec2& t) {
    const size_t n = src.size();
    Vec2 mu_s{}, mu_d{};
    for (size_t i = 0; i < n; ++i) { mu_s = mu_s + src[i]; mu_d = mu_d + dst[i]; }
    mu_s = mu_s * (1.0 / n);
    mu_d = mu_d * (1.0 / n);
    Mat2 C{};   // (dst_c^T @ src_c) / n
    double var_s = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const Vec2 sc = src[i] - mu_s, dc = dst[i] - mu_d;
        C.a += dc.x * sc.x; C.b += dc.x * sc.y;
        C.c += dc.y * sc.x; C.d += dc.y * sc.y;
        var_s += sc.x * sc.x + sc.y * sc.y;
    }
    C.a /= n; C.b /= n; C.c /= n; C.d /= n;
    var_s /= n;
    Mat2 U, Vt;
    double d1, d2;
    svd2x2(C, U, d1, d2, Vt);
    double sign2 = 1.0;
    if (U.det() * Vt.det() < 0) sign2 = -1.0;   // S = diag(1, -1)
    Mat2 US = U;
    US.b *= sign2; US.d *= sign2;               // U @ S
    R = US.mul(Vt);
    s = with_scale ? (d1 + sign2 * d2) / std::max(var_s, 1e-12) : 1.0;
    const Vec2 Rm = R.mul(mu_s);
    t = mu_d - Rm * s;
}

namespace detail {
inline void common_pairs(const std::map<int, Vec2>& est,
                         const std::map<int, Vec2>& gt,
                         std::vector<Vec2>& E, std::vector<Vec2>& G,
                         std::vector<int>& keys) {
    for (const auto& [k, p] : est) {
        auto it = gt.find(k);
        if (it != gt.end()) { E.push_back(p); G.push_back(it->second); keys.push_back(k); }
    }
}
inline double rmse_of(const std::vector<Vec2>& A, const std::vector<Vec2>& B) {
    double acc = 0.0;
    for (size_t i = 0; i < A.size(); ++i) {
        const Vec2 e = A[i] - B[i];
        acc += e.x * e.x + e.y * e.y;
    }
    return std::sqrt(acc / A.size());
}
}  // namespace detail

// RMSE after the best rigid (or scaled) Umeyama alignment est -> gt.
inline double aligned_rmse(const std::map<int, Vec2>& est,
                           const std::map<int, Vec2>& gt,
                           bool with_scale, double* scale_out = nullptr) {
    std::vector<Vec2> E, G; std::vector<int> keys;
    detail::common_pairs(est, gt, E, G, keys);
    if (E.size() < 2) return std::nan("");
    double s; Mat2 R; Vec2 t;
    umeyama(E, G, with_scale, s, R, t);
    if (scale_out) *scale_out = s;
    std::vector<Vec2> Ea(E.size());
    for (size_t i = 0; i < E.size(); ++i) Ea[i] = R.mul(E[i]) * s + t;
    return detail::rmse_of(Ea, G);
}

// RMSE under the best orthogonal transform that MAY include a reflection
// (R = U V^T, no det fix). rigid - reflect >> 0  ==>  mirrored estimate.
inline double aligned_rmse_reflect(const std::map<int, Vec2>& est,
                                   const std::map<int, Vec2>& gt) {
    std::vector<Vec2> E, G; std::vector<int> keys;
    detail::common_pairs(est, gt, E, G, keys);
    if (E.size() < 2) return std::nan("");
    const size_t n = E.size();
    Vec2 mu_s{}, mu_d{};
    for (size_t i = 0; i < n; ++i) { mu_s = mu_s + E[i]; mu_d = mu_d + G[i]; }
    mu_s = mu_s * (1.0 / n); mu_d = mu_d * (1.0 / n);
    Mat2 C{};
    for (size_t i = 0; i < n; ++i) {
        const Vec2 sc = E[i] - mu_s, dc = G[i] - mu_d;
        C.a += dc.x * sc.x; C.b += dc.x * sc.y;
        C.c += dc.y * sc.x; C.d += dc.y * sc.y;
    }
    C.a /= n; C.b /= n; C.c /= n; C.d /= n;
    Mat2 U, Vt; double d1, d2;
    svd2x2(C, U, d1, d2, Vt);
    const Mat2 R = U.mul(Vt);                    // reflection allowed
    const Vec2 t = mu_d - R.mul(mu_s);
    std::vector<Vec2> Ea(n);
    for (size_t i = 0; i < n; ++i) Ea[i] = R.mul(E[i]) + t;
    return detail::rmse_of(Ea, G);
}

// Mean Jaccard overlap of each node's k nearest neighbours (est vs gt).
inline double neighbor_overlap(const std::map<int, Vec2>& est,
                               const std::map<int, Vec2>& gt, int k = 3) {
    std::vector<int> common;
    for (const auto& [key, _] : est)
        if (gt.count(key)) common.push_back(key);
    if (static_cast<int>(common.size()) <= k) return std::nan("");
    auto knn = [&](const std::map<int, Vec2>& P, int node) {
        std::vector<std::pair<double, int>> ds;
        for (int o : common)
            if (o != node) ds.push_back({(P.at(node) - P.at(o)).norm(), o});
        std::sort(ds.begin(), ds.end());
        std::set<int> out;
        for (int i = 0; i < k; ++i) out.insert(ds[i].second);
        return out;
    };
    double acc = 0.0;
    for (int node : common) {
        const auto ne = knn(est, node), ng = knn(gt, node);
        std::vector<int> inter, uni;
        std::set_intersection(ne.begin(), ne.end(), ng.begin(), ng.end(),
                              std::back_inserter(inter));
        std::set_union(ne.begin(), ne.end(), ng.begin(), ng.end(),
                       std::back_inserter(uni));
        acc += uni.empty() ? 1.0 : double(inter.size()) / uni.size();
    }
    return acc / common.size();
}

}  // namespace meshtopo
