// Minimal dense linear algebra for the estimator: 2-vectors and a dense
// symmetric solve. Problem sizes are small (2*tracks for the offset stage,
// 2*tracks*frames <~ 500 for the full graph), so plain Gaussian elimination
// with partial pivoting is fast and keeps the port dependency-free
// (up/ASSESSMENT.md, "Concrete recommendation" option 3).
#pragma once
#include <cmath>
#include <vector>

namespace meshtopo {

struct Vec2 {
    double x = 0.0, y = 0.0;
    Vec2 operator+(const Vec2& o) const { return {x + o.x, y + o.y}; }
    Vec2 operator-(const Vec2& o) const { return {x - o.x, y - o.y}; }
    Vec2 operator*(double s) const { return {x * s, y * s}; }
    double norm() const { return std::sqrt(x * x + y * y); }
};

// Row-major dense square matrix.
struct Mat {
    int n = 0;
    std::vector<double> a;
    explicit Mat(int n_) : n(n_), a(static_cast<size_t>(n_) * n_, 0.0) {}
    double& operator()(int r, int c) { return a[static_cast<size_t>(r) * n + c]; }
    double operator()(int r, int c) const { return a[static_cast<size_t>(r) * n + c]; }
};

// Solve A x = b by Gaussian elimination with partial pivoting (A copied).
// Returns false on (near-)singularity -- callers treat that like numpy's
// LinAlgError and increase the LM damping.
inline bool solve_dense(Mat A, std::vector<double> b, std::vector<double>& x) {
    const int n = A.n;
    std::vector<int> piv(n);
    for (int i = 0; i < n; ++i) piv[i] = i;
    for (int k = 0; k < n; ++k) {
        int p = k;
        double best = std::fabs(A(k, k));
        for (int r = k + 1; r < n; ++r)
            if (std::fabs(A(r, k)) > best) { best = std::fabs(A(r, k)); p = r; }
        if (best < 1e-12) return false;
        if (p != k) {
            for (int c = 0; c < n; ++c) std::swap(A(k, c), A(p, c));
            std::swap(b[k], b[p]);
        }
        const double inv = 1.0 / A(k, k);
        for (int r = k + 1; r < n; ++r) {
            const double f = A(r, k) * inv;
            if (f == 0.0) continue;
            for (int c = k; c < n; ++c) A(r, c) -= f * A(k, c);
            b[r] -= f * b[k];
        }
    }
    x.assign(n, 0.0);
    for (int r = n - 1; r >= 0; --r) {
        double s = b[r];
        for (int c = r + 1; c < n; ++c) s -= A(r, c) * x[c];
        x[r] = s / A(r, r);
    }
    return true;
}

}  // namespace meshtopo
