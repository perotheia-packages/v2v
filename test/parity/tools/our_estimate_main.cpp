// Driver for OUR (ara::osi::v2v, Eigen) estimator — reads the SAME fixture format
// as tts estimate_main.cpp, runs our estimator, and prints TRACK/COST + (with a
// gt.txt) a rigid/reflect Umeyama RMSE METRICS line. Lets us three-way compare
// OUR estimator vs tts vs Python on identical fixtures.
//
// NOTE: our estimator uses its OWN std::mt19937(0) restart RNG (no external-start
// injection) — so the STARTS block in the fixture is IGNORED. We measure SOLUTION
// QUALITY (RMSE, boundedness, cost), not byte-parity with numpy's restart stream.
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "algo/beacon.hpp"
#include "algo/estimator.hpp"

using namespace ara::osi::v2v;

// Rigid (rotation+translation, no scale) Umeyama alignment est->gt, RMSE.
// allow_reflection: also try a reflected fit, return min (for the mirror gap).
static double umeyama_rmse(const std::vector<Vec2>& est,
                           const std::vector<Vec2>& gt, bool allow_reflection) {
    const int n = (int)est.size();
    if (n < 2) return 0.0;
    Vec2 me{0, 0}, mg{0, 0};
    for (int i = 0; i < n; i++) { me.x += est[i].x; me.y += est[i].y; mg.x += gt[i].x; mg.y += gt[i].y; }
    me.x /= n; me.y /= n; mg.x /= n; mg.y /= n;
    // 2x2 cross-covariance H = sum (gt-mg)(est-me)^T
    double h00 = 0, h01 = 0, h10 = 0, h11 = 0, var_e = 0;
    for (int i = 0; i < n; i++) {
        double ex = est[i].x - me.x, ey = est[i].y - me.y;
        double gx = gt[i].x - mg.x, gy = gt[i].y - mg.y;
        h00 += gx * ex; h01 += gx * ey; h10 += gy * ex; h11 += gy * ey;
        var_e += ex * ex + ey * ey;
    }
    // SVD of 2x2 H via closed form → rotation R = U V^T (det>0 for rigid).
    double best = 1e300;
    for (int refl = 0; refl <= (allow_reflection ? 1 : 0); refl++) {
        // Solve rotation angle that maximizes trace(R^T H): theta = atan2(h10-h01, h00+h11).
        double s = refl ? -1.0 : 1.0;   // flip est x for reflection candidate
        double a00 = h00, a01 = h01, a10 = s * h10, a11 = s * h11;
        double theta = std::atan2(a10 - a01, a00 + a11);
        double c = std::cos(theta), sn = std::sin(theta);
        double rmse2 = 0;
        for (int i = 0; i < n; i++) {
            double ex = (est[i].x - me.x) * s, ey = est[i].y - me.y;
            double rx = c * ex - sn * ey + mg.x;
            double ry = sn * ex + c * ey + mg.y;
            double dx = rx - gt[i].x, dy = ry - gt[i].y;
            rmse2 += dx * dx + dy * dy;
        }
        double rmse = std::sqrt(rmse2 / n);
        if (rmse < best) best = rmse;
    }
    return best;
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <fixture.txt> [gt.txt]\n", argv[0]); return 2; }
    std::ifstream in(argv[1]);
    if (!in) { std::fprintf(stderr, "cannot open %s\n", argv[1]); return 2; }

    EstConfig cfg;
    std::vector<std::vector<Beacon>> frames;
    std::vector<double> times;
    std::map<std::string, int> eid_true;   // last-seen eid -> true_id (for GT map)
    std::string tok;
    while (in >> tok) {
        if (tok == "CONFIG") {
            in >> cfg.A >> cfg.n >> cfg.sigma_rssi >> cfg.sigma_odom
               >> cfg.anchor_sigma >> cfg.weak_prior_sigma >> cfg.huber_delta;
        } else if (tok == "FRAMES") {
            int F; in >> F;
        } else if (tok == "FRAME") {
            double t; int K; in >> t >> K;
            times.push_back(t);
            std::vector<Beacon> fr(K);
            for (int k = 0; k < K; k++) {
                std::string b; int M, tid; in >> b;
                Beacon& bc = fr[k]; bc.t = t;
                in >> bc.eid >> bc.seq >> bc.heading_deg >> bc.speed_mps >> tid >> M;
                bc.true_id = tid; eid_true[bc.eid] = tid;
                bc.neighbors.resize(M);
                for (int m = 0; m < M; m++) {
                    std::string nn; in >> nn;
                    in >> bc.neighbors[m].neighbor_eid >> bc.neighbors[m].rssi;
                }
            }
            frames.push_back(std::move(fr));
        } else if (tok == "STARTS") {
            int R, N; in >> R >> N;
            for (int r = 0; r < R * N; r++) { double a, b; in >> a >> b; }  // ignored
        } else if (tok == "TIMES") {
            // times already captured per-FRAME
            std::string rest; std::getline(in, rest);
        }
    }

    TopologyEstimator est(cfg);
    EstimateResult res = est.estimate(frames, times);

    std::printf("NTRACKS %zu\nCOST %.10g\n", res.positions.size(), res.cost);
    double maxabs = 0;
    for (const auto& kv : res.positions) {
        const Vec2& p = kv.second;
        Vec2 v = res.velocities.count(kv.first) ? res.velocities.at(kv.first) : Vec2{};
        std::printf("TRACK %d %.10g %.10g %.10g %.10g\n", kv.first, p.x, p.y, v.x, v.y);
        maxabs = std::max(maxabs, std::max(std::fabs(p.x), std::fabs(p.y)));
    }
    std::printf("MAXABS %.10g\n", maxabs);   // divergence detector

    if (argc >= 3) {
        std::ifstream gin(argv[2]);
        std::map<int, Vec2> gt;   // true_id -> gt pos
        std::string g; int tid; double gx, gy;
        while (gin >> g >> tid >> gx >> gy) gt[tid] = {gx, gy};
        // Build est/gt pairs keyed by true_id (our track_id == true_id when
        // id-rotation is off; the fixture uses stable ids). Map track->true via
        // the latest eid_true isn't available per-track here, so we align by
        // assuming track_id ordering matches gt insertion — use positions we have.
        std::vector<Vec2> pe, pg;
        for (const auto& kv : res.positions) {
            auto it = gt.find(kv.first);
            if (it != gt.end()) { pe.push_back(kv.second); pg.push_back(it->second); }
        }
        double rigid = umeyama_rmse(pe, pg, false);
        double refl = umeyama_rmse(pe, pg, true);
        std::printf("METRICS rigid=%.6g reflect=%.6g gap=%.6g paired=%zu\n",
                    rigid, refl, rigid - refl, pe.size());
    }
    return 0;
}
