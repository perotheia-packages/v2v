// CLI: read one beacon-window fixture, run the topology estimator, print the
// solution. Used by cpp/check_parity.py against the Python reference.
//
// Fixture (text, written by cpp/make_fixture.py):
//   CONFIG A n sigma_rssi sigma_odom anchor_sigma weak_prior_sigma huber_delta
//   FRAMES F
//   FRAME t K            (repeated F times; K beacons follow)
//   B eid seq heading_deg speed_mps true_id M     (M neighbour lines follow)
//   N eid rssi
//   STARTS R N           (optional: R restart matrices of N tracks x 2)
//   x y                  (R*N lines)
//
// Output:
//   NTRACKS n / COST c
//   MAP f eid track                (association, per frame per beacon)
//   TRACK track x y vx vy          (latest-frame output per track)
//   FULL track frame x y           (full per-(track,frame) solution)
// With a second argument -- a ground-truth file of lines "G true_id x y" --
// also prints a METRICS line (rigid/reflect RMSE, scale, 3-NN overlap)
// computed by the C++ metrics port, tracks mapped to true ids by majority
// vote over the fixture's evaluation-only true_id field.
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "meshtopo/estimator.hpp"
#include "meshtopo/metrics.hpp"

using namespace meshtopo;

int main(int argc, char** argv) {
    if (argc != 2 && argc != 3) {
        std::fprintf(stderr, "usage: %s <fixture.txt> [gt.txt]\n", argv[0]);
        return 2;
    }
    std::ifstream in(argv[1]);
    if (!in) { std::fprintf(stderr, "cannot open %s\n", argv[1]); return 2; }

    EstConfig cfg;
    std::vector<std::vector<Beacon>> frames;
    std::vector<double> times;
    std::vector<std::vector<Vec2>> starts;

    std::string tok;
    while (in >> tok) {
        if (tok == "CONFIG") {
            in >> cfg.A >> cfg.n >> cfg.sigma_rssi >> cfg.sigma_odom
               >> cfg.anchor_sigma >> cfg.weak_prior_sigma >> cfg.huber_delta;
        } else if (tok == "FRAMES") {
            int F; in >> F;
            frames.reserve(F); times.reserve(F);
        } else if (tok == "FRAME") {
            double t; int K; in >> t >> K;
            times.push_back(t);
            std::vector<Beacon> fr(K);
            for (int k = 0; k < K; ++k) {
                std::string b; int M;
                in >> b;  // "B"
                Beacon& bc = fr[k];
                bc.t = t;
                in >> bc.eid >> bc.seq >> bc.heading_deg >> bc.speed_mps
                   >> bc.true_id >> M;
                bc.neighbors.resize(M);
                for (int m = 0; m < M; ++m) {
                    std::string nn; in >> nn;  // "N"
                    in >> bc.neighbors[m].neighbor_eid >> bc.neighbors[m].rssi;
                }
            }
            frames.push_back(std::move(fr));
        } else if (tok == "STARTS") {
            int R, N; in >> R >> N;
            starts.assign(R, std::vector<Vec2>(N));
            for (int r = 0; r < R; ++r)
                for (int i = 0; i < N; ++i) in >> starts[r][i].x >> starts[r][i].y;
        }
    }

    TopologyEstimator est(cfg);
    est.restart_starts = std::move(starts);
    EstimateResult res = est.estimate(frames, times);

    std::printf("NTRACKS %zu\nCOST %.10g\n", res.present.size(), res.cost);
    for (size_t f = 0; f < res.assoc.size(); ++f)
        for (const Beacon& b : frames[f])
            std::printf("MAP %zu %s %d\n", f, b.eid.c_str(),
                        res.assoc[f].at(b.eid));
    for (const auto& [tr, p] : res.positions) {
        const Vec2 v = res.velocities.at(tr);
        std::printf("TRACK %d %.10g %.10g %.10g %.10g\n", tr, p.x, p.y, v.x, v.y);
    }
    for (const auto& [key, p] : res.full)
        std::printf("FULL %d %d %.10g %.10g\n", key.first, key.second, p.x, p.y);

    if (argc == 3) {
        std::ifstream gin(argv[2]);
        if (!gin) { std::fprintf(stderr, "cannot open %s\n", argv[2]); return 2; }
        std::map<int, Vec2> gt;
        std::string g;
        int tid;
        double x, y;
        while (gin >> g >> tid >> x >> y) gt[tid] = {x, y};

        // majority-vote true id per track (evaluation only)
        std::map<int, std::map<int, int>> votes;   // track -> true_id -> count
        for (size_t f = 0; f < frames.size(); ++f)
            for (const Beacon& b : frames[f])
                votes[res.assoc[f].at(b.eid)][b.true_id]++;
        std::map<int, Vec2> est_true;
        for (const auto& [tr, p] : res.positions) {
            int best = -1, best_n = -1;
            for (const auto& [t_id, cnt] : votes[tr])
                if (cnt > best_n) { best_n = cnt; best = t_id; }
            est_true[best] = p;
        }
        double scale = 1.0;
        const double rigid = aligned_rmse(est_true, gt, false);
        aligned_rmse(est_true, gt, true, &scale);
        const double reflect = aligned_rmse_reflect(est_true, gt);
        std::printf("METRICS %.10g %.10g %.10g %.10g\n",
                    rigid, reflect, scale, neighbor_overlap(est_true, gt, 3));
    }
    return 0;
}
