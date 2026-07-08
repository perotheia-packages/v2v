// CLI: replay a whole consensus network from a beacon fixture + witness-event
// schedule, mirroring run_consensus.py::run_consensus_pass. Used by
// cpp/check_consensus_parity.py against the Python reference.
//
// Fixture = the estimator fixture format (CONFIG replaced by CCONFIG) plus:
//   CCONFIG n_decisions sigma_w sigma_u x_u sigma_c cap_w cap_h
//           lost_after damping robust_c stitch target
//   EVENT r WITNESS true_id decision      (recruit, applied before round r)
//   EVENT r SWITCH decision               (re-prime all witnesses; new truth)
//
// Output:  FRAC r frac_of_uninformed_at_current_truth   (per round)
//          DEC true_id decision                          (final, per vehicle)
#include <cstdio>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "meshtopo/consensus.hpp"

using namespace meshtopo;

struct Event { int r; bool is_switch; int tid; int decision; };

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <fixture.txt>\n", argv[0]);
        return 2;
    }
    std::ifstream in(argv[1]);
    if (!in) { std::fprintf(stderr, "cannot open %s\n", argv[1]); return 2; }

    ConsensusConfig cfg;
    int target = 2;
    std::vector<std::vector<Beacon>> frames;
    std::vector<double> times;
    std::vector<Event> events;

    std::string tok;
    while (in >> tok) {
        if (tok == "CCONFIG") {
            int stitch;
            in >> cfg.n_decisions >> cfg.sigma_witness >> cfg.sigma_uninformed
               >> cfg.x_uninformed >> cfg.sigma_consensus >> cfg.cap_witness
               >> cfg.cap_hearsay >> cfg.lost_after_s >> cfg.damping
               >> cfg.robust_c >> stitch >> target;
            cfg.stitch = stitch != 0;
        } else if (tok == "FRAMES") {
            int F; in >> F;
        } else if (tok == "FRAME") {
            double t; int K; in >> t >> K;
            times.push_back(t);
            std::vector<Beacon> fr(K);
            for (int k = 0; k < K; ++k) {
                std::string b; int M;
                in >> b;
                Beacon& bc = fr[k];
                bc.t = t;
                in >> bc.eid >> bc.seq >> bc.heading_deg >> bc.speed_mps
                   >> bc.true_id >> M;
                bc.neighbors.resize(M);
                for (int m = 0; m < M; ++m) {
                    std::string nn; in >> nn;
                    in >> bc.neighbors[m].neighbor_eid >> bc.neighbors[m].rssi;
                }
            }
            frames.push_back(std::move(fr));
        } else if (tok == "EVENT") {
            Event e{}; std::string kind;
            in >> e.r >> kind;
            if (kind == "SWITCH") { e.is_switch = true; in >> e.decision; }
            else                  { in >> e.tid >> e.decision; }
            events.push_back(e);
        }
    }

    std::map<int, std::unique_ptr<ConsensusNode>> nodes;   // by true_id
    std::map<int, int> witness_of;                         // true_id -> camp
    size_t next_event = 0;

    for (int r = 0; r < static_cast<int>(frames.size()); ++r) {
        const double t = times[r];
        // events scheduled for this round, in recorded order (switch first)
        while (next_event < events.size() && events[next_event].r == r) {
            const Event& e = events[next_event++];
            if (e.is_switch) {
                target = e.decision;
                for (auto& [tid, d] : witness_of) {
                    d = e.decision;
                    auto it = nodes.find(tid);
                    if (it != nodes.end()) it->second->set_witness(e.decision);
                }
            } else {
                witness_of[e.tid] = e.decision;
            }
        }
        for (const Beacon& b : frames[r])
            if (!nodes.count(b.true_id)) {
                auto w = witness_of.find(b.true_id);
                nodes[b.true_id] = std::make_unique<ConsensusNode>(
                    cfg, w != witness_of.end(),
                    w != witness_of.end() ? w->second : 0);
            }

        // simultaneous broadcast snapshot, keyed by this round's eid
        std::unordered_map<std::string, const Beacon*> by_eid;
        std::unordered_map<std::string, HeardBelief> bcast;
        for (const Beacon& b : frames[r]) {
            by_eid[b.eid] = &b;
            const auto& nd = *nodes.at(b.true_id);
            bcast[b.eid] = {&b, nd.bcast_eta, nd.bcast_lam, nd.witness};
        }
        for (const Beacon& b : frames[r]) {
            std::vector<HeardBelief> heard;
            for (const NeighborObs& o : b.neighbors) {
                auto it = bcast.find(o.neighbor_eid);
                if (it != bcast.end()) heard.push_back(it->second);
            }
            nodes.at(b.true_id)->step(t, heard);
        }

        int ok = 0, n_plain = 0;
        for (const Beacon& b : frames[r])
            if (!witness_of.count(b.true_id)) {
                ++n_plain;
                if (nodes.at(b.true_id)->decision(t) == target) ++ok;
            }
        std::printf("FRAC %d %.10g\n", r, ok / double(std::max(n_plain, 1)));
    }

    const double t_last = times.back();
    for (const Beacon& b : frames.back())
        if (!witness_of.count(b.true_id))
            std::printf("DEC %d %d\n", b.true_id,
                        nodes.at(b.true_id)->decision(t_last));
    return 0;
}
