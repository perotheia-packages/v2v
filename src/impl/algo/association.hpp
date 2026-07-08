// Stage 1 -- lift rotating ephemeral ids into persistent tracks.
// 1:1 port of mesh_topo/estimator/association.py (TrackManager): a vanished
// EID is stitched to a recently-lost track by continuity of the global-frame
// velocity vector, greedy nearest assignment under a gate. With rotation off
// this reduces to the identity map.
//
// Ordering parity with the Python: track ids are assigned sequentially, and
// Python iterates its dicts in insertion order == creation order, so we keep
// tracks in a vector indexed by id and iterate ascending.
#pragma once
#include <cmath>
#include <string>
#include <unordered_map>
#include <vector>

#include "beacons.hpp"
#include "linalg.hpp"

namespace meshtopo {

inline Vec2 beacon_vel(const Beacon& b) {
    const double h = b.heading_deg * M_PI / 180.0;
    return {b.speed_mps * std::cos(h), b.speed_mps * std::sin(h)};
}

class TrackManager {
  public:
    double gate_vel = 6.0;       // max |dv| (m/s) to stitch
    double lost_after_s = 3.0;   // a track is "lost" after this long unseen

    // Per-frame eid -> track mapping (mirrors TrackManager.update()).
    std::unordered_map<std::string, int> update(double t,
                                                const std::vector<Beacon>& frame) {
        std::unordered_map<std::string, int> mapping;
        std::vector<const Beacon*> unknown;
        std::vector<char> seen(last_.size(), 0);
        for (const Beacon& b : frame) {
            auto it = eid_track_.find(b.eid);
            if (it != eid_track_.end()) {
                mapping[b.eid] = it->second;
                last_[it->second] = {t, beacon_vel(b)};
                seen[it->second] = 1;
            } else {
                unknown.push_back(&b);
            }
        }

        // candidate "lost" tracks: not seen this frame, recently alive
        // (creation order, like Python's dict iteration)
        std::vector<int> lost;
        for (int tr = 0; tr < static_cast<int>(last_.size()); ++tr)
            if (!seen[tr] && (t - last_[tr].first) <= lost_after_s)
                lost.push_back(tr);

        // greedy velocity-continuity stitching of new EIDs to lost tracks
        for (const Beacon* b : unknown) {
            const Vec2 v = beacon_vel(*b);
            int best = -1;
            double best_d = gate_vel;
            for (int k = 0; k < static_cast<int>(lost.size()); ++k) {
                const double d = (v - last_[lost[k]].second).norm();
                if (d < best_d) { best_d = d; best = k; }
            }
            int tr;
            if (best >= 0) {
                tr = lost[best];
                lost.erase(lost.begin() + best);
            } else {
                tr = static_cast<int>(last_.size());
                last_.push_back({t, v});
            }
            eid_track_[b->eid] = tr;
            last_[tr] = {t, v};
            mapping[b->eid] = tr;
        }

        // retire EID bindings that didn't appear (track survives for stitching)
        for (auto it = eid_track_.begin(); it != eid_track_.end();) {
            if (!mapping.count(it->first)) it = eid_track_.erase(it);
            else ++it;
        }
        return mapping;
    }

  private:
    std::unordered_map<std::string, int> eid_track_;   // active EID -> track
    std::vector<std::pair<double, Vec2>> last_;        // track id -> (t, vel)
};

}  // namespace meshtopo
