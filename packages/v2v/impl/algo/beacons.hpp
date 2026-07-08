// Input data contract (HANDOFF_CPP_V2V.md section 2). Field names map 1:1 to
// mesh_topo/beacons.py. true_id is simulator-only ground truth carried through
// fixtures for evaluation; the estimator never reads it.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace meshtopo {

struct NeighborObs {
    std::string neighbor_eid;   // ephemeral id of a heard neighbor
    double      rssi;           // dBm, as measured
};

struct Beacon {
    double      t;              // timestamp (s)
    std::string eid;            // sender ephemeral id (may rotate over time)
    uint64_t    seq;            // sender sequence no. (not used by estimator math)
    double      heading_deg;    // global-frame heading (deg). REQUIRED.
    double      speed_mps;      // speed (m/s). REQUIRED.
    std::vector<NeighborObs> neighbors;
    int         true_id = -1;   // evaluation only -- never used by the estimator
};

}  // namespace meshtopo
