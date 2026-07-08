// State struct for OsiV2v — APP-OWNED, WRITE-ONCE.
//
// Holds the sliding window of decoded beacons (one frame per beacon-interval),
// the stateful meshtopo::TopologyEstimator (its TrackManager stitches rotating
// ids across solves), the applied static params, and the last-broadcast
// constellation (so the solve diffs against it to send only CHANGED vertices,
// NodeEdge-style, and so GetConstellation can serve a full snapshot).
//
// ALGO SOURCE: the dependency-free, Python-parity meshtopo C++ port (tts
// cpp/include/meshtopo — HANDOFF_CPP_V2V + HANDOFF2). Estimator + graph are a
// drop-in; consensus is per-topic (meshtopo::ConsensusNode is one scalar belief
// per (vehicle, topic)), so we hold a map<topic, ConsensusNode> here and drive
// each from that topic's slice of the heard-beacon alert stream.
//
// Config: all knobs are STATIC params (config/v2v.json, read once in init()) —
// NOT etcd/per-backed. No on_config_update, no per dependency.

#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <vector>

#include "algo/beacons.hpp"
#include "algo/estimator.hpp"
#include "algo/consensus.hpp"          // meshtopo::ConsensusNode (HANDOFF2)
#include "packages/v2v/v2v.pb.h"   // ConstellationVertex (raw pb cache)

namespace ara::v2v {

// A piggybacked alert belief carried on a beacon (HANDOFF2 §2), kept separate
// from meshtopo::Beacon (estimator-only, no alerts field). The consensus round
// turns these into meshtopo::HeardBelief per topic.
struct AlertBeliefRaw {
    uint8_t topic   = 0;
    double  mu      = 0.5;
    double  lam     = 0.0;
    bool    witness = false;
};

struct OsiV2vState {
    // ---- applied params (from config/v2v.json, read once in init()) ----
    uint32_t window            = 10;
    uint32_t k_neighbors       = 6;
    double   beacon_interval_s = 5.0;
    // Estimator config (a_dbm/n_exp/sigmas/anchor/huber), built from params in
    // init(). meshtopo::EstConfig — no Eigen.
    ::meshtopo::EstConfig est_cfg;
    double   gate_vel     = 6.0;
    double   lost_after_s = 3.0;

    // ---- the estimator (STATEFUL: TrackManager persists across solves) ----
    std::shared_ptr<::meshtopo::TopologyEstimator> est;

    // ---- cooperative-alert consensus (HANDOFF2) — this vehicle's belief PER
    //      TOPIC, fused from heard beacon alerts each round. meshtopo::
    //      ConsensusNode is one scalar belief; a topic is created lazily on first
    //      step. Independent of the SLAM estimate; shares only the heard-beacon
    //      stream. ----
    ::meshtopo::ConsensusConfig            con_cfg;
    std::map<uint8_t, ::meshtopo::ConsensusNode> con;   // topic -> belief node
    double con_t = 0.0;   // last consensus round time (monotone beacon clock)

    // ---- the beacon window: one frame (vector<Beacon>) per beacon tick ----
    std::vector<std::vector<::meshtopo::Beacon>> frames;
    std::vector<double>                          frame_times;
    std::vector<::meshtopo::Beacon>              pending;
    // Piggybacked alert beliefs (HANDOFF2 §2), parallel to `pending` (one list
    // per beacon). Consumed by the per-topic consensus round, then cleared with
    // `pending` on the solve tick. meshtopo::Beacon has no alerts field (it is
    // estimator-only), so the node carries them here.
    std::vector<std::vector<AlertBeliefRaw>>     pending_alerts;


    // ---- last broadcast constellation (for the partial-update diff + getter) ----
    uint64_t generation   = 0;
    int      anchor_track = -1;
    std::map<int, packages_v2v_ConstellationVertex> last_vertices;
};

}  // namespace ara::v2v
