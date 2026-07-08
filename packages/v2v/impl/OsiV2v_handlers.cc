// User handler bodies for OsiV2v — the V2V relative-topology SLAM node.
//
// Consumes Beacons (from the Meshtastic transport over V2vBeaconStream), runs
// the windowed factor-graph SLAM estimator (impl/algo — the dependency-free,
// Python-parity meshtopo C++ port), holds the constellation STATE
// (GetConstellation serves it), and BROADCASTS vertex-format partial updates ON
// CHANGE (ConstellationStream). Per-vertex node-metrics: estimated distance to
// the gauge anchor + velocity vector in NED. See package.art.
//
// ALGO: meshtopo (tts cpp/include/meshtopo — HANDOFF_CPP_V2V + HANDOFF2). The
// estimator is a drop-in. meshtopo::ConsensusNode is ONE scalar belief per
// (vehicle, topic), so multi-topic consensus is a map<topic, ConsensusNode> in
// state, each stepped from that topic's slice of the heard-beacon alerts. The
// beacon's piggybacked AlertBeliefs (HANDOFF2 §2) ride in a parallel
// pending_alerts, since meshtopo::Beacon (estimator-only) has no alerts field.
//
// Config: all knobs are STATIC params (config/v2v.json), read once in init().
// No on_config_update / per dependency.

#include "lib/OsiV2v.hh"

#include "TimerService.hh"   // post_info / send_after / process_timers
#include "ParamsConfig.hh"   // get_config().node(kNodeName).<type>(key, dflt)

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "algo/beacons.hpp"
#include "algo/estimator.hpp"
#include "algo/consensus.hpp"

namespace ara::v2v {

namespace {

uint64_t now_ns_() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
}

// nanopb Beacon (fixed char[] fields, per v2v.options) → estimator beacon + its
// piggybacked alert beliefs.
void decode_beacon(const Beacon& b, ::meshtopo::Beacon& out,
                   std::vector<AlertBeliefRaw>& alerts_out) {
    out.t           = b.t;
    out.eid         = b.eid;        // char[] — direct
    out.seq         = b.seq;
    out.heading_deg = b.heading_deg;
    out.speed_mps   = b.speed_mps;
    out.neighbors.clear();
    for (pb_size_t i = 0; i < b.neighbors_count && i < 16; ++i) {
        out.neighbors.push_back({std::string(b.neighbors[i].neighbor_eid),
                                 b.neighbors[i].rssi});
    }
    alerts_out.clear();
    for (pb_size_t i = 0; i < b.alerts_count && i < 8; ++i) {
        AlertBeliefRaw a;
        a.topic   = static_cast<uint8_t>(b.alerts[i].topic);
        a.mu      = b.alerts[i].mu;
        a.lam     = b.alerts[i].lam;
        a.witness = b.alerts[i].witness;
        alerts_out.push_back(a);
    }
}

// The anchor track meshtopo uses internally: the most-observed track (ties → the
// smallest id, matching meshtopo::TopologyEstimator::anchor_track). EstimateResult
// exposes `present` (track → frames seen), so we recompute it here.
int anchor_from_present(const std::map<int, std::vector<int>>& present) {
    int best = -1; size_t best_seen = 0;
    for (const auto& [tr, frames] : present) {
        if (frames.size() > best_seen) { best_seen = frames.size(); best = tr; }
    }
    return best;
}

}  // namespace

// init: load static params (config/v2v.json), build the estimator, kick the
// solve tick.
void OsiV2v::init(OsiV2vState& s) {
    auto cfg = ::theia::runtime::get_config().node(kNodeName);
    s.window            = static_cast<uint32_t>(cfg.u32("window", 10));
    s.k_neighbors       = static_cast<uint32_t>(cfg.u32("k_neighbors", 6));
    s.beacon_interval_s = cfg.f64("beacon_interval_s", 5.0);
    s.gate_vel          = cfg.f64("gate_vel", 6.0);
    s.lost_after_s      = cfg.f64("lost_after_s", 3.0);
    s.est_cfg.A           = cfg.f64("a_dbm", -40.0);
    s.est_cfg.n           = cfg.f64("n_exp", 2.8);
    s.est_cfg.sigma_rssi  = cfg.f64("sigma_rssi", 4.5);
    s.est_cfg.sigma_odom  = cfg.f64("sigma_odom", 1.5);
    s.est_cfg.anchor_sigma = cfg.f64("anchor_sigma", 0.5);
    s.est_cfg.huber_delta = cfg.f64("huber_delta", 6.0);
    s.est = std::make_shared<::meshtopo::TopologyEstimator>(s.est_cfg);

    // Cooperative-alert consensus (HANDOFF2 §4). The caps are load-bearing
    // (§5.1). n_decisions=1 → a binary topic (production shape); stitch keys
    // alerts by track so they survive EID rotation.
    s.con_cfg.n_decisions      = 1;
    s.con_cfg.sigma_witness    = cfg.f64("c_sigma_witness", 0.05);
    s.con_cfg.sigma_uninformed = cfg.f64("c_sigma_uninformed", 2.0);
    s.con_cfg.sigma_consensus  = cfg.f64("c_sigma_consensus", 0.1);
    s.con_cfg.cap_witness      = cfg.f64("c_cap_witness", 300.0);
    s.con_cfg.cap_hearsay      = cfg.f64("c_cap_hearsay", 30.0);
    s.con_cfg.damping          = cfg.f64("c_damping", 0.5);
    s.con_cfg.lost_after_s     = cfg.f64("c_lost_after_s", 15.0);
    s.con_cfg.stitch           = true;   // key alerts by track (§3.2)
    s.con.clear();                       // topics created lazily on first step

    // Consume the Beacon group (Meshtastic multicasts it → handle_cast) + produce
    // the ConstellationUpdate group (GUI/firehose consumes it). pg_join/pg_watch
    // are blocking CALLs to the supervisor's PG allocator — SAFE here now that
    // main.cc wires + starts config_mux BEFORE node.start() (init() runs on a
    // pumping stack, OTP-style).
    pg_join<Beacon>();
    pg_watch<ConstellationUpdate>();

    log().info(std::string("osi v2v up — meshtopo SLAM estimator "
        "(window=") + std::to_string(s.window) +
        ", K=" + std::to_string(s.k_neighbors) +
        ", interval=" + std::to_string(s.beacon_interval_s) + "s)");

    // First solve tick after one beacon interval (also arms the PG groups).
    ::theia::runtime::send_after(::theia::runtime::process_timers(),
        static_cast<uint32_t>(s.beacon_interval_s * 1000.0), *this, "solve");
}

// handle_cast(Beacon): accrue the decoded beacon into the current frame bucket,
// keeping its piggybacked alert beliefs alongside for the consensus round.
void OsiV2v::handle_cast(const Beacon& msg, OsiV2vState& s) {
    ::meshtopo::Beacon bc;
    std::vector<AlertBeliefRaw> alerts;
    decode_beacon(msg, bc, alerts);
    s.pending.push_back(std::move(bc));
    s.pending_alerts.push_back(std::move(alerts));
}

// One consensus round for all topics present in this round's heard beacons.
// meshtopo::ConsensusNode is per (vehicle, topic); we drive each topic's node
// from the beacons that carry an AlertBelief for it, building HeardBelief with
// the sender's (eta, lam, witness). A topic node is created lazily.
static void consensus_round(OsiV2vState& s, double t) {
    std::map<uint8_t, std::vector<::meshtopo::HeardBelief>> by_topic;
    for (size_t i = 0; i < s.pending.size(); ++i) {
        const ::meshtopo::Beacon& bc = s.pending[i];
        for (const AlertBeliefRaw& a : s.pending_alerts[i]) {
            // sender's belief in information form: eta = mu*lam.
            ::meshtopo::HeardBelief hb;
            hb.beacon  = &bc;
            hb.lam     = a.lam;
            hb.eta     = a.mu * a.lam;
            hb.witness = a.witness;
            by_topic[a.topic].push_back(hb);
        }
    }
    for (auto& [topic, heard] : by_topic) {
        auto it = s.con.find(topic);
        if (it == s.con.end()) {
            // A topic we don't own an observation for yet: seed an UNINFORMED
            // node (weak prior at x_uninformed) that fuses the heard beliefs.
            it = s.con.emplace(topic,
                ::meshtopo::ConsensusNode(s.con_cfg, /*is_witness=*/false,
                                          /*witness_decision=*/0)).first;
        }
        it->second.step(t, heard);
    }
}

// handle_info "solve": close the current frame, run the windowed estimate, and
// broadcast only the vertices that CHANGED since the last solve. Reschedule.
void OsiV2v::handle_info(const char* info, OsiV2vState& s) {
    if (!info || std::strcmp(info, "solve") != 0) return;
    const uint32_t period_ms =
        static_cast<uint32_t>((s.beacon_interval_s > 0 ? s.beacon_interval_s : 5.0) * 1000.0);

    const double t = s.frames.empty()
        ? 0.0
        : s.frame_times.back() + s.beacon_interval_s;
    if (!s.pending.empty()) {
        // Cooperative-alert consensus round: fuse THIS round's heard beacons'
        // alert beliefs before the pending frame is moved into the window. The
        // consensus clock is monotone in beacon intervals (§5.4).
        s.con_t += s.beacon_interval_s;
        consensus_round(s, s.con_t);

        s.frames.push_back(std::move(s.pending));
        s.frame_times.push_back(s.frames.back().empty() ? t : s.frames.back().front().t);
        s.pending.clear();
        s.pending_alerts.clear();
    }
    // Slide the window: keep the latest `window` frames.
    while (s.frames.size() > s.window) {
        s.frames.erase(s.frames.begin());
        s.frame_times.erase(s.frame_times.begin());
    }

    if (!s.frames.empty()) {
        auto res = s.est->estimate(s.frames, s.frame_times);
        const int anchor = anchor_from_present(res.present);
        s.anchor_track = anchor;

        const ::meshtopo::Vec2 anchor_pos =
            res.positions.count(anchor) ? res.positions.at(anchor)
                                        : ::meshtopo::Vec2{};

        packages_v2v_ConstellationUpdate upd =
            packages_v2v_ConstellationUpdate_init_zero;
        upd.gen          = ++s.generation;
        upd.ts_ns        = now_ns_();
        upd.anchor_track = static_cast<uint32_t>(anchor < 0 ? 0 : anchor);
        pb_size_t nv = 0;
        constexpr double kEps = 0.5;   // metres; below this a track is "unchanged"

        for (const auto& kv : res.positions) {
            if (nv >= 64) break;
            const int tr = kv.first;
            const ::meshtopo::Vec2& p = kv.second;
            const ::meshtopo::Vec2& v = res.velocities.at(tr);

            packages_v2v_ConstellationVertex vert =
                packages_v2v_ConstellationVertex_init_zero;
            vert.op             = 0;   // UPSERT
            vert.track_id       = static_cast<uint32_t>(tr);
            vert.x = p.x; vert.y = p.y;
            vert.vx = v.x; vert.vy = v.y;
            vert.est_distance_m = std::hypot(p.x - anchor_pos.x, p.y - anchor_pos.y);
            vert.vel_n = v.x; vert.vel_e = v.y; vert.vel_d = 0.0;
            vert.mirrored = false;     // (rigid-vs-reflect detector: TODO telemetry)

            auto prev = s.last_vertices.find(tr);
            const bool changed = (prev == s.last_vertices.end()) ||
                std::hypot(prev->second.x - vert.x, prev->second.y - vert.y) > kEps;
            s.last_vertices[tr] = vert;
            if (changed) upd.vertices[nv++] = vert;
        }

        // REMOVE vertices for tracks that vanished from the estimate.
        for (auto it = s.last_vertices.begin(); it != s.last_vertices.end();) {
            if (res.positions.count(it->first) == 0) {
                if (nv < 64) {
                    packages_v2v_ConstellationVertex rm =
                        packages_v2v_ConstellationVertex_init_zero;
                    rm.op = 1;   // REMOVE
                    rm.track_id = static_cast<uint32_t>(it->first);
                    upd.vertices[nv++] = rm;
                }
                it = s.last_vertices.erase(it);
            } else {
                ++it;
            }
        }
        upd.vertices_count = nv;

        if (nv > 0) broadcast_broadcast_upd(upd);
    }

    ::theia::runtime::send_after(::theia::runtime::process_timers(), period_ms,
                                 *this, "solve");
}

// NOTE: no on_config_update — OsiV2v's knobs are static `params {}` (config/
// v2v.json), read once in init(). They are NOT etcd/per-backed `config {}`, so
// the runtime never casts ConfigUpdated to this node and there is no per
// dependency. To retune, edit config/v2v.json and restart the node.

// GetConstellation: serve the full cached constellation (the getter).
ConstellationUpdate OsiV2v::handle_call(
        const GetConstellationReq& /*req*/, OsiV2vState& s) {
    packages_v2v_ConstellationUpdate out =
        packages_v2v_ConstellationUpdate_init_zero;
    out.gen          = s.generation;
    out.ts_ns        = now_ns_();
    out.anchor_track = static_cast<uint32_t>(s.anchor_track < 0 ? 0 : s.anchor_track);
    pb_size_t nv = 0;
    for (const auto& kv : s.last_vertices) {
        if (nv >= 64) break;
        out.vertices[nv++] = kv.second;
    }
    out.vertices_count = nv;
    return out;
}

// GetAlertDecision: this vehicle's current consensus belief/decision on a topic
// (HANDOFF2 §3.4). Read-only; the decision is mu > 0.5 (precision-weighted vote).
AlertDecision OsiV2v::handle_call(
        const GetAlertDecisionReq& req, OsiV2vState& s) {
    packages_v2v_AlertDecision out =
        packages_v2v_AlertDecision_init_zero;
    out.topic = req.topic;
    auto it = s.con.find(static_cast<uint8_t>(req.topic));
    if (it != s.con.end()) {
        const ::meshtopo::ConsensusNode& node = it->second;
        double eta, lam;
        node.belief(s.con_t, eta, lam);
        const double mu = (lam > 1e-12) ? eta / lam : 0.5;
        out.mu       = mu;
        out.lam      = lam;
        out.decision = mu > 0.5;      // binary precision-weighted majority vote
        out.witness  = node.witness;
    } else {
        out.mu = 0.5;
    }
    return out;
}

// InjectBeacon: the TEST path — a probe injects a neighbour beacon over TIPC when
// the Meshtastic radio node is disabled. It lands in the same `pending` bucket as
// a radio-decoded beacon, so the next solve tick fuses its alert beliefs into
// consensus (and the beacon into the SLAM window) exactly as if the radio
// delivered it.
InjectBeaconReply OsiV2v::handle_call(
        const InjectBeaconReq& req, OsiV2vState& s) {
    packages_v2v_InjectBeaconReply out =
        packages_v2v_InjectBeaconReply_init_zero;
    ::meshtopo::Beacon bc;
    std::vector<AlertBeliefRaw> alerts;
    decode_beacon(req.beacon, bc, alerts);
    s.pending.push_back(std::move(bc));
    s.pending_alerts.push_back(std::move(alerts));
    out.accepted = true;
    return out;
}

}  // namespace ara::v2v
