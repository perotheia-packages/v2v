// Cooperative-alert consensus -- 1:1 port of mesh_topo/consensus.py per
// HANDOFF2_CPP_ALERTS.md. One scalar belief per (vehicle, topic); own
// observation is the Gaussian prior; heard beliefs become smoothness messages
// capped by evidence provenance (the 1-bit witness flag); per-neighbour
// damped EMA + expiry. NO echo cancellation -- ablated and removed (HANDOFF2
// section 5.3); the provenance caps are the echo control. Do not change the
// section-5 load-bearing decisions.
#pragma once
#include <algorithm>
#include <cmath>
#include <string>
#include <unordered_map>
#include <vector>

#include "association.hpp"
#include "beacons.hpp"

namespace meshtopo {

// Decision embedding: N discrete decisions <-> scalar in [0,1).
// n_decisions == 1 gives bins {0,1}: a binary topic (production shape).
inline double decision_to_x(int d, int n) { return double(d) / n; }
inline int x_to_decision(double x, int n) {
    const double xc = std::min(std::max(x, 0.0), 1.0 - 1e-4);
    return int(std::lround(xc * n));
}

struct ConsensusConfig {
    int n_decisions = 10;
    double sigma_witness = 0.05;     // prior sigma of an informed vehicle
    double sigma_uninformed = 2.0;   // weak prior of an uninformed vehicle
    double x_uninformed = 0.5;       // where the weak prior sits
    double sigma_consensus = 0.1;    // smoothness potential between neighbours
    double cap_witness = 300.0;      // direct-witness message precision cap
    double cap_hearsay = 30.0;       // relayed-message precision cap (5.1)
    double lost_after_s = 3.0;       // neighbour message expiry (3 x interval)
    double damping = 0.5;            // new-message EMA weight
    double robust_c = -1.0;          // Huber weight on disagreement; <0 = off
    bool stitch = false;             // key neighbours by track (else raw EID)
};

// What a vehicle broadcasts per topic (HANDOFF2 section 2 AlertBelief),
// paired here with the sender's beacon for keying.
struct HeardBelief {
    const Beacon* beacon;   // sender's beacon (eid, heading, speed)
    double eta, lam;        // sender's belief, information form
    bool witness;           // sender directly observes this topic
};

class ConsensusNode {
  public:
    ConsensusNode(const ConsensusConfig& cfg, bool is_witness,
                  int witness_decision)
        : witness(is_witness), cfg_(cfg) {
        double mu0, sig;
        if (is_witness) {
            mu0 = decision_to_x(witness_decision, cfg.n_decisions);
            sig = cfg.sigma_witness;
        } else {
            mu0 = cfg.x_uninformed;
            sig = cfg.sigma_uninformed;
        }
        prior_eta = mu0 / (sig * sig);
        prior_lam = 1.0 / (sig * sig);
        bcast_eta = prior_eta;
        bcast_lam = prior_lam;
    }

    // Re-observe (witness prior changed -- e.g. the hazard state flipped).
    void set_witness(int decision) {
        witness = true;
        const double sig = cfg_.sigma_witness;
        prior_eta = decision_to_x(decision, cfg_.n_decisions) / (sig * sig);
        prior_lam = 1.0 / (sig * sig);
    }

    void belief(double t, double& eta, double& lam) const {
        eta = prior_eta; lam = prior_lam;
        for (const auto& [k, m] : in_)
            if (t - m.t <= cfg_.lost_after_s) { eta += m.eta; lam += m.lam; }
    }
    double mu(double t) const {
        double e, l; belief(t, e, l); return e / l;
    }
    int decision(double t) const {
        return x_to_decision(mu(t), cfg_.n_decisions);
    }

    // One beacon round; `heard` = every neighbour belief physically received.
    void step(double t, const std::vector<HeardBelief>& heard) {
        const auto& cfg = cfg_;
        std::unordered_map<std::string, std::string> keys;
        if (cfg.stitch) {
            std::vector<Beacon> frame;
            frame.reserve(heard.size());
            for (const HeardBelief& h : heard) frame.push_back(*h.beacon);
            for (const auto& [eid, tr] : tracks_.update(t, frame))
                keys[eid] = "T" + std::to_string(tr);
        } else {
            for (const HeardBelief& h : heard) keys[h.beacon->eid] = h.beacon->eid;
        }

        for (const HeardBelief& h : heard) {
            const std::string& key = keys.at(h.beacon->eid);
            auto prev = in_.find(key);
            // through the smoothness potential
            double m_eta = 0.0, m_lam = 0.0;
            if (h.lam > 1e-12) {
                m_lam = 1.0 / (1.0 / h.lam + cfg.sigma_consensus * cfg.sigma_consensus);
                m_eta = m_lam * (h.eta / h.lam);
            }
            const double cap = h.witness ? cfg.cap_witness : cfg.cap_hearsay;
            if (m_lam > cap) { m_eta *= cap / m_lam; m_lam = cap; }
            if (cfg.robust_c > 0 && m_lam > 1e-12) {
                const double own_mu = bcast_eta / std::max(bcast_lam, 1e-12);
                const double M = std::fabs(m_eta / m_lam - own_mu) * std::sqrt(m_lam);
                const double w = std::min(1.0, cfg.robust_c / std::max(M, 1e-12));
                m_eta *= w; m_lam *= w;
            }
            if (prev != in_.end()) {          // damp against the old message
                const double g = cfg.damping;
                m_eta = g * m_eta + (1 - g) * prev->second.eta;
                m_lam = g * m_lam + (1 - g) * prev->second.lam;
            }
            in_[key] = {m_eta, m_lam, t};
        }

        // bounded memory: drop long-dead entries
        for (auto it = in_.begin(); it != in_.end();)
            it = (t - it->second.t > 4 * cfg.lost_after_s) ? in_.erase(it) : ++it;

        belief(t, bcast_eta, bcast_lam);
    }

    bool witness;
    double bcast_eta, bcast_lam;      // belief actually broadcast last round

  private:
    struct InMsg { double eta, lam, t; };
    ConsensusConfig cfg_;
    double prior_eta, prior_lam;
    std::unordered_map<std::string, InMsg> in_;
    TrackManager tracks_;             // used only in stitch mode
};

}  // namespace meshtopo
