"""Distributed best-of-N alert consensus via broadcast Gaussian BP.

Clean-room implementation of the consensus idea published in the DANCeRS
paper (Patwardhan & Davison, ICRA 2026): each vehicle holds ONE scalar
variable x in [0,1) embedding N discrete decisions; its own observation is a
Gaussian prior on x (a confident "witness" gets a tight prior, an uninformed
vehicle a weak one); neighbours are tied by zero-mean smoothness potentials
and agreement emerges from Gaussian message passing. No DANCeRS code is used
-- the maths is standard scalar Gaussian BP, adapted here to a broadcast
medium and rotating ephemeral ids.

Broadcast adaptation: GBP messages are per-edge (the sender excludes the
receiver's own contribution), but a LoRa beacon is one broadcast per vehicle.
Each vehicle simply broadcasts its full belief (mu, lam ~ 4 bytes on the
beacon). Echo (your own opinion reflected back and cycle double-counting) is
controlled NOT by per-edge division but by the per-message precision caps
split by evidence provenance -- explicit echo cancellation (receiver-side
divide-out of its own last contribution) was implemented, ablated, and
removed: with the caps in place it only added transients, converging slower.

Incoming messages are still bookkept PER NEIGHBOUR (damping EMA + expiry) --
which is what rotating ephemeral ids attack: after a rotation the sender looks
brand new and the stale entry keeps counting until it expires. `key_mode`
selects the countermeasure to test:

- "eid":    key neighbours by raw EID, expire after `lost_after_s` (naive).
- "stitch": key by persistent track from a per-vehicle TrackManager
            (velocity-continuity stitching, same Stage-1 as the estimator).
"""
from __future__ import annotations

from dataclasses import dataclass

from .estimator.association import TrackManager


# ------------------------------------------------------------------ #
# Decision embedding: N discrete decisions <-> scalar in [0,1)
# ------------------------------------------------------------------ #
def decision_to_x(d: int, n: int) -> float:
    return d / float(n)


def x_to_decision(x: float, n: int) -> int:
    return int(round(min(max(x, 0.0), 1.0 - 1e-4) * n))


@dataclass
class ConsensusConfig:
    n_decisions: int = 10
    sigma_witness: float = 0.05   # prior sigma of an informed vehicle
    sigma_uninformed: float = 2.0 # weak prior of an uninformed vehicle
    x_uninformed: float = 0.5     # where the weak prior sits
    sigma_consensus: float = 0.1  # smoothness potential between neighbours
    # Per-message precision caps, split by evidence provenance (the broadcast
    # carries a 1-bit "I directly observe this" flag). Loopy broadcast BP
    # inflates relayed confidence -- cycles double-count -- so hearsay must be
    # capped well below a direct observation or the crowd's echo outweighs the
    # witnesses and the network can neither change its mind nor re-converge.
    cap_witness: float = 300.0    # a direct witness's message
    cap_hearsay: float = 30.0     # a relayed opinion (sum over ~10 live
                                  # neighbours stays below one witness prior)
    lost_after_s: float = 3.0     # neighbour message expiry
    damping: float = 0.5          # new-message weight in [0,1]
    robust_c: float | None = None # Huber threshold (Mahalanobis) on incoming
                                  # messages; None = plain Gaussian (averages
                                  # conflicting camps), set ~2 for majority
                                  # (best-of-N) behaviour
    key_mode: str = "eid"         # "eid" | "stitch"


def _through_smoothness(eta: float, lam: float, sigma_c: float):
    """Pass an information-form Gaussian through the x_i = x_j + noise potential."""
    if lam <= 1e-12:
        return 0.0, 0.0
    var = 1.0 / lam + sigma_c * sigma_c
    lam_out = 1.0 / var
    return lam_out * (eta / lam), lam_out


class ConsensusNode:
    """The consensus state one vehicle carries. Sees only heard beacons."""

    def __init__(self, cfg: ConsensusConfig, witness_decision: int | None = None):
        self.cfg = cfg
        n = cfg.n_decisions
        if witness_decision is not None:
            mu0, sig = decision_to_x(witness_decision, n), cfg.sigma_witness
        else:
            mu0, sig = cfg.x_uninformed, cfg.sigma_uninformed
        self.witness = witness_decision is not None
        self.prior_eta = mu0 / (sig * sig)
        self.prior_lam = 1.0 / (sig * sig)
        # per-neighbour-key state: last incoming message + when, in info form
        self._in: dict[object, tuple[float, float, float]] = {}  # key -> (eta, lam, t)
        self._tracks = TrackManager(lost_after_s=cfg.lost_after_s) \
            if cfg.key_mode == "stitch" else None
        # belief actually broadcast last round (what neighbours folded in)
        self.bcast_eta, self.bcast_lam = self.prior_eta, self.prior_lam

    # -------------------------------------------------------------- #
    def belief(self, t: float) -> tuple[float, float]:
        """Current belief (eta, lam): prior x product of live neighbour messages."""
        eta, lam = self.prior_eta, self.prior_lam
        for e, l, tt in self._in.values():
            if t - tt <= self.cfg.lost_after_s:
                eta += e
                lam += l
        return eta, lam

    def mu(self, t: float) -> float:
        eta, lam = self.belief(t)
        return eta / lam

    def decision(self, t: float) -> int:
        return x_to_decision(self.mu(t), self.cfg.n_decisions)

    # -------------------------------------------------------------- #
    def step(self, t: float, heard: list):
        """One beacon round. `heard` = [(beacon, bcast_eta, bcast_lam, is_witness)]
        for every neighbour beacon this vehicle physically received, with the
        sender's piggybacked belief + witness flag. Updates neighbour messages,
        then the broadcast."""
        cfg = self.cfg
        keys = {b.eid: b.eid for b, *_ in heard}
        if self._tracks is not None:
            keys = self._tracks.update(t, [b for b, *_ in heard])

        for b, s_eta, s_lam, s_wit in heard:
            key = keys[b.eid]
            prev = self._in.get(key)
            m_eta, m_lam = _through_smoothness(s_eta, s_lam, cfg.sigma_consensus)
            cap = cfg.cap_witness if s_wit else cfg.cap_hearsay
            if m_lam > cap:
                m_eta *= cap / m_lam
                m_lam = cap
            if cfg.robust_c is not None and m_lam > 1e-12:
                # Huber IRLS weight on the message's disagreement with our own
                # last belief: w = min(1, c/M). Outlier camps stop pulling.
                own_mu = self.bcast_eta / max(self.bcast_lam, 1e-12)
                M = abs(m_eta / m_lam - own_mu) * (m_lam ** 0.5)
                w = min(1.0, cfg.robust_c / max(M, 1e-12))
                m_eta *= w
                m_lam *= w
            if prev is not None:                       # damp against the old message
                g = cfg.damping
                m_eta = g * m_eta + (1 - g) * prev[0]
                m_lam = g * m_lam + (1 - g) * prev[1]
            self._in[key] = (m_eta, m_lam, t)

        # drop long-dead entries so the store can't grow without bound
        self._in = {k: v for k, v in self._in.items()
                    if t - v[2] <= 4 * cfg.lost_after_s}

        self.bcast_eta, self.bcast_lam = self.belief(t)
