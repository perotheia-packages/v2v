"""Lift rotating ephemeral IDs into persistent tracks.

The estimator never sees true ids. As long as an EID persists it maps to a
stable track. When EIDs rotate, a newly-appeared EID is stitched to a
recently-lost track by continuity of the *global-frame velocity vector*
(heading+speed) -- the cue that survives rotation -- via a greedy nearest
assignment under a gating threshold. With rotation off this reduces to the
identity map.
"""
from __future__ import annotations

import numpy as np


def _vel(b):
    h = np.radians(b.heading_deg)
    return b.speed_mps * np.array([np.cos(h), np.sin(h)])


class TrackManager:
    def __init__(self, gate_vel: float = 6.0, lost_after_s: float = 3.0):
        self.gate_vel = float(gate_vel)     # max |dv| (m/s) to stitch
        self.lost_after_s = float(lost_after_s)
        self._eid_track: dict[str, int] = {}      # active EID -> track
        self._track_last: dict[int, tuple] = {}   # track -> (t, vel)
        self._next = 0

    def _new_track(self, t, vel):
        tr = self._next
        self._next += 1
        self._track_last[tr] = (t, vel)
        return tr

    def update(self, t: float, frame) -> dict:
        mapping: dict[str, int] = {}
        unknown = []
        for b in frame:
            tr = self._eid_track.get(b.eid)
            if tr is not None:
                mapping[b.eid] = tr
                self._track_last[tr] = (t, _vel(b))
            else:
                unknown.append(b)

        # candidate "lost" tracks: not seen this frame, but recently alive
        seen = set(mapping.values())
        lost = [(tr, v) for tr, (tt, v) in self._track_last.items()
                if tr not in seen and (t - tt) <= self.lost_after_s]

        # greedy velocity-continuity stitching of new EIDs to lost tracks
        for b in unknown:
            v = _vel(b)
            best, best_d = None, self.gate_vel
            for k, (tr, lv) in enumerate(lost):
                d = float(np.linalg.norm(v - lv))
                if d < best_d:
                    best, best_d = k, d
            if best is not None:
                tr = lost[best][0]
                del lost[best]
            else:
                tr = self._new_track(t, v)
            self._eid_track[b.eid] = tr
            self._track_last[tr] = (t, v)
            mapping[b.eid] = tr

        # retire EIDs that didn't appear (so a reused random EID can't collide)
        present_eids = {b.eid for b in frame}
        for eid in list(self._eid_track):
            if eid not in present_eids and eid not in mapping:
                # keep the track (for stitching) but drop the EID binding
                del self._eid_track[eid]
        return mapping
