"""Causal two-team estimates and stable labels for prototype refresh."""
from collections import deque
from dataclasses import dataclass, field
import math

import numpy as np


def align(previous, new):
    """Align (2,D) proposals to existing identities, keeping the old pair on drift."""
    old, proposed = np.asarray(previous, float), np.asarray(new, float)
    if old.ndim != 2 or old.shape[0] != 2 or old.shape != proposed.shape:
        raise ValueError("Expected two equally sized prototype pairs")
    separation = np.linalg.norm(old[0] - old[1])
    if not np.isfinite(old).all() or separation == 0:
        raise ValueError("Previous team prototypes must be finite and distinct")
    if not np.isfinite(proposed).all():
        return old.copy()
    costs = np.linalg.norm(old[:, None] - proposed[None, :], axis=2)
    if costs.trace() > costs[:, ::-1].trace():
        proposed = proposed[::-1]
    drift = np.linalg.norm(old - proposed, axis=1)
    span = np.linalg.norm(proposed[0] - proposed[1])
    if drift.max() >= .5 * separation or span < .5 * separation:
        return old.copy()
    return proposed.copy()


@dataclass
class _Track:
    time: float = -math.inf
    votes: deque = field(default_factory=deque)  # (presentation time, P(A), quality)
    estimate: float | None = None


class Temporal:
    """Independent bounded histories per temporary track within one clip."""
    METHODS = ("raw", "majority", "weighted", "bayes", "ema", "decay")

    def __init__(self, method="decay", *, gap_s=.6, window_s=1.2, half_life_s=.35):
        if method not in self.METHODS:
            raise ValueError("Unknown temporal method")
        if not all(math.isfinite(x) and x > 0 for x in (gap_s, window_s, half_life_s)):
            raise ValueError("Time constants must be positive and finite")
        self.method = method
        self.gap_s = gap_s
        self.window_s = window_s
        self.half_life_s = half_life_s
        self.tracks = {}

    def _estimate(self, votes):
        if self.method == "raw":
            return votes[-1][1]
        if self.method == "majority":
            return sum(p > .5 for _, p, _ in votes) / len(votes)
        if self.method == "bayes":
            # Independent observations under an equal prior. Cap log odds for
            # exact zeros and ones. Correlated frames can still overstate certainty.
            odds = 0.
            for _, p, q in votes:
                p = min(1-1e-6, max(1e-6, p))
                odds += q * math.log(p/(1-p))
            return 1 / (1 + math.exp(-max(-30., min(30., odds))))
        if self.method == "ema":
            last, estimate, quality = votes[0]
            estimate = .5 + quality*(estimate-.5)
            for t, p, q in votes:
                alpha = q*(1 - 2**((last-t)/self.half_life_s))
                estimate += alpha*(p-estimate)
                last = t
            return estimate
        total, weight = 0., 0.
        for t, p, q in votes:
            if self.method == "decay":
                q *= 2**((t-votes[-1][0])/self.half_life_s)
            total += q*(p-.5)
            weight += q
        # Below one effective observation, allocate unused mass to equal odds.
        return .5 + total/max(1., weight)

    def update(self, key, t, p_a, quality=1.):
        """Return (P(A) or None, reason). Missing evidence cannot extend a lock."""
        if not math.isfinite(t) or not 0 <= quality <= 1 or (p_a is not None and not 0 <= p_a <= 1):
            raise ValueError("Expected finite seconds and probabilities in [0,1]")
        state = self.tracks.setdefault(key, _Track())
        if t <= state.time:
            raise ValueError("Timestamps must increase within each track")
        state.time = t
        votes = state.votes
        expired = bool(votes and t-votes[-1][0] > self.gap_s+1e-9)
        if expired:
            votes.clear()
        while votes and t-votes[0][0] > self.window_s+1e-9:
            votes.popleft()
        if p_a is None or not quality or p_a == .5:
            if not votes or self.method == "raw":
                state.estimate = None
                return None, "expired" if expired else "no_evidence"
            fade = 2**((votes[-1][0]-t)/self.half_life_s)
            state.estimate = .5 + fade*(self._estimate(votes)-.5)
            return state.estimate, "decaying"
        if not votes:
            reason = "reacquired" if expired else "initial"
        elif state.estimate is not None and (p_a-.5)*(state.estimate-.5) < 0:
            reason = "contradiction"
        else:
            reason = "revalidated"
        votes.append((t, float(p_a), float(quality)))
        state.estimate = self._estimate(votes)
        return state.estimate, reason
