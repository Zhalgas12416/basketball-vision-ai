"""Temporal recovery, routing decisions and player-level evaluation."""
from types import SimpleNamespace
import unittest

from configs import config
from identification.jersey_router import Evidence, Policy, interruptions, route
from scripts.score_jersey_routing import bootstrap, frontier


class RoutingTests(unittest.TestCase):
    def test_incorrect_confirmation_can_be_replaced(self):
        state = Evidence()
        state.observe(1, 0, "10", "fixed")
        state.observe(2, .2, "10", "fixed")
        self.assertEqual(state.check(.3, False, "fixed"), "early_stop")
        self.assertEqual(state.observe(3, .3, "4", "fixed"), "conflict_reopen")
        self.assertIsNone(state.confirmed)
        self.assertEqual(state.observe(4, .5, "4", "fixed"), "confirmed")
        self.assertEqual(state.confirmed, "4")
        self.assertEqual(state.start, 3)

    def test_timeout_gap_and_occlusion(self):
        for cause in ("gap", "occlusion", "expired"):
            state = Evidence()
            state.observe(0, 0., "4", "adaptive")
            state.observe(1, .2, "4", "adaptive")
            self.assertEqual(state.check(.3, False, "adaptive"), "early_stop")
            if cause == "expired":
                state.check(.7, False, "adaptive")
            now = dict(occlusion=.4, expired=1.01, gap=1.5)[cause]
            self.assertEqual(state.check(now, cause == "occlusion", "adaptive"), cause)
            self.assertIsNone(state.confirmed)
            self.assertEqual(state.check(now+.1, False, "adaptive"), "acquire")
            self.assertEqual(state.observe(5, now+.1, "11", "adaptive"), "conflict_reopen")

    def test_adaptive_period_is_bounded(self):
        state = Evidence()
        for i in range(6):
            state.observe(i, i*.2, "4", "adaptive")
        self.assertEqual(state.check(2., False, "adaptive"), "early_stop")
        state.check(2.4, False, "adaptive")
        self.assertEqual(state.check(1.+config.JERSEY_RECHECK_MAX_S, False, "adaptive"),
                         "expired")

    def test_intervening_overlap_and_new_fragment(self):
        def row(fid, tid):
            return SimpleNamespace(frame_id=fid, timestamp_s=fid*.2, temp_track_id=tid,
                                   bbox_xyxy=(0, 0, 50, 100))
        parts = {0: [row(i, "a") for i in range(5)], 1: [row(2, "other")],
                 2: [row(5, "a")]}
        crops = {(i, "a"): (None, 100, [("4", 2, None)]) for i in (0, 1, 3, 4, 5)}
        flags = interruptions(parts, crops)
        self.assertEqual(flags, {(3, "a")})
        log, _, _ = route(parts, dict.fromkeys(parts, "A"), crops, Policy(temporal="adaptive"),
                          features=dict.fromkeys(crops, (None, None, None, 15)),
                          cached=dict.fromkeys(crops, "4"), occlusions=flags)
        self.assertEqual(log[3, "a"]["check"], "occlusion")
        self.assertEqual(log[5, "a"]["action"], "fallback")
        self.assertTrue(log[5, "a"]["new_segment"])
        self.assertIsNone(log[5, "a"]["confirmed"])

    def test_frontier_and_bootstrap(self):
        runs = {"slow": dict(s=4, correct=6), "fast": dict(s=2, correct=6),
                "cheap": dict(s=1, correct=3)}
        self.assertEqual(frontier(runs, "s"), ["fast", "cheap"])
        self.assertEqual(bootstrap({"a": (1, 1), "b": (4, 4)}), [1., 1.])

    def test_conflict_replaces_wrong_prefix_without_relabelling_it(self):
        rows = [SimpleNamespace(frame_id=i, timestamp_s=i*.2, temp_track_id="a")
                for i in range(6)]
        crops = {(i, "a"): (None, 100, [("10", 1, None), ("4", 2, None)])
                 for i in range(6)}
        features = dict.fromkeys(crops, (None, None, None, 15))
        features[3, "a"] = ("4", .97, .3, 15)
        cached = {k: "10" if k[0] < 2 else "4" for k in crops}
        log, mapping, _ = route({0: rows}, {0: "A"}, crops, Policy(temporal="adaptive"),
                                features=features, cached=cached)
        self.assertEqual(log[2, "a"]["action"], "skip_confirmed")
        self.assertEqual(log[3, "a"]["event"], "conflict_reopen")
        self.assertEqual(log[4, "a"]["action"], "fallback")
        self.assertEqual(mapping, {(i, "a"): "A#4" for i in range(3, 6)})

    def test_rank_preserves_template_hits_and_uses_no_future_votes(self):
        rows = [SimpleNamespace(frame_id=i, timestamp_s=i*.2, temp_track_id="a")
                for i in range(4)]
        crops = {(i, "a"): (None, 100, [("4", 2, None)]) for i in range(4)}
        features = {k: (None, None, None, 10+k[0]) for k in crops}
        features[0, "a"] = ("4", .97, .3, 1.)
        log, _, _ = route({0: rows}, {0: "A"}, crops, Policy(top=1),
                          features=features, cached={(3, "a"): "4"})
        self.assertEqual(log[0, "a"]["answer"], "4")
        self.assertIsNone(log[1, "a"]["confirmed"])
        self.assertEqual(log[2, "a"]["action"], "skip_rank")
        self.assertEqual(log[3, "a"]["confirmed"], "4")
