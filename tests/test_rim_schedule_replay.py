import unittest

from evaluation.rim_schedule_replay import schedule, uniform


class RimScheduleReplayTests(unittest.TestCase):
    def test_seed_expansion_is_bounded_and_does_not_recurse(self):
        eligible = set(range(13)) - {1, 8}
        self.assertEqual(schedule(eligible, {0, 2, 5, 8, 10}, 4, 0, 2), {0, 2, 4, 12})
        with self.assertRaisesRegex(ValueError, "stride"):
            schedule(eligible, {0}, 0, 0, 2)

    def test_uniform_replay_spends_the_exact_paired_budget(self):
        eligible = {3, 4, 7, 9, 12, 15, 18}
        for phase in range(4):
            selected = uniform(eligible, 5, phase, 4)
            self.assertEqual(len(selected), 5)
            self.assertTrue(selected <= eligible)
            self.assertEqual(uniform(eligible, 0, phase, 4), set())
