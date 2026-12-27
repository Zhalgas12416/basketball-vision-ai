import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluation.coco_role_replay import game_name, load_references
from scripts.team_run import dump


class CocoRoleReplayTest(unittest.TestCase):
    def test_player_actions_are_players_and_ball_is_excluded(self):
        dataset = {
            "categories": [{"id": 4, "name": "player-jump-shot"},
                           {"id": 9, "name": "referee"},
                           {"id": 1, "name": "ball"}],
            "images": [{"id": 3, "width": 100, "height": 80}],
            "annotations": [{"category_id": role, "image_id": 3, "bbox": [90, 50, 20, 40]}
                            for role in (4, 9, 1)],
        }
        with TemporaryDirectory() as directory:
            path = Path(directory) / "test.json"
            dump(path, dataset)
            _, refs = load_references(path)
        self.assertEqual(refs[3], [{"role": "player", "box": [90, 50, 100, 80]},
                                  {"role": "referee", "box": [90, 50, 100, 80]}])

    def test_preserves_game_boundary_across_quarters(self):
        self.assertEqual(game_name("boston-new-york-game-4-q2-0100.jpg"), "boston-new-york-game-4")
        with self.assertRaisesRegex(ValueError, "Source game"):
            game_name("unidentified.jpg")
