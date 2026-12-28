"""CPU-only checks for source supervision, projections and local evidence."""

from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn

from vesl import evidence, grounding, lora, offsets, regions, tracking, train, views


class VerifierTest(unittest.TestCase):
    def test_loss_order_and_detached_target(self):
        ids = torch.tensor([1, 3, 4])
        order = torch.tensor([0, 3, 2, 1, 4])
        for state in range(3):
            x = torch.tensor([-1.0, 2.0, 0.0, 1.0, 0.5], requires_grad=True)
            y = x[order].detach().requires_grad_()
            direct = train.state_loss(x, [0, 1], state, ids)[0]
            swapped = train.state_loss(y, [1, 0], state, ids)[0]
            torch.testing.assert_close(direct, swapped)
            direct.backward()
            swapped.backward()
            torch.testing.assert_close(x.grad, y.grad[order])
        teacher = torch.tensor([0.0, 1.0, 3.0], requires_grad=True)
        student = torch.tensor([1.0, 3.0, 0.0], requires_grad=True)
        train.stop_gradient_symmetric_kl(teacher, student).backward()
        self.assertIsNone(teacher.grad)
        self.assertGreater(student.grad.norm().item(), 0)

    def test_lora_scope(self):
        layer = lora.LoRA(nn.Linear(3, 2, bias=False))
        x = torch.ones(1, 3)
        native = layer.base(x)
        torch.testing.assert_close(layer(x), native)
        with torch.no_grad():
            layer.a.weight.fill_(0.25)
            layer.b.weight.fill_(0.25)
        self.assertFalse(layer.base.weight.requires_grad)
        self.assertFalse(torch.equal(layer(x), native))
        with lora.enabled(layer, False):
            torch.testing.assert_close(layer(x), native)
            with lora.enabled(layer, True):
                self.assertFalse(torch.equal(layer(x), native))
            torch.testing.assert_close(layer(x), native)
        self.assertTrue(layer.enabled)

    def test_scoped_offset_only_changes_last_position(self):
        proj = nn.Linear(4, 4, bias=False)
        with torch.no_grad():
            proj.weight.copy_(torch.eye(4))
        layer = SimpleNamespace(self_attn=SimpleNamespace(o_proj=proj))
        cfg = SimpleNamespace(
            num_attention_heads=2,
            head_dim=2,
            num_hidden_layers=1,
            layer_types=["full_attention"],
            hidden_size=4,
        )
        model = SimpleNamespace(
            config=SimpleNamespace(text_config=cfg),
            model=SimpleNamespace(language_model=SimpleNamespace(layers=[layer])),
        )
        entry = dict(layer=0, head=1, direction=[1.0, 0.0], scale=0.5)
        x = torch.zeros(1, 2, 4)
        with offsets.inject(model, [entry], 8.0) as receipt:
            out = proj(x)
        expected = torch.zeros_like(x)
        expected[0, 1, 2] = 4.0
        torch.testing.assert_close(out, expected)
        self.assertEqual(receipt["changed_heads"], 1)
        torch.testing.assert_close(proj(x), torch.zeros_like(x))

    def test_source_deletion_and_mismatch(self):
        media = {"clip": {"total_frames": 120, "fps": 10.0, "duration": 12.0}}
        indices = views.outside_evidence_frames(
            {"video": "clip", "evidence_seconds": [[2, 4]]}, media
        )
        self.assertEqual(len(set(indices)), 32)
        self.assertTrue(all(i < 15 or i > 45 for i in indices))
        rows = [
            dict(
                uid=str(i),
                source_uid=str(i),
                dataset="STAR",
                structure="binary_claim",
                isolation_group=i // 2,
                video=str(i // 2),
            )
            for i in range(4)
        ]
        for row in views.mismatched_rows(rows, 4, "demo"):
            self.assertNotEqual(row["isolation_group"], row["query_isolation_group"])
            self.assertEqual(row["state"], 2)


class ObservationTest(unittest.TestCase):
    def test_unmeasurable_disallows_any_entity(self):
        prefix = '{"measure":"not_measurable","entities":[ '
        parser = grounding.parser()
        for char in prefix:
            self.assertIn(char, parser.get_allowed_characters())
            parser = parser.add_character(char)
        self.assertNotIn("{", parser.get_allowed_characters())
        self.assertTrue(grounding.conforms(prefix + "]}"))
        entity = '{"name":"visible region","bbox":[10,100,300,350]}'
        self.assertFalse(grounding.conforms(prefix + entity + "]}"))
        self.assertTrue(
            grounding.conforms('{"measure":"screen_trajectory","entities":[' + entity + "]}")
        )

    def test_grounding_and_boundaries(self):
        self.assertTrue(grounding.conforms('{"measure":"not_measurable","entities":[]}'))
        self.assertFalse(grounding.conforms('{"measure":"screen_trajectory","entities":[]}'))
        self.assertEqual(tracking.window_ids(300, 150, 60.0), list(range(86, 215)))
        self.assertEqual(tracking.window_ids(40, 1, 10.0), list(range(22)))
        image = np.arange(600, dtype=np.uint8).reshape(10, 20, 3)
        patch, box = regions.crop(image, [110, 250, 555, 901])
        self.assertEqual(box, [2, 2, 12, 10])
        np.testing.assert_array_equal(patch, image[2:10, 2:12])

    def test_independent_observation_excludes_planner_name(self):
        record = {"usable": True, "entities": [{"name_proposed_by_planner": "guess"}]}
        observed = {"visible_content": "unidentified", "clarity": "ambiguous"}
        bound = evidence.neutralize(record, [observed], {"includes_video_start": False})
        self.assertNotIn("name_proposed_by_planner", bound["entities"][0])
        self.assertEqual(bound["entities"][0]["independent_region_observation"], observed)
        self.assertIn("name_proposed_by_planner", record["entities"][0])

    def test_no_motion_across_gaps(self):
        edges = [
            dict(
                slots=[i, i + 1],
                time_seconds=[float(i), float(i + 1)],
                background_compensated_dx_dy=[delta, 0.0],
            )
            for i, delta in [(1, 0.1), (2, -0.1), (5, 1.0)]
        ]
        profile = evidence.trajectory_profile(edges)
        self.assertEqual(profile["all_supported_runs"], 2)
        self.assertEqual(profile["net_dx_dy"], [0.0, 0.0])
        self.assertEqual(profile["absolute_travel_xy"], [0.2, 0.0])
        self.assertEqual(profile["run_time_seconds"], [1.0, 3.0])


if __name__ == "__main__":
    unittest.main()
