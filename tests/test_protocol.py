"""Small, fully synthetic tests. No weights, dataset labels or GPU are needed."""

import unittest

from vesl.benchmarks import VH_CATEGORIES, frame_ids
from vesl.decision import canonical_states, decide, orders_for, reference, replay, top_two
from vesl.prompts import bind_propositions, pair_prompt
from vesl.score import evaluate, metrics


def comparison(challenger, scores, orders=((0, 1), (1, 0))):
    return dict(
        challenger=challenger,
        orders=orders,
        displayed_state_logits=scores,
        canonical_states=canonical_states(scores, orders),
    )


class DecisionTest(unittest.TestCase):
    def test_order_is_over_pair_positions_not_global_indices(self):
        displayed = [[5, 1, 2], [1, 5, 2]]
        alt = comparison(2, displayed, ((1, 0), (0, 1)))
        other = comparison(0, displayed)
        self.assertEqual(decide(1, 3, [alt, other])["prediction"], 2)
        self.assertEqual(decide(1, 3, [other, alt])["prediction"], 2)

    def test_abstain_disagreement_tie_or_multiple_winners(self):
        win = [[0, 2, 1], [2, 0, 1]]
        for first in ([0, 2, 3], [3, 2, 1], [2, 2, 0], [0, 2, 2]):
            check = comparison(1, [first, win[1]])
            self.assertEqual(decide(0, 2, [check])["prediction"], 0)
        checks = [comparison(i, win) for i in (0, 2)]
        self.assertEqual(decide(1, 3, checks)["prediction"], 1)
        with self.assertRaises(ValueError):
            decide(1, 3, checks[:1])
        with self.assertRaises(ValueError):
            canonical_states(win, ((1, 0), (1, 0)))

    def test_reference_recovers_at_exact_threshold(self):
        orders = [[0, 1], [1, 0]]
        logits = [[0, 0, 4], [0, 0, 3]]
        high = [0.3, 0.47, 0.23]
        low = [0.3, 0.46, 0.24]
        self.assertEqual(reference([1, 4, 3], logits, orders, [high, high]), 2)
        self.assertEqual(reference([1, 4, 3], logits, orders, [high, low]), 1)
        self.assertEqual(reference([1, 4, 3], [[0, 3, 1], [3, 0, 1]], orders, [low, low]), 2)
        self.assertEqual(top_two([2.0, 2.0, 1.0]), [0, 1])

    def test_missing_record_keeps_reference_not_native(self):
        uid = "demo:1"
        row = dict(
            uid=uid,
            native_logits=[4, 3],
            native=0,
            a0=1,
            available=False,
            checks=[],
            stage1=dict(logits=[[1, 1, 3], [1, 1, 3]], utility=[[0.2, 0.6, 0.2]] * 2),
        )
        self.assertEqual(replay(row), 1)
        row["a0"] = 0
        with self.assertRaises(ValueError):
            replay(row)

    def test_binding_does_not_relabel_unknown(self):
        row = dict(
            question="Which action?",
            choices=["turn left", "turn right", "neither action A nor B happened"],
        )
        bound, _ = bind_propositions(row)
        self.assertIn("turn left", bound["choices"][2])
        self.assertIn("turn right", bound["choices"][2])
        self.assertEqual(row["choices"][2], "neither action A nor B happened")
        prompt = pair_prompt(bound, (1, 2), (1, 0))
        self.assertIn("Candidate A: Neither", prompt)
        self.assertIn("or U if", prompt)
        self.assertEqual(orders_for("demo")[0], orders_for("demo")[1][::-1])


class BenchmarkTest(unittest.TestCase):
    def test_sampling_clocks(self):
        self.assertEqual(frame_ids(100, "VidHal")[:5], [1, 4, 7, 10, 13])
        self.assertEqual(frame_ids(100, "VH")[:5], [1, 4, 7, 10, 14])
        self.assertEqual(frame_ids(23, "MH-P"), list(range(23)))
        self.assertEqual(len(frame_ids(23, "VH")), 32)

    def test_macro_vs_micro_and_pair_units(self):
        gold, pred = {}, {}

        def add(task, unit, index, target, guess, category=None):
            uid = (task, category, unit, index)
            gold[uid] = dict(task=task, unit=unit, category=category, gold=target)
            pred[uid] = guess

        add("VidHal", "one", 0, 1, 1)
        for i in range(3):
            add("MH-C", i, 0, i, i)
        add("MH-P", "pair", 0, 0, 0)
        add("MH-P", "pair", 1, 0, 1)
        for i, category in enumerate(VH_CATEGORIES):
            for unit in range(1 if i else 3):
                add("VH", unit, 0, 0, 0, category)
                add("VH", unit, 1, 0, int(i == 0), category)
        result = metrics(pred, gold)
        self.assertEqual(result["VH"], 0.8)
        self.assertEqual(result["MH-P"], 0.0)
        self.assertEqual(result["MH-C_macro_F1"], 1.0)
        pred.popitem()
        with self.assertRaises(ValueError):
            metrics(pred, gold)
        gold.popitem()
        with self.assertRaisesRegex(ValueError, "Incomplete unit"):
            metrics(pred, gold)

    def test_duplicate_id(self):
        row = dict(uid="duplicate", native=0, a0=0, prediction=1)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            evaluate([row, row], {"duplicate": {}})


if __name__ == "__main__":
    unittest.main()
