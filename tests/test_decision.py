import json
import unittest

from swarm_reason.decision import evaluate_table


class DecisionTests(unittest.TestCase):
    def setUp(self):
        self.table = dict(states=["high", "low"], prior=[0.4, 0.6],
                          actions={"launch": [180, -80], "decline": [0, 0]},
                          signals={"positive": [0.8, 0.2], "negative": [0.2, 0.8]}, fee=15)
        self.problem = "Gain 180 or lose 80. High demand 40 percent. Signal rates 80% and 20%. Fee 15."

    def test_joint_payoffs_charge_fee_in_all_outcomes(self):
        result = evaluate_table(json.dumps(self.table), self.problem)
        for part in ["positive → launch", "negative → decline", "net payoff 33",
                     "Break-even observation fee 24", "Best choice at the quoted fee: acquire"]:
            self.assertIn(part, result)

    def test_expensive_signal_changes_best_policy(self):
        self.table["fee"] = 30
        result = evaluate_table(json.dumps(self.table), self.problem + " New fee 30.")
        self.assertIn("net payoff 18", result)
        self.assertIn("Best choice at the quoted fee: launch", result)

    def test_named_state_maps_are_reordered_and_require_exact_labels(self):
        self.table["actions"]["launch"] = {"low": -80, "high": 180}
        self.table["signals"]["positive"] = {"low": 0.2, "high": 0.8}
        self.assertIn("net payoff 33", evaluate_table(json.dumps(self.table), self.problem))
        self.table["signals"]["positive"] = {"low": 0.2, "unknown": 0.8}
        self.assertIsNone(evaluate_table(json.dumps(self.table), self.problem))

    def test_rejects_invented_numbers_inconsistent_probabilities_and_invalid_json(self):
        self.assertIsNone(evaluate_table("null", self.problem))
        self.assertIsNone(evaluate_table("some prose", self.problem))
        self.table["actions"]["launch"][0] = 800
        self.assertIsNone(evaluate_table(json.dumps(self.table), self.problem))
        self.table["actions"]["launch"][0] = 180
        self.table["signals"]["positive"] = [0.2, 0.2]
        self.assertIsNone(evaluate_table(json.dumps(self.table), self.problem))
