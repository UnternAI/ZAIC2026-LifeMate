import copy
import importlib
import importlib.util
import unittest


class DependencyTests(unittest.TestCase):


    def test_many_independent_calls_do_not_count_as_a_chain(self):
        turns = [turn(i, {}, [{"id": f"r{i}"}]) for i in range(8)]
        report = self.report(turns)
        self.assertFalse(report["passed"])
        self.assertEqual(report["max_chain_nodes"], 1)
        self.assertEqual(report["edges"], [])
        self.assertEqual(report["reasons"], ["insufficient_dependency_chain:1<3"])


    def test_known_history_ids_never_generate_edges(self):
        report = self.report(restaurant_chain(), initial_known_ids={"restaurant-a", "dish-a"})
        self.assertEqual(report["edges"], [])
        self.assertEqual(report["max_chain_nodes"], 1)
        self.assertFalse(report["passed"])


    def test_no_tool_turns_have_zero_chain_nodes(self):
        report = self.report([{"turn_id": 0, "tool_calls": [], "tool_results": []}])
        self.assertEqual(report["max_chain_nodes"], 0)
        self.assertEqual(report["decision_turns"], [])
        self.assertFalse(report["passed"])

    def test_two_node_minimum_can_be_selected(self):
        report = self.report(restaurant_chain()[:2], min_chain_nodes=2)
        self.assertTrue(report["passed"])
        self.assertEqual(report["max_chain_nodes"], 2)

    def test_invalid_minimum_does_not_silently_relax_gate(self):
        for value in [0, 1, True, 2.5]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.report([], min_chain_nodes=value)

    def test_missing_results_fail_closed(self):
        turns = restaurant_chain()
        del turns[1]["tool_results"]
        report = self.report(turns)
        self.assertFalse(report["passed"])
        self.assertIn("turns[1]:tool_results_invalid", report["reasons"])


    def test_duplicate_turn_ids_fail_closed(self):
        turns = restaurant_chain()
        turns[1]["turn_id"] = "list"
        report = self.report(turns)
        self.assertFalse(report["passed"])
        self.assertIn("turns[1]:turn_id_duplicate", report["reasons"])

    def test_report_does_not_mutate_turns_or_known_ids(self):
        turns = restaurant_chain()
        known = {"unrelated"}
        before = copy.deepcopy(turns)
        self.report(turns, initial_known_ids=known)
        self.assertEqual(turns, before)
        self.assertEqual(known, {"unrelated"})


if __name__ == "__main__":
    unittest.main()
