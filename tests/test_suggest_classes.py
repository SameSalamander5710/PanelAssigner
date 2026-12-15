"""Limiting the suggestions to classes of fluorophores (the "only these classes" box of the WebUI).

A class is a pattern with `*` as a wildcard ("BV*", "cFluor*"); a pattern without `*` is a
start, so "BV" is "BV*". The pool is limited to the classes first, and the leave-out list
then removes from what is left, exactly as if the other fluorophores did not exist.
"""

import json
import os
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import Panel_optimized as P

ALIASES = P.load_fluorophore_aliases(str(ROOT / "constants" / "Fluorophore_Aliases.csv"))
NAMES = ["BV421", "BV605", "BUV395", "PE", "PE-Cy7", "FITC", "APC", "Alexa Fluor 700", "Qdot 605", "PerCP"]


def similarity(names, seed=7):
    """A random symmetric, strictly diagonally dominant matrix (so every set has a finite score)."""
    rng = np.random.default_rng(seed)
    n = len(names)
    values = rng.uniform(0.0, 0.9, size=(n, n))
    values = (values + values.T) / 2.0
    np.fill_diagonal(values, 0.0)
    values *= 0.9 / np.abs(values).sum(axis=1).max()
    return P.SimilarityMatrix(names, names, values + np.eye(n))


def only(sim, names, keep):
    idx = [i for i, name in enumerate(names) if name in keep]
    kept = [names[i] for i in idx]
    return P.SimilarityMatrix(kept, kept, sim.values[np.ix_(idx, idx)]), kept


def suggest(classes, exclude=None, panel=("APC",), n=1, sim=None):
    sim = sim or similarity(NAMES)
    return P.suggest_additions(
        sim, NAMES, None, list(panel), n, top_n=5, aliases=ALIASES, classes=classes, exclude=exclude,
    )


def picked(result):
    return {f for s in result["suggestions"] for f in s["fluors"]}


class ParseClassesTest(unittest.TestCase):
    def test_a_name_without_star_is_a_start(self):
        self.assertEqual(P.parse_classes("BV, cFluor\nPE*"), ["BV*", "cFluor*", "PE*"])

    def test_star_anywhere_is_kept_as_typed(self):
        self.assertEqual(P.parse_classes("*605, BV4*"), ["*605", "BV4*"])

    def test_repeats_count_once(self):
        self.assertEqual(P.parse_classes("BV, BV*; bv *\nBV"), ["BV*"])

    def test_empty(self):
        self.assertEqual(P.parse_classes(""), [])
        self.assertEqual(P.parse_classes(None), [])
        self.assertEqual(P.parse_classes(" , ;\n"), [])


class RestrictTest(unittest.TestCase):
    def kept(self, pattern):
        kept, info = P._restrict_to_classes(NAMES, P.parse_classes(pattern), ALIASES)
        self.assertEqual([e["kept"] for e in info], [len(e["names"]) for e in info])
        return kept

    def test_start_of_a_name(self):
        self.assertEqual(self.kept("BV"), ["BV421", "BV605"])
        self.assertEqual(self.kept("Qdot"), ["Qdot 605"])

    def test_keeps_the_order_of_the_candidates(self):
        self.assertEqual(self.kept("Qdot, BV"), ["BV421", "BV605", "Qdot 605"])

    def test_alias_spellings(self):
        self.assertEqual(self.kept("Brilliant Violet"), ["BV421", "BV605"])
        self.assertEqual(self.kept("AF"), ["Alexa Fluor 700"])

    def test_wildcard_in_front(self):
        self.assertEqual(self.kept("*605"), ["BV605", "Qdot 605"])

    def test_a_class_can_match_nothing(self):
        kept, info = P._restrict_to_classes(NAMES, ["Nonsense*", "BV*"], ALIASES)
        self.assertEqual([(e["pattern"], e["kept"]) for e in info], [("Nonsense*", 0), ("BV*", 2)])
        self.assertEqual(kept, ["BV421", "BV605"])


class SuggestWithClassesTest(unittest.TestCase):
    def test_no_classes_change_nothing(self):
        plain = P.suggest_additions(similarity(NAMES), NAMES, None, ["APC"], 2, top_n=5, aliases=ALIASES)
        same = suggest([], n=2)
        self.assertEqual(plain["suggestions"], same["suggestions"])
        self.assertEqual(same["restricted"], [])

    def test_only_the_classes_are_suggested(self):
        got = suggest(["BV*", "Qdot"], n=2)
        self.assertTrue(picked(got) <= {"BV421", "BV605", "Qdot 605"})
        self.assertEqual(got["candidates"], 3)
        self.assertEqual([(e["pattern"], e["names"]) for e in got["restricted"]],
                         [("BV*", ["BV421", "BV605"]), ("Qdot*", ["Qdot 605"])])

    def test_equals_a_reference_with_only_those_fluorophores(self):
        sim = similarity(NAMES)
        keep = {"BV421", "BV605", "BUV395", "APC"}  # the panel stays in the reference
        reduced, names = only(sim, NAMES, keep)
        expected = P.suggest_additions(reduced, names, None, ["APC"], 2, top_n=5, aliases=ALIASES)
        got = suggest(["BV", "BUV"], n=2, sim=sim)
        self.assertEqual(
            [(s["fluors"], round(s["matrix_complexity"], 9)) for s in got["suggestions"]],
            [(s["fluors"], round(s["matrix_complexity"], 9)) for s in expected["suggestions"]],
        )
        self.assertEqual(got["combinations"], expected["combinations"])

    def test_the_classes_come_first_and_the_leave_out_list_removes_from_them(self):
        got = suggest(["BV"], exclude=["BV605"])
        self.assertEqual(picked(got), {"BV421"})
        self.assertEqual(got["candidates"], 1)
        # a leave-out entry outside the classes has nothing left to remove
        other = suggest(["BV"], exclude=["FITC"])
        self.assertEqual([(e["pattern"], e["removed"]) for e in other["excluded"]], [("FITC", 0)])
        self.assertEqual(other["candidates"], 2)

    def test_the_panel_is_never_limited(self):
        sim = similarity(NAMES)
        panel = ["BV421", "APC"]
        plain = P.suggest_additions(sim, NAMES, None, panel, 1, top_n=5, aliases=ALIASES)
        got = P.suggest_additions(sim, NAMES, None, panel, 1, top_n=5, aliases=ALIASES, classes=["BUV"])
        self.assertEqual(plain["base_complexity"], got["base_complexity"])
        self.assertEqual(picked(got), {"BUV395"})

    def test_too_few_left(self):
        with self.assertRaisesRegex(ValueError, "Only 0 suitable fluorophores are left in the chosen classes"):
            suggest(["Nonsense"])
        with self.assertRaisesRegex(ValueError, "in the chosen classes after leaving out the excluded"):
            suggest(["BV"], exclude=["BV*"])
        with self.assertRaisesRegex(ValueError, "Only 2 suitable"):
            suggest(["BV"], n=3)

    def test_pool_count_follows_the_classes(self):
        args = (similarity(NAMES), NAMES, None, ["APC"])
        self.assertEqual(P.eligible_fluorophore_count(*args, aliases=ALIASES, classes=["BV"]), 2)
        self.assertEqual(P.eligible_fluorophore_count(*args, aliases=ALIASES, classes=["BV"], exclude=["BV605"]), 1)


class WorkerSuggestClassesTest(unittest.TestCase):
    """worker.suggest: the text of both boxes goes in, what was applied comes back."""

    @classmethod
    def setUpClass(cls):
        cwd = os.getcwd()
        os.chdir(ROOT)  # worker.py reads ./constants at import time
        try:
            import worker
        finally:
            os.chdir(cwd)
        cls.worker = worker
        cls.panel = ["BUV395", "BV650", "BUV805", "PE-Cy7", "FITC", "PE", "APC-Fire 750"]

    def setUp(self):
        self.worker.STATE["panel_labels"] = [self.panel]
        self.worker.STATE["metric"] = "a_optimality"

    def run_suggest(self, exclude="", classes=""):
        return json.loads(self.worker.suggest(1, 2, exclude, classes))

    def test_no_classes(self):
        result = self.run_suggest()
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["classes"], [])
        self.assertEqual(result["restricted"], [])

    def test_classes_limit_the_suggestions(self):
        free = self.run_suggest()
        result = self.run_suggest(classes="BV, Brilliant Violet*\nnonsense")
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["classes"], ["BV*", "Brilliant Violet*", "nonsense*"])
        self.assertTrue(all(f.startswith("BV") for s in result["suggestions"] for f in s["fluors"]))
        kept = {e["pattern"]: e for e in result["restricted"]}
        self.assertGreater(kept["BV*"]["kept"], 0)
        self.assertEqual(kept["nonsense*"]["kept"], 0)
        self.assertLess(result["candidates"], free["candidates"])

    def test_leave_out_list_removes_from_the_classes(self):
        result = self.run_suggest(exclude="BV6*", classes="BV")
        self.assertTrue(result["ok"], result)
        self.assertFalse([f for s in result["suggestions"] for f in s["fluors"] if f.startswith("BV6")])
        removed = {e["pattern"]: e for e in result["excluded"]}
        self.assertGreater(removed["BV6*"]["removed"], 0)
        self.assertTrue(all(n.startswith("BV6") for n in removed["BV6*"]["names"]))

    def test_error_when_the_classes_match_nothing(self):
        result = self.run_suggest(classes="Nonsense")
        self.assertFalse(result["ok"])
        self.assertIn("chosen classes", result["error"])


if __name__ == "__main__":
    unittest.main()
