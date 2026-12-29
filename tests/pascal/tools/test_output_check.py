"""The comparisons of scripts/pascal/output_check.py, without a model."""
import importlib
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts" / "pascal"))
ab_bench = importlib.import_module("ab_bench")
oc = importlib.import_module("output_check")


def word(i, text, logprob=-0.5, second=-1.5):
    return oc.Word(i, text, logprob, [(i, text, logprob), (99, " other", second)])


def row(kind="a", depth=8192, no=0, want=5, top=5, kld=0.0, bits="00"):
    return oc.Row(kind, depth, no, want, top, "x", "y", -0.25, kld, bits)


class Words(unittest.TestCase):
    old = [word(1, "The"), word(2, " mill"), word(3, " was")]

    def test_same(self):
        self.assertIsNone(oc.first_difference(self.old, list(self.old)))

    def test_other_word_is_named(self):
        new = [self.old[0], word(7, " house"), word(3, " was")]
        i = oc.first_difference(self.old, new)
        self.assertEqual(i, 1)
        text = oc.describe(self.old, new, 1)
        for part in ("word 2 of 3", '" mill"', '" house"', "part at word 2"):
            self.assertIn(part, text)

    def test_last_bit_of_a_word_behind(self):
        new = [self.old[0], self.old[1], word(3, " was", second=-1.5000001)]
        self.assertEqual(oc.first_difference(self.old, new), 2)
        text = oc.describe(self.old, new, 2)
        self.assertIn("only probabilities differ", text)
        self.assertIn('" other"', text)

    def test_length(self):
        self.assertEqual(oc.first_difference(self.old, self.old[:2]), 2)
        self.assertIn("ends here", oc.describe(self.old, self.old[:2], 2))


class Long(unittest.TestCase):
    def test_bits(self):
        a = [row(no=0), row(no=1)]
        self.assertEqual(oc.row_difference(a, list(a)), "")
        self.assertEqual(oc.row_difference(a, a[:1]), "")  # a run that ended earlier
        self.assertIn("depth 8192, own answer, word 2", oc.row_difference(a, [a[0], row(no=1, bits="01")]))
        self.assertIn("scored different words", oc.row_difference(a, [a[0], row(no=1, want=6)]))

    def test_unfinished_line(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "rows.tsv"
            line = "a\t8192\t0\t5\t5\t41\t-\t-0.25\t-\t00\n"
            p.write_text(line + line[:9])
            rows = oc.read_rows(str(p))
        self.assertEqual([(r.want_text, r.top_text, r.kld) for r in rows], [("A", "", None)])

    def test_spec(self):
        argv = ["-ctk", "iq4_nl", "--cache-type-v=q8_0"]
        self.assertEqual(oc.read_spec("a:args", argv)[1:], ("a", "iq4_nl", "q8_0", 0))
        self.assertEqual(oc.read_spec("args", [])[1:], ("b", "f16", "f16", 0))
        self.assertEqual(oc.read_spec("f16/q8_0@8192", argv)[1:], ("b", "f16", "q8_0", 8192))
        self.assertRaises(ab_bench.Stop, oc.read_spec, "c:f16/f16", argv)

    def judge(self, got, max_kld=None):
        with tempfile.TemporaryDirectory() as d:
            check = oc.Check({**ab_bench.DEFAULTS, "gpus": "none"}, d, True, False)
            check.judge({"name": "m", "output": {"long": {"ctx": 9000, "max_kld": max_kld}}}, got)
        return check

    def test_hidden_numbers(self):
        ref, run = oc.Spec("B f16/f16", "b", "f16", "f16", 0), oc.Spec("B q4_0/q4_0", "b", "q4_0", "q4_0", 0)
        good = [row(), row("q", 0), row("q", 1, 0), row("q", 1, 1)]
        self.assertEqual(self.judge([(ref, good), (run, good)]).bad, [])
        lost = self.judge([(ref, good), (run, good[:3] + [row("q", 1, 1, top=6)])])
        self.assertIn("misses hidden numbers that B f16/f16 finds: 2", lost.bad[0])
        self.assertIn("1 of 2, missed no. 2", "\n".join(lost.lines))

    def test_kld_limit(self):
        ref, run = oc.Spec("B f16/f16", "b", "f16", "f16", 0), oc.Spec("B q4_0/q4_0", "b", "q4_0", "q4_0", 0)
        got = [(ref, [row(kld=None)]), (run, [row(kld=0.3)])]
        self.assertEqual(self.judge(got).bad, [])
        self.assertIn("the limit is 0.1", self.judge(got, 0.1).bad[0])


if __name__ == "__main__":
    unittest.main()
