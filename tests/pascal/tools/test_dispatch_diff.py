"""Exercise the trace comparator with direct and router-prefixed CUDA records."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


def node(name="A (view)", action="view", ev=0):
    return (f"DT dev=0 ev={ev} i=0 op=VIEW name={name} act={action} n=0 "
            "type=f32 ne=1,1,1,1 off=0 al=128 inpl=1\n")


class DispatchDiff(unittest.TestCase):
    def compare(self, a, b, expected):
        with tempfile.TemporaryDirectory() as d:
            paths = [Path(d) / name for name in ("a", "b")]
            for path, text in zip(paths, [a, b]):
                path.write_text(text)
            cmd = [sys.executable, str(Path(__file__).with_name("dispatch_diff.py")), *paths]
            result = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(result.returncode, expected, result.stdout + result.stderr)

    def test_router(self):
        self.compare(node(), "[321] 0.0 " + node(), 0)
        self.compare(node(), node(action="run"), 1)

    def test_missing_node(self):
        self.compare(node("x"), node("x") + node("ple_embd"), 1)

    def test_missing_graph(self):
        self.compare(node(), node(ev=1), 1)

    def test_all_reduce(self):
        self.compare(node() + "[123] DT-AR path=fp32\n", node() + "[123] DT-AR path=int8\n", 1)

    def test_missing_trace(self):
        self.compare("no trace\n", node(), 2)


if __name__ == "__main__":
    unittest.main()
