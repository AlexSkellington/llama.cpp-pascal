import unittest

from ub_calibrate import gpu_key


class Calibration(unittest.TestCase):
    def test_repetitions_preserve_card_count(self):
        for n in (1, 2, 4):
            row = {"gpu_info": ", ".join(["Quadro P6000"] * n), "devices": "auto"}
            self.assertEqual(gpu_key([row] * 12), "+".join(["Quadro_P6000"] * n))

    def test_mixed_order(self):
        row = {"gpu_info": "Quadro P6000, Quadro P5000"}
        self.assertEqual(gpu_key([row]), "Quadro_P6000+Quadro_P5000")

    def test_explicit_subset(self):
        row = {"devices": "CUDA1", "gpu_info": "Quadro P5000, Quadro P6000"}
        with self.assertRaises(ValueError):
            gpu_key([row])
        self.assertEqual(gpu_key([row], "Quadro P6000"), "Quadro_P6000")

    def test_no_silent_wildcard(self):
        with self.assertRaises(ValueError):
            gpu_key([{}])
        self.assertEqual(gpu_key([{}], "*"), "*")

    def test_mixed_benchmarks(self):
        with self.assertRaises(ValueError):
            gpu_key([{"gpu_info": "Quadro P6000"}, {"gpu_info": "Quadro P6000, Quadro P6000"}])


if __name__ == "__main__":
    unittest.main()
