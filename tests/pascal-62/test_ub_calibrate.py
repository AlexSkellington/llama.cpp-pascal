import unittest

from ub_calibrate import gpu_key, merge_table, model_key, norm_model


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


class TableKeys(unittest.TestCase):
    def test_model_name_rule(self):
        self.assertEqual(norm_model("Qwen4 35B A3B"), "Qwen4_35B_A3B")
        self.assertEqual(norm_model("a|b\tc"), "a_b_c")
        self.assertEqual(model_key("/models/x.gguf", "Qwen3.8 27B"), "Qwen3.8_27B")

    def test_replaces_only_its_own_section(self):
        q4 = ["# Qwen4|P5000+P5000  model=q4.gguf", "Qwen4|P5000+P5000 4096 1920", "Qwen4|P5000+P5000 any 1024"]
        q38 = ["# Qwen3.8|P5000+P5000  model=q38.gguf", "Qwen3.8|P5000+P5000 any 1024"]
        table = merge_table([], "Qwen4|P5000+P5000", q4)
        table = merge_table(table, "Qwen3.8|P5000+P5000", q38)
        self.assertEqual(sorted(table), sorted(q4 + q38))
        q4b = ["# Qwen4|P5000+P5000  model=q4.gguf", "Qwen4|P5000+P5000 any 2048"]
        table = merge_table(table, "Qwen4|P5000+P5000", q4b)
        self.assertEqual(sorted(table), sorted(q4b + q38))

    def test_match_order(self):
        lines = ["* any 512", "*|P5000+P5000 any 768", "Qwen4|P5000 any 1024", "Qwen4|P5000+P5000 any 1920"]
        keys = [ln.split()[0] for ln in merge_table([], "x", lines)]
        self.assertEqual(keys, ["Qwen4|P5000+P5000", "Qwen4|P5000", "*|P5000+P5000", "*"])

    def test_old_sections_are_kept(self):
        # keys of the first format (GPUs only) are ignored by llama.cpp, but the calibrator does not delete them
        table = merge_table(["Quadro_P5000+Quadro_P5000 any 1024\n"], "Qwen4|Quadro_P5000+Quadro_P5000",
                            ["Qwen4|Quadro_P5000+Quadro_P5000 any 1920"])
        self.assertIn("Quadro_P5000+Quadro_P5000 any 1024", table)


if __name__ == "__main__":
    unittest.main()
