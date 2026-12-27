import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from monocr import mlx_reader
from monocr.data import EOS_ID
from monocr.model import generate, is_oom, repeats

CFG = {"model": {"base": "b", "revision": "r"}}


class Choice(unittest.TestCase):
    def test_engine(self):
        for installed in (True, False):
            with mock.patch.object(mlx_reader, "available", return_value=installed):
                self.assertEqual(mlx_reader.chosen({}), installed)
                self.assertFalse(mlx_reader.chosen({"read": {"engine": "torch"}}))
        with mock.patch.object(mlx_reader, "available", return_value=False), self.assertRaises(SystemExit):
            mlx_reader.chosen({"read": {"engine": "mlx"}})
        with self.assertRaises(SystemExit):
            mlx_reader.chosen({"read": {"engine": "fast"}})

    def test_signature_follows_the_adapter(self):
        with tempfile.TemporaryDirectory() as folder:
            a = Path(folder)
            (a / "adapter_config.json").write_text("{}")
            (a / "adapter_model.safetensors").write_bytes(b"1")
            one = mlx_reader.signature(CFG, a, 8)
            self.assertEqual(one, mlx_reader.signature(CFG, a, 8))
            self.assertNotEqual(one, mlx_reader.signature(CFG, a, 4))
            (a / "adapter_model.safetensors").write_bytes(b"2")
            self.assertNotEqual(one, mlx_reader.signature(CFG, a, 8))

    def test_repeats(self):
        self.assertTrue(repeats([1, 2, 3, 4] * 100))
        self.assertFalse(repeats(list(range(400))))

    def test_memory_errors_of_mlx(self):
        self.assertTrue(is_oom(RuntimeError("[METAL] Command buffer execution failed: Insufficient Memory")))
        self.assertFalse(is_oom(RuntimeError("shapes do not match")))


@unittest.skipUnless(mlx_reader.available(), "MLX is only for Macs")
class Batch(unittest.TestCase):
    """The language model is replaced by one that writes the answers below."""

    def read(self, answers, limit=2000, stop_loops=True):
        import mlx.core as mx
        rows, sizes = list(range(len(answers))), []

        class State:
            @classmethod
            def merge(cls, layers): return cls()
            def filter(self, index): rows[:] = [rows[i] for i in index.tolist()]

        at = [1] * len(answers)
        def language_model(token, cache, rope_deltas):
            sizes.append(token.shape[0])
            logits = mx.zeros((len(rows), 1, 200))
            for k, i in enumerate(rows):
                logits[k, 0, answers[i][min(at[i], len(answers[i]) - 1)]] = 1
                at[i] += 1
            return SimpleNamespace(logits=logits)

        model = object.__new__(mlx_reader.MlxModel)
        model.net = SimpleNamespace(language_model=language_model)
        model.first = lambda processor, image, prompt: (mx.array([answers[image][0]]), [State()], mx.zeros((1, 1)))
        processor = SimpleNamespace(tokenizer=SimpleNamespace(decode=lambda ids, skip_special_tokens: ids))
        out = generate(model, processor, list(range(len(answers))), ["p"] * len(answers), limit, stop_loops)
        return out, sizes

    def test_answers_of_different_length(self):
        answers = [[5, 6, EOS_ID], [7, EOS_ID], [8, 9, 10, 11, EOS_ID]]
        out, sizes = self.read(answers)
        self.assertEqual([a["out"] for a in out], [a[:-1] for a in answers])
        self.assertFalse(any(a["loop"] or a["cut"] for a in out))
        self.assertEqual(sizes, [3, 3, 2, 1, 1])  # an answer that has ended costs nothing any more

    def test_one_image(self):
        out, _ = self.read([[5, 6, EOS_ID]])
        self.assertEqual(out[0]["out"], [5, 6])

    def test_length_limit(self):
        out, _ = self.read([[5] * 9 + [EOS_ID], [6, EOS_ID]], limit=4)
        self.assertEqual([(a["tokens"], a["cut"]) for a in out], [(4, True), (1, False)])

    def test_loop_ends_only_its_own_row(self):
        good = [10 + i * i % 173 + i % 11 for i in range(700)]
        out, _ = self.read([[5, 6, 7] * 600, good + [EOS_ID]])
        self.assertEqual([(a["loop"], a["tokens"]) for a in out], [(True, 500), (False, 700)])
        self.assertEqual(out[1]["out"], good)


if __name__ == "__main__":
    unittest.main()
