"""Person 3 tokenizer regression tests: python -m unittest discover -s tests."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tokenizer_utils import build_char_tokenizer
from transformers import AutoTokenizer


class CharTokenizerTests(unittest.TestCase):
    def test_exact_characters_and_special_ids(self):
        tokenizer = build_char_tokenizer(["Great film!", "a\nb"])
        self.assertEqual(
            tokenizer.convert_ids_to_tokens(tokenizer("GREAT FILM!")["input_ids"]),
            ["[CLS]", *list("great film!"), "[SEP]"],
        )
        self.assertEqual(tokenizer.convert_tokens_to_ids(
            ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
        ), list(range(5)))
        self.assertEqual(tokenizer.convert_ids_to_tokens(
            tokenizer("a\nb")["input_ids"]
        ), ["[CLS]", "a", "\n", "b", "[SEP]"])
        self.assertEqual(tokenizer("z")["input_ids"], [2, 1, 3])

    def test_truncation_and_roundtrip(self):
        tokenizer = build_char_tokenizer(["great film!"], max_length=8)
        expected = tokenizer("great film!", truncation=True)
        self.assertEqual(len(expected["input_ids"]), 8)
        self.assertEqual(expected["input_ids"][-1], tokenizer.sep_token_id)
        with tempfile.TemporaryDirectory() as path:
            tokenizer.save_pretrained(path)
            restored = AutoTokenizer.from_pretrained(path)
            self.assertEqual(restored("great film!", truncation=True), expected)
            self.assertEqual(restored.model_max_length, 8)


if __name__ == "__main__":
    unittest.main()
