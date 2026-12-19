import unittest

from src.extraction_model import ADAPTER_PATH, verify_adapter


class TestFinalAdapter(unittest.TestCase):
    def test_published_candidate_and_configuration(self):
        config = verify_adapter()
        self.assertEqual(config["name"], "v2_few_shot")
        self.assertTrue(config["normalize"])

    def test_fast_tokenizer(self):
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(ADAPTER_PATH, local_files_only=True, use_fast=True)
        self.assertEqual(tokenizer.pad_token_id, 151643)
        self.assertEqual(tokenizer.eos_token_id, 151645)
        tokens = tokenizer.apply_chat_template(
            [{"role": "user", "content": "Je cherche un gardien."}], tokenize=True, add_generation_prompt=True)
        self.assertTrue(len(tokens) > 0)
