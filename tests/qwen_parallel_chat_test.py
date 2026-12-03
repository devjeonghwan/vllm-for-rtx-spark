"""Exercise Qwen long-prompt splitting and the fallback for HF options."""

from pathlib import Path
import runpy
from unittest import TestCase, mock


helper = runpy.run_path(str(Path(__file__).resolve().parents[1] /
    "src/recipes/qwen3_8_flash_next/parallel_chat.py"))
parallel_ids = helper["parallel_chat_ids"]
split_prompt = helper["split_prompt"]


class ChatTokenizerTests(TestCase):
    def test_cut_is_at_an_ascii_word_or_digit_boundary(self):
        text = ("각각 A banana 1.23456 👩🏽‍🔬 e\u0301 <|im_end|> ") * 2500
        parts = split_prompt(text)
        self.assertEqual(len(parts), 4)
        self.assertEqual("".join(parts), text)
        offset = 0
        for part in parts[:-1]:
            offset += len(part)
            self.assertRegex(text[offset - 1:offset + 2], r"^[A-Za-z] [A-Za-z]|^[0-9]{2}")
        self.assertEqual(split_prompt("한국어" * 12_000), ["한국어" * 12_000])

    def test_hf_controls_and_multimodal_input_fall_through_before_rendering(self):
        tokenizer = mock.Mock()
        options = dict(tokenize=True, return_dict=False,
                       conversation=[dict(role="user", content="abc " * 9000)])
        for change in (dict(padding=True), dict(truncation=True), dict(return_dict=True),
                       dict(tokenize=False), dict(return_tensors="pt"), dict(max_length=8192),
                       dict(return_assistant_tokens_mask=True), dict(tokenizer_kwargs={"stride": 3}),
                       dict(conversation=[{"role": "user", "content": [{"type": "image"}]}])):
            with self.subTest(change=change):
                self.assertIsNone(parallel_ids(tokenizer, ".", {**options, **change}))
        tokenizer.apply_chat_template.assert_not_called()

    def test_render_once_for_a_long_chat_without_a_legal_cut(self):
        text = "한글" * 20_000
        tokenizer = mock.Mock(return_value={"input_ids": [[2, 7]]})
        tokenizer.apply_chat_template.return_value = text
        kwargs = dict(tokenize=True, return_dict=False, conversation=[{"content": text}])
        with mock.patch.dict(parallel_ids.__globals__, _eligible_tokenizer=lambda *args: True):
            self.assertEqual(parallel_ids(tokenizer, ".", kwargs), [2, 7])
        tokenizer.apply_chat_template.assert_called_once_with(**{**kwargs, "tokenize": False})
        self.assertEqual(tokenizer.call_args.args[0], [text])
