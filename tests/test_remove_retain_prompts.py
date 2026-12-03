import unittest

from scripts.remove_retain_inventory_benchmark_common import (
    build_teacher_input_row,
    extract_teacher_payload,
    render_prompt,
)
from scripts.remove_retain_contract import (
    REMOVE_RETAIN_PROMPT_STYLE,
    binary_candidate_completions,
    binary_choice_to_label,
    binary_completion_for_example,
    binary_positive_label,
    build_user_prompt,
    normalize_binary_target_label,
    parse_model_output,
)


def _teacher_row(dataset_setting: str, candidate_type: str | None = None) -> dict:
    source_row = {
        "sample_id": f"{dataset_setting}-1",
        "task_shape": "triplet",
        "dataset_setting": dataset_setting,
        "text_a": "Anchor text",
        "text_b": "Positive text",
        "text_c": "Negative text",
    }
    if candidate_type is not None:
        source_row["candidate_type"] = candidate_type
    return build_teacher_input_row(
        source_row
    )


def _pairwise_teacher_row(dataset_setting: str, candidate_type: str | None = None) -> dict:
    source_row = {
        "sample_id": f"{dataset_setting}-pairwise-1",
        "task_shape": "pairwise",
        "dataset_setting": dataset_setting,
        "query": "target query",
        "text_a": "Positive text",
        "text_b": "Negative text",
    }
    if candidate_type is not None:
        source_row["candidate_type"] = candidate_type
    return build_teacher_input_row(
        source_row
    )


class RemoveRetainPromptTests(unittest.TestCase):
    def test_gemini_pairwise_prompt_has_explicit_borderline_option(self) -> None:
        prompt = render_prompt(_pairwise_teacher_row("quote"))

        self.assertIn('"answer": "remove" or "retain" or "borderline"', prompt)
        self.assertIn("Answer `borderline`", prompt)
        self.assertNotIn("borderline, uncertain, or ambiguous, answer `retain`", prompt)

    def test_gemini_triplet_prompt_uses_anchor_relative_excerpt_wording(self) -> None:
        prompt = render_prompt(_teacher_row("statement"))

        self.assertIn("Anchor excerpt:", prompt)
        self.assertIn("Positive excerpt:", prompt)
        self.assertIn("Negative excerpt under review:", prompt)
        self.assertIn("specific scientific point", prompt)
        self.assertIn('"answer": "remove" or "retain" or "borderline"', prompt)
        self.assertIn("Answer `borderline`", prompt)
        self.assertNotIn("Which pair", prompt)
        self.assertNotIn("main scientific contribution", prompt)
        self.assertNotIn("excerpt A", prompt)
        self.assertNotIn("excerpt B", prompt)
        self.assertNotIn("excerpt C", prompt)

    def test_qwen_remove_retain_triplet_prompt_matches_excerpt_contract(self) -> None:
        prompt = build_user_prompt(
            {
                "task_shape": "triplet",
                "dataset_setting": "statement",
                "text_a": "Anchor text",
                "text_b": "Positive text",
                "text_c": "Negative text",
            },
            "binary_classification",
            REMOVE_RETAIN_PROMPT_STYLE,
        )

        self.assertIn("Anchor excerpt:", prompt)
        self.assertIn("Positive excerpt:", prompt)
        self.assertIn("Negative excerpt:", prompt)
        self.assertIn("specific scientific point", prompt)
        self.assertIn("Output exactly one label: remove, retain, or borderline.", prompt)
        self.assertIn("Choose borderline", prompt)
        self.assertNotIn("Excerpt A", prompt)
        self.assertNotIn("Excerpt B", prompt)
        self.assertNotIn("Excerpt C", prompt)

    def test_title_abstract_triplet_prompts_use_paper_triplet_contract(self) -> None:
        teacher_prompt = render_prompt(_teacher_row("citation_triplets_mix1_full", "title+abstract"))
        model_prompt = build_user_prompt(
            {
                "task_shape": "triplet",
                "dataset_setting": "citation_triplets_mix1_full",
                "candidate_type": "title+abstract",
                "text_a": "Anchor paper",
                "text_b": "Positive paper",
                "text_c": "Negative paper",
            },
            "binary_classification",
            REMOVE_RETAIN_PROMPT_STYLE,
        )

        self.assertIn("Anchor paper (title + abstract):", teacher_prompt)
        self.assertIn("main scientific contribution", teacher_prompt)
        self.assertIn("Anchor paper (title + abstract):", model_prompt)
        self.assertIn("main scientific contribution", model_prompt)
        self.assertNotIn("Anchor excerpt:", teacher_prompt)
        self.assertNotIn("Anchor excerpt:", model_prompt)

    def test_dataset_setting_name_alone_does_not_select_paper_prompt(self) -> None:
        teacher_prompt = render_prompt(_teacher_row("paper"))
        model_prompt = build_user_prompt(
            {
                "task_shape": "triplet",
                "dataset_setting": "paper",
                "text_a": "Anchor text",
                "text_b": "Positive text",
                "text_c": "Negative text",
            },
            "binary_classification",
            REMOVE_RETAIN_PROMPT_STYLE,
        )

        self.assertIn("Anchor excerpt:", teacher_prompt)
        self.assertIn("Anchor excerpt:", model_prompt)
        self.assertNotIn("Anchor paper (title + abstract):", teacher_prompt)
        self.assertNotIn("Anchor paper (title + abstract):", model_prompt)

    def test_retain_is_binary_positive_class(self) -> None:
        self.assertEqual(binary_positive_label(REMOVE_RETAIN_PROMPT_STYLE), "retain")

    def test_borderline_is_prompt_option_but_binary_remove_downstream(self) -> None:
        completions = binary_candidate_completions({}, REMOVE_RETAIN_PROMPT_STYLE)

        self.assertEqual(set(completions), {"remove", "retain", "borderline"})
        self.assertEqual(binary_choice_to_label({}, "borderline", REMOVE_RETAIN_PROMPT_STYLE), "remove")
        self.assertEqual(normalize_binary_target_label("borderline", REMOVE_RETAIN_PROMPT_STYLE), "remove")
        self.assertEqual(
            binary_completion_for_example(
                {"teacher_label": "remove", "teacher_raw_label": "borderline"},
                REMOVE_RETAIN_PROMPT_STYLE,
            ),
            "borderline",
        )

        parsed_answer, _explanation, parse_source = parse_model_output(
            '{"answer": "borderline"}',
            {"task_shape": "pairwise"},
            "binary_classification",
        )
        self.assertEqual(parsed_answer, "borderline")
        self.assertEqual(parse_source, "json")

    def test_gemini_teacher_borderline_normalizes_to_remove(self) -> None:
        teacher_label, normalized_teacher_label = extract_teacher_payload('{"answer": "borderline"}')

        self.assertEqual(teacher_label, "borderline")
        self.assertEqual(normalized_teacher_label, "remove")


if __name__ == "__main__":
    unittest.main()
