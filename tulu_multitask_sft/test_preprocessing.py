import unittest
import build_tulu_multitask as b


class PreprocessingTests(unittest.TestCase):
    def test_general_unchanged(self):
        pair = {"messages": [{"role": "user", "content": "Explain how clouds form."},
                              {"role": "assistant", "content": "Water vapor condenses into droplets."}]}
        self.assertEqual(b.clean_pair(pair, "general_if"), ("Explain how clouds form.", "Water vapor condenses into droplets."))

    def test_math_final_phrase(self):
        prompt, answer = b.clean_math("Find the value.", "We substitute to get 12.\nFinal Answer: The final answer is 12. I hope it is correct.")
        self.assertTrue(answer.endswith("\nANSWER: 12"))
        self.assertNotIn("I hope", answer)

    def test_nested_box(self):
        _, answer = b.clean_math("Solve the equation.", r"By substitution we obtain $\boxed{\frac{1}{2}}$.")
        self.assertTrue(answer.endswith(r"ANSWER: \frac{1}{2}"))

    def test_no_invented_answer(self):
        self.assertIsNone(b.clean_math("Find x.", "We can probably use a quadratic formula."))
        self.assertIsNone(b.clean_math("Give only the answer.", "Work.\nANSWER: 3"))

    def test_code_preserved(self):
        row = {"messages": [{"role": "user", "content": "Implement a Python function."},
                            {"role": "assistant", "content": "```python\ndef f():\n    return 1\n```"}]}
        self.assertEqual(b.clean_pair(row, "code")[1], row["messages"][1]["content"])
        self.assertIsNone(b.clean_pair(row, "general_if"))

    def test_sources_and_hardness(self):
        self.assertEqual(b.bucket("ai2-adapt-dev/tulu_v3.9_personahub_math_interm_algebra_20k"), "math")
        self.assertEqual(b.bucket("ai2-adapt-dev/codealpaca_cleaned"), "code")
        self.assertIsNone(b.bucket("AI-MO/NuminaMath-TIR"))
        self.assertFalse(b.harder("math", "Simple question", "word " * 300))
        self.assertTrue(b.harder("code", "Use dynamic programming", "step " * 130))

    def test_split_and_exclusion(self):
        index = b.old.BenchmarkIndex()
        index.add(b.old.words("forbidden benchmark prompt"), "test-ref", True)
        src = next(iter(b.GENERAL))
        rows = [{"id": str(i), "source": src, "messages": [
            {"role": "user", "content": f"Describe unique topic item{i} briefly."},
            {"role": "assistant", "content": f"This is topic item{i}."}]} for i in range(150)]
        rows.append({"id": "forbidden", "source": src, "messages": [
            {"role": "user", "content": "forbidden benchmark prompt"}, {"role": "assistant", "content": "No."}]})
        chosen, _, _, _ = b.select(rows, index, lambda _: 40, 575, quotas={"general_if": 100})
        values = chosen["general_if"]
        self.assertEqual(b.Counter(x["split"] for x in values), {"train": 80, "validation": 10, "test": 10})
        self.assertEqual(len(set(x["key"] for x in values)), 100)
        self.assertNotIn("forbidden", [x["id"] for x in values])


if __name__ == "__main__":
    unittest.main()
