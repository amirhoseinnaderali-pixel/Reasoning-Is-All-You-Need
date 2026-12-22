import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import evaluate
import main
import model
import plot
import reasoning
from config import DATASET_PATH


def settings(**overrides):
    values = {
        "MODEL_NAMES": ["model-a", "model-b", "model-c"],
        "MAX_TOKENS": 64,
        "TEMPERATURE": 0.0,
        "NUM_CANDIDATES": 2,
        "MAX_DEBUG_ATTEMPTS": 2,
        "MAX_MODEL_CALLS": 10,
    }
    values.update(overrides)
    return values


def fake_response(model, prompt, max_tokens, temperature):
    return {
        "text": "FIXED" if "Fix this C++17 program" in prompt else "BROKEN",
        "input_tokens": 2,
        "output_tokens": 3,
        "runtime": 0.01,
    }


def fake_evaluate(code, tests):
    passed = "FIXED" in code
    results = [
        {
            "input": test["input"],
            "expected": test["expected_output"],
            "actual": test["expected_output"] if passed else "wrong",
            "error": "",
            "status": "passed" if passed else "wrong_output",
            "passed": passed,
        }
        for test in tests
    ]
    return {
        "status": "passed" if passed else "wrong_output",
        "compiled": True,
        "tests_passed": len(results) if passed else 0,
        "total_tests": len(results),
        "all_passed": bool(results) and passed,
        "tests": results,
    }


class ReasoningTests(unittest.TestCase):
    def setUp(self):
        self.tests = [{"input": "1 2", "expected_output": "3"}]

    def test_all_methods_run_with_deterministic_responses(self):
        for method in reasoning.METHODS:
            with self.subTest(method=method):
                code, stats = reasoning.solve_problem(
                    "Add two integers.",
                    self.tests,
                    method,
                    settings(),
                    generate_fn=fake_response,
                    evaluate_fn=fake_evaluate,
                )
                self.assertTrue(code)
                self.assertLessEqual(stats["model_calls"], 10)
                if method in ("debugging", "full"):
                    self.assertTrue(stats["debug_repaired"])

    def test_token_and_call_accounting(self):
        _, stats = reasoning.solve_problem(
            "Add two integers.",
            self.tests,
            "repeated_sampling",
            settings(NUM_CANDIDATES=2),
            generate_fn=fake_response,
            evaluate_fn=fake_evaluate,
        )
        self.assertEqual(stats["model_calls"], 2)
        self.assertEqual(stats["input_tokens"], 4)
        self.assertEqual(stats["output_tokens"], 6)
        self.assertEqual(stats["total_tokens"], 10)
        self.assertEqual(stats["candidates"], 2)

    def test_debugging_attempts_are_bounded_and_counted(self):
        _, stats = reasoning.solve_problem(
            "Add two integers.",
            self.tests,
            "debugging",
            settings(MAX_DEBUG_ATTEMPTS=1),
            generate_fn=fake_response,
            evaluate_fn=fake_evaluate,
        )
        self.assertEqual(stats["debug_attempts"], 1)
        self.assertTrue(stats["debug_initially_failed"])
        self.assertTrue(stats["debug_repaired"])

    def test_global_model_call_budget_is_enforced(self):
        calls = []

        def count_call(*args):
            calls.append(args)
            return fake_response(*args)

        with self.assertRaisesRegex(RuntimeError, "budget"):
            reasoning.solve_problem(
                "Problem",
                self.tests,
                "full",
                settings(MAX_MODEL_CALLS=1),
                generate_fn=count_call,
                evaluate_fn=fake_evaluate,
            )
        self.assertEqual(len(calls), 1)

    def test_candidate_selection_uses_visible_test_results(self):
        selected, result = reasoning.select_candidate(
            ["partial", "complete"],
            self.tests,
            lambda code, tests: {
                **fake_evaluate(code, tests),
                "tests_passed": 0 if code == "partial" else 1,
            },
        )
        self.assertEqual(selected, "complete")
        self.assertEqual(result["tests_passed"], 1)

    def test_code_extraction(self):
        self.assertEqual(reasoning.extract_code("```cpp\nint main() {}\n```"), "int main() {}")


class DatasetAndEvaluationTests(unittest.TestCase):
    def test_original_dataset_loads_and_has_no_hidden_archive(self):
        problems = evaluate.load_problems(DATASET_PATH)
        self.assertEqual(len(problems), 94)
        self.assertEqual(sum(bool(row["visible_tests"]) for row in problems), 61)
        self.assertTrue(all(not row["hidden_tests"] for row in problems))

    def test_hidden_tests_are_separate_from_model_prompts(self):
        fixture = [{
            "_meta": {"uuid": "fixture"},
            "original": "Add two integers.",
            "implementation_view": {
                "samples": [{"input": "1 2", "output": "3"}],
                "hidden_tests": [{"input": "secret", "output": "PRIVATE_LABEL"}],
            },
        }]
        prompts = []

        def capture(model, prompt, max_tokens, temperature):
            prompts.append(prompt)
            return fake_response(model, prompt, max_tokens, temperature)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "fixture.json")
            path.write_text(json.dumps(fixture), encoding="utf-8")
            problem = evaluate.load_problems(path)[0]
        self.assertEqual(len(problem["hidden_tests"]), 1)
        reasoning.solve_problem(
            problem["prompt"],
            problem["visible_tests"],
            "baseline",
            settings(),
            generate_fn=capture,
            evaluate_fn=fake_evaluate,
        )
        self.assertTrue(prompts)
        self.assertNotIn("PRIVATE_LABEL", "\n".join(prompts))

    def test_generated_program_output_is_compared_to_expected(self):
        results = iter([
            {"status": "ok", "returncode": 0, "stdout": "", "stderr": ""},
            {"status": "ok", "returncode": 0, "stdout": "", "stderr": ""},
        ])
        with patch("evaluate.run_in_docker", side_effect=lambda *a, **k: next(results)):
            result = evaluate.evaluate_candidate(
                "int main() { return 0; }",
                [{"input": "", "expected_output": "required"}],
            )
        self.assertEqual(result["status"], "wrong_output")
        self.assertFalse(result["all_passed"])

    def test_compile_error_and_timeout_are_not_success(self):
        compile_error = {"status": "nonzero", "returncode": 1, "stdout": "", "stderr": "syntax"}
        with patch("evaluate.run_in_docker", return_value=compile_error):
            result = evaluate.evaluate_candidate("bad c++", self.tests)
        self.assertEqual(result["status"], "compile_error")

        timeout = {"status": "timeout", "stdout": "", "stderr": "timed out"}
        with patch("evaluate.run_in_docker", side_effect=[
            {"status": "ok", "returncode": 0, "stdout": "", "stderr": ""},
            timeout,
        ]):
            result = evaluate.evaluate_candidate("int main() {}", self.tests)
        self.assertEqual(result["status"], "timeout")
        self.assertFalse(result["all_passed"])

    def test_runtime_error_and_container_failure_are_distinct(self):
        nonzero = {"status": "nonzero", "returncode": 2, "stdout": "", "stderr": "runtime"}
        with patch("evaluate.run_in_docker", side_effect=[
            {"status": "ok", "returncode": 0, "stdout": "", "stderr": ""},
            nonzero,
        ]):
            result = evaluate.evaluate_candidate("int main() {}", self.tests)
        self.assertEqual(result["status"], "runtime_error")

        failure = {
            "status": "infrastructure_error",
            "stdout": "",
            "stderr": "Docker is unavailable",
        }
        with patch("evaluate.run_in_docker", return_value=failure):
            result = evaluate.evaluate_candidate("int main() {}", self.tests)
        self.assertEqual(result["status"], "infrastructure_error")

    def test_docker_execution_has_resource_and_network_limits(self):
        command = evaluate.docker_command("/tmp/example", writable=False)
        self.assertIn("--network=none", command)
        self.assertIn("--read-only", command)
        self.assertIn("--pids-limit=64", command)
        self.assertIn("/tmp/example:/work:ro", command)

    @property
    def tests(self):
        return [{"input": "", "expected_output": "ok"}]


class OutputTests(unittest.TestCase):
    def test_csv_and_summary_include_denominators(self):
        rows = [
            {
                "problem_id": "p1", "method": "baseline", "model": "m",
                "correct": True, "evaluation_split": "public_samples",
                "input_tokens": 2, "output_tokens": 3, "total_tokens": 5,
                "model_calls": 1, "candidates": 1, "debug_attempts": 0,
                "debug_initially_failed": False, "debug_repaired": False,
                "runtime": 1.0, "seed": 42, "status": "passed",
            },
            {
                "problem_id": "p1", "method": "debugging", "model": "m|m",
                "correct": True, "evaluation_split": "public_samples",
                "input_tokens": 4, "output_tokens": 6, "total_tokens": 10,
                "model_calls": 2, "candidates": 2, "debug_attempts": 1,
                "debug_initially_failed": True, "debug_repaired": True,
                "runtime": 2.0, "seed": 42, "status": "passed",
            },
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "results.csv")
            evaluate.save_results(path, rows)
            with path.open(newline="", encoding="utf-8") as file:
                saved = list(csv.DictReader(file))
        self.assertEqual(len(saved), 2)
        summary = {row["method"]: row for row in evaluate.summarize(saved)}
        self.assertEqual(summary["debugging"]["debug_initially_failed"], 1)
        self.assertEqual(summary["debugging"]["debug_repaired"], 1)
        self.assertEqual(summary["debugging"]["accuracy_change_pp"], 0)

    def test_plot_generation_writes_three_figures(self):
        with tempfile.TemporaryDirectory() as directory:
            results_dir = Path(directory, "results")
            plots_dir = Path(directory, "plots")
            results_dir.mkdir()
            path = results_dir / "real_results_fixture.csv"
            with path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=["method", "correct", "total_tokens"],
                )
                writer.writeheader()
                writer.writerows([
                    {"method": "baseline", "correct": "True", "total_tokens": "5"},
                    {"method": "full", "correct": "False", "total_tokens": "20"},
                ])
            rows = plot.load_result_rows(results_dir)
            plot.create_plots(rows, plots_dir)
            names = {path.name for path in plots_dir.iterdir()}
        self.assertEqual(
            names,
            {"accuracy.png", "tokens.png", "accuracy_vs_tokens.png"},
        )

    def test_offline_demo_uses_only_mock_functions(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            main.run_demo()
        self.assertIn("OFFLINE DEMONSTRATION ONLY", output.getvalue())
        self.assertIn("Final program repaired: True", output.getvalue())

    def test_main_sends_hidden_tests_only_to_final_evaluation(self):
        visible = [{"input": "1 2", "expected_output": "3"}]
        hidden = [{"input": "secret", "expected_output": "PRIVATE_LABEL"}]
        problem = {
            "problem_id": "fixture",
            "prompt": "Add two integers.",
            "visible_tests": visible,
            "hidden_tests": hidden,
        }
        calls = {}
        stats = {
            "models": ["mock"], "input_tokens": 1, "output_tokens": 1,
            "total_tokens": 2, "model_calls": 1, "candidates": 1,
            "debug_attempts": 0, "debug_initially_failed": False,
            "debug_repaired": False,
        }

        def fake_solve(prompt, tests, method, config):
            calls["reasoning_tests"] = tests
            return "program", stats

        def fake_final_evaluation(code, tests):
            calls["final_tests"] = tests
            return {
                "status": "passed",
                "all_passed": True,
            }

        with tempfile.TemporaryDirectory() as directory:
            with patch("main.load_problems", return_value=[problem]), \
                    patch("main.solve_problem", side_effect=fake_solve), \
                    patch("main.evaluate_candidate", side_effect=fake_final_evaluation), \
                    contextlib.redirect_stdout(io.StringIO()):
                path = main.run_experiment(["baseline"], output_dir=directory)
            with Path(path).open(newline="", encoding="utf-8") as file:
                row = next(csv.DictReader(file))
        self.assertEqual(calls["reasoning_tests"], visible)
        self.assertEqual(calls["final_tests"], hidden)
        self.assertEqual(row["evaluation_split"], "hidden")


class ModelTests(unittest.TestCase):
    def test_google_usage_and_output_limit_are_forwarded(self):
        response = Mock(text="answer", usage_metadata=Mock(
            prompt_token_count=6,
            candidates_token_count=3,
        ))
        with patch.dict("os.environ", {"GOOGLE_API_KEY": "test-key"}), \
                patch("google.genai.Client") as client_class:
            client_class.return_value.models.generate_content.return_value = response
            result = model.generate("gemini-2.5-flash", "prompt", 50, 0.1)
        call = client_class.return_value.models.generate_content.call_args
        self.assertEqual(call.kwargs["config"]["max_output_tokens"], 50)
        self.assertEqual(result["input_tokens"], 6)
        self.assertEqual(result["output_tokens"], 3)

    def test_ollama_usage_is_taken_from_provider_response(self):
        response = Mock()
        response.json.return_value = {
            "response": "answer",
            "prompt_eval_count": 7,
            "eval_count": 4,
        }
        with patch.dict("os.environ", {"OLLAMA_BASE_URL": "http://local"}), \
                patch("requests.post", return_value=response):
            result = model.generate("qwen3-coder", "prompt", 10)
        self.assertEqual(result["input_tokens"], 7)
        self.assertEqual(result["output_tokens"], 4)
        self.assertEqual(result["usage_source"], "provider")

    def test_missing_provider_usage_is_an_error(self):
        response = Mock()
        response.json.return_value = {"response": "answer"}
        with patch.dict("os.environ", {"OLLAMA_BASE_URL": "http://local"}), \
                patch("requests.post", return_value=response):
            with self.assertRaisesRegex(RuntimeError, "did not report"):
                model.generate("qwen3-coder", "prompt", 10)


if __name__ == "__main__":
    unittest.main()
