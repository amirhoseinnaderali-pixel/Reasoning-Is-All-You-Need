import argparse
import random
from datetime import datetime, timezone
from pathlib import Path
import time

from config import (
    DATASET_PATH,
    MAX_DEBUG_ATTEMPTS,
    MAX_MODEL_CALLS,
    MAX_TOKENS,
    MODEL_NAMES,
    NUM_CANDIDATES,
    OUTPUT_DIR,
    RANDOM_SEED,
    TEMPERATURE,
)
from evaluate import evaluate_candidate, load_problems, save_results, summarize
from reasoning import METHODS, solve_problem


def settings():
    return {
        "MODEL_NAMES": MODEL_NAMES,
        "MAX_TOKENS": MAX_TOKENS,
        "TEMPERATURE": TEMPERATURE,
        "NUM_CANDIDATES": NUM_CANDIDATES,
        "MAX_DEBUG_ATTEMPTS": MAX_DEBUG_ATTEMPTS,
        "MAX_MODEL_CALLS": MAX_MODEL_CALLS,
    }


def _result_row(problem, method, stats, final_eval, evaluation_split, runtime):
    correct = final_eval["all_passed"]
    return {
        "problem_id": problem["problem_id"],
        "method": method,
        "model": "|".join(stats["models"]),
        "correct": "" if correct is None else correct,
        "evaluation_split": evaluation_split,
        "input_tokens": stats["input_tokens"],
        "output_tokens": stats["output_tokens"],
        "total_tokens": stats["total_tokens"],
        "model_calls": stats["model_calls"],
        "candidates": stats["candidates"],
        "debug_attempts": stats["debug_attempts"],
        "debug_initially_failed": stats["debug_initially_failed"],
        "debug_repaired": stats["debug_repaired"],
        "runtime": runtime,
        "seed": RANDOM_SEED,
        "status": final_eval["status"],
    }


def run_experiment(methods, limit=None, output_dir=OUTPUT_DIR):
    random.seed(RANDOM_SEED)
    problems = load_problems(DATASET_PATH)
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be a positive integer.")
        problems = problems[:limit]
    if not problems:
        raise ValueError("No benchmark problems were loaded.")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    csv_path = output_path / f"real_results_{stamp}.csv"
    save_results(csv_path, [])

    rows = []
    for problem in problems:
        for method in methods:
            started = time.perf_counter()
            code, stats = solve_problem(
                problem["prompt"], problem["visible_tests"], method, settings()
            )
            final_tests = problem["hidden_tests"] or problem["visible_tests"]
            evaluation_split = (
                "hidden" if problem["hidden_tests"]
                else "public_samples" if problem["visible_tests"]
                else "none"
            )
            final_eval = evaluate_candidate(code, final_tests)
            if final_eval["status"] == "infrastructure_error":
                raise RuntimeError("Docker evaluation failed; no result row was written.")
            row = _result_row(
                problem, method, stats, final_eval, evaluation_split,
                time.perf_counter() - started,
            )
            rows.append(row)
            save_results(csv_path, [row], append=True)
            print(
                f"{problem['problem_id']} {method}: "
                f"correct={row['correct']} calls={row['model_calls']} "
                f"tokens={row['total_tokens']}"
            )

    print(f"\nSaved measurements to {csv_path}")
    print_summary(summarize(rows))
    return csv_path


def print_summary(summaries):
    print("\nMethod summary (accuracy uses only rows with available tests):")
    for row in summaries:
        accuracy = "n/a" if row["accuracy"] is None else f"{100 * row['accuracy']:.1f}% ({row['scored']})"
        delta = row.get("accuracy_change_pp")
        change = "" if delta is None else f", change vs baseline {delta:+.1f} pp"
        print(
            f"{row['method']}: accuracy {accuracy}, "
            f"{row['average_tokens']:.0f} tokens, "
            f"{row['average_calls']:.1f} calls, "
            f"{row['average_runtime']:.1f}s{change}"
        )
        if row["debug_initially_failed"]:
            print(
                f"  debugging repaired {row['debug_repaired']}/"
                f"{row['debug_initially_failed']} initially failing programs"
            )


def _demo_response(model, prompt, max_tokens, temperature):
    if "Fix this C++17 program" in prompt:
        text = "#include <iostream>\nint main(){ int a,b; std::cin>>a>>b; std::cout<<a+b; }\n"
    elif "Analyze this competitive" in prompt or "Propose a correct" in prompt:
        text = "Read two integers, add them, and print their sum."
    else:
        text = "#include <iostream>\nint main(){ int a,b; std::cin>>a>>b; std::cout<<a-b; }\n"
    return {
        "text": text,
        "input_tokens": len(prompt.split()),
        "output_tokens": len(text.split()),
        "runtime": 0.001,
        "usage_source": "synthetic",
    }


def _demo_evaluate(code, tests):
    compact = code.replace(" ", "")
    correct_program = "a+b" in compact and "a-b" not in compact
    rows = []
    for test in tests:
        expected = test["expected_output"]
        rows.append({
            "input": test["input"],
            "expected": expected,
            "actual": expected if correct_program else "incorrect",
            "error": "",
            "status": "passed" if correct_program else "wrong_output",
            "passed": correct_program,
        })
    passed = sum(row["passed"] for row in rows)
    all_passed = bool(rows) and passed == len(rows)
    return {
        "status": "passed" if all_passed else "wrong_output",
        "compiled": True,
        "tests_passed": passed,
        "total_tests": len(rows),
        "all_passed": all_passed,
        "tests": rows,
    }


def run_demo():
    tests = [
        {"input": "2 3\n", "expected_output": "5"},
        {"input": "7 -2\n", "expected_output": "5"},
    ]
    code, stats = solve_problem(
        "Read two integers and print their sum.",
        tests,
        "full",
        settings(),
        generate_fn=_demo_response,
        evaluate_fn=_demo_evaluate,
    )
    print("OFFLINE DEMONSTRATION ONLY: synthetic responses and checks; no CSV saved.")
    print(f"Final program repaired: {stats['debug_repaired']}")
    print(f"Mock calls: {stats['model_calls']}; synthetic tokens: {stats['total_tokens']}")
    print(code)


def main():
    parser = argparse.ArgumentParser(description="Run the CTTR-VPS program-synthesis study.")
    parser.add_argument("--demo", action="store_true", help="Run the offline synthetic demonstration.")
    parser.add_argument("--limit", type=int, help="Run the first N benchmark problems.")
    parser.add_argument("--method", choices=METHODS, help="Run one method.")
    parser.add_argument("--all", action="store_true", help="Run all methods.")
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    args = parser.parse_args()

    if args.demo:
        run_demo()
        return
    if args.all and args.method:
        parser.error("Choose either --all or --method.")
    if not (args.all or args.method or args.limit):
        parser.print_help()
        return
    selected_methods = METHODS if args.all else [args.method or "full"]
    run_experiment(selected_methods, limit=args.limit, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
