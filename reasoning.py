import re

from config import (
    MAX_DEBUG_ATTEMPTS,
    MAX_MODEL_CALLS,
    MAX_TOKENS,
    MODEL_NAMES,
    NUM_CANDIDATES,
    TEMPERATURE,
)
from evaluate import evaluate_candidate
from model import generate

METHODS = ["baseline", "repeated_sampling", "planning", "verification", "debugging", "full"]


def extract_code(text):
    match = re.search(r"```(?:c\+\+|cpp)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else text.strip()


def _call(model, prompt, stats, settings, generate_fn):
    if stats["model_calls"] >= settings["MAX_MODEL_CALLS"]:
        raise RuntimeError(f"Model-call budget ({settings['MAX_MODEL_CALLS']}) exhausted.")
    stats["model_calls"] += 1
    result = generate_fn(model, prompt, settings["MAX_TOKENS"], settings["TEMPERATURE"])
    stats["input_tokens"] += int(result["input_tokens"])
    stats["output_tokens"] += int(result["output_tokens"])
    stats["model_runtime"] += float(result["runtime"])
    stats["models"].append(model)
    return result["text"]


def analyze_problem(problem, model, stats, settings, generate_fn):
    prompt = (
        "Give a correct algorithm, its key idea, and time and memory complexity.\n\n"
        f"Problem:\n{problem}"
    )
    return _call(model, prompt, stats, settings, generate_fn)


def generate_plans(problem, models, stats, settings, generate_fn):
    plans = [analyze_problem(problem, models[0], stats, settings, generate_fn)]
    for model in models[1:3]:
        prompt = (
            "Propose an independent efficient algorithm. Consider the earlier plans.\n\n"
            f"Problem:\n{problem}\n\nEarlier plans:\n{chr(10).join(plans)}"
        )
        plans.append(_call(model, prompt, stats, settings, generate_fn))
    return plans


def generate_code(problem, plan, model, stats, settings, generate_fn):
    prompt = (
        "Write a complete C++17 solution. Return only code.\n\n"
        f"Problem:\n{problem}\n\nAlgorithm plan:\n{plan}"
    )
    return extract_code(_call(model, prompt, stats, settings, generate_fn))


def select_candidate(candidates, visible_tests, evaluate_fn):
    if not candidates:
        raise RuntimeError("No non-empty candidates were generated.")
    results = [evaluate_fn(code, visible_tests) for code in candidates]
    if any(row["status"] == "infrastructure_error" for row in results):
        raise RuntimeError("Container evaluation failed; check Docker and the local image.")
    best = max(
        range(len(candidates)),
        key=lambda i: (results[i]["tests_passed"], int(results[i]["compiled"]), -i),
    )
    return candidates[best], results[best]


def _debug_prompt(problem, code, evaluation):
    failures = [row for row in evaluation.get("tests", []) if not row["passed"]]
    feedback = [
        f"Input: {row['input']}\nExpected: {row['expected']}\n"
        f"Actual: {row['actual']}\nError: {row['error']}"
        for row in failures
    ]
    return (
        "Fix this C++17 program using only the visible-test feedback. Return the full program.\n\n"
        f"Problem:\n{problem}\n\nProgram:\n```cpp\n{code}\n```\n"
        f"Execution status: {evaluation.get('status')}\n"
        f"Compiler/runtime error: {evaluation.get('error', '')}\n"
        f"Visible-test feedback:\n{chr(10).join(feedback)}"
    )


def debug_code(problem, code, tests, models, stats, settings, generate_fn, evaluate_fn, result):
    initially_failed = bool(tests) and not result["all_passed"]
    best_code, best_result = code, result
    for attempt in range(settings["MAX_DEBUG_ATTEMPTS"]):
        if result["all_passed"] or not tests or stats["model_calls"] >= settings["MAX_MODEL_CALLS"]:
            break
        model = models[attempt % len(models)]
        prompt = _debug_prompt(problem, code, result)
        repaired = extract_code(_call(model, prompt, stats, settings, generate_fn))
        stats["debug_attempts"] += 1
        if not repaired:
            break
        stats["candidates"] += 1
        if repaired == code:
            break
        code = repaired
        result = evaluate_fn(code, tests)
        if result["status"] == "infrastructure_error":
            raise RuntimeError("Container evaluation failed; check Docker and the local image.")
        if result["tests_passed"] > best_result["tests_passed"]:
            best_code, best_result = code, result
        if result["all_passed"]:
            best_code, best_result = code, result
            break
    return best_code, initially_failed, initially_failed and bool(best_result["all_passed"]), best_result


def solve_problem(problem, visible_tests, method, settings=None, generate_fn=None, evaluate_fn=None):
    settings = settings or {
        "MODEL_NAMES": MODEL_NAMES, "MAX_TOKENS": MAX_TOKENS,
        "TEMPERATURE": TEMPERATURE, "NUM_CANDIDATES": NUM_CANDIDATES,
        "MAX_DEBUG_ATTEMPTS": MAX_DEBUG_ATTEMPTS, "MAX_MODEL_CALLS": MAX_MODEL_CALLS,
    }
    generate_fn = generate_fn or generate
    evaluate_fn = evaluate_fn or evaluate_candidate
    models = list(settings["MODEL_NAMES"])
    if not models:
        raise ValueError("Set at least one model name in config.py.")
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")

    stats = {
        "model_calls": 0, "input_tokens": 0, "output_tokens": 0,
        "model_runtime": 0.0, "models": [], "candidates": 0,
        "debug_attempts": 0, "debug_initially_failed": False, "debug_repaired": False,
    }
    plans = generate_plans(problem, models, stats, settings, generate_fn) if method in ("planning", "full") else []
    plan = "\n\n".join(plans)
    count = settings["NUM_CANDIDATES"] if method in ("repeated_sampling", "full") else 1
    candidates = []
    for index in range(count):
        model = models[index % len(models)] if method == "full" else models[0]
        code = generate_code(problem, plan, model, stats, settings, generate_fn)
        if code:
            candidates.append(code)
            stats["candidates"] += 1

    if method in ("repeated_sampling", "full"):
        selected, visible_result = select_candidate(candidates, visible_tests, evaluate_fn)
    else:
        if not candidates:
            raise RuntimeError("The model returned no program.")
        selected = candidates[0]
        visible_result = evaluate_fn(selected, visible_tests)
        if visible_result["status"] == "infrastructure_error":
            raise RuntimeError("Container evaluation failed; check Docker and the local image.")

    if method == "full":
        prompt = (
            "Review this C++17 solution for correctness and efficiency. Return one improved program.\n\n"
            f"Problem:\n{problem}\n\nProgram:\n```cpp\n{selected}\n```"
        )
        refined = extract_code(_call(models[0], prompt, stats, settings, generate_fn))
        if refined:
            stats["candidates"] += 1
            selected, visible_result = select_candidate(
                [selected, refined], visible_tests, evaluate_fn
            )

    if method in ("debugging", "full"):
        selected, failed, repaired, visible_result = debug_code(
            problem, selected, visible_tests, models, stats, settings,
            generate_fn, evaluate_fn, visible_result,
        )
        stats["debug_initially_failed"] = failed
        stats["debug_repaired"] = repaired

    stats["total_tokens"] = stats["input_tokens"] + stats["output_tokens"]
    stats["visible_evaluation"] = visible_result
    return selected, stats
