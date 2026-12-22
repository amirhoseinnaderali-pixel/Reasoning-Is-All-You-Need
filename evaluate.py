import csv
import json
import os
import subprocess
import tempfile
from pathlib import Path

from config import (
    COMPILATION_TIMEOUT_SECONDS,
    DOCKER_IMAGE,
    EXECUTION_TIMEOUT_SECONDS,
    MEMORY_LIMIT_MB,
)

CSV_FIELDS = [
    "problem_id",
    "method",
    "model",
    "correct",
    "evaluation_split",
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "model_calls",
    "candidates",
    "debug_attempts",
    "debug_initially_failed",
    "debug_repaired",
    "runtime",
    "seed",
    "status",
]


def _tests(test_rows):
    result = []
    if not isinstance(test_rows, list):
        return result
    for test in test_rows:
        if not isinstance(test, dict):
            continue
        expected = test.get("expected_output", test.get("output"))
        if expected is not None:
            result.append({
                "input": str(test.get("input", "")),
                "expected_output": str(expected).strip(),
            })
    return result


def load_problems(path):
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError("The benchmark file must contain a JSON list.")

    problems = []
    for index, row in enumerate(rows):
        implementation = row.get("implementation_view", {})
        if not isinstance(implementation, dict):
            implementation = {}
        statement = row.get("original") or implementation.get("original_statement")
        if not statement:
            statement = implementation.get("problem") or row.get("algorithm_view", "")
        if not isinstance(statement, str):
            statement = json.dumps(statement, ensure_ascii=False, indent=2)

        meta = row.get("_meta", {})
        problems.append({
            "problem_id": str(meta.get("uuid", index)),
            "problem_url": str(meta.get("problem_url", "")),
            "prompt": statement,
            "visible_tests": _tests(
                implementation.get("visible_tests", implementation.get("samples", []))
            ),
            "hidden_tests": _tests(
                row.get("hidden_tests", implementation.get("hidden_tests", []))
            ),
        })
    return problems


def docker_command(work_dir, writable=False):
    mount_mode = "rw" if writable else "ro"
    return [
        "docker", "run", "--rm", "--pull=never", "--network=none",
        f"--memory={MEMORY_LIMIT_MB}m", f"--memory-swap={MEMORY_LIMIT_MB}m",
        "--cpus=1", "--pids-limit=64", "--read-only", "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--tmpfs", "/tmp:rw,exec,nosuid,size=128m", "-v",
        f"{work_dir}:/work:{mount_mode}", "-w", "/work", DOCKER_IMAGE,
    ]


def run_in_docker(work_dir, command, input_data="", timeout=5, writable=False):
    try:
        result = subprocess.run(
            docker_command(work_dir, writable) + command,
            input=input_data,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError:
        return {"status": "infrastructure_error", "stdout": "", "stderr": "Docker is not installed."}
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "stdout": "", "stderr": "Execution timed out."}

    error = result.stderr.strip()
    lower_error = error.lower()
    docker_errors = [
        "cannot connect to the docker daemon",
        "error response from daemon",
        "unable to find image",
        "no such image",
        "pull access denied",
        "permission denied while trying to connect",
        "docker: error",
    ]
    if any(message in lower_error for message in docker_errors):
        return {"status": "infrastructure_error", "stdout": result.stdout, "stderr": error}
    return {
        "status": "ok" if result.returncode == 0 else "nonzero",
        "returncode": result.returncode,
        "stdout": result.stdout,
        "stderr": error,
    }


def _result(status, test_results, total, compiled=False, error=""):
    passed = sum(row["passed"] for row in test_results)
    return {
        "status": status,
        "compiled": compiled,
        "tests_passed": passed,
        "total_tests": total,
        "all_passed": None if total == 0 else passed == total,
        "tests": test_results,
        "error": error,
    }


def evaluate_candidate(code, tests):
    if not code.strip():
        return _result("empty_code", [], len(tests))
    if not tests:
        return _result("no_tests", [], 0)

    with tempfile.TemporaryDirectory(prefix="cttr_vps_") as work_dir:
        Path(work_dir, "solution.cpp").write_text(code, encoding="utf-8")
        compile_result = run_in_docker(
            work_dir,
            ["g++", "-std=c++17", "-O2", "-pipe", "/work/solution.cpp", "-o", "/work/solution"],
            timeout=COMPILATION_TIMEOUT_SECONDS,
            writable=True,
        )
        if compile_result["status"] == "infrastructure_error":
            return _result("infrastructure_error", [], len(tests), error=compile_result["stderr"])
        if compile_result["status"] == "timeout":
            return _result("compile_timeout", [], len(tests), error=compile_result["stderr"])
        if compile_result["status"] != "ok":
            return _result("compile_error", [], len(tests), error=compile_result["stderr"])

        test_results = []
        for test in tests:
            result = run_in_docker(
                work_dir,
                ["/work/solution"],
                input_data=test["input"],
                timeout=EXECUTION_TIMEOUT_SECONDS,
            )
            if result["status"] == "infrastructure_error":
                return _result("infrastructure_error", test_results, len(tests), True, result["stderr"])
            if result["status"] == "timeout":
                test_status = "timeout"
            elif result["status"] != "ok":
                test_status = "runtime_error"
            else:
                test_status = "passed" if result["stdout"].strip() == test["expected_output"] else "wrong_output"
            test_results.append({
                "input": test["input"],
                "expected": test["expected_output"],
                "actual": result["stdout"].strip(),
                "error": result["stderr"],
                "status": test_status,
                "passed": test_status == "passed",
            })

        status = "passed" if all(row["passed"] for row in test_results) else next(
            (row["status"] for row in test_results if not row["passed"]),
            "wrong_output",
        )
        return _result(status, test_results, len(tests), True)


def save_results(path, rows, append=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a" if append else "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        if not append:
            writer.writeheader()
        writer.writerows(rows)


def _as_bool(value):
    return value is True or str(value).lower() in ("true", "1")


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row["method"], []).append(row)

    summaries = []
    for method, items in sorted(groups.items()):
        scored = [
            row for row in items
            if str(row.get("correct", "")).lower() in ("true", "false", "1", "0")
        ]
        accuracy = sum(_as_bool(row["correct"]) for row in scored) / len(scored) if scored else None
        debug_cases = [row for row in items if _as_bool(row.get("debug_initially_failed", False))]
        repaired = sum(_as_bool(row.get("debug_repaired", False)) for row in debug_cases)
        summaries.append({
            "method": method, "scored": len(scored), "accuracy": accuracy,
            "average_tokens": sum(int(row.get("total_tokens", 0)) for row in items) / len(items),
            "average_calls": sum(int(row.get("model_calls", 0)) for row in items) / len(items),
            "average_runtime": sum(float(row.get("runtime", 0)) for row in items) / len(items),
            "debug_repaired": repaired, "debug_initially_failed": len(debug_cases),
            "debug_success_rate": repaired / len(debug_cases) if debug_cases else None,
        })

    baseline = next((row for row in summaries if row["method"] == "baseline"), None)
    if baseline and baseline["accuracy"] is not None:
        for row in summaries:
            row["accuracy_change_pp"] = (
                100 * (row["accuracy"] - baseline["accuracy"])
                if row["accuracy"] is not None else None
            )
    return summaries
