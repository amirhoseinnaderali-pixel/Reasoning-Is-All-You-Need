import argparse
import csv
from pathlib import Path

from config import OUTPUT_DIR


def load_result_rows(result_dir):
    rows = []
    for path in sorted(Path(result_dir).glob("real_results_*.csv")):
        with path.open(newline="", encoding="utf-8") as file:
            rows.extend(csv.DictReader(file))
    if not rows:
        raise ValueError(f"No real result CSV files found in {result_dir}.")
    return rows


def _accuracy(rows):
    grouped = {}
    for row in rows:
        if row["correct"].lower() in ("true", "false", "1", "0"):
            grouped.setdefault(row["method"], []).append(
                row["correct"].lower() in ("true", "1")
            )
    return {method: sum(values) / len(values) for method, values in grouped.items()}


def _average_tokens(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault(row["method"], []).append(int(row["total_tokens"]))
    return {method: sum(values) / len(values) for method, values in grouped.items()}


def create_plots(rows, output_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    accuracy = _accuracy(rows)
    tokens = _average_tokens(rows)
    methods = sorted(accuracy)
    if not methods:
        raise ValueError("No evaluated rows contain correctness results.")

    plt.figure(figsize=(7, 4))
    plt.bar(methods, [100 * accuracy[method] for method in methods], color="#4472C4")
    plt.ylabel("Accuracy on recorded evaluation split (%)")
    plt.xlabel("Method")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(output / "accuracy.png", dpi=160)
    plt.close()

    token_methods = sorted(tokens)
    plt.figure(figsize=(7, 4))
    plt.bar(token_methods, [tokens[method] for method in token_methods], color="#70AD47")
    plt.ylabel("Average input + output tokens")
    plt.xlabel("Method")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(output / "tokens.png", dpi=160)
    plt.close()

    paired = [method for method in methods if method in tokens]
    plt.figure(figsize=(6, 4))
    plt.scatter(
        [tokens[method] for method in paired],
        [100 * accuracy[method] for method in paired],
        color="#C55A11",
    )
    for method in paired:
        plt.annotate(
            method,
            (tokens[method], 100 * accuracy[method]),
            xytext=(4, 4),
            textcoords="offset points",
        )
    plt.xlabel("Average input + output tokens (compute proxy)")
    plt.ylabel("Accuracy on recorded evaluation split (%)")
    plt.tight_layout()
    plt.savefig(output / "accuracy_vs_tokens.png", dpi=160)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Plot recorded CTTR-VPS measurements.")
    parser.add_argument("--results", default=OUTPUT_DIR)
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    args = parser.parse_args()
    create_plots(load_result_rows(args.results), args.output_dir)
    print(f"Saved three plots to {args.output_dir}.")


if __name__ == "__main__":
    main()
