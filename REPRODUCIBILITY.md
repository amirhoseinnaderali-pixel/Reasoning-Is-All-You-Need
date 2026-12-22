# Reproducibility

Install the listed Python packages and make the `gcc:14` Docker image available locally. The evaluator uses `--pull=never`; it will not download an image.

Set `GOOGLE_API_KEY` (or `GOOGLE_API_KEYS`) for Gemini. Non-Gemini models use the Ollama-compatible endpoint in `OLLAMA_BASE_URL` and may use `OLLAMA_API_KEY`. Keep credentials in the environment, not in source files.

Run `python main.py --demo` to check the workflow offline. Real experiments require an explicit `--limit`, `--method`, or `--all` command and may incur provider charges. Each method/problem has a 16-call ceiling, and the full default method uses at most 14 calls.

Result CSVs record the method, problem, models, correctness split, provider token usage, call count, candidate count, debugging attempts, runtime, and seed. The current benchmark supplies public examples only; its accuracy is not hidden/full-judge accuracy.
