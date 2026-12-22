# Pipeline

The rewritten entry point is `main.py`. It loads one problem statement and separates public examples from any explicitly supplied hidden tests. `reasoning.py` runs a selected method and receives only the statement and public examples. `model.py` makes direct Gemini or Ollama-compatible calls and records provider usage. `evaluate.py` compiles and runs C++ only inside Docker. `plot.py` reads timestamped real-run CSV files.

The full method performs up to three sequential model plans, five candidate generations, one refinement, and five debugging calls. Every model call uses the same per-problem call counter. Public-test feedback can guide selection and debugging; hidden tests, if provided, are used only after the method returns.

## Original pipeline

The historical implementation used multi-model planning, five 20-attempt generation phases, four optimization passes, visible-test selection, and a multi-model debugger. Historical source and configurations are preserved in Git history and `configs/`. The public benchmark only contains sample tests, so success on this data is not hidden-judge correctness.
