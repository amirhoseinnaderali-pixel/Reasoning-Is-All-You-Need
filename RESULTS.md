# Results and Evidence

## Historical material

The repository's historical audit mentions A0 single-pass at 5%, A3 execution refinement at 15%, and A4 CTTR-VPS at 25%. The `RESULTS.md` from the prior research-harness revision states that task-level rows and denominators are unavailable and therefore omits those numbers. The audit also refers to uncertainty intervals in the README, but no such intervals are present in the tracked README.

These conflicting summaries are retained as provenance, not accepted as independently verified measurements. The older claims that the first four runs were correct and that success was about 80% are explicitly documented in the historical report as unsupported by judge records.

## Evidence available in Git

- 94 transformed task records from the `HumanLastCodeExam/ioi` source dataset; 61 have public sample cases.
- Four historical planning files containing 14 retained plan records.
- Four generated-code files containing 54 labeled code variants.
- Original A0-A4 descriptions, configurations, source code, and research reports in Git history.

These artifacts show that the pipeline was developed and exercised. They do not establish hidden-test accuracy, exact API calls, tokens, runtime, or a compute-matched comparison. No task-level raw experiment CSV or judge archive is tracked.

## Rewritten implementation

No new research experiment has been run for this rewrite. The offline demo is synthetic, is labeled in its output, and does not create result files. Newly executed experiments write real measurements to timestamped CSV files; no historical values are inserted into evaluation code.
