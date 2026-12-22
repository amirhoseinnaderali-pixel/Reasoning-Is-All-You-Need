# Research and Evidence Audit

## Research question

Can collective test-time reasoning, candidate selection, execution feedback, and debugging improve objectively verified program synthesis?

## Original contribution

The original code builds multiple views of programming tasks, requests plans from a large mixed-model pool, generates sequential groups of C++ candidates, asks models to optimize candidates, selects using public sample tests, and applies execution-feedback debugging. Its central research idea is combining inference-time reasoning with objective execution feedback rather than relying on model self-evaluation.

The source/configuration describes three planning rounds, five generation phases with 20 attempts per phase, four optimizer passes, and a multi-model debugging stage. These are requested/configured calls, not observed successful-call counts. The legacy optimizer selected the first successful response, and an older debug path examined only the first three tests. The new implementation uses a transparent 16-call cap, five candidates, one refinement, and at most five repair attempts; this is a bounded rewrite, not a reproduction of the old call plan.

## Benchmark

The original preprocessing script loads `HumanLastCodeExam/ioi`. The committed `ioi_multi_view.json` has 94 task records with Codeforces-hosted contest URLs. It contains 61 public sample cases and no hidden-test archive. The four preserved case artifact sets, 14 retained planning records, and 54 labeled code variants are evidence of development, not judge outcomes.

## Historical result claims

One historical audit states A0=5%, A3=15%, and A4=25%; the corresponding raw rows, denominators, and uncertainty intervals are not available in Git. Other historical documents say numerical results were omitted because they could not be reconstructed. The older “first four runs” and “about 80%” statements lack judge records. These claims are preserved as unverified documentation and are not used in the rewritten evaluator.

The existing A0-A4 descriptions are A0 single-pass, A1 eight-candidate sampling, A2 self-refinement, A3 execution-based refinement, and A4 the full CTTR-VPS pipeline. The implementation and descriptions are not perfectly aligned: for example, the old self-refinement code regenerated answers without passing its prior answer forward. This is a methodological limitation, not silently corrected historical evidence.

## Current safeguards

- Only public examples are supplied to candidate selection and debugging.
- Hidden tests, if a future dataset supplies them explicitly, are evaluated after reasoning is complete.
- The current dataset has no hidden tests, so new runs measure public-sample agreement only.
- Generated C++ is evaluated only in a restricted Docker container.
- Real provider usage is taken from provider-reported token counts; offline demo usage is synthetic.
