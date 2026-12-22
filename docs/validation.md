# Validation

The offline test suite uses deterministic mock model responses and mocked container results. It checks all methods, call and token accounting, call/debug limits, public/hidden test separation, wrong outputs, compile errors, timeouts, CSV summaries, plotting, and the synthetic demo.

Real generated code is never executed on the host. Docker checks use `--network=none`, a read-only container filesystem, a read-only mount for execution, memory/CPU/process limits, and `--pull=never`.

No provider request is made by the test suite. New real runs require explicit CLI arguments, provider credentials, and a locally available `gcc:14` image.
