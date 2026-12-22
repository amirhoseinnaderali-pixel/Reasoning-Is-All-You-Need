# Original Experimental Conditions

The original README describes five conditions:

| Arm | Historical description |
|---|---|
| A0 | Single-pass generation. |
| A1 | Eight-way multi-sampling with candidate selection. |
| A2 | Self-refinement without execution feedback. |
| A3 | Execution-based refinement. |
| A4 | Full multi-model CTTR-VPS pipeline. |

The committed YAML records additional harness settings: a single-pass baseline, eight samples, three self-refinement rounds, five execution-refinement rounds, and a CTTR-VPS configuration with three planning rounds, five generation rounds, and 20 candidates per round. The original source includes multiple optimizer calls and a debugger pool.

These settings document the historical protocol; they are not proof that every configured call succeeded. Available branches contain no task-level run archive or judge outputs. The rewritten methods use a 16-call ceiling, five candidate generations, one refinement, and at most five repairs. These are new bounded comparisons, not a replication of A0-A4.
