# CTTR-VPS
Collective Test-Time Reasoning for Verified Program Synthesis

## Research Question

Can multiple reasoning strategies, candidate generation, execution feedback, and debugging improve program synthesis on algorithmic problems?

## Main Idea

CTTR-VPS combines algorithm plans from several models, generates alternative C++ solutions, checks them with public examples, and asks for bounded repairs when visible tests fail. The final score is based on program output, not a model's opinion.

For example, if a generated sum program prints `a-b` instead of `a+b`, the sandbox reports the public input and mismatched output. The model receives that visible feedback and can return a corrected program.

## Pipeline

```mermaid
flowchart TD
    P[Problem statement] --> A[Up to three model plans]
    A --> G[Generate candidate programs]
    G --> V[Run public sample tests in Docker]
    V --> S[Select the strongest candidate]
    S --> R[One bounded refinement]
    R --> D[Limited debugging from visible feedback]
    D --> F[Final program]
    F --> H[Hidden tests at final evaluation only, if supplied]
```

The committed benchmark has no hidden-test archive, so current runs score public sample cases and label them as such.

## Methods

| Method | Procedure |
|---|---|
| `baseline` | One program generation. |
| `repeated_sampling` | Generate independent programs from one model and select with public examples. |
| `planning` | Ask one model for an algorithm plan, then generate one program. |
| `verification` | Generate one program and check it on public examples. |
| `debugging` | Generate one program and allow bounded repairs from public-test feedback. |
| `full` | Multiple model plans, candidate generation, visible-test selection, one refinement, and limited debugging. |

These are bounded rewrite methods, not a claim that the historical A0–A4 runs were reproduced. The original arms were A0 single-pass, A1 eight-way sampling, A2 self-refinement, A3 execution refinement, and A4 CTTR-VPS.

## Experimental Setup

`ioi_multi_view.json` contains 94 transformed tasks from `HumanLastCodeExam/ioi`, linked to Codeforces-hosted IOI contest problems. It has 61 public sample cases across 61 tasks and no hidden tests. The original model pools included Gemini, DeepSeek, Qwen, GPT-OSS, GLM, Kimi, and MiniMax. The editable default uses Gemini 2.5 Flash, Gemini 2.5 Pro, and Gemini 2.0 Flash.

Each method is limited to 16 model calls, 2,048 output tokens per call, and five debugging attempts. The full method uses at most 14 calls with the default candidate count. These are maximum request limits, not equal realized token use, FLOPs, latency, or price. Provider-reported tokens are recorded for real calls; mock token counts are synthetic and never saved as research results.

Generated C++ is compiled and run only in a no-network Docker container with CPU, memory, process, and filesystem restrictions. Docker image `gcc:14` must already be present; the program does not download it.

## Results

No historical task-level result archive is tracked, and historical documents disagree. `RESEARCH_AUDIT.md` mentions A0=5%, A3=15%, and A4=25%, while `RESULTS.md` says the raw rows and denominators are unavailable and omits the numbers. Treat those figures as unverified historical summaries, not reproduced findings. Older “first four runs” and “about 80%” statements are also documentation-only. No new research results are included.

## How to Run

```bash
pip install -r requirements.txt
python main.py --demo
python main.py --limit 5
python main.py --method baseline
python main.py --method full
python main.py --all
python plot.py
```

The demo is offline, uses deterministic mock model and evaluator functions, and writes no CSV. Real runs require provider credentials in environment variables and a local Docker image. They may incur provider charges. Real CSV files are saved under `results/`; plots are made only from those files.

## Limitations

Public samples are not a hidden judge, and many tasks have no sample cases. Accuracy on public samples is not full problem correctness. The original pipeline used much larger, inconsistently documented call plans; this rewrite's smaller limits are explicit changes for bounded, understandable reruns. Model capabilities and costs differ, so equal ceilings do not make compute equal. The historical accuracy claims cannot be verified without raw outputs.

## References

- Dataset: [HumanLastCodeExam/ioi](https://huggingface.co/datasets/HumanLastCodeExam/ioi)
- Original task links are stored in the benchmark metadata and point to [Codeforces](https://codeforces.com/).
- Historical method and artifact audit: [`docs/research_report.md`](docs/research_report.md), [`CITATION.cff`](CITATION.cff).
