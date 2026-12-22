# CSV Result Fields

Each experiment writes one row per problem and method:

`problem_id`, `method`, `model`, `correct`, `evaluation_split`, `input_tokens`, `output_tokens`, `total_tokens`, `model_calls`, `candidates`, `debug_attempts`, `debug_initially_failed`, `debug_repaired`, `runtime`, `seed`, and `status`.

`correct` is blank when no test cases are available. `evaluation_split` is `hidden` only when a dataset explicitly supplies hidden cases; otherwise it is `public_samples` or `none`. Public-sample correctness is not a hidden-judge result.

Debugging success is the number of initially failing programs repaired to pass all available visible tests divided by the number of initially failing programs for which debugging was attempted. Summary output prints both counts.
