from pathlib import Path

MODEL_NAMES = [
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-2.0-flash",
]

DATASET_PATH = str(Path(__file__).with_name("ioi_multi_view.json"))
TEMPERATURE = 0.2
MAX_TOKENS = 2048
NUM_CANDIDATES = 5
MAX_DEBUG_ATTEMPTS = 5
MAX_MODEL_CALLS = 16
RANDOM_SEED = 42
OUTPUT_DIR = "results"

DOCKER_IMAGE = "gcc:14"
EXECUTION_TIMEOUT_SECONDS = 5
COMPILATION_TIMEOUT_SECONDS = 30
MEMORY_LIMIT_MB = 512
