import os
import time


def _environment_key(single_name, list_name):
    value = os.getenv(single_name, "") or os.getenv(list_name, "")
    return value.split(",")[0].strip()


def _token_count(value, name):
    if value is None:
        raise RuntimeError(f"The model provider did not report {name} usage.")
    return int(value)


def generate(model, prompt, max_tokens, temperature=0.2):
    started = time.perf_counter()

    if model.startswith("gemini-"):
        api_key = _environment_key("GOOGLE_API_KEY", "GOOGLE_API_KEYS")
        if not api_key:
            raise RuntimeError("Set GOOGLE_API_KEY or GOOGLE_API_KEYS to call Gemini.")

        from google import genai

        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config={
                "temperature": temperature,
                "max_output_tokens": max_tokens,
            },
        )
        usage = response.usage_metadata
        if usage is None:
            raise RuntimeError("The model provider did not report token usage.")
        text = response.text or ""
        input_tokens = _token_count(usage.prompt_token_count, "input-token")
        output_tokens = _token_count(usage.candidates_token_count, "output-token")
    else:
        import requests

        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        api_key = _environment_key("OLLAMA_API_KEY", "OLLAMA_API_KEYS")
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        response = requests.post(
            f"{base_url}/api/generate",
            headers=headers,
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "num_predict": max_tokens,
                },
            },
            timeout=(10, 120),
        )
        response.raise_for_status()
        result = response.json()
        text = result.get("response", "")
        input_tokens = _token_count(result.get("prompt_eval_count"), "input-token")
        output_tokens = _token_count(result.get("eval_count"), "output-token")

    return {
        "text": text,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "runtime": time.perf_counter() - started,
        "usage_source": "provider",
    }
