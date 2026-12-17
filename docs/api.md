# Decision API

[Quick start](../README.md) · English · [Русский](api.ru.md)

## HTTP

`make serve` listens on `127.0.0.1:8791`. Send a JSON object to `POST /v1/systemone`. Each named question evaluates the same `state` independently.

```json
{
  "state": "I received my order, but I was charged twice. Please refund the second charge.",
  "questions": {
    "route": {
      "type": "choice",
      "instructions": "Which department should handle this request?",
      "criteria": {"delivery": "Delivery", "billing": "Payments and refunds", "login": "Account access"}
    }
  }
}
```

Read `answers.route.choice` for the winning key (`billing`). [Try all four question types](../examples/refund.en.json).

| `type` | `criteria` | Fields under `answers[name]` |
| :--- | :--- | :--- |
| `choice` | Key → description | `choice`: winning key |
| `noul` | Omit for yes/no, or describe `true` and `false` | `noul`: probability of yes |
| `score` | Ordered list of levels | `level`: most likely index, `score`: mean index, both zero-based |
| `ranking` | Key → description | `ranking`: keys from best to worst |

`probabilities` sum to one **among the supplied options**. `confidence` is the highest of these values. `option_mass` is the total probability assigned to the label tokens before correction or restriction, averaged across passes. Estimating the probability of a correct answer requires separate calibration.

The endpoint accepts text only: 1–64 questions per request, 2–26 options per question and up to 1 MiB per request body. The server rejects invalid options and rendered prompts over 4,096 tokens with HTTP 400 and an `error` field.

## Python

Run `make build` from the repository root, then start `uv run --with-requirements requirements.txt python`. The Python API loads the model directly in a local worker.

```python
import json
from pathlib import Path
from decision import load

request = json.loads(Path('examples/refund.en.json').read_text(encoding='utf-8'))
with load(profile='single') as engine:
    result = engine.decide(request)
    print(result['answers']['route']['choice'])  # billing
```

For batches, use `engine.decide_many(requests)`. Replies keep input order. Reuse one context and serialize calls.

## Profiles and files

- `make demo` runs the Russian refund example once. `make serve ARGS='--profile adaptive --port 8792'` starts the optional profile on a different port.
- `single` takes one pass. For [entity sentiment](../examples/sentiment.en.json), pass `state` as `{ "text": "…", "entity": "…" }` with `choice` keys `negative`, `neutral`, `positive` or their Russian equivalents. `adaptive` rechecks only neutral choices or those with confidence below 70%. See `usage.reviews` and the [evaluation method](../bench/README.md).
- The build uses a [pinned llama.cpp fork](https://github.com/ajpqs/test_llama.cpp/tree/0541e50e2fd463b376a3332fd891243aa5ce9c6a). To reuse local files, set `GGUF` to [Mixed20](https://huggingface.co/necrasov-ilya/GigaChat4-37B-A4B-NKSV-GGUF) and `TOKENIZER_DIR` to the directory containing `tokenizer.json`, `tokenizer_config.json` and `chat_template.jinja` from [this revision](https://huggingface.co/ai-sage/GigaChat4-37B-A4B-bf16/tree/e8f40e01f289d9bd71b10a21ca3fbad8a8f0d6dc). Omit either flag to download the corresponding files.

```sh
make serve ARGS="--model '$GGUF' --source '$TOKENIZER_DIR'"
```
