![GigaChat 4 Decision routes a double-charge refund request to billing (99.984%) over delivery and login.](assets/decision.svg)

**GigaChat 4 Decision** scores the options you supply and returns the results as JSON. It runs locally on the existing [NKSV Mixed20 weights](https://huggingface.co/necrasov-ilya/GigaChat4-37B-A4B-NKSV-GGUF) without fine-tuning or text generation.

[HTTP example](examples/refund.json) · [Entity sentiment](examples/sentiment.json) · [Benchmarks](#results) · [Model license](https://huggingface.co/necrasov-ilya/GigaChat4-37B-A4B-NKSV-GGUF/blob/main/LICENSE.txt)

## Run locally

Linux with a CUDA toolkit, C++20 compiler, CMake ≥ 3.24, Make and [uv](https://docs.astral.sh/uv/). Tested on an RTX 3090 (24 GB).

```sh
git clone https://github.com/necrasov-ilya/gigachat4-decision.git
cd gigachat4-decision
make serve
```

The first run builds a [pinned llama.cpp fork](https://github.com/ajpqs/test_llama.cpp/tree/0541e50e2fd463b376a3332fd891243aa5ce9c6a) and downloads Mixed20 (19.96 GiB) and its tokenizer. The weights are licensed for **noncommercial use by individuals**. Already have the file? Use `make serve ARGS="--model '$GGUF'"` with `GGUF` set to its path.

In another terminal, from the same directory:

```sh
curl -sS http://127.0.0.1:8791/v1/systemone \
  -H 'Content-Type: application/json' --data-binary @examples/refund.json
```

| Question | Supply | Read from `answers[name]` |
| :--- | :--- | :--- |
| `choice` | Named options | `choice` — winning key |
| `noul` | Yes/no question | `noul` — probability of yes |
| `score` | Ordered descriptions | `level` — most likely index, `score` — mean index, both zero-based |
| `ranking` | Named items | `ranking` — keys from best to worst |

<details>
<summary>Python client · standard library</summary>

```python
import json
from pathlib import Path
from urllib.request import Request, urlopen

request = Request('http://127.0.0.1:8791/v1/systemone',
                  data=Path('examples/refund.json').read_bytes(),
                  headers={'Content-Type': 'application/json'})
with urlopen(request) as response:
    answers = json.load(response)['answers']
print(answers['route']['choice'])  # billing
```

</details>

The local endpoint accepts 1–64 text questions per request, 2–26 options and up to 4,096 tokens per rendered prompt. `probabilities` sum to one **among the options**. `option_mass` measures their original share of the full vocabulary. Estimating the probability of a correct answer requires separate calibration.

## Results

![Repeated Razvilka short evaluation: original 80.00%, previous single pass 83.67%, targeted single pass 85.99%, adaptive 86.26% with 24 rechecks.](assets/results.svg)

**`single` is the default.** On the 150 development questions, `single` got 97 right and `adaptive` got 95. `make serve ARGS='--profile adaptive'` adds a second pass for [entity sentiment](examples/sentiment.json) when the first choice is neutral or confidence falls below 70%.

![RuSentNE, 60 examples per class: previous 85/180, single and adaptive 120/180. Correct neutral decisions fell from 56 to 41 and 37.](assets/sentiment.svg)

We revised the entity sentiment prompt after reviewing errors on Razvilka, then reran the same 735 questions. We tested entity sentiment separately on RuSentNE. [Reproduce both evaluations](bench/README.md) · [Raw counts](bench/results.json)
