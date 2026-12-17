# gigachat4-decision

GigaChat 4 scores the options you supply and returns the results as JSON. The engine runs locally on Mixed20 weights without fine-tuning or text generation.

<p align="center">
  <a href="https://huggingface.co/necrasov-ilya/GigaChat4-37B-A4B-NKSV-GGUF"><img src="assets/gguf.png" width="99" height="20" alt="GGUF: Mixed20"></a>&nbsp;
  <img src="assets/python.png" width="92" height="20" alt="Python ≥ 3.10">&nbsp;
  <img src="assets/cpp.png" width="62" height="20" alt="C++20">
</p>

<p align="center">
  English · <a href="docs/README.ru.md">Русский</a>
</p>

## One request, four decisions

![A customer asks for a refund after being charged twice. The model picks billing, detects a refund request (99.22%), counts two charges and ranks help articles b, a, c.](assets/decision.en.png)

[Example request](examples/refund.en.json) · [HTTP and Python API](docs/api.md) · [Entity sentiment](examples/sentiment.en.json)

## Quick start

Linux, CUDA toolkit, a C++20 compiler, CMake ≥ 3.24, Make and [uv](https://docs.astral.sh/uv/). Tested on an RTX 3090 (24 GB).

```sh
git clone https://github.com/necrasov-ilya/gigachat4-decision.git
cd gigachat4-decision
make serve
```

The first run builds the engine and downloads the tokenizer and [Mixed20](https://huggingface.co/necrasov-ilya/GigaChat4-37B-A4B-NKSV-GGUF) (19.96 GiB). The [model license](https://huggingface.co/necrasov-ilya/GigaChat4-37B-A4B-NKSV-GGUF/blob/main/LICENSE.txt) limits use to noncommercial purposes by individuals.

From another terminal in the same directory:

```sh
curl -sS http://127.0.0.1:8791/v1/systemone \
  -H 'Content-Type: application/json' --data-binary @examples/refund.en.json
```

## Results

![Razvilka short, 735 items: original 80.00%, base 83.67%, single 85.99%, adaptive 86.26%.](assets/results.png)

**`single` is the default.** We chose it on 150 examples from the RuSentNE training set. `single` got 97 right and `adaptive` got 95.

We revised the entity sentiment prompt after reviewing errors on Razvilka, then reran the same 735 questions. `single` got 632 right in one pass. `adaptive` rechecked 24 answers and scored 634 out of 735.

![RuSentNE: base scored 85/180, single and adaptive scored 120/180. Correct neutral decisions fell from 56 to 41 and 37 out of 60.](assets/sentiment.png)

The separate RuSentNE evaluation used 60 examples per class. Both profiles improved recall for positive and negative sentiment. Neutral recall fell for both. [Reproduce the measurements](bench/README.md) · [Raw counts](bench/results.json)
