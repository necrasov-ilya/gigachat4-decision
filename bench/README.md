# Reproduce the measurements

[Quick start](../README.md) · English · [Русский](README.ru.md)

Run from the repository root:

```sh
make bench                       # single, the primary profile
make bench ARGS='--profile adaptive'
make bench ARGS='--profile base'
make bench ARGS='--profile original'
```

To use local files, set `GGUF` to the Mixed20 file and `TOKENIZER_DIR` to the directory containing `tokenizer.json`, `tokenizer_config.json` and `chat_template.jinja` from [the pinned revision](https://huggingface.co/ai-sage/GigaChat4-37B-A4B-bf16/tree/e8f40e01f289d9bd71b10a21ca3fbad8a8f0d6dc).

```sh
make bench ARGS="--profile single --model '$GGUF' --source '$TOKENIZER_DIR'"
```

Each run prints aggregate JSON for both sets. Compare it with `profiles` in [results.json](results.json). `reviews` counts extra passes. The archived `original` run used the pilot prompt on Razvilka short only. For identical prompts we reused predictions across runs. Batch composition and backend differences can change close decisions.

## What the two sets measure

**[Razvilka short](https://huggingface.co/datasets/artemsnegirev/razvilka)** covers all 735 rows of `data/test.jsonl` in file order. We used 120 questions in the pilot. After reviewing errors on the full set, we revised the entity sentiment prompt and **reran the same 735 questions**. On the 50 entity questions, `single` corrected 19 errors from `base` and introduced two. Both new profiles matched `base` on the other 685 questions.

**[RuSentNE-2023](https://github.com/dialogue-evaluation/RuSentNE-evaluation)** (Golubev, Rusnachenko & Loukachevitch, MIT) tests entity sentiment separately. We sampled 180 previously unused validation sentences, 60 per class. Both new profiles got 120 right. Of the 60 neutral sentences, `base` identified 56, `single` 41 and `adaptive` 37.

We chose the `base` templates on 240 external development questions. We selected the default profile on 150 separate RuSentNE training sentences, 50 per class. `single` got 97 right and `adaptive` got 95. All runs used the same Mixed20 weights.

## How the profiles differ

`original` scores a letter for every question. `base` uses yes/no tokens for binary questions and digits for scales of up to ten levels. `single` adds an entity-specific prompt for three-way sentiment: it subtracts each label’s mean development log probability from its current log probability before normalizing.

`adaptive` rechecks neutral or low-confidence (<70%) sentiment decisions with the `base` prompt. It centers the second pass separately, aligns labels by name and averages the two log scores before softmax. The other questions still take one pass.

## Data and scoring

[The script](evaluate.py) fetches only the three source files, checks SHA-256 on every run and caches them under `$XDG_CACHE_HOME/gigachat4-decision/bench` (default `~/.cache/gigachat4-decision/bench`). It also verifies the hashes of both ordered, label-free request sets. Only request bodies reach the runner.

For RuSentNE, exclude sentences matching any training or short-set text by the first 80 normalized letters (case-fold, map `ё` to `е`, strip punctuation, whitespace and digits). Ignore the entity when checking overlaps. In negative, neutral, positive order, take 60 unique prefixes per class in ascending SHA-256 order of `entity/validation/{i}` (zero-based data row). Sort the final set by SHA-256 of `validation/{i}`. Reuse the short set’s three-way sentiment question.

Accuracy is the fraction of correct top choices. Ties go to the lexicographically smallest key. For scales, the scorer uses the most probable level. For rankings, it uses the first item. We cross-checked the archived short-set scores with the [FRIDA v0.1.0 evaluator](https://github.com/ai-forever/FRIDA/blob/v0.1.0/benchmarks/razvilka/razvilka_eval.py).
