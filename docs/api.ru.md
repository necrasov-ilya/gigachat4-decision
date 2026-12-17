# API движка Decision

[Быстрый старт](README.ru.md) · [English](api.md) · Русский

## HTTP

`make serve` запускает сервер на `127.0.0.1:8791`. Отправьте JSON на `POST /v1/systemone`. Для каждого вопроса из `questions` модель независимо оценивает один и тот же текст `state`.

```json
{
  "state": "Заказ получил, но деньги за него списали дважды. Верните второе списание.",
  "questions": {
    "route": {
      "type": "choice",
      "instructions": "Куда направить обращение?",
      "criteria": {"delivery": "Доставка", "billing": "Оплата и возвраты", "login": "Вход в аккаунт"}
    }
  }
}
```

Победивший вариант (`billing`) будет в `answers.route.choice`. [Пример со всеми четырьмя типами вопросов](../examples/refund.json).

| `type` | Что передать в `criteria` | Что читать в `answers[name]` |
| :--- | :--- | :--- |
| `choice` | Ключ → описание варианта | `choice`: ключ лучшего варианта |
| `noul` | Для «да» и «нет» поле можно опустить или описать ключи `true` и `false` | `noul`: вероятность ответа «да» |
| `score` | Список уровней по порядку | `level`: наиболее вероятный индекс, `score`: средний индекс. Отсчёт с нуля |
| `ranking` | Ключ → описание варианта | `ranking`: ключи от лучшего к худшему |

Сумма `probabilities` равна единице **среди заданных вариантов**. `confidence` — наибольшее из этих значений. `option_mass` показывает, какая доля вероятности приходилась на метки во всём словаре до коррекции и нормализации. При перепроверке движок усредняет `option_mass` за два прохода. Для оценки вероятности правильного ответа нужна отдельная калибровка.

Сервер принимает только текст: 1–64 вопроса в запросе, по 2–26 вариантов на каждый. Максимальный размер тела запроса — 1 МиБ. Если варианты заданы неверно или вопрос вместе с шаблоном занимает больше 4096 токенов, сервер отклоняет запрос и возвращает HTTP 400 с полем `error`.

## Python

В корне проекта выполните `make build`, затем запустите `uv run --with-requirements requirements.txt python`. Python загрузит модель в отдельном локальном процессе.

```python
import json
from pathlib import Path
from decision import load

request = json.loads(Path('examples/refund.json').read_text(encoding='utf-8'))
with load(profile='single') as engine:
    result = engine.decide(request)
    print(result['answers']['route']['choice'])  # billing
```

Для пакета запросов используйте `engine.decide_many(requests)`. Ответы придут в исходном порядке. Загружайте модель один раз и вызывайте методы последовательно.

## Профили и файлы

- `make demo` один раз выполнит пример с возвратом. `make serve ARGS='--profile adaptive --port 8792'` запустит дополнительный профиль на другом порту.
- `single` оценивает вопрос за один проход. Для [тональности по отношению к объекту](../examples/sentiment.json) передайте `state` в виде `{ "text": "…", "entity": "…" }` и вопрос `choice` с ключами `Отрицательная`, `Нейтральная`, `Положительная` или их английскими аналогами. `adaptive` перепроверит ответ, только если он нейтральный или `confidence` ниже 70 %. Число перепроверок — в `usage.reviews`. [Методика измерений](../bench/README.ru.md).
- Сборка использует [закреплённую версию llama.cpp](https://github.com/ajpqs/test_llama.cpp/tree/0541e50e2fd463b376a3332fd891243aa5ce9c6a). Для запуска с локальными файлами укажите в `GGUF` путь к [Mixed20](https://huggingface.co/necrasov-ilya/GigaChat4-37B-A4B-NKSV-GGUF), а в `TOKENIZER_DIR` — каталог с `tokenizer.json`, `tokenizer_config.json` и `chat_template.jinja` из [этой ревизии](https://huggingface.co/ai-sage/GigaChat4-37B-A4B-bf16/tree/e8f40e01f289d9bd71b10a21ca3fbad8a8f0d6dc). Если опустить один из параметров, движок скачает нужные файлы сам.

```sh
make serve ARGS="--model '$GGUF' --source '$TOKENIZER_DIR'"
```
