# gigachat4-decision

GigaChat 4 оценивает предложенные варианты ответа и возвращает результат в JSON. Движок работает локально на весах Mixed20 без дообучения и генерации текста.

<p align="center">
  <a href="https://huggingface.co/necrasov-ilya/GigaChat4-37B-A4B-NKSV-GGUF"><img src="../assets/gguf.png" width="99" height="20" alt="GGUF: Mixed20"></a>&nbsp;
  <img src="../assets/python.png" width="92" height="20" alt="Python ≥ 3.10">&nbsp;
  <img src="../assets/cpp.png" width="62" height="20" alt="C++20">
</p>

<p align="center">
  <a href="../README.md">English</a> · Русский
</p>

## Один запрос, четыре решения

![Клиент просит вернуть повторное списание. Модель выбирает отдел оплаты (99,984 %), распознаёт просьбу о возврате (99,32 %), насчитывает два списания и ранжирует статьи: b, a, c.](../assets/decision.ru.png)

[Пример запроса](../examples/refund.json) · [API для HTTP и Python](api.ru.md) · [Тональность по отношению к объекту](../examples/sentiment.json)

## Быстрый старт

Понадобятся Linux, CUDA Toolkit, компилятор C++20, CMake ≥ 3.24, Make и [uv](https://docs.astral.sh/uv/). Проверено на RTX 3090 с 24 ГБ памяти.

```sh
git clone https://github.com/necrasov-ilya/gigachat4-decision.git
cd gigachat4-decision
make serve
```

При первом запуске команда соберёт движок, скачает токенизатор и [Mixed20](https://huggingface.co/necrasov-ilya/GigaChat4-37B-A4B-NKSV-GGUF) (19,96 ГиБ). [Лицензия модели](https://huggingface.co/necrasov-ilya/GigaChat4-37B-A4B-NKSV-GGUF/blob/main/LICENSE.txt) разрешает только некоммерческое использование физическими лицами.

Во втором терминале из каталога проекта выполните:

```sh
curl -sS http://127.0.0.1:8791/v1/systemone \
  -H 'Content-Type: application/json' --data-binary @examples/refund.json
```

## Результаты

![Короткая «Развилка», 735 заданий: original — 80,00 %, base — 83,67 %, single — 85,99 %, adaptive — 86,26 %.](../assets/results.ru.png)

**По умолчанию выбран `single`.** На 150 примерах из обучающей части RuSentNE он дал 97 верных ответов, `adaptive` — 95.

После разбора ошибок на «Развилке» мы изменили шаблон для оценки тональности и повторили замер на тех же 735 заданиях. `single` дал 632 верных ответа за один проход. `adaptive` перепроверил 24 ответа и набрал 634 из 735.

![RuSentNE: base — 85/180, single и adaptive — 120/180. Из 60 нейтральных примеров профили распознали 56, 41 и 37 соответственно.](../assets/sentiment.ru.png)

Для отдельной проверки на RuSentNE взяли по 60 примеров каждого класса. Оба профиля лучше распознали положительные и отрицательные оценки. На нейтральных примерах ошибок стало больше. [Как повторить замеры](../bench/README.ru.md) · [Данные](../bench/results.json)
