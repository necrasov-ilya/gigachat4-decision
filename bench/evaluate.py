"""Score Razvilka short and a sentence-disjoint, class-balanced RuSentNE slice."""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen


CACHE = Path(os.environ.get('XDG_CACHE_HOME') or Path.home() / '.cache') / 'gigachat4-decision/bench'
RUSENTNE = 'https://raw.githubusercontent.com/dialogue-evaluation/RuSentNE-evaluation/f4c4ddaf36e228216a76778864d732213f28c693/'
RAZVILKA = 'https://huggingface.co/datasets/artemsnegirev/razvilka/resolve/c15227a7e03bf33c2bc4750721ca79467b4469eb/'
SOURCES = {
    'razvilka.jsonl': (RAZVILKA + 'data/test.jsonl',
                       '0cfca0d07d1d4db2dc3a54663c7dd6f539b9a4e0fda1bf3f654580de2e64b5fc'),
    'rusentne-train.tsv': (RUSENTNE + 'train_data.csv',
                           '75c443abcdee178b4e2ac2cbdd63179f9202347b9cc49a652e2f164bb8b8a31d'),
    'rusentne-validation.tsv': (RUSENTNE + 'validation_data_labeled.csv',
                                'e52595886128a46a12f53c174abc8b17347b9e4685e56905d09817c41f5c1252'),
}
LABELS = {'-1': 'Отрицательная', '0': 'Нейтральная', '1': 'Положительная'}


def fetch(name):
    url, expected = SOURCES[name]
    path = CACHE / name
    cached = path.is_file()
    with (path.open('rb') if cached else urlopen(url, timeout=60)) as stream:
        data = stream.read(3 * 1024 * 1024)  # All three pinned files are smaller than 3 MiB each.
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f'SHA-256 mismatch: {path if cached else url}')
    if not cached:
        CACHE.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=CACHE) as tmp:
            staged = Path(tmp) / name
            staged.write_bytes(data)
            staged.replace(path)
    return path


@dataclass(frozen=True)
class Item:
    uid: str
    request: dict
    gold: str
    group: str


def check_inputs(items, expected):
    """Check request contents, option order and batch order against the original unlabelled run."""
    digest = hashlib.sha256()
    for item in items:
        line = json.dumps({'id': item.uid, 'request': item.request}, ensure_ascii=False)
        digest.update((line + '\n').encode())
    if digest.hexdigest() != expected:
        raise ValueError('Reconstructed requests differ from the measured split')


def razvilka():
    items = []
    with fetch('razvilka.jsonl').open(encoding='utf-8') as f:
        for row in map(json.loads, f):
            gold = json.loads(row['gold'])
            key = str(gold).lower() if isinstance(gold, bool) else str(gold)
            group = 'entity_sentiment' if row['task'] == 'entity_sentiment' else 'other'
            items.append(Item(row['id'], json.loads(row['request']), key, group))
    check_inputs(items, '6ac7005f75dd253fb3e9a7cc558c481681450b2325a2c226a2d1587d033c61b0')
    return items


def prefix(text):
    return re.sub(r'[\W\d_]+', '', text.casefold().replace('ё', 'е'))[:80]


def digest(text):
    return hashlib.sha256(text.encode()).digest()


def rusentne(short):
    # Reuse the public question, never a source sentence or answer.
    question = next(q for item in short for q in item.request['questions'].values()
                    if q['type'] == 'choice' and q['criteria'].keys() == set(LABELS.values()))
    blocked = {prefix(item.request['state'].removeprefix('Текст: ').partition('\nСущность: ')[0])
               for item in short}
    with fetch('rusentne-train.tsv').open(encoding='utf-8', newline='') as f:
        blocked.update(prefix(row['sentence']) for row in csv.DictReader(f, delimiter='\t'))
    with fetch('rusentne-validation.tsv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f, delimiter='\t'))
    order = sorted(range(len(rows)), key=lambda i: digest(f'entity/validation/{i}'))
    items = []
    for label, group in zip(LABELS, ('negative', 'neutral', 'positive'), strict=True):
        count = 0
        for i in order:
            row = rows[i]
            if row['label'] != label:
                continue
            key = prefix(row['sentence'])
            if not key or key in blocked:
                continue
            blocked.add(key)
            state = f"Текст: {row['sentence']}\nСущность: {row['entity']}"
            request = {'state': state, 'questions': {'sentiment': question}}
            items.append(Item(f'validation/{i}', request, LABELS[label], group))
            count += 1
            if count == 60:
                break
    items.sort(key=lambda item: digest(item.uid))
    check_inputs(items, '0a7e0f8ad820fa1e309f9b1d434fff6eaf875c62ceca908037560b7d9e6269ff')
    return items


def score(items, responses):
    totals, hits = Counter(), Counter()
    reviews = 0
    for item, response in zip(items, responses, strict=True):
        (name, question), = item.request['questions'].items()
        probs = response['answers'][name]['probabilities']
        criteria = question['criteria']
        keys = {str(i) for i in range(len(criteria))} if question['type'] == 'score' else criteria.keys()
        if (probs.keys() != keys or not all(0 <= p <= 1 for p in probs.values())
                or not math.isclose(sum(probs.values()), 1, abs_tol=1e-5)):
            raise ValueError(f'{item.uid}: invalid option probabilities')
        winner = min(probs, key=lambda k: (-probs[k], k))
        totals[item.group] += 1
        hits[item.group] += winner == item.gold
        reviews += response['usage']['reviews']
    correct = sum(hits.values())
    return {'correct': correct, 'n': len(items), 'accuracy': round(correct / len(items), 6),
            'reviews': reviews, 'by_group': {k: {'correct': hits[k], 'n': n} for k, n in totals.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', choices=('single', 'adaptive', 'base', 'original'), default='single')
    parser.add_argument('--model', type=Path, help='local Mixed20 GGUF')
    parser.add_argument('--source', type=Path, help='directory with the pinned tokenizer, config and chat template')
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from decision import load

    short = razvilka()
    external = rusentne(short)
    results = {}
    with load(model=args.model, source=args.source, profile=args.profile) as engine:
        for name, items in [('rusentne_balanced', external), ('razvilka_short', short)]:
            responses = engine.decide_many([item.request for item in items])
            results[name] = score(items, responses)
    print(json.dumps({args.profile: results}, indent=2))


if __name__ == '__main__':
    main()
