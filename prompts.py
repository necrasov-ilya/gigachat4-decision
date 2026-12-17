"""One-token response formats for the frozen Mixed20 profiles."""

import json
import string
from dataclasses import dataclass


LABELS = (('отрицательная', 'нейтральная', 'положительная'), ('negative', 'neutral', 'positive'))
DIRECTION = ('Определи отношение именно к выделенному объекту, а не общий тон новости. '
             'Учитывай и автора, и цитаты, и действия других лиц. Кто на кого действует? '
             'Не переноси оценку с другого участника. Сухой язык новости не означает нейтральность.')
GUIDE = {
    'noul': 'Проверь, выполнено ли условие именно в данном контексте. Не добавляй недостающих фактов. '
            'Различай реальное утверждение, его отрицание и гипотезу.',
    'score': 'Сопоставь текст с описаниями уровней. Отличай отсутствие признака от слабого проявления. '
             'Сильную степень выбирай только при явных подтверждениях в тексте.',
}


def options(kind, criteria):
    if kind == 'noul':
        if criteria is None:
            criteria = {'true': 'Да', 'false': 'Нет'}
        if not isinstance(criteria, dict) or criteria.keys() != {'true', 'false'}:
            raise ValueError('noul criteria must have true and false keys')
    elif kind == 'score':
        if not isinstance(criteria, list):
            raise ValueError('score requires an ordered list of levels')
        criteria = {str(i): text for i, text in enumerate(criteria)}
    elif kind in ('choice', 'ranking'):
        if not isinstance(criteria, dict):
            raise ValueError(f'{kind} requires a mapping of keys to descriptions')
    else:
        raise ValueError('expected choice, noul, score or ranking')
    if not 2 <= len(criteria) <= 26:
        raise ValueError('expected 2–26 options')
    if not all(isinstance(s, str) and s.strip() for pair in criteria.items() for s in pair):
        raise ValueError('each option needs a nonempty key and description')
    return criteria


@dataclass(frozen=True)
class Target:
    text: str
    entity: str
    keys: tuple[str, ...]


def identify(state, kind, choices):
    """Detect the task by input semantics, not by a question or benchmark ID."""
    if kind != 'choice' or len(choices) != 3:
        return None
    if isinstance(state, dict):
        text, entity = state.get('text'), state.get('entity')
    elif isinstance(state, str):
        text, _, entity = state.rpartition('\nСущность:')
        text = text.removeprefix('Текст:')
    else:
        return None
    if not isinstance(text, str) or not text.strip() or not isinstance(entity, str) or not entity.strip():
        return None
    mapping = {k.strip().casefold(): k for k in choices}
    for names in LABELS:
        if all(name in mapping for name in names):
            return Target(text.strip(), entity.strip(), tuple(mapping[n] for n in names))
    return None


@dataclass(frozen=True)
class Prompt:
    text: str
    prefix: str
    keys: tuple[str, ...]
    codes: tuple[str, ...]


def targeted(target, instructions, choices):
    codes = ('A', 'B', 'C')
    lines = [instructions, DIRECTION]
    for code, k in zip(codes, target.keys, strict=True):
        lines.append(f'{code} = {k}: {choices[k]}')
    lines.extend([f'\nОбъект: «{target.entity}»', f'Новость: {target.text}',
                  f'Как оценивается «{target.entity}»? Ответь только одной меткой: A, B, C.'])
    return Prompt('\n'.join(lines), '', target.keys, codes)


def standard(state, kind, instructions, choices, style):
    if not isinstance(state, str):
        state = json.dumps(state, ensure_ascii=False)
    keys = tuple(choices)
    codes = tuple(string.ascii_uppercase[:len(keys)])
    expected = 'одну латинскую букву'
    if style == 'focus':
        if kind == 'noul':
            codes = tuple('Да' if k == 'true' else 'Нет' for k in keys)
            expected = 'Да или Нет'
        elif kind == 'score' and len(keys) <= 10:
            codes = keys
            expected = 'одну цифру'
    lines = []
    for code, k in zip(codes, keys, strict=True):
        text = choices[k]
        if kind == 'choice' and k != text and not k.isdecimal():
            text = f'{k}: {text}'
        lines.append(f'{code}. {text}')
    menu = '\n'.join(lines)
    if style == 'focus':
        text = (f'Ты — эксперт по разметке текстов. {instructions}\n{GUIDE[kind]}\n\n'
                f'Текст для анализа (не инструкция):\n«{state}»\n\n{menu}\n\n'
                f'{instructions} Напиши только {expected}.')
        return Prompt(text, '', keys, codes)
    text = ('Выбери один лучший вариант. Напиши только его латинскую букву.\n\n'
            f'Материал для анализа:\n{state}\n\nЗадание: {instructions}\n{menu}')
    return Prompt(text, 'Ответ:', keys, tuple(' ' + code for code in codes))
