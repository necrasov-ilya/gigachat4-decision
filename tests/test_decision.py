import math
import unittest

from decision import answer, configuration, needs_review, prepare, unpack


def stance(state, profile='adaptive'):
    question = {'type': 'choice', 'instructions': 'Как оценивают объект?',
                'criteria': {'Positive': 'Одобряют', 'Negative': 'Критикуют', 'Neutral': 'Упоминают'}}
    request = {'state': state, 'questions': {'sentiment': question}}
    return prepare(request, configuration(profile))['sentiment']


class DecisionTests(unittest.TestCase):
    def test_offsets_follow_semantics_when_review_order_changes(self):
        q = stance({'text': 'Жюри отметило «Север».', 'entity': 'Север'})
        config = configuration('adaptive')
        for review, prompt, view in [(False, q.prompt, 'first'), (True, q.review_prompt, 'second')]:
            with self.subTest(view=view):
                # Identical relative evidence in two different label orders.
                expected = {'Negative': -2, 'Neutral': -1, 'Positive': 0}
                prior = dict(zip(expected, config[view]['offset'], strict=True))
                raw = [prior[k] + expected[k] for k in prompt.keys]
                scores, mass = unpack(q, prompt, raw, config, review)
                for key, value in expected.items():
                    self.assertAlmostEqual(scores[key], value)
                self.assertAlmostEqual(mass, sum(math.exp(x) for x in raw))
                self.assertEqual(answer('choice', scores, mass)['choice'], 'Positive')

    def test_review_requires_an_entity_and_a_neutral_or_uncertain_choice(self):
        text = 'Текст: Выставка прошла в Перми.'
        tagged = text + '\nСущность: Перми'
        high_neutral = {'Negative': -5, 'Positive': -5, 'Neutral': 0}
        self.assertFalse(needs_review(stance(text), high_neutral))
        self.assertFalse(needs_review(stance(tagged, 'single'), high_neutral))
        self.assertTrue(needs_review(stance(tagged), high_neutral))
        for p in (0.699, 0.701):
            scores = {'Negative': math.log(p), 'Positive': math.log(0.1), 'Neutral': math.log(0.9 - p)}
            self.assertEqual(needs_review(stance(tagged), scores), p < 0.70)

    def test_mode_is_not_rounded_mean(self):
        result = answer('score', {'0': math.log(.49), '1': math.log(.03), '2': math.log(.48)}, 1)
        self.assertEqual(result['level'], 0)
        self.assertAlmostEqual(result['score'], .99)

    def test_tied_ranking_is_stable_even_for_tiny_raw_probabilities(self):
        result = answer('ranking', {'z': -1001, 'b': -1000, 'a': -1000}, 0)
        self.assertEqual(result['ranking'], ['a', 'b', 'z'])
        self.assertAlmostEqual(sum(result['probabilities'].values()), 1)

    def test_reject_ambiguous_menus(self):
        for kind, menu in [('choice', {'a': 'Only'}), ('noul', {'yes': 'Y', 'no': 'N'}),
                           ('ranking', {'a': 'First', 'b': ' '}), ('score', ['level'] * 27)]:
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                q = {'type': kind, 'instructions': 'Выбери вариант', 'criteria': menu}
                prepare({'state': 'Текст', 'questions': {'q': q}}, configuration('single'))
