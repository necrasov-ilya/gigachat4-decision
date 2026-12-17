"""Local structured decisions with GigaChat 4 Mixed20. No text decoding."""

import argparse
import hashlib
import json
import math
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from huggingface_hub import hf_hub_download
from jinja2 import Environment
from tokenizers import Tokenizer

from prompts import Prompt, Target, identify, options, standard, targeted


ROOT = Path(__file__).resolve().parent
MODEL_REPO = 'necrasov-ilya/GigaChat4-37B-A4B-NKSV-GGUF'
MODEL_REV = 'fafb1adaa40b65b58bcacfe1c9f9d357b9f7416f'
MODEL_FILE = 'GigaChat4-37B-A4B-Mixed20.gguf'
SOURCE_REPO = 'ai-sage/GigaChat4-37B-A4B-bf16'
SOURCE_REV = 'e8f40e01f289d9bd71b10a21ca3fbad8a8f0d6dc'
SOURCE_FILES = {
    'tokenizer.json': '359786e8a6ef4574d560d34c870ebb129120a0353b4ddd3960c36a50808d72f3',
    'tokenizer_config.json': 'e7c784db68ecb8b8ac90e0a0f9e8bdd4bfe1d033fb4fec59aeec4968cc88b41c',
    'chat_template.jinja': '3446d26c36c28cc5af809c109d9764669c381c63ab5d84acafb55702ce65c5ef',
}
PROFILES = ('single', 'adaptive', 'base', 'original')


def configuration(name):
    if name not in PROFILES:
        raise ValueError(f'unknown profile: {name}')
    path = ROOT / 'profiles' / ('adaptive.json' if name == 'adaptive' else 'single.json')
    config = json.loads(path.read_text(encoding='utf-8'))
    if name == 'original':
        return {'base': dict.fromkeys(config['base'], 'pilot')}
    if name == 'base':
        return {'base': config['base']}
    return config


def tokenizer_path(source):
    for name, digest in SOURCE_FILES.items():
        if source is None:
            path = Path(hf_hub_download(SOURCE_REPO, name, revision=SOURCE_REV, token=False))
        else:
            path = Path(source).expanduser() / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'{name} does not match {SOURCE_REPO}@{SOURCE_REV}; omit --source to fetch it')
    return path.parent


class Encoder:
    def __init__(self, source):
        self.tokenizer = Tokenizer.from_file(str(source / 'tokenizer.json'))
        config = json.loads((source / 'tokenizer_config.json').read_text(encoding='utf-8'))
        self.special = {k: config[k] for k in ('bos_token', 'eos_token')}
        self.template = Environment(extensions=['jinja2.ext.loopcontrols']).from_string(
            (source / 'chat_template.jinja').read_text(encoding='utf-8'))
        self.labels = {}

    def render(self, text):
        return self.template.render(messages=[{'role': 'user', 'content': text}], **self.special,
                                    add_generation_prompt=True, reasoning=False, tools=None)

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def pack(self, prompt, capacity):
        ids = self.encode(self.render(prompt.text) + prompt.prefix)
        if len(ids) > capacity:
            raise ValueError(f'{len(ids)} tokens exceed context {capacity}')
        # The assistant prefix fixes the token boundary, including the leading space.
        key = (prompt.prefix, prompt.codes)
        if key not in self.labels:
            start = self.render('') + prompt.prefix
            prefix_ids = self.encode(start)
            labels = []
            for code in prompt.codes:
                full = self.encode(start + code)
                if full[:-1] != prefix_ids or full[-1] in labels:
                    raise ValueError(f'not a distinct one-token continuation: {code!r}')
                labels.append(full[-1])
            self.labels[key] = labels
        return ids, self.labels[key]


@dataclass
class Question:
    kind: str
    prompt: Prompt
    target: Target | None
    review_prompt: Prompt | None


def prepare(request, config):
    if not isinstance(request, dict) or 'state' not in request or request.get('images'):
        raise ValueError('expected a text request with state, without images')
    questions = request.get('questions')
    if not isinstance(questions, dict) or not 1 <= len(questions) <= 64:
        raise ValueError('questions must contain 1–64 named questions')
    state = request['state']
    result = {}
    for name, q in questions.items():
        if not name or not isinstance(q, dict):
            raise ValueError('expected a named question object')
        kind, instructions = q.get('type'), q.get('instructions')
        if not isinstance(instructions, str) or not instructions.strip():
            raise ValueError(f'{name}: instructions are required')
        choices = options(kind, q.get('criteria'))
        target = identify(state, kind, choices) if 'first' in config else None
        style = config['base'][kind]
        second = None
        if target:
            prompt = targeted(target, instructions, choices)
            if 'second' in config:
                second = standard(state, kind, instructions, choices, style)
        else:
            prompt = standard(state, kind, instructions, choices, style)
        result[name] = Question(kind, prompt, target, second)
    return result


def probabilities(scores):
    high = max(scores.values())
    weights = {k: math.exp(v - high) for k, v in scores.items()}
    total = sum(weights.values())
    return {k: w / total for k, w in weights.items()}


def needs_review(q, scores):
    if q.review_prompt is None:
        return False
    top = min(scores, key=lambda k: (-scores[k], k))
    return top == q.target.keys[1] or probabilities(scores)[top] < 0.70


def answer(kind, scores, mass):
    p = probabilities(scores)
    order = sorted(p, key=lambda k: (-p[k], k))
    result = {'type': kind, 'probabilities': p, 'confidence': p[order[0]], 'option_mass': mass}
    if kind == 'noul':
        result['noul'] = p['true']
    elif kind == 'score':
        result['score'] = sum(int(k) * value for k, value in p.items())
        result['level'] = int(order[0])
    elif kind == 'ranking':
        result['ranking'] = order
    else:
        result['choice'] = order[0]
    return result


def unpack(q, prompt, values, config, review):
    scores = dict(zip(prompt.keys, values, strict=True))
    mass = sum(map(math.exp, values))
    if q.target:
        # Offsets follow negative, neutral, positive, NOT the order supplied by a caller.
        offsets = config['second' if review else 'first']['offset']
        for k, shift in zip(q.target.keys, offsets, strict=True):
            scores[k] -= shift
    return scores, mass


class Engine:
    """One native context. Serialize calls; each prompt has its own KV sequence."""

    def __init__(self, process, encoder, config):
        self.process, self.encoder, self.config = process, encoder, config
        self.capacity, self.sequences = self._receive()

    def _receive(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f'native worker exited ({self.process.wait()}); check stderr')
        return json.loads(line)

    def _score(self, questions, review=False):
        def flush():
            print(json.dumps(batch), file=self.process.stdin, flush=True)
            for (q, prompt), (tokens, _), values in zip(pending, batch, self._receive(), strict=True):
                scores, mass = unpack(q, prompt, values, self.config, review)
                yield scores, mass, len(tokens)

        batch, pending, size = [], [], 0
        for q in questions:
            prompt = q.review_prompt if review else q.prompt
            packed = self.encoder.pack(prompt, self.capacity)
            if len(batch) == self.sequences or size + len(packed[0]) > self.capacity:
                yield from flush()
                batch.clear()
                pending.clear()
                size = 0
            batch.append(packed)
            pending.append((q, prompt))
            size += len(packed[0])
        if batch:
            yield from flush()

    def decide_many(self, requests):
        groups = [prepare(r, self.config) for r in requests]
        questions = [q for group in groups for q in group.values()]
        first = list(self._score(questions))
        review = [needs_review(q, s) for q, (s, _, _) in zip(questions, first, strict=True)]
        second = self._score((q for q, flag in zip(questions, review, strict=True) if flag), review=True)
        results = []
        i = 0
        for group in groups:
            answers = {}
            usage = {'prompt_tokens': 0, 'completion_tokens': 0, 'reviews': 0}
            for name, q in group.items():
                scores, mass, count = first[i]
                if review[i]:
                    other, raw_mass, tokens = next(second)
                    scores = {k: (v + other[k]) / 2 for k, v in scores.items()}
                    mass = (mass + raw_mass) / 2
                    count += tokens
                    usage['reviews'] += 1
                answers[name] = answer(q.kind, scores, mass)
                usage['prompt_tokens'] += count
                i += 1
            results.append({'answers': answers, 'temperature': 1.0, 'usage': usage})
        return results

    def decide(self, request):
        return self.decide_many([request])[0]


@contextmanager
def load(model=None, source=None, profile='single'):
    worker = ROOT / 'build' / 'score'
    if not worker.is_file():
        raise FileNotFoundError('run make build before loading the model')
    config = configuration(profile)
    encoder = Encoder(tokenizer_path(source))
    if model is None:
        model = hf_hub_download(MODEL_REPO, MODEL_FILE, revision=MODEL_REV, token=False)
    model = Path(model).expanduser()
    if model.stat().st_size != 21430084928:
        raise ValueError(f'expected the 19.96 GiB NKSV {MODEL_FILE}')
    with subprocess.Popen([worker, model], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, encoding='utf-8') as process:
        yield Engine(process, encoder, config)


def serve(engine, port):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != '/v1/systemone':
                self.send_error(404)
                return
            try:
                size = int(self.headers.get('Content-Length', 0))
                if not 0 < size <= 1_048_576:
                    raise ValueError('expected JSON up to 1 MiB')
                response = engine.decide(json.loads(self.rfile.read(size)))
                status = 200
            except ValueError as exc:
                status, response = 400, {'error': str(exc)}
            data = json.dumps(response, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with HTTPServer(('127.0.0.1', port), Handler) as server:
        print(f'http://127.0.0.1:{server.server_port}/v1/systemone', file=sys.stderr, flush=True)
        server.serve_forever()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serve', action='store_true', help='serve locally instead of reading one request from stdin')
    parser.add_argument('--port', type=int, default=8791)
    parser.add_argument('--model', type=Path, help='existing NKSV Mixed20 GGUF')
    parser.add_argument('--source', type=Path, help='directory containing the pinned tokenizer and template')
    parser.add_argument('--profile', choices=PROFILES, default='single')
    args = parser.parse_args()
    try:
        with load(args.model, args.source, args.profile) as engine:
            if args.serve:
                serve(engine, args.port)
            else:
                print(json.dumps(engine.decide(json.load(sys.stdin)), ensure_ascii=False, indent=2))
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        pass
