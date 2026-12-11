"""Time fixed prompt batches through the OpenAI completions endpoint."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path
from urllib import request

parser = argparse.ArgumentParser()
parser.add_argument('url')
parser.add_argument('run')
parser.add_argument('out', type=Path)
args = parser.parse_args()
prefixes = ['confidential', 'private', 'restricted', 'internal', 'personal', 'sensitive',
            'temporary', 'revoked']
suffixes = ['access token', 'account number', 'product identifier', 'recovery phrase',
            'contact address', 'tracking number', 'serial number', 'customer identifier']
words = [f'{a} {b}' for b in suffixes for a in prefixes]
words += [f'{d} {phrase}' for d in ('billing', 'insurance', 'procurement') for phrase in words]
headers = {'Content-Type': 'application/json'}
with args.out.open('x') as out:
    writer = csv.writer(out)
    writer.writerow(['run','batch','phrases','round','elapsed_ms','token_sha256'])
    for rnd in range(-2, 8):
        for batch, phrases in [(64, 64), (64, 256)]:
            prompts = [f'Explain with an example number {i} how tides form.' for i in range(batch)]
            body = dict(model='qwen', prompt=prompts, max_tokens=64,
                        temperature=0.0, ignore_eos=True, bad_words=words[:phrases],
                        return_token_ids=True)
            req = request.Request(args.url + '/v1/completions', data=json.dumps(body).encode(),
                                  headers=headers)
            start = time.perf_counter_ns()
            with request.urlopen(req, timeout=120) as response:
                raw = response.read()
            elapsed = (time.perf_counter_ns() - start) / 1e6
            data = json.loads(raw)
            if 'choices' not in data:
                raise ValueError(data)
            choices = sorted(data['choices'], key=lambda x: x['index'])
            assert [x['index'] for x in choices] == list(range(batch))
            ids = [x['token_ids'] for x in choices]
            assert all(len(row) == 64 for row in ids)
            digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
            writer.writerow([args.run, batch, phrases, rnd, elapsed, digest])
            out.flush()
            print(args.run, batch, phrases, rnd, round(elapsed, 2), digest, flush=True)
