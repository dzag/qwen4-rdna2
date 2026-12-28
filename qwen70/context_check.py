"""Check occupied context and retrieval separately from the coding throughput benchmark."""
import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path

from bench import Client, log_entry
from serve import ROOT, TERMINAL


def tokenizer(path):
    sys.path.insert(0, str(TERMINAL/'tools'))
    import strata_tokenizer as st
    vocab = json.loads((path/'vocab.json').read_text())
    tokens = [None]*len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    cfg = json.loads((path/'tokenizer.json').read_text())
    return st.Tokenizer(tokens, (path/'merges.txt').read_text().split('\n'),
                        json.loads((path/'token_type.json').read_text()), cfg['pre'],
                        cfg.get('special_ids'), normalizer=cfg.get('normalizer'))


def make_prompt(tok, target, *, seed=94057, marker='COBALT', value='738251'):
    # Different independent record values; the question does not contain the answer.
    rng = random.Random(seed)
    data = ''.join(f'Item {i:06} of lot {rng.randrange(1000):03}: {rng.randrange(1000000):06} units.\n'
                   for i in range(target//10))
    ids = tok.encode(data)
    assert len(ids) >= target
    mid = target//3
    prompt = ('Find the marked invoice total in the inventory below.\n' + tok.decode(ids[:mid]) +
              f'\n*** Marked invoice {marker}: total {value} units. ***\n' + tok.decode(ids[mid:target-100]) +
              f'\nWhat is the total on the marked invoice {marker}? Reply with the six digits only.')
    n = len(tok.encode(prompt))
    assert target-256 < n < target
    return prompt


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--port',type=int,default=18081)
    ap.add_argument('--target',type=int,default=261888)
    ap.add_argument('--followup',type=Path,help='reuse the exact inventory and a previous retrieval result for a coding turn')
    args = ap.parse_args()
    run = ROOT/'run'/str(args.port)
    cfg = json.loads((run/'config.json').read_text())
    cli = Client(args.port, os.environ['STRATA_API_KEY'], 3600)
    model = cli.call('models')['data'][0]
    if model['context_length'] < args.target + 128 or model['id'] != cfg['model_name']:
        raise ValueError('Server or configured context mismatch')
    body = dict(model=model['id'], temperature=0, max_tokens=32, reasoning_effort='none',
                chat_template_kwargs={'enable_thinking':False},
                messages=[dict(role='user',content=make_prompt(tokenizer(Path(cfg['tokenizer'])),args.target))])
    if args.followup:
        prev = json.loads(args.followup.read_text())
        if prev['model'] != model['id'] or len(prev['answer']) > 48:
            raise ValueError('Unexpected previous answer')
        body['messages'].extend([dict(role='assistant',content=prev['answer']),
                                 dict(role='user',content='Now write a Python function to parse the inventory rows and return the total units per lot. Add validation and two examples.')])
        body['max_tokens'] = 192
    offset = os.path.getsize(cfg['log'])
    start = time.monotonic()
    res = cli.call('chat/completions',body)
    dt = time.monotonic()-start
    log = log_entry(cfg['log'],offset,5.0)
    answer = res['choices'][0]['message']['content'] or ''
    valid = ('def ' in answer and log['gen'] >= 128) if args.followup else re.sub(r'[,\s]', '', answer)=='738251'
    passed = (args.target-256 < log['prompt'] <= model['context_length'] and
              log['prompt']==res['usage']['prompt_tokens'] and valid)
    print(json.dumps(dict(model=model['id'],configured=model['context_length'],usage=res['usage'],
                          engine=log,wall_s=round(dt,2),answer=answer[:80],passed=passed)))
    return 0 if passed else 1


if __name__=='__main__':
    sys.exit(main())
