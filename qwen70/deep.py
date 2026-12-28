"""Time successive coding turns in a nearly full window. Separate prefill from decode."""
import argparse
import json
import os
import time
from pathlib import Path

from bench import Client, log_entry, text_quality
from context_check import tokenizer, make_prompt
from serve import ROOT

QUESTIONS = [
    'Write a concise Python generator that validates and parses the inventory records into typed objects. Include two short tests.',
    'Now implement a streaming Go program to compute the number of items and the total units per lot. Skip the marker and report malformed records. Be concise.',
    'Design a PostgreSQL schema to store these inventory records and two queries that check the totals and detect duplicate items. Keep the explanation short.',
    'Write a Python script using only the standard library to export those inventory entries as CSV in a single pass. Include a short usage example.',
]


def run(port):
    run_dir = ROOT/'run'/str(port)
    cfg = json.loads((run_dir/'config.json').read_text())
    cli = Client(port,os.environ['STRATA_API_KEY'],3600)
    model = cli.call('models')['data'][0]
    assert model['context_length'] >= 262144 and model['id'] == cfg['model_name']
    messages = []
    first = make_prompt(tokenizer(Path(cfg['tokenizer'])),258700)
    total_ms = total_tokens = 0
    for index,prompt in enumerate([first]+QUESTIONS):
        messages.append({'role':'user','content':prompt})
        offset=os.path.getsize(cfg['log'])
        start=time.monotonic()
        r=cli.call('chat/completions',dict(model=model['id'],messages=messages,temperature=0,
                    max_tokens=32 if index==0 else 768,reasoning_effort='none',chat_template_kwargs={'enable_thinking':False}))
        elapsed=time.monotonic()-start
        row=log_entry(cfg['log'],offset,5)
        answer=r['choices'][0]['message']['content'] or ''
        assert row['gen']==r['usage']['completion_tokens'] and row['prompt']==r['usage']['prompt_tokens'] >= 258400
        valid=(text_quality(answer)=='ok' and row['gen']>100) if index else answer.strip()=='738251'
        print(json.dumps(dict(model=model['id'],index=index,**row,elapsed=round(elapsed,3),
                         finish=r['choices'][0]['finish_reason'],rate=round(1000*row['gen']/row['gen_ms'],2),
                         valid=valid,preview=answer[:70])),flush=True)
        if not valid:
            raise ValueError(f'Unexpected answer on turn {index}')
        messages.append(dict(role='assistant',content=answer))
        if index:
            total_ms+=row['gen_ms']
            total_tokens+=row['gen']
    print(json.dumps(dict(coding_tokens=total_tokens,decode_ms=total_ms,pooled_decode_tok_s=round(total_tokens*1000/total_ms,2))))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--port',type=int,default=18081)
    run(ap.parse_args().port)
