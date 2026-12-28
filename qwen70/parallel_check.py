"""Check 2–4 simultaneous Q8 streams against the 256K preset and its live slot count."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import threading
import time
import urllib.request

from serve import ROOT


def memory():
    rows = dict(line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())
    return [round(int(rows[k].split()[0])/2**20,3) for k in ('MemAvailable','SwapFree')]


CONTEXT = 262144
INVENTORY_SIZE = CONTEXT - 1288


def prompts(long, config):
    count = config['parallel']
    if not long:
        return [
            ('PYTHON', 'Start with the exact word PYTHON on its own line. Implement a stable merge sort in Python. Include unit tests with edge cases and describe its complexity.'),
            ('RUST', 'Start with the exact word RUST on its own line. Implement a thread-safe queue in Rust. Include an example using two threads, plus tests for ordering.'),
            ('GOLANG', 'Start with the exact word GOLANG on its own line. Implement a bounded worker pool in Go with context cancellation. Explain the shutdown logic and include a test.'),
            ('TYPESCRIPT', 'Start with the exact word TYPESCRIPT on its own line. Implement an LRU cache using a Map in TypeScript. Include tests for capacity and eviction order.')][:count]
    from context_check import tokenizer, make_prompt
    tok = tokenizer(Path(config['tokenizer']))
    rows = []
    records = [('COBALT',94057,'738251'),('SILVER',82619,'476823'),
               ('COPPER',17527,'183469'),('INDIGO',30721,'294817')]
    for name, seed, code in records[:count]:
        text = make_prompt(tok, INVENTORY_SIZE, seed=seed, marker=name, value=code)
        rows.append((code,text.replace('Reply with the six digits only.',
            'Begin with the exact six digits on their own line. Then write a Python function to read the inventory and sum units by lot. Include usage and tests.')))
    return rows


def retrieval_ok(opening, expected):
    # A short introductory sentence is not a retrieval error. Check the first
    # number, not any arbitrary occurrence of the answer later in the output.
    first = re.search(r'\d[\d,]*', opening[:64])
    return first is not None and first.group().replace(',', '') == expected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port', type=int, default=8081)
    p.add_argument('--long', action='store_true', help='submit an independent near-256K inventory per slot')
    p.add_argument('--followup', action='store_true', help='add new coding turns to the inventory prefixes')
    args = p.parse_args()
    if args.followup:
        args.long = True
    cfg = json.loads((ROOT/'run'/str(args.port)/'config.json').read_text())
    base = f'http://127.0.0.1:{args.port}/'
    headers = {'Authorization':'Bearer '+os.environ['STRATA_API_KEY'],'Content-Type':'application/json'}
    def get(path):
        with urllib.request.urlopen(urllib.request.Request(base+path,headers=headers),timeout=5) as r:
            return json.load(r)
    def slots():
        return get('slots')
    model = get('v1/models')['data'][0]
    start_slots = slots()
    count = cfg['parallel']
    if model['id'] != 'qwen4-35b-a3b-q8-0-rdna2' or model['context_length'] != CONTEXT:
        raise RuntimeError('Wrong model or context')
    if count not in (2, 3, 4) or len(start_slots)!=count or any(s['n_ctx']!=CONTEXT or s['is_processing'] for s in start_slots):
        raise RuntimeError(f'Expected {count} idle {CONTEXT}-token slots')
    start_mem = memory()
    if start_mem[0] < 2.5:
        raise RuntimeError(f'Limited available RAM: {start_mem[0]} GiB')
    cases = prompts(args.long,cfg)
    barrier = threading.Barrier(count+1)
    def request(index,case):
        marker, prompt = case
        messages = [{'role':'user','content':prompt}]
        if args.followup:
            # Fixed short answer in the history to continue the cached prompt. Only the
            # first pass checks retrieval; here all streams have new coding tasks.
            messages.append({'role':'assistant','content':marker})
            marker, task = prompts(False,cfg)[index]
            messages.append({'role':'user','content':task})
        body = dict(model=model['id'],temperature=0,stream=True,stream_options={'include_usage':True},
                    reasoning_effort='none',chat_template_kwargs={'enable_thinking':False},
                    max_tokens=512, messages=messages)
        req=urllib.request.Request(base+'v1/chat/completions',json.dumps(body).encode(),headers)
        barrier.wait(timeout=15)
        start=time.monotonic()
        parts=[]; stamps=[]; usage=None; finish=None; done=False
        with urllib.request.urlopen(req,timeout=2400) as r:
            for line in r:
                if not line.startswith(b'data:'): continue
                if line[5:].strip()==b'[DONE]':
                    done=True
                    break
                event=json.loads(line[5:])
                if event.get('error'): raise RuntimeError('Server reported a stream error')
                if event.get('usage'): usage=event['usage']
                for choice in event.get('choices',[]):
                    finish=choice.get('finish_reason') or finish
                    piece=choice.get('delta',{}).get('content')
                    if piece:
                        stamps.append(time.monotonic()); parts.append(piece)
        end=time.monotonic()
        if not (done and usage and stamps): raise RuntimeError('Incomplete stream')
        content=''.join(parts).strip(); n=usage['completion_tokens']
        # Preserve only the opening of the synthetic retrieval test, so a missed
        # marker can be distinguished from a number formatted with commas.
        opening = content[:64] if args.long and not args.followup else None
        match = retrieval_ok(opening, marker) if opening is not None else marker in content[:24]
        return dict(prompt_tokens=usage['prompt_tokens'],cached=usage.get('prompt_tokens_details',{}).get('cached_tokens',0),
                    output=n,finish=finish,marker_ok=match,prefix_ok=content.startswith(marker),opening=opening,ttft_s=round(stamps[0]-start,3),
                    wall_s=round(end-start,3),client_tps=round(n/(end-start),2),stamps=stamps)
    minimum=start_mem.copy(); active=0
    with ThreadPoolExecutor(max_workers=count) as pool:
        tasks=[pool.submit(request,i,c) for i,c in enumerate(cases)]
        barrier.wait(timeout=15)
        while not all(t.done() for t in tasks):
            minimum=list(map(min,minimum,memory()))
            if active < count:
                try: active=max(active,sum(s['is_processing'] for s in slots()))
                except (TimeoutError,OSError): pass
            time.sleep(.25 if args.long else .1)
        rows=[t.result() for t in tasks]
    times=[r.pop('stamps') for r in rows]; a=max(t[0] for t in times); b=min(t[-1] for t in times)
    overlap=[sum(a<=v<=b for v in t) for t in times]
    total=max(r['wall_s'] for r in rows)
    valid=all(r['marker_ok'] and r['output']>=100 and r['finish'] in ('stop','length') and
              (not args.long or r['prompt_tokens']>INVENTORY_SIZE-256) for r in rows)
    shared=active==count and b>a and min(overlap)>=10
    print(json.dumps(dict(slots=len(start_slots),context=model['context_length'],long=args.long,followup=args.followup,
          requests=rows,busy_peak=active,overlap_s=round(max(0,b-a),3),chunks_in_overlap=overlap,
          aggregate_client_tps=round(sum(r['output'] for r in rows)/total,2),
          min_available_gib=minimum[0],max_swap_increase_gib=round(start_mem[1]-minimum[1],3),
          answers_ok=valid,concurrent_output=shared)),flush=True)
    return 0 if valid and shared else 1


if __name__=='__main__':
    raise SystemExit(main())
