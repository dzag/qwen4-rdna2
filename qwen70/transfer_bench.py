"""Single-stream Q8 512K experiment: verify copies, then screen throughput and correctness.

The benchmark requires exclusive GPU access. It never stops the regular service.
It binds a private test server and releases the shared arena even on failure.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import bench
import serve
import turbo_bench as tb

# Each entry is (environment, arguments, proof of activation in the log).
VARIANTS = {
    'base': ({}, {}, ''),
    'profile': ({'STRATA_VERIFY_PROFILE': '1', 'STRATA_DECODE_TIMING': '1'}, {}, 'waitB-split'),
    'stripe': ({}, {}, 'Q8 stripe dispatch:'),
    'overlap': ({'STRATA_Q8_FETCH_OVERLAP': '1', 'STRATA_SH_STREAM': '0'}, {}, 'STRATA_Q8_FETCH_OVERLAP=on'),
    'carry': ({'STRATA_Q8_CARRY': '1'}, {}, 'STRATA_Q8_CARRY=1 active'),
    'smooth': ({'STRATA_Q8_CARRY': '2'}, {}, 'STRATA_Q8_CARRY=2 active'),
    'p40': ({}, {'--pcie-frac': '0.40'}, '--pcie-frac 0.40'),
    'p65': ({}, {'--pcie-frac': '0.65'}, '--pcie-frac 0.65'),
    'short': ({}, {'--spec': '5', '--draft-conf': '0.33'}, '--draft-conf 0.33'),
    'skip': ({'STRATA_DF2_LOOKUP_SKIP': '6'}, {}, ''),
    'wide': ({'STRATA_DF2_LOOKUP_SKIP': '6'}, {'--lookup-max-t': '12'}, '--lookup-max-t 12:'),
    'audit': ({'STRATA_ADAPT_CHECKRES': '1'}, {}, 'res check:'),
}
SCREEN = ['profile', 'base', 'stripe', 'carry', 'smooth', 'p40', 'base', 'p65',
          'short', 'skip', 'overlap', 'stripe+overlap', 'wide', 'base']
PROSE = ['Explain to a museum visitor how local clocks were synchronized before radio. Use three short examples.',
         'Explain why a city might have a water shortage in a rainy year. Compare three possible responses.']
FILE = '\n'.join(f'  record_{i:02} = "{(i*53+101)%997:03}"' for i in range(32))
EDITED = FILE.replace('record_17 = "005"', 'record_17 = "999"')
EDIT = 'Change record_17 to "999". Keep every other character. Return only the entire updated file, no markdown.\n' + FILE
DELTA = 'Change record_17 to "999". Reply only with the single changed line, no explanation or markdown.\n' + FILE


def variants(arm, blocks):
    env, args, markers = {}, {}, []
    for part in arm.split('+'):
        e, a, marker = VARIANTS[part]
        if set(env) & set(e) or set(args) & set(a):
            raise ValueError(f'Conflicting switches: {arm}')
        env.update(e)
        args.update(a)
        if marker:
            markers.append(marker)
    if 'stripe' in arm.split('+'):
        env['STRATA_Q8_FETCH_BLOCKS'] = str(blocks)
    if 'profile' in arm and 'overlap' in arm:
        raise ValueError('Profiler serializes fetch overlap')
    return env, args, markers


def check_copies(opt, root):
    """Pick the fastest verified stripe width for a fixed 1/2/4-miss mix."""
    stats = {}
    for blocks in (0, 16, 48, 96, 204, 384):
        env = {k: v for k, v in os.environ.items() if not k.startswith('STRATA_')}
        env.update(LD_LIBRARY_PATH=str(serve.LIB), STRATA_Q8_FETCH_BLOCKS=str(blocks))
        report = root / f'copy-{blocks}.log'
        with report.open('w') as sink:
            subprocess.run([str(opt.engine.with_name('q8_fetch_check'))], env=env, check=True,
                           timeout=45, stdout=sink, stderr=subprocess.STDOUT)
        text = report.read_text()
        if ('18 copy, alias and guard tests passed' not in text or
                (blocks and f'Q8 stripe dispatch: {blocks} blocks' not in text)):
            raise RuntimeError(f'Copy check did not run: {blocks}')
        times = {int(k): float(t) for k, t in re.findall(r'count=(\d+) median_us=([\d.]+)', text)}
        stats[blocks] = {'us': times, 'mix_us': sum(times[n] for n in (1, 2, 4))}
    tb.write(root, 'copies.json', stats)
    best = min((b for b in stats if b), key=lambda b: stats[b]['mix_us'])
    tb.say('copy selection', best, 'blocks', stats[best]['mix_us'], 'us vs', stats[0]['mix_us'])
    return best


def task(cli, cfg, name, prompt, cap, *, think=False):
    start = os.stat(cfg['log']).st_size
    row = bench.run_one(cli, cfg['model_name'], cfg['log'], name, prompt, cap, 4, answers=not think)
    if not row['gen'] or not row['gen_ms'] or row['reused'] or (not think and row['reasoning_chars']):
        raise ValueError(f'Invalid or reused request {name}')
    end = time.monotonic() + 2
    while not (counts := tb.counters(bench.read_new(cfg['log'], start))):
        if time.monotonic() >= end:
            raise bench.BenchError('Missing route counters: ' + name)
        time.sleep(.01)
    if counts['routes'] != 320 * (counts['windows'] + row['offered']):
        raise ValueError('Unexpected route count')
    text = row.pop('content')
    row.update(counts)
    row['digest'] = hashlib.sha256(text.encode()).hexdigest()[:16]
    if name == 'edit':
        row['correct'] = text.strip() == EDITED.strip()
    elif name == 'delta':
        # The edit location is known. Apply a single literal line only, never execute model output.
        row['correct'] = FILE.replace(FILE.splitlines()[17].strip(), text.strip()) == EDITED
    else:
        row['correct'] = row['quality'] == 'ok' and (not think or row['reasoning_chars'] > 0)
    return row


def toolcheck(cli, cfg):
    spec = dict(name='lookup_lot', description='Return the stock for a numeric lot.',
                parameters={'type':'object', 'properties':{'lot':{'type':'integer'}}, 'required':['lot']})
    body = dict(model=cfg['model_name'], temperature=0, max_tokens=100, reasoning_effort='none',
                chat_template_kwargs={'enable_thinking': False}, tools=[dict(type='function', function=spec)],
                messages=[dict(role='user', content='Call lookup_lot once for lot 842. Do not guess stock.')])
    result = cli.call('chat/completions', body)
    calls = result['choices'][0]['message'].get('tool_calls') or []
    if len(calls) != 1:
        return False
    fn = calls[0].get('function', {})
    try:
        return fn.get('name') == 'lookup_lot' and json.loads(fn.get('arguments')) == {'lot':842}
    except (TypeError, ValueError):
        return False


def measure(opt, root, index, arm, arena, blocks, *, full=False, history=0):
    env, args, markers = variants(arm, blocks)
    folder = root / f'{index:02}-{arm}'
    folder.mkdir()
    tb.say('start', folder.name, 'full' if full else 'screen', history)
    with tb.server(opt, folder, arm, arena, extra_env=env, engine_args=args) as (cli, cfg, child):
        for i, prompt in enumerate(bench.WARMUP):
            bench.run_one(cli, cfg['model_name'], cfg['log'], f'warm{i}', prompt, 64, 4)
        ids = range(13) if full else (0, 1, 2, 3, 5, 7, 9, 12)
        questions = [(f'code{i:02}', bench.FINAL[i], 4096 if full else 256) for i in ids]
        questions.extend((f'prose{i}', p, 256) for i, p in enumerate(PROSE))
        questions.extend([('think', bench.QUICK[1], 256),
                          ('zh', '请用中文解释为什么海边有潮汐。包括两个例子。', 192),
                          ('edit', EDIT, 1024), ('delta', DELTA, 128)])
        rows = []
        for name, prompt, limit in questions:
            row = task(cli, cfg, name, prompt, limit, think=name == 'think')
            rows.append(row)
            tb.write(folder, 'rows.json', rows)
            if full:
                tb.say(arm, name, row['gen'], round(row['gen'] * 1000 / row['gen_ms'], 2))
        groups = {g: bench.summarize([r for r in rows if r['name'].startswith(g)])
                  for g in ('code', 'prose', 'think', 'zh', 'edit', 'delta')}
        checks = {r['name']: r['correct'] for r in rows}
        if full:
            checks['complete'] = all(r['finish'] == 'stop' for r in rows if r['name'].startswith('code'))
        for name, prompt, check in bench.SANITY:
            r = bench.run_one(cli, cfg['model_name'], cfg['log'], name, prompt, 192, 4, answers=True)
            checks[name] = bool(check(r['content']))
        checks['tool'] = toolcheck(cli, cfg)
        text = Path(cfg['log']).read_text()
        checks['dispatch'] = all(m in text for m in markers)
        if 'audit' in arm:
            checks['residency'] = '0 with mismatches (0 entries)' in text and not re.search(r'[1-9]\d* with mismatches', text)
        summary = dict(arm=arm, full=full, groups=groups, checks=checks, memory=tb.memory(), blocks=blocks)
        tb.write(folder, 'summary.json', summary)
        tb.say(arm, 'decode', {k:v['pooled_decode_tok_s'] for k,v in groups.items()}, 'failed', [k for k,v in checks.items() if not v])
        if history:
            h = tb.history(cli, cfg, history)
            summary['history'] = h
            checks['history'] = all(r['passed'] for r in h['rows'])
            tb.say(arm, 'history', history, h['summary']['pooled_decode_tok_s'], checks['history'])
            tb.write(folder, 'summary.json', summary)
        if full or opt.images:
            with (folder/'vision.log').open('w') as sink:
                cmd = [sys.executable, str(serve.ROOT/'vision_check.py'), '--port', str(opt.port)]
                rc = subprocess.run(cmd, env=child, timeout=150, stdout=sink, stderr=subprocess.STDOUT)
            checks['vision'] = rc.returncode == 0
        tb.write(folder, 'summary.json', summary)
        return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('arms', nargs='*', default=SCREEN,
                        help='Variants, in order. Join compatible variants with +. Choices: ' + ', '.join(VARIANTS))
    parser.add_argument('--engine', type=Path, default=serve.ROOT/'build-transfer/build/strata')
    parser.add_argument('--gpu', type=Path, default=tb.GPU)
    parser.add_argument('--port', type=int, default=18081)
    parser.add_argument('--blocks', type=int, choices=[16, 48, 96, 204, 384],
                        help='Grid blocks for stripe (default: fastest passing 1/2/4-expert mix)')
    parser.add_argument('--images', action='store_true')
    parser.add_argument('--full', action='store_true', help='13 complete coding answers, plus the mixed and image tests')
    parser.add_argument('--history', type=int, default=0, help='Inventory token target for two cached follow-ups (0: skip)')
    opt = parser.parse_args()
    opt.context = '512k'
    opt.engine = opt.engine.resolve(strict=True)
    if opt.history and not 2048 <= opt.history <= 520000:
        parser.error('Invalid history length')
    for arm in opt.arms:
        try:
            variants(arm, opt.blocks or 48)
        except (KeyError, ValueError) as exc:
            parser.error(f'Invalid arm {arm}: {exc}')
    os.umask(0o077)
    tb.check_free(opt.port, opt.gpu)
    if tb.memory()['MemAvailable'] < 42000:
        parser.error('Not enough RAM')
    root = opt.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    best = check_copies(opt, root)
    fd = os.memfd_create('q8-transfer-bench')
    passed = True
    try:
        for i, arm in enumerate(opt.arms):
            result = measure(opt, root, i, arm, f'/proc/{os.getpid()}/fd/{fd}', opt.blocks or best,
                             full=opt.full, history=opt.history)
            passed &= all(result['checks'].values())
    finally:
        os.close(fd)
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(main())
