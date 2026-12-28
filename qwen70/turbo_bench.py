"""Compare isolated Q8 variants on a free RX 6900 XT, one child at a time.

Only synthetic prompts. Never stops an existing service. Use the lab engine built
with the companion patch, not the stock binary. Linux memfd keeps the unmodified
expert arena warm between arms and vanishes when the last process releases it.
"""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import signal
import socket
import subprocess
import sys
import time

import bench
import context_check
import deep
import serve

ARMS = {
    'base': {}, 'fused': {'STRATA_EXP_MODE': '8'},
    'balance': {'STRATA_PCIE_BALANCE': '1'}, 'wave': {'STRATA_Q8_RDNA2': '1'},
    'quarter': {'STRATA_REJECT_WEIGHT': '0.25'}, 'zero': {'STRATA_REJECT_WEIGHT': '0'},
    'prefix': {'STRATA_DF2_PREFIX': '98304'},
    'profile': {'STRATA_DECODE_TIMING': '1', 'STRATA_VERIFY_PROFILE': '1',
                'STRATA_DF2_TIMING': '1', 'STRATA_SPEC_DEPTH': '1'},
}
GPU = Path('/sys/class/drm/card1/device')
MARKERS = {
    'fused': 'Q8 fused gate/up mode 8 dispatch',
    'wave': 'STRATA_Q8_RDNA2=1 dispatch',
    'balance': 'PCIe balance active:',
    'quarter': 'STRATA_REJECT_WEIGHT=0.25:',
    'zero': 'STRATA_REJECT_WEIGHT=0:',
    'prefix': 'native head prefix: token ids 0..98303',
    'profile': 'strata decode GPU stages',
}


def settings(arm):
    env = {}
    for k in arm.split('+'):
        if k not in ARMS or set(env) & set(ARMS[k]):
            raise ValueError(f'Unknown or incompatible arm: {arm}')
        env.update(ARMS[k])
    if 'STRATA_EXP_MODE' in env and 'STRATA_Q8_RDNA2' in env:
        raise ValueError('Wave32 and fused compete for the same dispatch')
    return env


def say(*args):
    print(time.strftime('%T'), *args, flush=True)


def write(folder, name, obj):
    (folder/name).write_text(json.dumps(obj, indent=2) + '\n')


def memory():
    data = Path('/proc/meminfo').read_text()
    return {k: int(re.search(rf'^{k}:\s+(\d+)', data, re.M)[1]) // 1024
            for k in ('MemAvailable', 'SwapFree')}


def check_free(port, gpu):
    if int((gpu/'mem_info_vram_used').read_text()) > 1024**3:
        raise RuntimeError('GPU in use. Stop other inference first.')
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(('127.0.0.1', port))


def parity(engine, root, arms):
    """Each HIP path must run, not silently defer to the default kernel."""
    binary = engine.resolve(strict=True).with_name('native_expert_parity')
    targets = {part for arm in arms for part in arm.split('+')}
    for part in ['base', *sorted(targets & {'fused', 'wave'})]:
        env = {k: v for k, v in os.environ.items() if not k.startswith('STRATA_')}
        env.update(LD_LIBRARY_PATH=str(serve.LIB), Q4KQ_PARITY_EMBD='2048',
                   Q4KQ_PARITY_FF='512', **settings(part))
        log = root / f'{part}.parity.log'
        with log.open('w') as dest:
            subprocess.run([str(binary), '--synthetic', 'q8_0/q8_0', '--bench'],
                           env=env, stdout=dest, stderr=subprocess.STDOUT, timeout=90, check=True)
        report = log.read_text()
        if (MARKERS.get(part, '') not in report or 'native_expert_parity: 0 failures' not in report
                or report.count('hq bitwise equal, down bitwise equal') != 2):
            raise RuntimeError(f'Dispatch or exact parity failed: {log}')


@contextlib.contextmanager
def server(opt, folder, arm, arena, *, extra_env=None, engine_args=None):
    check_free(opt.port, opt.gpu)
    cfg = serve.config(opt.port, folder/'engine.log', 'q8', context=opt.context, vision=True)
    cfg['exe'] = str(opt.engine.resolve(strict=True))
    cfg['env'].update(settings(arm) if extra_env is None else extra_env)
    for flag, value in (engine_args or {}).items():
        args = cfg['args']
        if flag in args:
            args[args.index(flag) + 1] = str(value)
        else:
            args.extend([flag, str(value)])
    if arena:
        cfg['args'].extend(['--shared-expert-arena', arena])
    child = {k: v for k, v in os.environ.items() if not k.startswith('STRATA_')}
    child['STRATA_API_KEY'] = secrets.token_hex(24)
    write(folder, 'run.json', cfg)
    cli = bench.Client(opt.port, child['STRATA_API_KEY'], 2)
    cmd = serve.command(folder/'run.json', '127.0.0.1', opt.port)
    start = time.monotonic()
    with (folder/'server.log').open('w') as sink:
        proc = subprocess.Popen(cmd, env=child, cwd=serve.TERMINAL, start_new_session=True,
                                stdin=subprocess.DEVNULL, stdout=sink, stderr=subprocess.STDOUT)
        try:
            while time.monotonic() - start < 300 and proc.poll() is None:
                try:
                    model = cli.call('models')['data'][0]
                except (bench.BenchError, IndexError):
                    time.sleep(1)
                    continue
                if model['id'] != cfg['model_name'] or model['context_length'] != serve.CONTEXTS[opt.context][0]:
                    raise RuntimeError('Unexpected model or context')
                if 'image' not in model.get('architecture', {}).get('input_modalities', []):
                    raise RuntimeError('Vision not enabled')
                break
            else:
                raise RuntimeError(f'Startup failed; inspect {folder}')
            say('ready', arm, round(time.monotonic()-start, 1), 's', memory())
            cli.timeout = 900
            yield cli, cfg, child
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=20)
            for _ in range(30):
                if int((opt.gpu/'mem_info_vram_used').read_text()) < 1024**3:
                    break
                time.sleep(1)


def counters(log):
    events = re.findall(r'(\d+) hits / (\d+) lookups\); (\d+) more read .*?of all (\d+) routed', log)
    windows = re.findall(r'lookup chain: \d+ of (\d+) windows', log)
    if len(events) != 1 or len(windows) != 1:
        return {}
    h, look, off, total = map(int, events[0])
    if look + off != total or h > look:
        raise ValueError('Unexpected route accounting')
    return dict(windows=int(windows[0]), hits=h, cpu=look-h, pcie=off, routes=total)


def sample(cli, cfg, name, prompt, limit, *, thinking=False):
    log = cfg['log']
    start = os.stat(log).st_size
    r = bench.run_one(cli, cfg['model_name'], log, name, prompt, limit, 5, answers=not thinking)
    # The completion line arrives before the routing/lookup lines; the logger may
    # publish them separately. Do not silently compute hit rates on partial data.
    if name.startswith('q'):
        end = time.monotonic() + 2
        while not (stats := counters(bench.read_new(log, start))):
            if time.monotonic() > end:
                raise bench.BenchError(f'Missing routing or window counters for {name}')
            time.sleep(0.01)
        if stats['routes'] != 320 * (stats['windows'] + r['offered']):
            raise bench.BenchError(f'Inconsistent expert routes for {name}')
        r.update(stats)
    r['text_digest'] = hashlib.sha256(r['content'].encode()).hexdigest()[:16]
    if not r['tokens'] or r['gen_ms'] <= 0 or (not thinking and r['reasoning_chars']):
        raise ValueError(f'Invalid response for {name}')
    return r


def history(cli, cfg, target):
    tok = context_check.tokenizer(Path(cfg['tokenizer']))
    prompts = [context_check.make_prompt(tok, target), *deep.QUESTIONS[:2]]
    messages, rows = [], []
    for i, question in enumerate(prompts):
        messages.append(dict(role='user', content=question))
        start = os.stat(cfg['log']).st_size
        now = time.monotonic()
        result = cli.call('chat/completions', dict(
            model=cfg['model_name'], messages=messages, temperature=0, max_tokens=384 if i else 32,
            reasoning_effort='none', chat_template_kwargs={'enable_thinking': False}))
        wall = time.monotonic() - now
        row = bench.log_entry(cfg['log'], start, 5)
        content = result['choices'][0]['message']['content'] or ''
        if row['prompt'] != result['usage']['prompt_tokens'] or row['gen'] != result['usage']['completion_tokens']:
            raise ValueError('Unexpected history token counts')
        if i:
            ok = row['reused'] >= target - 256 and row['gen'] >= 100 and bench.text_quality(content) == 'ok'
        else:
            ok = row['prompt'] >= target - 256 and re.sub(r'[,\s*]', '', content) == '738251'
        row.update(tokens=row['gen'], wall_s=round(wall, 3), reasoning_chars=0, passed=ok)
        rows.append(row)
        messages.append(dict(role='assistant', content=content))
    return dict(rows=rows, summary=bench.summarize(rows[1:]))


def measure(opt, folder, arm, arena):
    with server(opt, folder, arm, arena) as (cli, cfg, child):
        for i, prompt in enumerate(bench.WARMUP):
            sample(cli, cfg, 'warm' + str(i), prompt, 64, thinking=True)
        rows = []
        for i, prompt in enumerate(bench.FINAL):
            row = sample(cli, cfg, f'q{i:02}', prompt, opt.tokens)
            row.pop('content')
            rows.append(row)
            write(folder, 'rows.json', rows)
            say(arm, row['name'], row['gen'], round(row['gen'] * 1000 / row['gen_ms'], 2), row['quality'])
        summary = bench.summarize(rows)
        checks = {'coding': all(r['quality'] == 'ok' and r['reused'] == 0 for r in rows)}
        if opt.tokens == 4096:
            checks['complete'] = all(r['finish'] == 'stop' for r in rows)
        say(arm, 'decode', summary['pooled_decode_tok_s'], 'client', summary['client_tok_s'])
        log_text = Path(cfg['log']).read_text()
        checks['dispatch'] = all(MARKERS.get(part, '') in log_text for part in arm.split('+'))
        for name, prompt, check in bench.SANITY:
            row = sample(cli, cfg, name, prompt, 192)
            checks[name] = bool(check(row['content']))
        zh = sample(cli, cfg, 'zh', '请用中文解释什么是二分查找，并给出一个实际例子。', 128)
        checks['zh'] = len(re.findall('[\u4e00-\u9fff]', zh.pop('content'))) >= 15
        think = sample(cli, cfg, 'think', bench.QUICK[0], 192, thinking=True)
        think.pop('content')
        checks['thinking'] = think['reasoning_chars'] > 0 and think['quality'] == 'ok'
        out = dict(arm=arm, context=opt.context, limit=opt.tokens, summary=summary, checks=checks,
                   chinese=zh, thinking=think, memory=memory())
        write(folder, 'results.json', out)
        if opt.history:
            out['history'] = history(cli, cfg, opt.history)
            checks['history'] = all(r['passed'] for r in out['history']['rows'])
            write(folder, 'results.json', out)
        if opt.images:
            with (folder/'vision.log').open('w') as sink:
                cmd = [sys.executable, str(serve.ROOT/'vision_check.py'), '--port', str(opt.port)]
                vision = subprocess.run(cmd, env=child, stdout=sink, stderr=subprocess.STDOUT, timeout=180)
            checks['vision'] = vision.returncode == 0
        write(folder, 'results.json', out)
        say(arm, checks, memory())
        return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('arms', nargs='+')
    parser.add_argument('--engine', type=Path, default=serve.ROOT/'build-turbo/build/strata')
    parser.add_argument('--port', type=int, default=18081)
    parser.add_argument('--gpu', type=Path, default=GPU)
    parser.add_argument('--tokens', type=int, default=192)
    parser.add_argument('--history', type=int, default=0)
    parser.add_argument('--images', action='store_true')
    parser.add_argument('--context', choices=['256k', '512k'], default='512k')
    parser.add_argument('--private-arena', action='store_true')
    opt = parser.parse_args()
    if not 64 <= opt.tokens <= 4096 or (opt.history and not 2048 <= opt.history <= serve.CONTEXTS[opt.context][0] - 2048):
        parser.error('Check output and inventory lengths')
    for arm in opt.arms:
        settings(arm)
    os.umask(0o077)
    check_free(opt.port, opt.gpu)
    if memory()['MemAvailable'] < 42000:
        parser.error('Not enough host RAM free for a fresh Q8 launch')
    root = opt.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    parity(opt.engine, root, opt.arms)
    passed = True
    fd = None if opt.private_arena else os.memfd_create('q8-turbo-bench')
    try:
        for i, arm in enumerate(opt.arms):
            folder = root/f'{i:02}-{arm}'
            folder.mkdir()
            say('starting', folder)
            result = measure(opt, folder, arm, None if fd is None else f'/proc/{os.getpid()}/fd/{fd}')
            passed &= all(result['checks'].values())
    finally:
        if fd is not None:
            os.close(fd)
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(main())
