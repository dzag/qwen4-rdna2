"""Serial, local-only A/B comparisons. Never reuse a running server or its key."""
import argparse
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import time

import bench
import serve


def trial(label, modes, port, args, env, engine=None, quant='q6'):
    os.umask(0o077)
    folder = serve.ROOT/'trials'/label
    folder.mkdir(parents=True, exist_ok=False)
    log = folder/'engine.log'
    cfg_path = folder/'run.json'
    cfg = serve.config(port, log, quant)
    if engine:
        cfg['exe'] = str(Path(engine).resolve())
    paired = [arg for arg in cfg['args'] if arg != '--vision']
    options = dict(zip(paired[::2], paired[1::2], strict=True))
    for override in args:
        k, v = override.split('=', 1)
        options['--'+k] = v
    cfg['args'] = [i for pair in options.items() for i in pair]
    if 'vision' in cfg:
        cfg['args'].append('--vision')
    cfg['env'].update(x.split('=', 1) for x in env)
    cfg_path.write_text(json.dumps(cfg, indent=2))
    os.environ['STRATA_API_KEY'] = secrets.token_hex(24)
    cli = bench.Client(port, os.environ['STRATA_API_KEY'], 2)
    print('Starting', label, 'at', time.strftime('%T'), flush=True)
    started = time.monotonic()
    with (folder/'server.log').open('w') as sink:
        proc = subprocess.Popen(serve.command(cfg_path,'127.0.0.1',port), cwd=serve.TERMINAL,
                                stdout=sink, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while True:
                if proc.poll() is not None or time.monotonic()-started > 300:
                    raise RuntimeError(f'Server startup failed; see {folder}')
                try:
                    model=cli.call('models')['data'][0]
                except (bench.BenchError, OSError):
                    time.sleep(1)
                    continue
                print('Model', model['id'], 'context',model.get('context_length'),model.get('max_model_len'),
                      'ready after',round(time.monotonic()-started,1),'s',flush=True)
                if int(model.get('max_model_len') or model.get('context_length') or 0) < 262144:
                    raise RuntimeError('Expected at least 256K context')
                break
            for mode in modes:
                result=bench.bench(mode,port,str(log),out=lambda line: print(line,flush=True))
                (folder/f'{mode}.json').write_text(json.dumps(result, indent=2))
                if not result['ok']:
                    raise RuntimeError(result['errors'])
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGTERM)
                    proc.wait(timeout=20)
            print('Stopped',label,time.strftime('%T'),flush=True)


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('label')
    ap.add_argument('--port',type=int,default=18081)
    ap.add_argument('--modes',nargs='+',choices=['warmup','quick','final'],default=['warmup','quick'])
    ap.add_argument('--arg',action='append',default=[])
    ap.add_argument('--env',action='append',default=[])
    ap.add_argument('--engine')
    ap.add_argument('--quant', choices=['q6','q8'],default='q6')
    o=ap.parse_args()
    trial(o.label,o.modes,o.port,o.arg,o.env,o.engine,o.quant)
