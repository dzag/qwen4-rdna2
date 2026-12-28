"""Run the isolated Qwen4 RDNA2 build. No mutation of Strata's model catalog or launch state."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import sys
import time

from fetch import FILES as MODEL_FILES

ROOT = Path(__file__).resolve().parent
TERMINAL = ROOT / 'source/terminal'
MODEL = Path(os.environ.get('QWEN_MODEL_DIR') or Path.home()/'local-models/qwen4-q6').expanduser().resolve()
LIB = Path(os.environ.get('QWEN_HIP_LIB') or Path.home()/'.local/share/strata/components/engine/0.1.94-linux-x86_64-hip-rx6000').expanduser().resolve()
MODEL_ID = 'qwen4-35b-a3b-q6-k-rdna2'


CONTEXTS = {
    '256k': (262144, 'int8'),
    '512k': (524288, 'int8'),
    '1m': (1048576, 'k8v4'),
}


def config(port, log, quant='q6', *, parallel=1, context='256k', vision=None, turbo_v3=False):
    if turbo_v3 and context != '512k':
        raise ValueError('Turbo V3 requires the 512K context')
    if context != '256k' and (quant != 'q8' or parallel != 1):
        raise ValueError('Long context requires single-agent Q8_0')
    size, kv = CONTEXTS[context]
    weights = MODEL/'q8' if quant == 'q8' else MODEL
    # These two releases can share the Q8_0 PLE only after verify_ple.py compared every byte.
    ple = MODEL/'Qwen4-35B-A3B-Q6_K.gguf'
    if quant == 'q8' and not (weights/'shared-ple.json').is_file():
        ple = weights/'Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf'
    recipe = ROOT / 'gfx1030.json'
    cfg = json.loads(recipe.read_text())
    cfg.pop('_comment')
    cfg.update(exe=str(ROOT/'build/strata'), cwd=str(TERMINAL), port=port,
               tokenizer=str(weights/'pack/tokenizer'),
               model_name='qwen4-35b-a3b-q8-0-rdna2' if quant == 'q8' else MODEL_ID,
               arch='qwen4exp', geometry='q4_lite', log=str(log), sampling={'temperature': 0.0})
    args = dict(zip(cfg['args'][::2], cfg['args'][1::2], strict=True))
    args.update({'--pack':weights/'pack', '--native':weights/'trunk.gguf',
                 '--native-dense-gguf':weights/'trunk.gguf',
                 '--ple-gguf':ple,
                 '--expert-profile':MODEL/'expert-profile.bin',
                 '--draft-model':MODEL/'dflash2/selq4.pack',
                 '--max-context':size, '--kv':kv, '--kv-resident':16384,
                 '--conversation-cache-mib':2048})
    if parallel not in (1, 2, 3, 4) or (parallel > 1 and quant != 'q8'):
        raise ValueError('Use one slot or 2–4 slots with Q8_0 weights')
    cfg['parallel'] = parallel
    if turbo_v3:
        # Winning p40+short+wide trial. Use the normal engine and full Q8 head.
        cfg['preset'] = 'q8-512k-turbo-v3'
        args.update({'--pcie-frac': '0.40', '--spec': 5, '--draft-conf': '0.33',
                     '--lookup-max-t': 12, '--lookup-chain': 2})
        cfg['env']['STRATA_DF2_LOOKUP_SKIP'] = '6'
    if parallel > 1 or context != '256k':
        # Keep live checkpoints, but do not park extra conversations alongside
        # the large pinned KV buffers used by long contexts and batch slots.
        args.update({'--prompt-cache':2, '--conversation-cache-mib':0, '--ram-keep-gib':4})
    if parallel > 1:
        args['--kv'] = 'q4_0'
        # Keep DFlash2 for solo turns. Avoid variable-width multi-slot verifier
        # graphs on gfx1030 (AQL invalid packet during simultaneous streams).
        cfg['env'].update(STRATA_SLOT_RAM_RESERVE_GIB='4', STRATA_BATCH_DF2='0')
    cfg['args'] = [str(x) for pair in args.items() for x in pair]
    projector = MODEL / MODEL_FILES['vision'][0]
    if vision is True or (vision is None and projector.is_file()):
        # Share one projector across targets. The CPU reader starts with the
        # first image, then frees its RAM after two minutes without images.
        cfg['vision'] = dict(exe=str(LIB/'strata-vision'), mmproj=str(projector),
                             model=str(weights/'trunk.gguf'), gpu=False, threads=7,
                             max_tokens=768, elastic=True, elastic_idle_s=120)
        cfg['args'].append('--vision')
    cfg['env'].update(LD_LIBRARY_PATH=str(LIB), STRATA_ROCBLAS_TUNING=str(TERMINAL/'tools/hip'),
                      STRATA_POOL_CORES='1,2,3,4,5,6,7', STRATA_L3_PF='0')
    return cfg


def command(cfg_path, host, port, parallel=1):
    return [sys.executable, '-m', 'serve.server', '--engine', 'strata', '--config', str(cfg_path),
            '--host', host, '--port', str(port), '--parallel', str(parallel), '--offline']


def running(cfg_path, pid_path):
    try:
        pid = int(pid_path.read_text())
        if pid <= 1:
            return None
        argv = (Path('/proc') / str(pid) / 'cmdline').read_bytes().split(b'\0')
    except (OSError, ValueError):
        return None
    return pid if b'serve.server' in argv and os.fsencode(cfg_path) in argv else None


def stop(cfg_path, pid_path):
    pid = running(cfg_path, pid_path)
    if not pid:
        print('No running custom Qwen4 server on this port.')
        return
    os.kill(pid, signal.SIGTERM)
    for _ in range(120):
        if running(cfg_path, pid_path) != pid:
            print('Stopped Qwen4 custom engine.')
            return
        time.sleep(.25)
    raise SystemExit('Shutdown requested; still waiting for server exit.')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--port', type=int, default=8081)
    ap.add_argument('--quant', choices=('q6','q8'), default='q6')
    ap.add_argument('--access', choices=('local','lan'), default='local')
    ap.add_argument('--context', type=str.lower, choices=CONTEXTS, default='256k')
    ap.add_argument('--parallel', type=int, choices=(1, 2, 3, 4), default=1,
                    help='256K slots; parallel Q8_0 uses Q4_0 KV')
    ap.add_argument('--turbo-v3', action='store_true',
                    help='Tuned PCIe split, DFlash2 and prompt lookup for single-agent Q8 512K')
    ap.add_argument('--vision', action=argparse.BooleanOptionalAction, default=None,
                    help='CPU image input (automatic if the vision projector is installed)')
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument('--plan', action='store_true')
    modes.add_argument('--stop', action='store_true')
    modes.add_argument('--running', action='store_true', help='exit successfully if this launcher owns the server')
    opt = ap.parse_args()
    if not 1 <= opt.port <= 65535:
        ap.error('port must be in 1..65535')
    os.umask(0o077)
    run = ROOT/'run'/str(opt.port)
    cfg_path, pid_path = run/'config.json', run/'server.pid'
    if opt.running:
        raise SystemExit(0 if running(cfg_path, pid_path) else 1)
    if opt.stop:
        return stop(cfg_path, pid_path)
    if opt.parallel > 1 and opt.quant != 'q8':
        ap.error('multiple slots require --quant q8')
    if opt.context != '256k' and (opt.quant != 'q8' or opt.parallel != 1):
        ap.error('long context requires --quant q8 and --parallel 1')
    if opt.turbo_v3 and opt.context != '512k':
        ap.error('--turbo-v3 requires --context 512k')
    cfg = config(opt.port, run/'engine.log', opt.quant, parallel=opt.parallel,
                 context=opt.context, vision=opt.vision, turbo_v3=opt.turbo_v3)
    host = '127.0.0.1' if opt.access == 'local' else '0.0.0.0'
    if opt.plan:
        print(json.dumps(dict(host=host, **cfg), indent=2))
        return
    if 'vision' in cfg:
        reader = cfg['vision']
        if not os.access(reader['exe'], os.X_OK):
            ap.error(f"Missing CPU vision reader: {reader['exe']}. Use --no-vision for text only.")
        proj = Path(reader['mmproj'])
        if not proj.is_file() or proj.stat().st_size != MODEL_FILES['vision'][1]:
            ap.error('Missing or incomplete projector. Run python3 qwen70/fetch.py vision or use --no-vision.')
    if not os.environ.get('STRATA_API_KEY','').strip():
        ap.error('set STRATA_API_KEY to a nonempty value before starting the server')
    run.mkdir(parents=True, exist_ok=True)
    lock = (run/'lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((host, opt.port))
    except OSError as exc:
        ap.error(f'port {opt.port} unavailable: {exc}')
    for path in (TERMINAL/'serve/server.py', cfg['exe'], cfg['tokenizer'], LIB/'libamdhip64.so.7',
                 *(s for s in cfg['args'] if s.startswith('/'))):
        if not Path(path).exists():
            ap.error(f'Missing file or directory: {path}')
    os.set_inheritable(lock.fileno(), True)
    cfg_path.write_text(json.dumps(cfg, indent=2))
    pid_path.write_text(str(os.getpid()))
    os.chdir(TERMINAL)
    cmd = command(cfg_path, host, opt.port, cfg['parallel'])
    os.execv(cmd[0], cmd)


if __name__ == '__main__':
    main()
