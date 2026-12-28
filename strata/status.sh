#!/bin/sh
set -eu
root=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
. "$root/strata/common.sh"
cd "$root/qwen70"
exec python3 - "$PORT" <<'PY'
import json, os, sys, urllib.request
from pathlib import Path
from serve import ROOT, running

port = int(sys.argv[1])
run = ROOT/'run'/str(port)
pid = running(run/'config.json', run/'server.pid')
if not pid:
    sys.exit(f'No custom server from this checkout on port {port}.')
url = f'http://127.0.0.1:{port}'
try:
    with urllib.request.urlopen(url+'/health',timeout=3) as response:
        health = json.load(response)
except (OSError, ValueError):
    sys.exit('Launcher active; waiting for the local API.')
# This fork can still answer /health after the inference process has exited.
cfg = json.loads((run/'config.json').read_text())
exe = Path(cfg['exe']).resolve()
children = [c for f in Path(f'/proc/{pid}/task').glob('*/children') for c in f.read_text().split()]
if not any(Path(f'/proc/{child}/exe').resolve() == exe for child in children):
    sys.exit('Server active but engine stopped. Check strata/logs.sh.')
print(health.get('status'), health.get('model'), 'context:', health.get('max_context'), 'at', url)
if cfg.get('preset'):
    print('Preset:', cfg['preset'])
print('Image input:', 'enabled' if health.get('images') else 'disabled')
if os.environ.get('STRATA_API_KEY'):
    req = urllib.request.Request(url+'/slots', headers={'Authorization':'Bearer '+os.environ['STRATA_API_KEY']})
    try:
        with urllib.request.urlopen(req,timeout=3) as response:
            print('Parallel slots:', len(json.load(response)))
    except (OSError, ValueError):
        sys.exit('Could not read the slot count. Check STRATA_API_KEY.')
PY
