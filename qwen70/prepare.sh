#!/usr/bin/env bash
# No model redownload, package installation, or replacement of an installed profile.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
M=${QWEN_MODEL_DIR:-$HOME/local-models/qwen4-q6}
C=${QWEN_CONTROL:-$HOME/.local/share/strata/components/control/0.1.96}
T=source/terminal/tools
original=$M/Qwen4-35B-A3B-Q6_K.gguf
if [[ ! -f $original || ! -f $M/dflash2/model.safetensors ]]; then
    echo 'Expected verified model files. First run python3 fetch.py q6 draft.' >&2; exit 1
fi
if [[ ! -s $M/dflash2/config.json ]]; then
    curl -fsSL https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GSQ-RCO-GGUF/raw/04808b9a4fb979cf9c23417b72b8725854fadd4b/dflash2/config.json -o "$M/dflash2/config.json.tmp"
    printf '%s  %s\n' 62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f "$M/dflash2/config.json.tmp" | sha256sum -c -
    mv "$M/dflash2/config.json.tmp" "$M/dflash2/config.json"
fi
if [[ ! -f $M/dflash2/selq4.pack ]]; then
    python3 "$T/dflash2_pack.py" "$M/dflash2/model.safetensors" "$M/dflash2/config.json" "$M/dflash2/selq4.tmp" --q4_0 --q4_0-selector
    mv "$M/dflash2/selq4.tmp" "$M/dflash2/selq4.pack"
fi
if [[ ! -f $M/expert-profile.bin ]]; then
    PYTHONPATH=$C "$C/python/bin/python3" tuning_profile.py "$M/expert-profile.bin"
fi
python3 "$T/qwen4_intake.py" "$original" --out "$M/intake.json"
if [[ ! -f $M/trunk.gguf ]]; then
    python3 "$T/qwen4_split_gguf.py" --gguf "$original" --out "$M/trunk.tmp.gguf"
    mv "$M/trunk.tmp.gguf" "$M/trunk.gguf"
fi
if [[ ! -d $M/pack ]]; then
    stage=$(mktemp -d "$M/pack.XXXXXXXX")
    python3 "$T/iq_pack.py" --gguf "$M/trunk.gguf" --out "$stage" --compat-bf16
    test -s "$stage/tokenizer/vocab.json"
    test -s "$stage/native_experts.txt"
    mv -T "$stage" "$M/pack"
fi
PYTHONPATH=$T python3 - "$M" <<'PY'
from pathlib import Path
import sys
from _paths import gguf_lib
read = gguf_lib().GGUFReader
root = Path(sys.argv[1]); trunk = read(str(root/'trunk.gguf'))
assert int(trunk.fields['qwen4exp.block_count'].contents()) == 40
experts = [t for t in trunk.tensors if '_exps.weight' in t.name]
assert len(experts) == 120 and all(t.tensor_type.name == 'Q6_K' and t.shape[-1] == 256 for t in experts)
assert (root/'pack/native_experts.txt').is_file()
print('Checked: 40 layers, 256 experts per layer, 120 Q6_K expert tensors.')
PY
