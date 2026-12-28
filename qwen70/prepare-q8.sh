#!/usr/bin/env bash
# LM Studio split Q8_0; the Q8_0 PLE tensor is in the first shard.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
M=${QWEN_MODEL_DIR:-$HOME/local-models/qwen4-q6}/q8
T=source/terminal/tools
shards=("$M"/Qwen4-35B-A3B-Q8_0-0000{1,2}-of-00002.gguf)
for s in "${shards[@]}"; do test -s "$s" || { echo "Missing verified shard: $s"; exit 1; }; done
if [[ ! -s $M/trunk.gguf ]]; then
    python3 "$T/split_q8.py" --gguf "${shards[@]}" --out "$M/trunk.tmp.gguf" --dry-run
    python3 "$T/split_q8.py" --gguf "${shards[@]}" --out "$M/trunk.tmp.gguf"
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
root = Path(sys.argv[1]); read=gguf_lib().GGUFReader
trunk = read(str(root/'trunk.gguf'))
assert int(trunk.fields['qwen4exp.block_count'].contents()) == 40
source = {t.name:t for f in root.glob('*of-00002.gguf') for t in read(str(f)).tensors}
experts = [t for t in trunk.tensors if '_exps.weight' in t.name]
assert len(experts) == 120 and all(t.tensor_type.name == 'Q8_0' and t.shape[-1] == 256 for t in experts)
for t in experts:
    ref=source[t.name]; assert t.n_bytes==ref.n_bytes
    # Cheap boundary checks on every expert tensor, not a second 35GB hash.
    for i in [0, -1]: assert (t.data[i,0]==ref.data[i,0]).all(), t.name
print('Checked: 40 layers, 256 experts per layer, 120 Q8_0 expert tensors.')
PY
