"""Check the two pinned releases' PLE payloads before sharing the original Q6 file."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from serve import MODEL, TERMINAL

sys.path.insert(0, str(TERMINAL/'tools'))
from _paths import gguf_lib


def table(path):
    gguf = gguf_lib().GGUFReader(str(path))
    tensor, = [t for t in gguf.tensors if t.name == 'per_layer_token_embd.weight']
    return tensor.data_offset, (tensor.tensor_type.name, list(map(int,tensor.shape)), int(tensor.n_bytes))


def main():
    a = MODEL/'Qwen4-35B-A3B-Q6_K.gguf'
    b = MODEL/'q8/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf'
    off_a, meta_a = table(a)
    off_b, meta_b = table(b)
    if meta_a != meta_b or meta_a[0] != 'Q8_0' or meta_a[2] != 21760487424:
        raise ValueError('Different table format')
    digest = sha256()
    with a.open('rb') as fa, b.open('rb') as fb:
        fa.seek(off_a); fb.seek(off_b)
        remaining = meta_a[2]
        while remaining:
            size = min(16<<20,remaining)
            data = fa.read(size)
            if len(data) != size or data != fb.read(size):
                raise ValueError('Table data differs; keep both GGUFs.')
            digest.update(data)
            remaining -= size
    record = dict(type=meta_a[0], shape=meta_a[1], size=meta_a[2], sha256=digest.hexdigest(),
                  sources=[a.name,b.name],offsets=[int(off_a),int(off_b)])
    path = MODEL/'q8/shared-ple.json'
    stage = path.with_suffix('.tmp')
    stage.write_text(json.dumps(record,indent=2)); os.replace(stage,path)
    print('PLE: identical',json.dumps(record))


if __name__=='__main__':
    main()
