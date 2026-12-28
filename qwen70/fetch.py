"""Get immutable model files in resumable ranges; verify against upstream SHA-256 before use."""
import concurrent.futures as cf
import hashlib, os, sys, time, urllib.request as url
from pathlib import Path

REPO = 'https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GSQ-RCO-GGUF/resolve/04808b9a4fb979cf9c23417b72b8725854fadd4b/'
DEST = Path(os.environ.get('QWEN_MODEL_DIR') or Path.home()/'local-models/qwen4-q6').expanduser().resolve()
FILES = {
    'q6': ('Qwen4-35B-A3B-Q6_K.gguf', 51308755424, 'b860432fed533a378616651e9b5da6d5c675c0de2ab0a6cfebdcf3999c42ce2b'),
    'draft': ('dflash2/model.safetensors',790326352,'50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d'),
    'vision': ('mmproj-Qwen4-35B-A3B-BF16.gguf',902821984,'af28c20c2a8a0f2f1779f0bef109178724cac9c6c257e17d2e178c217c55e26a'),
    'q8a': ('q8/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf',39772274080,'0265e093b21828715f62ea7fbcf1ef7afbdc48e9b8c8cda518bc21dfad994dda'),
    'q8b': ('q8/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf',20220957440,'b36ebfc722184175393af4f3e8cabab7ed3af57de8b1013b2f181b7ae3bc465f'),
}

def fetch(name, size, sha):
    repo = REPO if name.startswith('dflash2/') else 'https://huggingface.co/lmstudio-community/Qwen4-35B-A3B-GGUF/resolve/bfb8d610311d828f233e15a756c7e99210ec1bf2/'
    out=DEST/name
    out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():
        with out.open('rb') as fp:
            if hashlib.file_digest(fp,'sha256').hexdigest() != sha: raise ValueError(f'Unexpected existing file {out}')
        return
    tmp=out.with_suffix(out.suffix+'.part'); mark=tmp.with_suffix('.ranges')
    chunk=64<<20; start=time.monotonic()
    existent=set(map(int,mark.read_text().split())) if tmp.exists() and mark.exists() else set()
    with tmp.open('a+b') as f: f.truncate(size)
    # These pinned releases share the Q8_0 PLE tensor. Reuse complete chunks only;
    # the full shard must still match the publisher's hash, including those bytes.
    local=DEST/FILES['q6'][0]
    def get(i):
        a=i*chunk; b=min(a+chunk,size)-1
        if name==FILES['q8a'][0] and 555807648<=a and b<555807648+21760487424 and local.exists():
            with local.open('rb') as src, tmp.open('r+b') as f:
                offset=431657440+(a-555807648); f.seek(a)
                while f.tell() <= b:
                    n=os.sendfile(f.fileno(),src.fileno(),offset,b+1-f.tell())
                    if not n: raise IOError('Short PLE read')
                    offset+=n
                os.fdatasync(f.fileno())
            return i
        for trial in range(7):
            try:
                req=url.Request(repo+name.removeprefix('q8/')+f'?download=true&part={i}',headers={'Range':f'bytes={a}-{b}'})
                with url.urlopen(req,timeout=60) as r, tmp.open('r+b') as f:
                    if r.status!=206 or r.headers.get('Content-Range')!=f'bytes {a}-{b}/{size}': raise ValueError('Bad range')
                    f.seek(a)
                    while f.tell()<=b:
                        data=r.read(min(1<<20,b+1-f.tell()))
                        if not data: raise ValueError('Short read')
                        f.write(data)
                    f.flush(); os.fdatasync(f.fileno())
                return i
            except Exception as ex:
                print('retry',i,type(ex).__name__,getattr(ex,'code',''),flush=True)
                if trial==6: raise RuntimeError(f'cannot read part {i}') from None
                time.sleep(2**trial)
    todo=[i for i in range((size+chunk-1)//chunk) if i not in existent]
    with cf.ThreadPoolExecutor(6) as pool, mark.open('a' if existent else 'w') as log:
        for j,t in enumerate(cf.as_completed([pool.submit(get,i) for i in todo]),1):
            print(t.result(),file=log,flush=True)
            if j%10==0 or j==1: print(name,j,'/',len(todo), round(j*chunk/1e6/(time.monotonic()-start),1),'MB/s',flush=True)
    with tmp.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=sha: raise ValueError(f'corrupt file {tmp}')
    tmp.rename(out);mark.unlink(); print('verified',out,flush=True)

if __name__=='__main__':
    for key in sys.argv[1:]: fetch(*FILES[key])
