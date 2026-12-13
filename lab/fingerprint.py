"""Checkpoint fingerprint for a byte-for-byte replication. No weights in this release."""
from pathlib import Path
import hashlib,json,os,importlib.metadata as md,platform
root=Path(__file__).resolve().parents[1]
w=Path(os.environ['QWEN_DIR'])
files=sorted(p for p in w.glob('*') if p.is_file() and p.suffix in {'.safetensors','.json','.jinja','.txt'})
data={}
for p in files:
    with p.open('rb') as f:
        data[p.name]=hashlib.file_digest(f,'sha256').hexdigest()
print('Hashed',len(data),'files')
out=dict(model='mlx-community/Qwen4-35B-A3B-4bit',runtime='mlx-lm',commit='9e1accb772d078c8702a5173b0ba4dfc3d50d030',
  versions={k:md.version(k) for k in ['mlx','mlx-metal','mlx-lm','numpy','scipy','transformers','safetensors','tokenizers']},
  python=platform.python_version(),architecture=platform.machine(),sha256=data)
(root/'results'/'checkpoint.json').write_text(json.dumps(out,indent=2)+'\n')
