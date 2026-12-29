import json, os, sys
import numpy as np
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1
            else os.environ.get('G4_RAW_DIR', 'gemma4-raw'))
index = {}
for line in open('/tmp/tensors.jsonl'):
    r = json.loads(line)
    index[r['name']] = r

def load(name):
    r = index[name]
    mm = np.memmap(root / r['shard'], dtype=np.uint16, mode='r',
                   offset=r['offset'], shape=tuple(r['shape']))
    x = (np.asarray(mm).astype(np.uint32) << 16).view(np.float32)
    return x[:8192] if x.shape[0] > 20000 else x

def probe(x, g, mode):
    rows, cols = x.shape
    v = x.reshape(rows, cols // g, g)
    if mode == 'sym':
        scale = np.max(np.abs(v), axis=2, keepdims=True) / 7.0
        scale[scale == 0] = 1.0
        q = np.clip(np.round(v / scale), -8, 7)
        deq = (q * scale).reshape(rows, cols)
    else:
        lo = np.min(v, axis=2, keepdims=True)
        hi = np.max(v, axis=2, keepdims=True)
        scale = (hi - lo) / 15.0
        scale[scale == 0] = 1.0
        q = np.clip(np.round((v - lo) / scale), 0, 15)
        deq = (lo + q * scale).reshape(rows, cols)
    err = x - deq
    rel = np.linalg.norm(err) / np.linalg.norm(x)
    cos = float(np.sum(x * deq) / (np.linalg.norm(x) * np.linalg.norm(deq)))
    snr = 10 * np.log10(np.sum(x * x) / np.sum(err * err))
    return rel, cos, snr

names = [
    'model.language_model.layers.0.mlp.gate_proj.weight',
    'model.language_model.layers.0.mlp.down_proj.weight',
    'model.language_model.layers.0.self_attn.q_proj.weight',
    'model.language_model.embed_tokens.weight',
]
for name in names:
    x = load(name)
    print(f"{name} {x.shape}")
    for g in (32, 64, 128):
        for mode in ('sym', 'asym'):
            rel, cos, snr = probe(x, g, mode)
            print(f"  g={g:3d} {mode:4s} rel={rel:.4f} cos={cos:.5f} snr={snr:5.1f} dB")
    del x
