import json, os, struct, sys
from pathlib import Path
import numpy as np

SRC = Path(sys.argv[1] if len(sys.argv) > 1
           else os.environ.get('G4_RAW_DIR', 'gemma4-raw'))
OUT = Path(sys.argv[2] if len(sys.argv) > 2
           else os.environ.get('G4_Q4_FILE', 'gemma4-31b-q4g64.g4q'))
GROUP = 64

index = {}
for line in open('/tmp/tensors.jsonl'):
    r = json.loads(line)
    index[r['name']] = r

ORDER = [
    ('input_layernorm.weight', 'raw'),
    ('self_attn.q_proj.weight', 'q4'),
    ('self_attn.k_proj.weight', 'q4'),
    ('self_attn.v_proj.weight', 'q4'),
    ('self_attn.q_norm.weight', 'raw'),
    ('self_attn.k_norm.weight', 'raw'),
    ('self_attn.o_proj.weight', 'q4'),
    ('post_attention_layernorm.weight', 'raw'),
    ('pre_feedforward_layernorm.weight', 'raw'),
    ('mlp.gate_proj.weight', 'q4'),
    ('mlp.up_proj.weight', 'q4'),
    ('mlp.down_proj.weight', 'q4'),
    ('post_feedforward_layernorm.weight', 'raw'),
    ('layer_scalar', 'raw'),
]

def align64(n):
    return n + (-n) % 64

def q4_bytes(name):
    rows, cols = index[name]['shape']
    return rows * (cols // GROUP) * 36

data = OUT.open('rb')
head = data.read(4096)
magic, ver, hbytes, group, layers, hidden, embed_off, embed_bytes, \
    final_norm_off, file_bytes = struct.unpack('<4sIIIIIQQQQ', head[:56])
print(f"magic={magic} ver={ver} header={hbytes} group={group} "
      f"layers={layers} hidden={hidden}")
print(f"embed_off={embed_off} embed_bytes={embed_bytes} "
      f"final_norm_off={final_norm_off} file_bytes={file_bytes} "
      f"actual={OUT.stat().st_size}")
assert magic == b'G4Q1' and ver == 1 and group == 64 and layers == 60
assert file_bytes == OUT.stat().st_size
assert embed_off % 4096 == 0
assert embed_off + embed_bytes == file_bytes
assert embed_bytes == q4_bytes('model.language_model.embed_tokens.weight')

records = []
for i in range(60):
    off, size, flags = struct.unpack('<QQQ', head[56 + i * 24:56 + (i + 1) * 24])
    records.append((off, size, flags))
    assert off % 4096 == 0, f"layer {i} offset not page aligned"
full = [i for i, (_, _, f) in enumerate(records) if f & 1]
has_v = [i for i, (_, _, f) in enumerate(records) if f & 2]
print(f"full_layers={full}")
assert full == list(range(5, 60, 6))
assert sorted(full + has_v) == list(range(60))

offsets = {}
for layer, (off, size, _) in enumerate(records):
    cursor = off
    for suffix, kind in ORDER:
        name = f'model.language_model.layers.{layer}.{suffix}'
        if name not in index:
            continue
        offsets[name] = cursor
        cursor += q4_bytes(name) if kind == 'q4' else index[name]['bytes']
        cursor = align64(cursor)
    assert cursor == off + size, f"layer {layer} end {cursor} != {off + size}"
offsets['model.language_model.norm.weight'] = final_norm_off
offsets['model.language_model.embed_tokens.weight'] = embed_off
print(f"layout ok, tensors={len(offsets)}")

def source_row(name, row):
    r = index[name]
    mm = np.memmap(SRC / r['shard'], dtype=np.uint16, mode='r',
                   offset=r['offset'], shape=tuple(r['shape']))
    return (np.asarray(mm[row]).astype(np.uint32) << 16).view(np.float32)

def decode_row(name, row):
    rows, cols = index[name]['shape']
    groups = cols // GROUP
    data.seek(offsets[name] + row * groups * 36)
    arr = np.frombuffer(data.read(groups * 36), dtype=np.uint8).reshape(groups, 36)
    scale = arr[:, 0:2].copy().view(np.float16).astype(np.float32).ravel()
    lo = arr[:, 2:4].copy().view(np.float16).astype(np.float32).ravel()
    packed = arr[:, 4:]
    q = np.empty((groups, GROUP), dtype=np.uint8)
    q[:, 0::2] = packed & 15
    q[:, 1::2] = packed >> 4
    deq = (lo[:, None] + q * scale[:, None]).ravel()
    return deq, q, scale, lo

cases = [
    ('model.language_model.layers.0.self_attn.q_proj.weight', 0),
    ('model.language_model.layers.0.self_attn.o_proj.weight', 5375),
    ('model.language_model.layers.5.self_attn.q_proj.weight', 16383),
    ('model.language_model.layers.5.self_attn.k_proj.weight', 2047),
    ('model.language_model.layers.30.mlp.gate_proj.weight', 21503),
    ('model.language_model.layers.59.mlp.down_proj.weight', 5375),
    ('model.language_model.embed_tokens.weight', 0),
    ('model.language_model.embed_tokens.weight', 12345),
    ('model.language_model.embed_tokens.weight', 262143),
]
for name, row in cases:
    x = source_row(name, row)
    deq, q, scale, lo = decode_row(name, row)
    groups = len(x) // GROUP
    q_expected = np.clip(
        np.rint((x.reshape(groups, GROUP) - lo[:, None]) / scale[:, None]),
        0, 15).astype(np.uint8)
    exact = float(np.mean(q == q_expected))
    rel = float(np.linalg.norm(x - deq) / np.linalg.norm(x))
    cos = float(x @ deq / (np.linalg.norm(x) * np.linalg.norm(deq)))
    print(f"{name.split('layers.')[-1]:45s} row={row:6d} "
          f"rel={rel:.4f} cos={cos:.5f} q_exact={exact:.6f}")
    assert exact == 1.0, "packed nibbles do not match stored scale/min"
    # Rare-token embed rows carry a shared outlier at column 2041;
    # their rel reaches 0.203 while Arabic tokens stay at p99 0.104.
    rel_limit = 0.21 if 'embed_tokens' in name else 0.12
    cos_limit = 0.98 if 'embed_tokens' in name else 0.99
    assert rel < rel_limit and cos > cos_limit

print("VERIFY PASS")
