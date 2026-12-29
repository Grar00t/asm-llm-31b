import json, os, struct, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np

SRC = Path(sys.argv[1] if len(sys.argv) > 1
           else os.environ.get('G4_RAW_DIR', 'gemma4-raw'))
OUT = Path(sys.argv[2] if len(sys.argv) > 2
           else os.environ.get('G4_Q4_FILE', 'gemma4-31b-q4g64.g4q'))
PART = OUT.with_suffix('.part')
INDEX_PATH = Path(os.environ.get('G4_INDEX_JSONL', '/tmp/tensors.jsonl'))
GROUP = 64
HEADER = 4096

index = {}
for line in open(INDEX_PATH):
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

ordered = []
for layer in range(60):
    for suffix, kind in ORDER:
        name = f'model.language_model.layers.{layer}.{suffix}'
        if name in index:
            ordered.append((name, kind, layer))
ordered.append(('model.language_model.norm.weight', 'raw', None))
ordered.append(('model.language_model.embed_tokens.weight', 'q4', None))

language = {n for n in index if n.startswith('model.language_model.')}
assert {n for n, _, _ in ordered} == language, (
    f"missing={sorted(language - {n for n, _, _ in ordered})[:5]} "
    f"extra={sorted({n for n, _, _ in ordered} - language)[:5]}")
print(f"tensors={len(ordered)} accounted, vision excluded")

expected = HEADER
for name, kind, _ in ordered:
    r = index[name]
    if kind == 'q4':
        rows, cols = r['shape']
        expected += rows * (cols // GROUP) * 36
    else:
        expected += r['bytes']
print(f"expected_gb~{expected/1e9:.2f} out={OUT}")
assert not OUT.exists(), f"{OUT} exists, refusing to overwrite"

stats = defaultdict(lambda: [0.0, 0.0])
t0 = time.time()

def align(f, n):
    pad = (-f.tell()) % n
    if pad:
        f.write(b'\0' * pad)

def load_rows(r, a, b):
    mm = np.memmap(SRC / r['shard'], dtype=np.uint16, mode='r',
                   offset=r['offset'], shape=tuple(r['shape']))
    return (np.asarray(mm[a:b]).astype(np.uint32) << 16).view(np.float32)

def write_q4(f, name):
    r = index[name]
    rows, cols = r['shape']
    groups = cols // GROUP
    kind = name.split('.')[-2] if 'proj' in name else 'embed'
    step = max(1, 4_000_000 // cols)
    for a in range(0, rows, step):
        x = load_rows(r, a, min(rows, a + step))
        n = x.shape[0]
        v = x.reshape(n, groups, GROUP)
        lo16 = v.min(axis=2).astype(np.float16)
        hi = v.max(axis=2)
        lo = lo16.astype(np.float32)
        scale16 = ((hi - lo) / 15.0).astype(np.float16)
        scale = scale16.astype(np.float32)
        scale[scale == 0] = 1.0
        q = np.clip(np.rint((v - lo[:, :, None]) / scale[:, :, None]),
                    0, 15).astype(np.uint8)
        deq = (lo[:, :, None] + q * scale[:, :, None]).reshape(n, cols)
        stats[kind][0] += float(np.sum(x * x))
        stats[kind][1] += float(np.sum((x - deq) ** 2))
        blocks = np.empty((n, groups, 36), dtype=np.uint8)
        blocks[:, :, 0:2] = scale16.view(np.uint8).reshape(n, groups, 2)
        blocks[:, :, 2:4] = lo16.view(np.uint8).reshape(n, groups, 2)
        blocks[:, :, 4:] = q[:, :, 0::2] | (q[:, :, 1::2] << 4)
        f.write(blocks.tobytes())

def write_raw(f, name):
    r = index[name]
    with open(SRC / r['shard'], 'rb') as src:
        src.seek(r['offset'])
        data = src.read(r['bytes'])
        assert len(data) == r['bytes'], (name, len(data), r['bytes'])
        f.write(data)

layer_records = []
with open(PART, 'wb', buffering=8 * 1024 * 1024) as f:
    f.write(b'\0' * HEADER)
    for layer in range(60):
        align(f, 4096)
        start = f.tell()
        q_name = f'model.language_model.layers.{layer}.self_attn.q_proj.weight'
        v_name = f'model.language_model.layers.{layer}.self_attn.v_proj.weight'
        full = index[q_name]['shape'][0] == 16384
        for name, kind, lay in ordered:
            if lay != layer:
                continue
            if kind == 'q4':
                write_q4(f, name)
            else:
                write_raw(f, name)
            align(f, 64)
        flags = (1 if full else 0) | (2 if v_name in index else 0)
        layer_records.append((start, f.tell() - start, flags))
        print(f"layer {layer:2d} full={int(full)} v={int(v_name in index)} "
              f"written_gb={f.tell()/1e9:.2f} elapsed={time.time()-t0:.0f}s",
              flush=True)
    align(f, 64)
    final_norm_offset = f.tell()
    write_raw(f, 'model.language_model.norm.weight')
    align(f, 4096)
    embed_offset = f.tell()
    write_q4(f, 'model.language_model.embed_tokens.weight')
    embed_bytes = f.tell() - embed_offset
    file_bytes = f.tell()
    f.seek(0)
    f.write(struct.pack('<4sIIIIIQQQQ', b'G4Q1', 1, HEADER, GROUP, 60, 5376,
                        embed_offset, embed_bytes, final_norm_offset,
                        file_bytes))
    for start, size, flags in layer_records:
        f.write(struct.pack('<QQQ', start, size, flags))

PART.rename(OUT)
print(f"done file={OUT} bytes={file_bytes} gb={file_bytes/1e9:.3f} "
      f"elapsed={time.time()-t0:.0f}s")
for kind in sorted(stats):
    ss, ee = stats[kind]
    print(f"  {kind:10s} rel={(ee/ss)**0.5:.4f} "
          f"snr={10*np.log10(ss/ee):.1f} dB")
