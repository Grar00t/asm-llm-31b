import json, os, struct, sys
from pathlib import Path
import numpy as np

SRC = Path(sys.argv[1] if len(sys.argv) > 1
           else os.environ.get('G4_RAW_DIR', 'gemma4-raw'))
OUT = Path(sys.argv[2] if len(sys.argv) > 2
           else os.environ.get('G4_Q4_FILE', 'gemma4-31b-q4g64.g4q'))
index = {}
for line in open('/tmp/tensors.jsonl'):
    r = json.loads(line)
    index[r['name']] = r

with open(OUT, 'rb') as f:
    head = f.read(4096)
    layer0_off = struct.unpack('<QQQ', head[56:80])[0]
    norm_bytes = index['model.language_model.layers.0.input_layernorm.weight']['bytes']
    q_off = layer0_off + norm_bytes + (-norm_bytes) % 64
    f.seek(q_off)
    blocks = f.read(84 * 36)
assert len(blocks) == 3024

rng = np.random.default_rng(20261228)
x = (rng.standard_normal(5376) * 0.05).astype(np.float32)
v = x.reshape(84, 64)
x_perm = np.concatenate([v[:, 0::2], v[:, 1::2]], axis=1).ravel()
group_sums = v.sum(axis=1).astype(np.float32)

arr = np.frombuffer(blocks, dtype=np.uint8).reshape(84, 36)
scale = arr[:, 0:2].copy().view(np.float16).astype(np.float32).ravel()
lo = arr[:, 2:4].copy().view(np.float16).astype(np.float32).ravel()
q = np.empty((84, 64), dtype=np.uint8)
q[:, 0::2] = arr[:, 4:] & 15
q[:, 1::2] = arr[:, 4:] >> 4
deq = (lo[:, None] + q * scale[:, None]).ravel()
expected = float(np.dot(deq.astype(np.float64), x.astype(np.float64)))
Path('/tmp/q4_expected.txt').write_text(repr(expected))
print(f"q_off={q_off} expected_dot={expected:.8f} "
      f"x_norm={np.linalg.norm(x):.4f} deq_norm={np.linalg.norm(deq):.4f}")

def byte_lines(data):
    return '\n'.join(
        '    .byte ' + ','.join(str(b) for b in data[i:i + 24])
        for i in range(0, len(data), 24))

def float_lines(vals):
    bits = [struct.unpack('<I', struct.pack('<f', float(t)))[0] for t in vals]
    return '\n'.join(
        '    .long ' + ','.join(str(b) for b in bits[i:i + 8])
        for i in range(0, len(bits), 8))

Path('tests/q4_row_data.inc').write_text(f""".section .rodata
.balign 32
row_blocks:
{byte_lines(blocks)}
.balign 32
x_perm:
{float_lines(x_perm)}
.balign 32
group_sums:
{float_lines(group_sums)}
""")
print("wrote tests/q4_row_data.inc")
