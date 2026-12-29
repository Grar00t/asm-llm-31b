import json, os, struct, sys
from pathlib import Path
import numpy as np

OUT = Path(sys.argv[1] if len(sys.argv) > 1
           else os.environ.get('G4_Q4_FILE', 'gemma4-31b-q4g64.g4q'))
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
]
def q4_bytes(name):
    rows, cols = index[name]['shape']
    return rows * (cols // 64) * 36

with open(OUT, 'rb') as f:
    head = f.read(4096)
    cursor = struct.unpack('<QQQ', head[56:80])[0]
    gate_off = None
    for suffix, kind in ORDER:
        name = f'model.language_model.layers.0.{suffix}'
        if suffix == 'mlp.gate_proj.weight':
            gate_off = cursor
        cursor += q4_bytes(name) if kind == 'q4' else index[name]['bytes']
        cursor += (-cursor) % 64
    rng = np.random.default_rng(20261228)
    x = (rng.standard_normal(5376) * 0.05).astype(np.float32)
    v = x.reshape(84, 64)
    x_perm = np.concatenate([v[:, 0::2], v[:, 1::2]], axis=1).ravel()
    group_sums = v.sum(axis=1).astype(np.float32)
    expected = []
    for row in (0, 10752, 21503):
        f.seek(gate_off + row * 84 * 36)
        arr = np.frombuffer(f.read(84 * 36), dtype=np.uint8).reshape(84, 36)
        scale = arr[:, 0:2].copy().view(np.float16).astype(np.float32).ravel()
        lo = arr[:, 2:4].copy().view(np.float16).astype(np.float32).ravel()
        q = np.empty((84, 64), dtype=np.uint8)
        q[:, 0::2] = arr[:, 4:] & 15
        q[:, 1::2] = arr[:, 4:] >> 4
        deq = (lo[:, None] + q * scale[:, None]).ravel()
        expected.append(float(np.dot(deq.astype(np.float64),
                                     x.astype(np.float64))))
Path('/tmp/q4_bench_expected.txt').write_text(
    '\n'.join(repr(e) for e in expected))
print(f"gate_off={gate_off} expected={expected}")

def float_lines(vals):
    bits = [struct.unpack('<I', struct.pack('<f', float(t)))[0] for t in vals]
    return '\n'.join(
        '    .long ' + ','.join(str(b) for b in bits[i:i + 8])
        for i in range(0, len(bits), 8))

Path('tests/q4_bench_data.inc').write_text(f""".equ GATE_OFF, {gate_off}
.section .rodata
.balign 32
x_perm:
{float_lines(x_perm)}
.balign 32
group_sums:
{float_lines(group_sums)}
""")
print("wrote tests/q4_bench_data.inc")
