import json, os, re, struct, sys
from collections import defaultdict
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1
            else os.environ.get('G4_RAW_DIR', 'gemma4-raw'))
rows = []
for shard in sorted(root.glob('*.safetensors')):
    with shard.open('rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(n))
    base = 8 + n
    for name, meta in header.items():
        if name == '__metadata__':
            continue
        start, end = meta['data_offsets']
        numel = 1
        for d in meta['shape']:
            numel *= d
        m = re.search(r'layers\.(\d+)\.', name)
        kind = 'other'
        for k in ('embed', 'lm_head', 'q_proj', 'k_proj', 'v_proj', 'o_proj',
                  'gate_proj', 'up_proj', 'down_proj', 'norm',
                  'vision', 'audio', 'projector', 'rotary'):
            if k in name:
                kind = k
                break
        rows.append({
            'name': name, 'shard': shard.name, 'offset': base + start,
            'bytes': end - start, 'shape': meta['shape'],
            'dtype': meta['dtype'], 'numel': numel,
            'layer': int(m.group(1)) if m else None, 'kind': kind,
        })

rows.sort(key=lambda r: (r['shard'], r['offset']))
with open('/tmp/tensors.jsonl', 'w') as out:
    for r in rows:
        out.write(json.dumps(r) + '\n')

total = sum(r['bytes'] for r in rows)
print(f"tensors={len(rows)} total_bytes={total} total_gb={total/1e9:.3f}")
by_kind = defaultdict(int)
by_layer = defaultdict(int)
for r in rows:
    by_kind[r['kind']] += r['bytes']
    if r['layer'] is not None:
        by_layer[r['layer']] += r['bytes']
print('by kind:')
for k, v in sorted(by_kind.items(), key=lambda x: -x[1]):
    print(f"  {k:12s} {v/1e9:8.3f} GB  {100*v/total:5.1f}%")
if by_layer:
    vals = [by_layer[i] for i in sorted(by_layer)]
    print(f"layers={len(vals)} layer_gb min={min(vals)/1e9:.3f} "
          f"max={max(vals)/1e9:.3f} avg={sum(vals)/len(vals)/1e9:.3f}")
print('non-layer tensors, largest first:')
non = sorted((r for r in rows if r['layer'] is None),
             key=lambda r: -r['bytes'])
print(f"  count={len(non)} total_gb={sum(r['bytes'] for r in non)/1e9:.3f}")
for r in non[:40]:
    print(f"  {r['bytes']/1e6:10.1f} MB  {r['name']}  {r['shape']}")
print('largest tensors:')
for r in sorted(rows, key=lambda r: -r['bytes'])[:15]:
    print(f"  {r['bytes']/1e6:10.1f} MB  {r['name']}  {r['shape']}")
