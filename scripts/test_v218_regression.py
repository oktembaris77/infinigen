import json
import subprocess
import sys
from pathlib import Path

report, reference = map(Path, sys.argv[1:])
for seed, expected in enumerate(json.loads(reference.read_text())):
    dest = report / f'baseline_{seed}'
    subprocess.run([sys.executable, '-m', 'infinigen2.generate', 'room_livingroom_rand', '--seed', str(seed), '--output', str(dest)], check=True)
    actual = json.loads((dest/'metadata.json').read_text())
    assert {k: actual[k] for k in expected} == expected, f'Seed {seed} differs'
    print(f'Seed {seed} PASS', flush=True)
