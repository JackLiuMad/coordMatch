"""验证重跑一致率：生成两次，比较 SHA256。"""
import hashlib
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
data_dir = ROOT / "data"
files = ["char_coordinate.csv", "char_features.csv", "char_id_map.csv"]

hashes1 = {}
for f in files:
    p = data_dir / f
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    hashes1[f] = h
    print(f"{f}: {h[:16]}...")

print()
print("重新生成 T2 + T3...")
subprocess.run(["python", "scripts/generate_coordinates.py"], capture_output=True, cwd=ROOT)
subprocess.run(["python", "scripts/generate_ids.py"], capture_output=True, cwd=ROOT)

print("重跑后哈希:")
all_match = True
for f in files:
    p = data_dir / f
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    match = "MATCH" if h == hashes1[f] else "DIFF"
    if h != hashes1[f]:
        all_match = False
    print(f"  {f}: {h[:16]}... {match}")

print()
print(f"重跑一致率: {'100%' if all_match else 'NOT 100%'}")