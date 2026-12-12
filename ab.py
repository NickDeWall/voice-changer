import argparse
import csv
import random
import shutil
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("seedvc")
p.add_argument("rvc")
p.add_argument("--out", default="out/ab")
a = p.parse_args()

seed = sorted(Path(a.seedvc).glob("*.wav"))
pairs = [
    (s, r)
    for r in sorted(Path(a.rvc).glob("*.wav"))
    for s in seed
    if s.name.startswith(f"vc_{r.stem}_")
]
assert pairs, "no matching file names in both folders"
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
rng = random.Random()
with open(out / "key.csv", "w", newline="") as k:
    w = csv.writer(k)
    w.writerow(["n", "A", "B"])
    for n, pair in enumerate(pairs, 1):
        x, y = rng.sample(pair, 2)
        shutil.copy(x, out / f"{n:02d}_A.wav")
        shutil.copy(y, out / f"{n:02d}_B.wav")
        w.writerow([n, x, y])
print(f"{len(pairs)} pairs in {out}. Don't open key.csv until you've picked.")
