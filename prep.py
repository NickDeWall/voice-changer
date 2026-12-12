import argparse
import random
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

SR = 44100


def slice_bounds(y, sr=SR, min_s=2.0, max_s=15.0, top_db=40):
    max_n = int(max_s * sr)
    chunks, start, end = [], None, None
    for s, e in librosa.effects.split(y, top_db=top_db):
        while e - s > max_n:
            if start is not None:
                chunks.append((start, end))
                start = None
            chunks.append((s, s + max_n))
            s += max_n
        if start is not None and e - start <= max_n:
            end = e
        else:
            if start is not None:
                chunks.append((start, end))
            start, end = s, e
    if start is not None:
        chunks.append((start, end))
    return [(s, e) for s, e in chunks if e - s >= min_s * sr]


def slice_audio(y, **kw):
    return [y[s:e] for s, e in slice_bounds(y, **kw)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--holdout", type=float, default=0.05)
    p.add_argument("--top-db", type=float, default=40)
    a = p.parse_args()
    clips = []
    for f in sorted(Path(a.input).rglob("*")):
        if f.suffix.lower() not in (".wav", ".flac", ".mp3"):
            continue
        y, _ = librosa.load(f, sr=SR, mono=True)
        for i, c in enumerate(slice_audio(y, top_db=a.top_db)):
            clips.append((f"{f.stem}_{i:03d}.wav", c))
    random.Random(0).shuffle(clips)
    n_val = max(1, round(len(clips) * a.holdout))
    for split, items in (("val", clips[:n_val]), ("train", clips[n_val:])):
        d = Path(a.output) / split
        d.mkdir(parents=True, exist_ok=True)
        for name, c in items:
            sf.write(d / name, c, SR)
    total = sum(len(c) for _, c in clips) / SR / 60
    print(f"{len(clips) - n_val} train, {n_val} val, {total:.1f} min total")


if __name__ == "__main__":
    main()
