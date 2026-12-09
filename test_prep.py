import numpy as np
from prep import SR, slice_audio

tone = lambda s: 0.5 * np.sin(np.arange(int(s * SR)) * 2 * np.pi * 220 / SR).astype(np.float32)
gap = lambda s: np.zeros(int(s * SR), np.float32)

y = np.concatenate([tone(4), gap(1), tone(5), gap(1), tone(8), gap(1), tone(1), gap(1), tone(40)])
lens = [len(c) / SR for c in slice_audio(y)]
assert all(2 <= l <= 15.01 for l in lens), lens
assert abs(sum(lens) - 60) < 2, lens
print("ok", [round(l, 1) for l in lens])
