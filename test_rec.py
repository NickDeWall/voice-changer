import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from prep import SR
from rec import build, record


class Loopback:
    def playrec(self, x, sr, channels, blocking):
        return x[:, None]


tone = lambda s: 0.5 * np.sin(np.arange(int(s * SR)) * 2 * np.pi * 220 / SR).astype(np.float32)
gap = lambda s: np.zeros(int(s * SR), np.float32)

with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    (d / "src").mkdir()
    sf.write(d / "src" / "a.wav", np.concatenate([tone(3), gap(1), tone(14)]), SR)
    rows = build(d / "src", d / "s", 6.0, 1.0, 1.0, 40)
    lens = [len(sf.read(d / "s" / "targets" / f"{r['id']}.wav")[0]) / SR for r in rows]
    assert all(1 <= l <= 6.01 for l in lens), lens
    assert len(sf.read(d / "s" / "pre" / f"{rows[1]['id']}.wav")[0]) == SR

pre, tgt = tone(1) * 0.3, tone(2)
sing = record(Loopback(), pre, tgt, False, 0.5)
assert len(sing) == len(tgt) + SR // 2 and np.allclose(sing[: len(tgt)], tgt)
acap = record(Loopback(), pre, tgt, True, 0.5)
assert len(acap) == len(tgt) + SR // 2 and not acap.any()
print("ok", [round(l, 1) for l in lens])
