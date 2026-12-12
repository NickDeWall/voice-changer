import argparse
import csv
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from prep import SR, slice_bounds

FIELDS = ["id", "status", "take"]
HELP = "[enter] play  r record  l listen  k keep  x exclude  c can't sing  m mode  b back  q quit"


def build(target_dir, session, max_s, min_s, preroll, top_db):
    (session / "targets").mkdir(parents=True, exist_ok=True)
    (session / "pre").mkdir(exist_ok=True)
    rows = []
    for f in sorted(Path(target_dir).rglob("*")):
        if f.suffix.lower() not in (".wav", ".flac", ".mp3"):
            continue
        y, _ = librosa.load(f, sr=SR, mono=True)
        for i, (s, e) in enumerate(slice_bounds(y, min_s=min_s, max_s=max_s, top_db=top_db)):
            cid = f"{f.stem}_{i:03d}"
            sf.write(session / "targets" / f"{cid}.wav", y[s:e], SR)
            sf.write(session / "pre" / f"{cid}.wav", y[max(0, s - int(preroll * SR)):s], SR)
            rows.append({"id": cid, "status": "pending", "take": ""})
    return rows


def load(session):
    with open(session / "manifest.csv", newline="") as f:
        return list(csv.DictReader(f))


def save(session, rows):
    tmp = session / "manifest.tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(session / "manifest.csv")


def take_path(session, cid, n):
    return session / "takes" / f"{cid}_{n}.wav"


def take_count(session, cid):
    n = 0
    while take_path(session, cid, n + 1).exists():
        n += 1
    return n


def record(sd, pre, tgt, acapella, tail):
    lead = np.concatenate([pre, tgt]) if acapella else pre
    play = np.zeros(len(lead) + len(tgt) + int(tail * SR), np.float32)
    play[: len(lead)] = lead
    if not acapella:
        play[len(lead) : len(lead) + len(tgt)] = tgt
    return sd.playrec(play, SR, channels=1, blocking=True)[len(lead) :, 0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("target")
    p.add_argument("session")
    p.add_argument("--max", type=float, default=6.0)
    p.add_argument("--min", type=float, default=1.0)
    p.add_argument("--preroll", type=float, default=1.0)
    p.add_argument("--tail", type=float, default=0.5)
    p.add_argument("--top-db", type=float, default=40)
    p.add_argument("--acapella", action="store_true")
    a = p.parse_args()

    import sounddevice as sd

    session = Path(a.session)
    (session / "takes").mkdir(parents=True, exist_ok=True)
    if (session / "manifest.csv").exists():
        rows = load(session)
    else:
        rows = build(a.target, session, a.max, a.min, a.preroll, a.top_db)
        save(session, rows)
    acapella = a.acapella
    i = next((k for k, r in enumerate(rows) if r["status"] == "pending"), 0)
    print(HELP)
    while 0 <= i < len(rows):
        r = rows[i]
        cid = r["id"]
        tgt, _ = sf.read(session / "targets" / f"{cid}.wav", dtype="float32")
        pre, _ = sf.read(session / "pre" / f"{cid}.wav", dtype="float32")
        n = take_count(session, cid)
        last = take_path(session, cid, n) if n else None
        done = sum(x["status"] != "pending" for x in rows)
        mode = "a cappella" if acapella else "sing-along"
        cmd = input(f"[{done}/{len(rows)}] {cid} {len(tgt) / SR:.1f}s {r['status']} takes:{n} ({mode}) > ").strip().lower()
        if cmd == "":
            sd.play(np.concatenate([pre, tgt]), SR, blocking=True)
        elif cmd == "r":
            take = record(sd, pre, tgt, acapella, a.tail)
            sf.write(take_path(session, cid, n + 1), take, SR)
        elif cmd == "l":
            if last:
                sd.play(sf.read(last, dtype="float32")[0], SR, blocking=True)
            else:
                print("no take yet")
        elif cmd == "k":
            if last:
                r["status"], r["take"] = "ok", last.name
                save(session, rows)
                i += 1
            else:
                print("no take yet")
        elif cmd in ("x", "c"):
            r["status"], r["take"] = ("exclude" if cmd == "x" else "cant_sing"), ""
            save(session, rows)
            i += 1
        elif cmd == "m":
            acapella = not acapella
        elif cmd == "b":
            i = max(0, i - 1)
        elif cmd == "q":
            break
        else:
            print(HELP)
    print(f"saved to {session / 'manifest.csv'}")


if __name__ == "__main__":
    main()
