import argparse
import os
import sys
import time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("dataset")
p.add_argument("--run-name", default="thom")
p.add_argument("--steps", type=int, default=1000)
p.add_argument("--batch-size", type=int, default=1)
p.add_argument("--pause", type=float, default=0.5)
p.add_argument("--save-every", type=int, default=100)
p.add_argument("--cpu", action="store_true")
a = p.parse_args()

if a.cpu:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
dataset = str(Path(a.dataset).resolve())
seed = Path(__file__).resolve().parent / "vendor" / "seed-vc"
os.chdir(seed)
sys.path.insert(0, str(seed))

import train

step = train.Trainer.train_one_step


def throttled(self, batch):
    loss = step(self, batch)
    time.sleep(a.pause)
    return loss


load = train.load_checkpoint


def resume(model, optimizer, path, **kw):
    if Path(path).name.startswith("DiT_epoch_"):
        kw["load_only_params"] = False
    return load(model, optimizer, path, **kw)


train.Trainer.train_one_step = throttled
train.load_checkpoint = resume
t = train.Trainer(
    config_path="configs/presets/config_dit_mel_seed_uvit_whisper_base_f0_44k.yml",
    pretrained_ckpt_path=None,
    data_dir=dataset,
    run_name=a.run_name,
    batch_size=a.batch_size,
    steps=a.steps,
    save_interval=a.save_every,
    device="cpu" if a.cpu else "cuda:0",
)
t.train()
train.torch.save(
    {
        "net": {k: t.model[k].state_dict() for k in t.model},
        "optimizer": t.optimizer.state_dict(),
        "scheduler": t.optimizer.scheduler_state_dict(),
        "iters": t.iters,
        "epoch": t.epoch,
    },
    os.path.join(t.log_dir, f"DiT_epoch_{t.epoch:05d}_step_{t.iters:05d}.pth"),
)
