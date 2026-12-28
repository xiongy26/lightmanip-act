"""Data self-check: no torch required. Run before training.

  python check_data.py [path/to/act_apple_plate_v1.npz]
"""
import io
import json
import sys

import numpy as np
from PIL import Image

path = sys.argv[1] if len(sys.argv) > 1 else "data/act_apple_plate_v1.npz"
d = np.load(path, allow_pickle=True)
meta = json.loads(str(d["meta_json"]))
print("task:", meta["task"], "| fps:", meta["fps"], "| cameras:", meta["cameras"])
print("state_names:", meta["state_names"])

n_ep = len(d["state"])
total = sum(len(d["state"][i]) for i in range(n_ep))
print(f"episodes: {n_ep}  total frames: {total}")

# Decode a sample of JPEGs from first/middle/last episode, all cameras.
for ep in (0, n_ep // 2, n_ep - 1):
    T = len(d["state"][ep])
    for t in (0, T // 2, T - 1):
        for cam in range(3):
            img = Image.open(io.BytesIO(bytes(d["images_jpeg"][ep][t, cam])))
            assert img.size == tuple(meta["image_size_wh"]), img.size
            assert img.mode == "RGB", img.mode
print("sample JPEG decode: OK (256x192 RGB, 3 cameras)")

states = np.concatenate([d["state"][i] for i in range(n_ep)])
actions = np.concatenate([d["action"][i] for i in range(n_ep)])
assert states.shape == actions.shape == (total, 14)
assert np.isfinite(states).all() and np.isfinite(actions).all()
print("state mean:", np.round(states.mean(0), 3))
print("state std :", np.round(states.std(0), 3))

# action[t] should equal state[t+1] within an episode
ep = 0
diff = np.abs(d["action"][ep][:-1] - d["state"][ep][1:]).max()
print(f"max |action[t]-state[t+1]| ep0: {diff:.2e}")
assert diff < 1e-5

# Build one training sample's indices/normalization without torch.
chunk = 30
t = 10
valid = min(chunk, len(d["state"][0]) - t)
print(f"sample chunk at ep0 t={t}: valid rows {valid}/{chunk}, "
      f"state[0]={np.round(d['state'][0][t], 3)}")
print("ALL CHECKS PASS")
