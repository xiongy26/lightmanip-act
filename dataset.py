"""Dataset for act_apple_plate_v1.npz (no LeRobot dependency).

NPZ layout (verified against the file's meta_json):
  images_jpeg: object array (n_episodes,), each (T, 3) JPEG bytes
               cameras = [top, left_wrist, right_wrist], 256x192 RGB
  state:       object array (n_episodes,), each (T, 14) float32
               [left q1..q6, left grip, right q1..q6, right grip]
  action:      object array (n_episodes,), each (T, 14) float32
               absolute joint targets = next-step state
  meta_json:   JSON string with task/fps/cameras/state_names/...

Each sample = (images at t, state at t, action chunk t..t+chunk-1).
Chunks that run past the episode end are padded by repeating the last
action, with a boolean mask marking the valid rows.
"""
import io
import json

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_npz(path):
    d = np.load(path, allow_pickle=True)
    meta = json.loads(str(d["meta_json"]))
    episodes = []
    for i in range(len(d["state"])):
        episodes.append({
            "images_jpeg": d["images_jpeg"][i],   # (T, 3) object bytes
            "state": d["state"][i].astype(np.float32),
            "action": d["action"][i].astype(np.float32),
        })
    return episodes, meta


def split_episodes(n, val_frac=0.15, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_val = max(1, int(round(n * val_frac)))
    return sorted(idx[n_val:].tolist()), sorted(idx[:n_val].tolist())


def compute_stats(episodes, ep_indices):
    states = np.concatenate([episodes[i]["state"] for i in ep_indices])
    actions = np.concatenate([episodes[i]["action"] for i in ep_indices])
    def stats(x):
        mean = x.mean(axis=0)
        std = np.maximum(x.std(axis=0), 1e-2)  # floor: constant dims (q5, right arm)
        return mean.astype(np.float32), std.astype(np.float32)
    s_mean, s_std = stats(states)
    a_mean, a_std = stats(actions)
    return {"state_mean": s_mean, "state_std": s_std,
            "action_mean": a_mean, "action_std": a_std}


def decode_jpeg(b):
    img = Image.open(io.BytesIO(bytes(b))).convert("RGB")
    return np.asarray(img, dtype=np.uint8)  # (H, W, 3)


# Augmentation note: geometric crop params are shared across the three
# cameras of a sample so cross-view geometry stays consistent, and the
# crop is mild (>=92% of frame) so position semantics are not taught
# wrong; brightness/contrast jitter is per-camera. Train split only.


class ACTDataset(Dataset):
    def __init__(self, episodes, ep_indices, chunk_size=30, stats=None,
                 augment=False):
        self.augment = augment
        self.episodes = episodes
        self.chunk_size = chunk_size
        self.stats = stats
        self.index = []  # (episode_pos_in_list, t)
        self.ep_list = ep_indices
        for pos, ep in enumerate(ep_indices):
            T = len(episodes[ep]["state"])
            self.index.extend((pos, t) for t in range(T))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        pos, t = self.index[i]
        ep = self.episodes[self.ep_list[pos]]
        T = len(ep["state"])

        # shared geometric params across cameras; per-camera photometric
        if self.augment:
            rng = np.random.default_rng()
            scale = rng.uniform(0.92, 1.0)          # random resized crop
            bright = rng.uniform(0.85, 1.15, size=3)
            contrast = rng.uniform(0.85, 1.15, size=3)
        imgs = []
        for cam in range(ep["images_jpeg"].shape[1]):
            pil = Image.open(io.BytesIO(bytes(ep["images_jpeg"][t, cam]))).convert("RGB")
            if self.augment:
                w, h = pil.size
                cw, ch = int(w * scale), int(h * scale)
                x0 = int(rng.integers(0, w - cw + 1)); y0 = int(rng.integers(0, h - ch + 1))
                pil = pil.crop((x0, y0, x0 + cw, y0 + ch)).resize((w, h), Image.BILINEAR)
            arr = np.asarray(pil, dtype=np.float32) / 255.0
            if self.augment:
                arr = np.clip((arr - 0.5) * contrast[cam] + 0.5, 0, 1) * bright[cam]
                arr = np.clip(arr, 0, 1)
            arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
            imgs.append(np.transpose(arr, (2, 0, 1)))  # (3,H,W)
        images = torch.from_numpy(np.stack(imgs))      # (n_cam,3,H,W)

        state = ep["state"][t].copy()
        chunk = np.repeat(ep["action"][-1:], self.chunk_size, axis=0)
        valid = min(self.chunk_size, T - t)
        chunk[:valid] = ep["action"][t:t + valid]
        mask = np.zeros(self.chunk_size, dtype=bool)
        mask[:valid] = True

        if self.stats is not None:
            state = (state - self.stats["state_mean"]) / self.stats["state_std"]
            chunk = (chunk - self.stats["action_mean"]) / self.stats["action_std"]

        return {
            "images": images,
            "state": torch.from_numpy(state.astype(np.float32)),
            "actions": torch.from_numpy(chunk.astype(np.float32)),
            "mask": torch.from_numpy(mask),
        }
