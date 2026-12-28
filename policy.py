"""Inference interface for a trained ACT checkpoint.

Usage:
    from policy import ACTPolicy, TemporalEnsembler
    policy = ACTPolicy("outputs/best.pt")          # auto CUDA/CPU
    chunk = policy.predict(images, state)          # (chunk_size, 14) raw units
    # images: list of 3 HxWx3 uint8 RGB arrays [top, left_wrist, right_wrist]
    # state:  (14,) float, raw units (q radians, grip in [0,1])

For closed-loop control at 10 Hz, query every step and blend overlapping
chunks with TemporalEnsembler (ACT paper's temporal ensembling).
"""
import numpy as np
import torch

from dataset import IMAGENET_MEAN, IMAGENET_STD
from model import ACT


class ACTPolicy:
    def __init__(self, checkpoint_path, device=None):
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = torch.load(checkpoint_path, map_location=self.device,
                          weights_only=False)
        self.args = ckpt["args"]
        self.stats = {k: np.asarray(v, dtype=np.float32)
                      for k, v in ckpt["stats"].items()}
        self.meta = ckpt.get("meta", {})
        self.chunk_size = self.args.get("chunk_size", 30)
        self.model = ACT(chunk_size=self.chunk_size,
                         pretrained_backbone=False).to(self.device)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()

    @torch.no_grad()
    def predict(self, images, state):
        """images: list of (H,W,3) uint8 RGB. state: (14,) raw.
        Returns (chunk_size, 14) absolute joint targets in raw units."""
        imgs = []
        for arr in images:
            a = np.asarray(arr, dtype=np.float32) / 255.0
            a = (a - IMAGENET_MEAN) / IMAGENET_STD
            imgs.append(np.transpose(a, (2, 0, 1)))
        x = torch.from_numpy(np.stack(imgs)).unsqueeze(0).to(self.device)
        s = (np.asarray(state, dtype=np.float32) - self.stats["state_mean"]) \
            / self.stats["state_std"]
        s = torch.from_numpy(s).unsqueeze(0).to(self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16,
                            enabled=self.device.type == "cuda"):
            pred, _, _ = self.model(x, s, actions=None)
        chunk = pred[0].float().cpu().numpy()
        return chunk * self.stats["action_std"] + self.stats["action_mean"]


class TemporalEnsembler:
    """Blend overlapping action chunks: at each step, average all chunk
    predictions that cover 'now' with exponential weights exp(-m * age),
    where age 0 = oldest prediction (ACT paper convention)."""

    def __init__(self, chunk_size=30, action_dim=14, coeff=0.01):
        self.chunk_size = chunk_size
        self.action_dim = action_dim
        self.coeff = coeff
        self.chunks = []  # list of (start_step, chunk array)
        self.step = 0

    def reset(self):
        self.chunks = []
        self.step = 0

    def add_chunk_and_get_action(self, chunk):
        """Call once per control step with the newest predicted chunk.
        Returns the blended action for the current step."""
        self.chunks.append((self.step, np.asarray(chunk, dtype=np.float64)))
        self.chunks = [(s, c) for s, c in self.chunks
                       if self.step - s < self.chunk_size]
        preds, weights = [], []
        for age, (start, c) in enumerate(self.chunks):
            offset = self.step - start
            preds.append(c[offset])
            weights.append(np.exp(-self.coeff * age))
        weights = np.array(weights)
        weights /= weights.sum()
        action = np.tensordot(weights, np.stack(preds), axes=1)
        self.step += 1
        return action.astype(np.float32)
