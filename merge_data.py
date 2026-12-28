#!/usr/bin/env python3
"""Merge act_apple_plate_v3_part01..10.npz -> act_apple_plate_v3.npz (500 eps).
Usage: python3 merge_data.py   (run in the folder with all part files)"""
import glob, json, sys
import numpy as np
KEYS = ['images_jpeg', 'state', 'action', 'timestamps', 'eef', 'apple_pos']
parts = sorted(glob.glob('act_apple_plate_v3_part*.npz'))
if len(parts) != 10:
    sys.exit(f"need 10 part files, found {len(parts)}: {parts}")
data = {k: [] for k in KEYS}; episodes = []; meta = None
for p in parts:
    d = np.load(p, allow_pickle=True)
    meta = json.loads(str(d['meta_json']))
    for k in KEYS:
        data[k].extend(list(d[k]))
    episodes.extend(meta['episodes'])
    print(p, len(d['state']), 'eps')
out = {}
for k in KEYS:
    a = np.empty(len(data[k]), dtype=object)
    for i, x in enumerate(data[k]):
        a[i] = x
    out[k] = a
meta['episodes'] = episodes
meta['n_episodes'] = len(episodes)
meta['total_frames'] = int(sum(e['n_frames'] for e in episodes))
for k in ('split_part', 'episode_range', 'seed_range'):
    meta.pop(k, None)
out['meta_json'] = np.array(json.dumps(meta))
np.savez_compressed('act_apple_plate_v3.npz', **out)
print('wrote act_apple_plate_v3.npz', len(episodes), 'eps', meta['total_frames'], 'frames')
