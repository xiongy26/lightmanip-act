"""ACT policy server for LightManip closed-loop deployment.

Run this INSIDE the training package folder (next to policy.py / model.py),
after training finishes:

    python serve_policy.py --ckpt outputs/best.pt --port 8765

Then open the LightManip page, load act_deploy.js in the browser console,
and call ACTDeploy.start(). The page POSTs {images:[b64 jpeg x3], state:[14]}
to /act at 10 Hz and receives {action:[14]} (temporal-ensembled).
POST /reset clears the ensembler between episodes. No extra deps beyond
the training package (torch, numpy, Pillow).
"""
import argparse, base64, io, json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image

from policy import ACTPolicy, TemporalEnsembler

parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", default="outputs/best.pt")
parser.add_argument("--port", type=int, default=8765)
args = parser.parse_args()

policy = ACTPolicy(args.ckpt)
ensembler = TemporalEnsembler(chunk_size=policy.chunk_size, coeff=0.01)
print(f"loaded {args.ckpt}  chunk={policy.chunk_size}  device={policy.device}")


def decode(b64):
    raw = base64.b64decode(b64.split(",", 1)[-1])
    return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))


class Handler(BaseHTTPRequestHandler):
    def _send(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self._send({})

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(n) or b"{}")
        if self.path == "/reset":
            ensembler.reset()
            return self._send({"ok": True})
        if self.path == "/act":
            images = [decode(x) for x in req["images"]]      # top, L wrist, R wrist
            state = np.asarray(req["state"], dtype=np.float32)
            chunk = policy.predict(images, state)            # (30, 14)
            action = ensembler.add_chunk_and_get_action(chunk)
            return self._send({"action": [float(x) for x in action]})
        self.send_response(404); self.end_headers()

    def log_message(self, *a):
        pass


print(f"serving on http://127.0.0.1:{args.port}  (POST /act, /reset)")
ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
