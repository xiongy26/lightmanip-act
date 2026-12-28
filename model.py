"""ACT (Action Chunking with Transformers) model, self-contained.

Architecture (following Zhao et al. 2023 / ALOHA, simplified):
- Vision: one ResNet18 backbone SHARED by the 3 cameras (top / left_wrist /
  right_wrist). Sharing keeps parameters and memory low and works well here
  because all views come from the same simulator; a learned camera embedding
  tells the transformer which view each token came from.
  SPATIAL TOKENS (patched 2026-12-27): the backbone's layer4 feature map is
  kept as a grid of tokens (256x192 input -> 8x6 = 48 tokens per camera,
  144 total) instead of global-average-pooling each camera to ONE token.
  Pooling throws away where the apple/plate are in the image, which is the
  main thing this policy has to localize; the original ACT also feeds the
  decoder spatial feature-map tokens. A fixed 2D sinusoidal position
  embedding marks each token's grid location. No parameters were added or
  renamed, so train_act.py / policy.py / serve_policy.py are unchanged --
  but a checkpoint trained with the pooled model must be retrained, since
  the image tokens it was trained on no longer exist in this form.
- CVAE encoder (training only): encodes [state, action chunk] into a latent
  style variable z (dim 32). At inference z = 0.
- Transformer decoder: chunk_size learned queries cross-attend to
  [image tokens, state token, z token] and regress the action chunk.
"""
import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


class ACT(nn.Module):
    def __init__(self, state_dim=14, action_dim=14, chunk_size=30,
                 n_cameras=3, dim=512, n_heads=8, enc_layers=2,
                 dec_layers=4, latent_dim=32, dropout=0.1,
                 pretrained_backbone=True):
        super().__init__()
        self.chunk_size = chunk_size
        self.action_dim = action_dim
        self.latent_dim = latent_dim
        self.dim = dim

        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained_backbone else None
        backbone = resnet18(weights=weights)
        backbone.fc = nn.Identity()
        self.backbone = backbone   # layer4 map used directly, no pooling/fc
        self.img_proj = nn.Linear(512, dim)
        self.cam_embed = nn.Embedding(n_cameras, dim)
        self.state_proj = nn.Linear(state_dim, dim)
        self.latent_proj = nn.Linear(latent_dim, dim)

        # CVAE encoder over [cls, state, action_1..action_k]
        self.enc_action_proj = nn.Linear(action_dim, dim)
        self.enc_cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.enc_pos = nn.Parameter(torch.randn(1, chunk_size + 2, dim) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            dim, n_heads, dim * 4, dropout, batch_first=True, norm_first=True)
        self.cvae_encoder = nn.TransformerEncoder(enc_layer, enc_layers)
        self.mu_head = nn.Linear(dim, latent_dim)
        self.logvar_head = nn.Linear(dim, latent_dim)

        # Decoder
        self.dec_queries = nn.Parameter(torch.randn(1, chunk_size, dim) * 0.02)
        dec_layer = nn.TransformerDecoderLayer(
            dim, n_heads, dim * 4, dropout, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(dec_layer, dec_layers)
        self.action_head = nn.Linear(dim, action_dim)
        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.enc_cls, std=0.02)

    def _spatial_pos(self, h, w, device, dtype):
        """Fixed 2D sinusoidal position embedding, (h*w, dim)."""
        quarter = self.dim // 4
        freqs = torch.exp(
            torch.arange(quarter, device=device, dtype=torch.float32)
            * (-torch.log(torch.tensor(10000.0)) / quarter))
        ys = torch.arange(h, device=device, dtype=torch.float32)
        xs = torch.arange(w, device=device, dtype=torch.float32)
        if h > 1:
            ys = ys / (h - 1) * (2 * torch.pi)
        if w > 1:
            xs = xs / (w - 1) * (2 * torch.pi)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")   # (h, w)
        emb = torch.cat([
            torch.sin(yy.unsqueeze(-1) * freqs),          # (h, w, quarter)
            torch.cos(yy.unsqueeze(-1) * freqs),
            torch.sin(xx.unsqueeze(-1) * freqs),
            torch.cos(xx.unsqueeze(-1) * freqs),
        ], dim=-1)                                        # (h, w, dim)
        return emb.reshape(h * w, self.dim).to(dtype)

    def encode_images(self, images):
        """images: (B, n_cam, 3, H, W) float in [0,1], already normalized.
        Returns (B, n_cam * h * w, dim) spatial tokens, where h = H/32 and
        w = W/32 (6 and 8 for the 192x256 collection images)."""
        B, C = images.shape[:2]
        x = images.reshape(B * C, *images.shape[2:])
        bb = self.backbone
        x = bb.conv1(x)
        x = bb.bn1(x)
        x = bb.relu(x)
        x = bb.maxpool(x)
        x = bb.layer1(x)
        x = bb.layer2(x)
        x = bb.layer3(x)
        x = bb.layer4(x)                                  # (B*C, 512, h, w)
        h, w = x.shape[2], x.shape[3]
        x = x.permute(0, 2, 3, 1)                         # (B*C, h, w, 512)
        feats = self.img_proj(x).reshape(B, C, h * w, self.dim)
        feats = feats + self.cam_embed.weight.reshape(1, C, 1, self.dim)
        feats = feats + self._spatial_pos(h, w, x.device, x.dtype)
        return feats.reshape(B, C * h * w, self.dim)

    def forward(self, images, state, actions=None):
        """state: (B, state_dim) normalized. actions: (B, chunk, action_dim)
        normalized, given during training for the CVAE encoder.
        Returns (pred_actions, mu, logvar). At inference pass actions=None
        and z is fixed to 0."""
        B = state.shape[0]
        img_tokens = self.encode_images(images)
        state_token = self.state_proj(state).unsqueeze(1)

        if actions is not None:
            seq = torch.cat([
                self.enc_cls.expand(B, -1, -1),
                state_token,
                self.enc_action_proj(actions),
            ], dim=1) + self.enc_pos
            h = self.cvae_encoder(seq)[:, 0]
            mu, logvar = self.mu_head(h), self.logvar_head(h)
            std = torch.exp(0.5 * logvar)
            z = mu + std * torch.randn_like(std)
        else:
            mu = logvar = None
            z = torch.zeros(B, self.latent_dim, device=state.device,
                            dtype=state.dtype)

        memory = torch.cat([
            img_tokens, state_token,
            self.latent_proj(z).unsqueeze(1),
        ], dim=1)
        queries = self.dec_queries.expand(B, -1, -1)
        out = self.decoder(queries, memory)
        return self.action_head(out), mu, logvar
