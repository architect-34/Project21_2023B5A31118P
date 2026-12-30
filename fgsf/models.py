"""FGSF-Net: Forgery-Aware Guided Spatial-Frequency Feature Fusion.

Variants via --ablation: full | spatial_only | freq_only | no_fam
Flags: --freq_bands, --hf_unshuffle, --sym, --mask_sup, --grad_checkpoint
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

from .haar import HaarDWT2D

# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class SPP(nn.Module):
    """Spatial Pyramid Pooling: max-pool at kernel sizes 5, 9, 13 (stride 1)."""
    def __init__(self, c):
        super().__init__()
        self.pools = nn.ModuleList([nn.MaxPool2d(k, 1, k // 2) for k in (5, 9, 13)])
        self.fuse = nn.Sequential(nn.Conv2d(c * 4, c, 1), nn.BatchNorm2d(c), nn.ReLU(True))

    def forward(self, x):
        return self.fuse(torch.cat([x] + [p(x) for p in self.pools], 1))


class LocalModule(nn.Module):
    """3x3 conv  + SPP + residual."""
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.BatchNorm2d(c), nn.ReLU(True))
        self.spp = SPP(c)

    def forward(self, x):
        return self.spp(self.conv(x)) + x


class SEBlock(nn.Module):
    def __init__(self, c, r=16):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(c, c // r), nn.ReLU(True), nn.Linear(c // r, c), nn.Sigmoid())

    def forward(self, x):
        s = x.mean(dim=[2, 3])
        return x * self.fc(s).unsqueeze(-1).unsqueeze(-1)


class StripConv(nn.Module):
    """Multi-scale strip convolutions (k×1 then 1×k, depthwise) at scales 7/11/21."""
    def __init__(self, c_in, c_out, ks=(7, 11, 21)):
        super().__init__()
        self.strips = nn.ModuleList()
        for k in ks:
            self.strips.append(nn.Sequential(
                nn.Conv2d(c_in, c_in, (k, 1), padding=(k // 2, 0), groups=c_in),
                nn.Conv2d(c_in, c_in, (1, k), padding=(0, k // 2), groups=c_in),
                nn.BatchNorm2d(c_in), nn.ReLU(True),
            ))
        self.proj = nn.Conv2d(c_in * len(ks), c_out, 1)

    def forward(self, x):
        return self.proj(torch.cat([s(x) for s in self.strips], 1))


# ---------------------------------------------------------------------------
# Branches
# ---------------------------------------------------------------------------

class SpatialBranch(nn.Module):
    """Swin-T (stage 3, 14x14, 384-ch) + local module."""
    FEAT_DIM = 384

    def __init__(self, pretrained=True, grad_ckpt=False):
        super().__init__()
        self.swin = timm.create_model(
            'swin_tiny_patch4_window7_224', pretrained=pretrained,
            features_only=True, out_indices=(2,),
        )
        if grad_ckpt:
            self.swin.set_grad_checkpointing(True)
        self.local_mod = LocalModule(self.FEAT_DIM)

    def forward(self, x):
        feats = self.swin(x)[0]            # (B, 384, 14, 14) or (B,14,14,384)
        if feats.shape[1] != self.FEAT_DIM:
            feats = feats.permute(0, 3, 1, 2).contiguous()
        return self.local_mod(feats)


class FrequencyBranch(nn.Module):
    """Small CNN on Haar wavelet bands: 56x56 -> 14x14, out_dim channels."""
    def __init__(self, in_ch, out_dim=384):
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm2d(in_ch),
            nn.Conv2d(in_ch, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(True),  # 56->28
            nn.Conv2d(128, 256, 3, stride=2, padding=1), nn.BatchNorm2d(256), nn.ReLU(True),  # 28->14
            nn.Conv2d(256, out_dim, 3, padding=1), nn.BatchNorm2d(out_dim), nn.ReLU(True),
        )

    def forward(self, x):
        return self.net(x)


class FAMDecoder(nn.Module):
    """FPN-style decoder: res2/3/4 -> saliency at 56x56."""
    def __init__(self):
        super().__init__()
        self.lat4 = nn.Conv2d(1024, 256, 1)
        self.lat3 = nn.Conv2d(512, 256, 1)
        self.lat2 = nn.Conv2d(256, 256, 1)
        self.m3 = nn.Sequential(nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(True))
        self.m2 = nn.Sequential(nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(True))
        self.head = nn.Sequential(nn.Conv2d(256, 64, 3, padding=1), nn.ReLU(True), nn.Conv2d(64, 1, 1))

    def forward(self, f2, f3, f4):
        p4 = self.lat4(f4)
        p3 = self.m3(self.lat3(f3) + F.interpolate(p4, size=f3.shape[2:], mode='bilinear', align_corners=False))
        p2 = self.m2(self.lat2(f2) + F.interpolate(p3, size=f2.shape[2:], mode='bilinear', align_corners=False))
        return torch.sigmoid(self.head(p2))


class FAM(nn.Module):
    """Forgery-Aware Module: ResNet-50 -> FPN decoder -> saliency M."""
    def __init__(self, pretrained=True, grad_ckpt=False):
        super().__init__()
        self.backbone = timm.create_model(
            'resnet50', pretrained=pretrained,
            features_only=True, out_indices=(1, 2, 3),
        )
        if grad_ckpt:
            self.backbone.set_grad_checkpointing(True)
        self.decoder = FAMDecoder()

    def forward(self, x):
        f2, f3, f4 = self.backbone(x)
        return self.decoder(f2, f3, f4)      # (B, 1, 56, 56)


# ---------------------------------------------------------------------------
# Fusion
# ---------------------------------------------------------------------------

class BidirectionalCrossAttention(nn.Module):
    def __init__(self, dim, heads=8):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim ** -0.5
        self.q_s = StripConv(dim, dim)
        self.k_s = StripConv(dim, dim)
        self.v_s = StripConv(dim, dim)
        self.q_f = StripConv(dim, dim)
        self.k_f = StripConv(dim, dim)
        self.v_f = StripConv(dim, dim)
        self.proj = nn.Conv2d(dim * 2, dim, 1)

    def _attn(self, q, k, v):
        B, C, H, W = q.shape
        N = H * W
        q = q.reshape(B, self.heads, self.head_dim, N).permute(0, 1, 3, 2)
        k = k.reshape(B, self.heads, self.head_dim, N).permute(0, 1, 3, 2)
        v = v.reshape(B, self.heads, self.head_dim, N).permute(0, 1, 3, 2)
        a = (q @ k.transpose(-2, -1)) * self.scale
        out = (a.softmax(-1) @ v).permute(0, 1, 3, 2).reshape(B, C, H, W)
        return out

    def forward(self, fs, ff):
        s2f = self._attn(self.q_s(fs), self.k_f(ff), self.v_f(ff))
        f2s = self._attn(self.q_f(ff), self.k_s(fs), self.v_s(fs))
        return self.proj(torch.cat([s2f, f2s], 1))


class GuidedFusion(nn.Module):
    """M-guided cross-attention -> SE -> spatial gate -> GAP -> FC."""
    def __init__(self, dim=384, num_classes=2, heads=8):
        super().__init__()
        self.cross_attn = BidirectionalCrossAttention(dim, heads)
        self.se = SEBlock(dim)
        self.gate = nn.Sequential(nn.Conv2d(dim, 1, 3, padding=1), nn.Sigmoid())
        self.fc = nn.Linear(dim, num_classes)

    def forward(self, fs, ff, M):
        M = F.interpolate(M, size=fs.shape[2:], mode='bilinear', align_corners=False)
        fused = self.cross_attn(M * fs, (1 - M) * ff)
        fused = self.se(fused) * self.gate(fused)
        return self.fc(fused.mean(dim=[2, 3]))


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------

def _freq_in_channels(freq_bands, hf_unshuffle):
    s1 = 36 if hf_unshuffle else 9   # 3 bands * 3ch [*4 for unshuffle]
    s2 = 9                             # 3 bands * 3ch
    if freq_bands == 'high+low':
        return s1 + s2 + 3
    if freq_bands == 'high':
        return s1 + s2
    if freq_bands == 'low':
        return 3
    if freq_bands == 'stage1_high':
        return s1
    raise ValueError(freq_bands)


class FGSFNet(nn.Module):
    def __init__(self, num_classes=2, freq_bands='high+low', hf_unshuffle=False,
                 sym_mode='paper', mask_sup=0.0, mode='full', grad_ckpt=False,
                 sym_weight=0.1):
        super().__init__()
        self.mode = mode
        self.sym_mode = sym_mode
        self.freq_bands = freq_bands
        self.hf_unshuffle = hf_unshuffle
        self.mask_sup = mask_sup
        self.sym_weight = sym_weight
        D = SpatialBranch.FEAT_DIM           # 384

        self.haar = HaarDWT2D()

        if mode in ('full', 'spatial_only', 'no_fam'):
            self.spatial = SpatialBranch(pretrained=True, grad_ckpt=grad_ckpt)
        if mode in ('full', 'freq_only', 'no_fam'):
            self.freq = FrequencyBranch(_freq_in_channels(freq_bands, hf_unshuffle), D)
        if mode == 'full':
            self.fam = FAM(pretrained=True, grad_ckpt=grad_ckpt)
            self.fusion = GuidedFusion(D, num_classes)
        elif mode == 'no_fam':
            self.fuse_proj = nn.Sequential(nn.Conv2d(D * 2, D, 1), nn.BatchNorm2d(D), nn.ReLU(True))
            self.head = nn.Linear(D, num_classes)
        else:
            self.head = nn.Linear(D, num_classes)

    # ---- frequency input construction ----
    def _freq_input(self, x):
        b = self.haar(x)
        if self.freq_bands == 'low':
            return b['L2']
        s1 = torch.cat([b['H1'], b['V1'], b['D1']], 1)      # (B,9,H/2,W/2)
        s2 = torch.cat([b['H2'], b['V2'], b['D2']], 1)      # (B,9,H/4,W/4)
        tgt = s2.shape[2:]
        if self.freq_bands == 'stage1_high':
            if self.hf_unshuffle:
                return F.pixel_unshuffle(s1, 2)
            return F.interpolate(s1, tgt, mode='bilinear', align_corners=False)
        if self.hf_unshuffle:
            s1 = F.pixel_unshuffle(s1, 2)
        else:
            s1 = F.interpolate(s1, tgt, mode='bilinear', align_corners=False)
        parts = [s1, s2]
        if self.freq_bands == 'high+low':
            parts.append(b['L2'])
        return torch.cat(parts, 1)

    # ---- symmetry loss ----
    def _sym_loss(self, fs, x, labels):
        if self.sym_mode == 'off':
            return torch.zeros(1, device=x.device)
        if self.sym_mode == 'paper':
            fs_flip = self.spatial(torch.flip(x, [-1]))
            return F.l1_loss(fs, torch.flip(fs_flip, [-1])) * self.sym_weight
        if self.sym_mode == 'bilateral':
            if labels is None:
                return torch.zeros(1, device=x.device)
            m = labels == 0
            if m.sum() == 0:
                return torch.zeros(1, device=x.device)
            fr = fs[m]
            return F.l1_loss(fr, torch.flip(fr, [-1])) * 0.1
        return torch.zeros(1, device=x.device)

    # ---- forward ----
    def forward(self, x, labels=None, masks=None):
        """Returns (logits, aux_losses_dict)."""
        aux = {}

        # -- spatial --
        fs = self.spatial(x) if hasattr(self, 'spatial') else None

        # -- frequency --
        ff = self.freq(self._freq_input(x)) if hasattr(self, 'freq') else None

        # -- symmetry --
        if fs is not None:
            aux['sym'] = self._sym_loss(fs, x, labels)

        # -- FAM --
        if self.mode == 'full':
            M = self.fam(x)
            if masks is not None and self.mask_sup > 0:
                Mt = F.interpolate(M, masks.shape[2:], mode='bilinear', align_corners=False)
                aux['mask'] = F.binary_cross_entropy(Mt, masks.float()) * self.mask_sup

        # -- classify --
        if self.mode == 'spatial_only':
            logits = self.head(fs.mean([2, 3]))
        elif self.mode == 'freq_only':
            logits = self.head(ff.mean([2, 3]))
        elif self.mode == 'no_fam':
            logits = self.head(self.fuse_proj(torch.cat([fs, ff], 1)).mean([2, 3]))
        else:  # full
            logits = self.fusion(fs, ff, M)

        return logits, aux
