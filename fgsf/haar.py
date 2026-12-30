import torch
import torch.nn as nn
import torch.nn.functional as F


class HaarDWT2D(nn.Module):
    """Fixed 2-level 2-D Haar wavelet transform via grouped convolution."""

    def __init__(self):
        super().__init__()
        s = 0.5  # 1/sqrt(2) * 1/sqrt(2) = 0.5 per 2-D filter
        haar = torch.tensor([
            [[s,  s], [ s,  s]],   # LL
            [[s,  s], [-s, -s]],   # LH  (horizontal detail = H)
            [[s, -s], [ s, -s]],   # HL  (vertical detail   = V)
            [[s, -s], [-s,  s]],   # HH  (diagonal detail   = D)
        ], dtype=torch.float32)
        self.register_buffer('kern', haar.unsqueeze(1))  # (4,1,2,2)

    def _dwt(self, x):
        B, C, H, W = x.shape
        if H % 2:
            x = F.pad(x, (0, 0, 0, 1), mode='reflect')
        if W % 2:
            x = F.pad(x, (0, 1, 0, 0), mode='reflect')
        w = self.kern.repeat(C, 1, 1, 1)                 # (4C,1,2,2)
        out = F.conv2d(x, w, stride=2, groups=C)          # (B,4C,H/2,W/2)
        out = out.view(B, C, 4, out.shape[2], out.shape[3])
        return out[:, :, 0], out[:, :, 1], out[:, :, 2], out[:, :, 3]

    def forward(self, x):
        """Return dict: L2, H1/V1/D1 (stage-1 high), H2/V2/D2 (stage-2 high)."""
        L1, H1, V1, D1 = self._dwt(x)
        L2, H2, V2, D2 = self._dwt(L1)
        return dict(L2=L2, H1=H1, V1=V1, D1=D1, H2=H2, V2=V2, D2=D2)
