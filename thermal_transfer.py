"""Transfer x4plus features and train a Landsat-specific pipeline."""
import hashlib
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from models.realesrgan.model import RRDB
from models.pix2pix.model import UNetGenerator

URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
SHA = "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1"


class ThermalSR(nn.Module):
    """x4plus topology. Existing RRDB blocks have equivalent operations."""
    def __init__(self):
        super().__init__()
        self.conv_first = nn.Conv2d(2, 64, 3, padding=1)
        self.body = nn.Sequential(*(RRDB(64, 32) for _ in range(23)))
        for name in ("conv_body", "conv_up1", "conv_up2", "conv_hr"):
            setattr(self, name, nn.Conv2d(64, 64, 3, padding=1))
        self.conv_last = nn.Conv2d(64, 2, 3, padding=1)

    def forward(self, x):
        x = self.conv_first(x)
        x = x + self.conv_body(self.body(x))
        for layer in (self.conv_up1, self.conv_up2):
            x = F.leaky_relu(layer(F.interpolate(x, scale_factor=2, mode="nearest")), .2)
        return self.conv_last(F.leaky_relu(self.conv_hr(x), .2))

    def initialize(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            torch.hub.download_url_to_file(URL, str(path), hash_prefix=SHA)
        if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
            raise ValueError("Wrong or incomplete RealESRGAN_x4plus.pth")
        raw = torch.load(path, map_location="cpu", weights_only=True)["params_ema"]
        state = {k.replace(".rdb", ".RDB"): v for k, v in raw.items()}
        # Start as replicated mean thermal input. Fine-tune both ends separately.
        w = state["conv_first.weight"]
        state["conv_first.weight"] = w.sum(1, keepdim=True).repeat(1, 2, 1, 1) / 2
        for key in ("conv_last.weight", "conv_last.bias"):
            state[key] = torch.stack([state[key].mean(0)] * 2)
        self.load_state_dict(state, strict=True)
        self.body.requires_grad_(False)


class Clouds(nn.Module):
    """Thermal segmentation plus mask-conditioned contextual reconstruction."""
    def __init__(self):
        super().__init__()
        def context(inputs, outputs):
            layers = [nn.Conv2d(inputs, 24, 3, padding=1), nn.ReLU()]
            for d in (2, 4, 8, 16, 8, 4, 2, 1):
                layers.extend([nn.Conv2d(24, 24, 3, padding=d, dilation=d), nn.ReLU()])
            return nn.Sequential(*layers, nn.Conv2d(24, outputs, 1))
        self.detect = context(2, 1)
        self.fill = context(3, 2)

    def forward(self, x, mask=None):
        if mask is None:
            mask = self.detect(x).sigmoid() >= .5
        hidden = x.masked_fill(mask, 0)
        estimate = self.fill(torch.cat([hidden, mask.float()], 1)).sigmoid()
        return torch.where(mask, estimate, x), mask


def enhance(sr, x):
    # Match utils.dataset's artificial degradation. Retain native details.
    low = F.interpolate(x, scale_factor=.25, mode="bilinear", align_corners=False)
    return torch.lerp(x, sr(low).clamp(0, 1), .25)


class Pipeline(nn.Module):
    def __init__(self, directory, use_cloud=True):
        super().__init__()
        mode = Path(directory) / "use_cloud.txt"
        if mode.exists() and mode.read_text() != str(use_cloud):
            raise ValueError("Checkpoint mode differs from transfer.use_cloud")
        self.cloud = Clouds() if use_cloud else None
        self.sr = ThermalSR()
        self.color = UNetGenerator()
        for name in self._modules:
            weights = torch.load(Path(directory) / (name + ".pth"), map_location="cpu", weights_only=True)
            getattr(self, name).load_state_dict(weights)
        self.eval()

    def forward(self, x, return_mask=False):
        clear, mask = self.cloud(x) if self.cloud is not None else (x, None)
        rgb = self.color(enhance(self.sr, clear))
        return (rgb, mask) if return_mask else rgb
