"""Inference for the original two-band IR-RGB generator."""

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from pathlib import Path


def display_rgb(p, gain=3.0, gamma=2.2):
    # Smooth the predicted channel differences to limit color artifacts.
    l = p.mean(1, keepdim=True)
    c = F.avg_pool2d(
        F.pad((p - l)[:, :, 4:-4, 4:-4], (8, 8, 8, 8), mode="replicate"), 9, 1
    )
    light = l.clamp(0, 1).pow(1 / gamma)
    scale = gain * (light / l.clamp_min(0.04)).sqrt().clamp(max=2)
    scale = torch.minimum(scale, light / (-c.amin(1, True)).clamp_min(1e-6))
    scale = torch.minimum(scale, (1 - light) / c.amax(1, True).clamp_min(1e-6))
    return (light + scale * c).clamp(0, 1)


def png(a):
    return Image.fromarray(
        (255 * a.detach().cpu().permute(1, 2, 0).clamp(0, 1)).round().byte().numpy()
    )


@torch.inference_mode()
def predict(model, x, gain=3.0, gamma=2.2, ensemble=True):
    if (
        x.shape != (256, 256, 2)
        or not np.isfinite(x).all()
        or x.min() < 0
        or x.max() > 1
    ):
        raise ValueError("Expected normalized 256 x 256 x 2 thermal input")
    if not (0 < gamma <= 5 and 0 <= gain <= 10):
        raise ValueError("Invalid display gamma or gain")
    t = torch.as_tensor(
        x, dtype=torch.float32, device=next(model.parameters()).device
    ).permute(2, 0, 1)[None]
    # Average four spatial phases of the strided decoder. Reflect input
    # edges and count only actual predictions when reversing each shift.
    raw = (model(t) + 1) / 2
    if ensemble:
        padded = F.pad(t, (1, 0, 1, 0), mode="reflect")
        count = torch.ones_like(raw[:, :1])
        for i, j in ((1, 0), (0, 1), (1, 1)):
            shifted = padded[:, :, 1 - i : 257 - i, 1 - j : 257 - j]
            pred = (model(shifted) + 1) / 2
            raw[:, :, : 256 - i, : 256 - j] += pred[:, :, i:, j:]
            count[:, :, : 256 - i, : 256 - j] += 1
        raw = raw / count
    return raw[0].cpu(), display_rgb(raw, gain, gamma)[0].cpu()


def patches(model, paths, out, gain=3.0, gamma=2.2, ensemble=True):
    for i, path in enumerate(paths, 1):
        with np.load(path, allow_pickle=False) as z:
            x = z["ir"]
        a, b = predict(model, x, gain, gamma, ensemble)
        png(a).save(out / f"raw_{i:02}.png")
        png(b).save(out / f"color_{i:02}.png")
        print(i, path.name)
    (out / "inputs.txt").write_text("\n".join(p.name for p in paths))


def scene(model, b10, b11, out, gain=3.0, gamma=2.2, ensemble=True):
    import rasterio as rio
    from rasterio.windows import Window

    if Path(b10).resolve() == Path(b11).resolve():
        raise ValueError("Two different thermal bands are required")
    with rio.open(b10) as a, rio.open(b11) as b:
        if not a.crs or (a.shape, a.transform, a.crs) != (b.shape, b.transform, b.crs):
            raise ValueError("B10 and B11 grids must match")
        h, w = a.shape
        bands = []
        masks = []
        for src in (a, b):
            band = src.read(1).astype("float32")
            ok = (src.read_masks(1) > 0) & (band > 0) & np.isfinite(band)
            if not ok.any():
                raise ValueError("Empty thermal band")
            lo, hi = np.percentile(band[ok], [2, 98])
            if hi <= lo:
                raise ValueError("Insufficient thermal range")
            band[~ok] = lo
            bands.append(np.clip((band - lo) / (hi - lo), 0, 1))
            masks.append(ok)
        valid = masks[0] & masks[1]
        x = np.pad(np.stack(bands, 2), ((32, 224), (32, 224), (0, 0)), mode="reflect")
        opts = dict(
            driver="GTiff",
            height=h,
            width=w,
            transform=a.transform,
            crs=a.crs,
            count=3,
            dtype="uint16",
            photometric="RGB",
            compress="deflate",
        )
        with rio.open(out / "raw.tif", "w", **opts) as raw, rio.open(
            out / "color.tif", "w", **opts
        ) as color:
            for r in range(0, h, 192):
                print("row", r, "of", h)
                for c in range(0, w, 192):
                    m = valid[r : r + 192, c : c + 192]
                    dy, dx = m.shape
                    win = Window(c, r, dx, dy)
                    pair = (
                        predict(
                            model, x[r : r + 256, c : c + 256], gain, gamma, ensemble
                        )
                        if m.any()
                        else (None, None)
                    )
                    for dst, v in zip((raw, color), pair):
                        arr = (
                            np.zeros((3, dy, dx), "uint16")
                            if v is None
                            else (65535 * v[:, 32 : 32 + dy, 32 : 32 + dx])
                            .round()
                            .numpy()
                            .astype("uint16")
                        )
                        arr[:, ~m] = 0
                        dst.write(arr, window=win)
            for dst in (raw, color):
                dst.write_mask(valid)


def main():
    import argparse
    from models.pix2pix.model import UNetGenerator

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("b10", type=Path)
    parser.add_argument("b11", type=Path)
    parser.add_argument(
        "output", type=Path, help="New directory for raw and display GeoTIFFs"
    )
    parser.add_argument(
        "--weights", type=Path, default=Path("checkpoints/pix2pix_gen_best.pth")
    )
    parser.add_argument(
        "--fast", action="store_true", help="Use a single prediction per tile"
    )
    args = parser.parse_args()
    weights = torch.load(args.weights, map_location="cpu", weights_only=True)
    state = weights.get("generator", weights.get("state_dict", weights))
    model = UNetGenerator()
    model.load_state_dict(
        {k.removeprefix("module."): v for k, v in state.items()}, strict=True
    )
    model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    args.output.mkdir(parents=True, exist_ok=False)
    scene(model, args.b10, args.b11, args.output, ensemble=not args.fast)


if __name__ == "__main__":
    main()
