import json
import unittest
import tempfile
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
import torch

from thermal_rgb import predict, scene


class IdentityRGB(torch.nn.Module):
    """Expose alignment errors by returning the first thermal band."""

    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(2.0))

    def forward(self, x):
        return x[:, :1].expand(-1, 3, -1, -1) * self.scale - 1


class NativeRGB(unittest.TestCase):
    def test_shifts_preserve_coordinates(self):
        x = np.random.default_rng(7).random((256, 256, 2), dtype=np.float32)
        for mode in [True, False]:
            out, display = predict(IdentityRGB(), x, ensemble=mode)
            np.testing.assert_allclose(out[0].numpy(), x[:, :, 0], atol=1e-6)
            self.assertTrue(torch.isfinite(display).all())

    def test_invalid_input(self):
        for x in (np.zeros((256, 256, 1)), np.full((256, 256, 2), np.nan)):
            with self.assertRaises(ValueError):
                predict(IdentityRGB(), x)

    def test_grid_and_mask(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            a, b = root / "B10.tif", root / "B11.tif"
            x = np.arange(1, 213 * 227 + 1, dtype="uint16").reshape(213, 227)
            transform = from_origin(100, 200, 30, 30)
            for path in (a, b):
                y = x.copy()
                if path == b:
                    y[0, 0] = 0
                with rasterio.open(
                    path,
                    "w",
                    driver="GTiff",
                    height=213,
                    width=227,
                    count=1,
                    dtype="uint16",
                    crs="EPSG:32643",
                    transform=transform,
                ) as dst:
                    dst.write(y, 1)
            scene(IdentityRGB(), a, b, root)
            for name in ("raw.tif", "color.tif"):
                with rasterio.open(root / name) as src:
                    self.assertEqual(src.transform, transform)
                    self.assertEqual(src.crs.to_epsg(), 32643)
                    self.assertEqual(src.dtypes, ("uint16",) * 3)
                    self.assertEqual(src.shape, x.shape)
                    self.assertEqual(src.dataset_mask()[0, 0], 0)
                    self.assertEqual(src.dataset_mask()[0, 1], 255)
                    if name == "raw.tif":
                        lo, hi = np.percentile(x, [2, 98])
                        expected = np.clip((x - lo) / (hi - lo), 0, 1) * 65535
                        np.testing.assert_allclose(src.read(1), expected, atol=1)
            with rasterio.open(b, "r+") as dst:
                dst.transform = from_origin(200, 200, 30, 30)
            with self.assertRaises(ValueError):
                scene(IdentityRGB(), a, b, root)

    def test_notebook_sync(self):
        root = Path(__file__).resolve().parents[1]
        cells = json.loads((root / "IR_to_RGB.ipynb").read_text())["cells"]
        self.assertEqual(
            "".join(cells[3]["source"]).strip(),
            (root / "thermal_rgb.py").read_text().split("def main(")[0].strip(),
        )
        for cell in cells:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), "notebook", "exec")
