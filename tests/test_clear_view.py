import tempfile
import unittest
from pathlib import Path
import numpy as np
import rasterio
from rasterio.transform import from_origin
from clear_view import composite


class ClearView(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "clear.tif"

    def scene(self, name, qa, value, offset=0):
        folder = self.root / name
        folder.mkdir()
        for b in ("QA_PIXEL", "B4", "B3", "B2"):
            with rasterio.open(folder / f"{name}_{b}.TIF", "w", driver="GTiff",
                               width=len(qa), height=1, count=1, dtype="uint16",
                               transform=from_origin(300000+offset, 10000, 30, 30),
                               crs="EPSG:32643") as ds:
                ds.write(np.array([qa if b == "QA_PIXEL" else [value]*len(qa)], "uint16"), 1)
        return folder

    def test_priority_and_shift(self):
        target = self.scene("target", [64, 2, 4, 8, 16, 1, 192, 96], 5600)
        first = self.scene("first", [64, 8, 64, 16, 64, 64, 64], 7400, 30)
        second = self.scene("second", [64, 64, 64, 64, 8, 64, 64, 64], 10400)
        stats = composite([target, first, second], self.out)
        self.assertEqual(stats, dict(footprint=7, flagged=4, filled=3, unresolved=1))
        with rasterio.open(self.out) as ds:
            self.assertEqual(ds.read(1)[0].tolist(), [51,102,153,102,0,0,51,51])
            self.assertEqual(ds.dataset_mask()[0].tolist(), [255]*4+[0,0,255,255])
        with rasterio.open(self.root / "clear_sources.tif") as ds:
            self.assertEqual(ds.read(1)[0].tolist(), [1,2,3,2,0,0,1,1])

    def test_single(self):
        target = self.scene("target", [64, 8], 5600)
        self.assertEqual(composite([target], self.out)["unresolved"], 1)

    def test_missing_qa(self):
        with self.assertRaises(ValueError):
            composite([self.root], self.out)

    def test_cloudy_training_patch(self):
        from preprocessing.preprocess import preprocess_scene, save_patches
        for band in ("B2","B3","B4","B5","B10","B11","QA_PIXEL"):
            a = np.full((4,8), 64, "uint16")
            if band == "QA_PIXEL":
                a[0,0] = 8
            with rasterio.open(self.root / f"scene_{band}.TIF", "w", driver="GTiff",
                               width=8, height=4, count=1, dtype="uint16",
                               transform=from_origin(300000, 10000, 30, 30),
                               crs="EPSG:32643") as ds:
                ds.write(a, 1)
        cfg = dict(data=dict(patch_size=4, stride=4, max_background_pct=0.3))
        data = preprocess_scene(self.root, cfg)
        self.assertEqual(save_patches("test", *data, self.root, cfg), 1)
        self.assertTrue((self.root / "test_p_0_4.npz").exists())
