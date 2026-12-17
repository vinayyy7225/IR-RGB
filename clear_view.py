"""Landsat 8/9 Collection 2 Level-1 clear optical mosaic."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import numpy as np
import rasterio
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling


def blocked(qa):
    # USGS QA_PIXEL bits 0..4: fill, dilated cloud, cirrus, cloud, shadow.
    return (qa & 31) != 0


def composite(folders, output):
    """First clear observation wins. Each RGB triplet comes from one date."""
    output = Path(output)
    sources = output.with_name(output.stem + "_sources.tif")
    if output.suffix.lower() not in (".tif", ".tiff"):
        raise ValueError("Choose a TIFF output")
    if output.exists() or sources.exists():
        raise FileExistsError("Choose a new output name")
    if not 1 <= len(folders) <= 254:
        raise ValueError("Provide a target and up to 253 alternate scenes")
    with ExitStack() as stack:
        scenes, tags = [], {}
        for i, folder in enumerate(folders, 1):
            files = list(Path(folder).glob("*_QA_PIXEL.TIF"))
            if len(files) != 1:
                raise ValueError(f"Expected one *_QA_PIXEL.TIF in {folder}")
            prefix = str(files[0])[:-len("_QA_PIXEL.TIF")]
            tags[f"source_{i}"] = Path(prefix).name
            bands = []
            for suffix in ("QA_PIXEL", "B4", "B3", "B2"):
                src = stack.enter_context(rasterio.open(f"{prefix}_{suffix}.TIF"))
                if not src.crs:
                    raise ValueError(f"Missing CRS in {src.name}")
                if i == 1 and not bands:
                    grid = dict(crs=src.crs, transform=src.transform,
                                width=src.width, height=src.height)
                bands.append(stack.enter_context(WarpedVRT(
                    src, **grid, resampling=Resampling.nearest,
                    src_nodata=src.nodata if src.nodata is not None else 0,
                    nodata=0)))
            scenes.append(bands)

        output.parent.mkdir(parents=True, exist_ok=True)
        profile = dict(**grid, driver="GTiff", tiled=True, compress="deflate", dtype="uint8")
        dst = stack.enter_context(rasterio.open(output, "w", **profile, count=3, photometric="RGB"))
        ids = stack.enter_context(rasterio.open(sources, "w", **profile, count=1, nodata=0))
        ids.update_tags(**tags)
        dst.update_tags(product="Multi-date optical display", **tags)
        totals = np.zeros(3, dtype=np.int64)
        for _, win in dst.block_windows(1):
            index = np.zeros((int(win.height), int(win.width)), dtype=np.uint8)
            rgb = np.zeros((3, *index.shape), dtype=np.uint8)
            for i, (qa, *visible) in enumerate(scenes, 1):
                flags = qa.read(1, window=win)
                values = np.stack([b.read(1, window=win) for b in visible])
                valid = (flags != 0) & ((flags & 1) == 0) & (values > 0).all(axis=0)
                if i == 1:
                    footprint = valid
                    gaps = footprint & blocked(flags)
                    totals[0] += footprint.sum()
                    totals[1] += gaps.sum()
                    take = valid & ~blocked(flags)
                else:
                    take = gaps & valid & ~blocked(flags)
                    gaps[take] = False
                # Fixed display stretch for L1 DN values, never per-tile.
                scaled = (values[:, take].astype("float32") - 5000) / 15000
                rgb[:, take] = np.rint(255 * np.sqrt(scaled.clip(0, 1))).astype("uint8")
                index[take] = i
                if not gaps.any():
                    break
            totals[2] += gaps.sum()
            dst.write(rgb, window=win)
            dst.write_mask(index > 0, window=win)
            ids.write(index, 1, window=win)
        area, cloudy, remaining = map(int, totals)
        return dict(footprint=area, flagged=cloudy, filled=cloudy-remaining, unresolved=remaining)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("scenes", nargs="+", help="Target first, then alternates in priority order")
    args = parser.parse_args()
    print(composite(args.scenes, args.output))
