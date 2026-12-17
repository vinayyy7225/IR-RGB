# IR-RGB

Estimate visible RGB from paired Landsat 8/9 thermal bands B10 and B11. The native workflow uses the original two-channel Pix2Pix generator. No cloud removal or super-resolution is applied.

**Research preview.** Thermal measurements cannot uniquely determine visible colors. Expect uncertain hues, blurred boundaries and occasional grid artifacts. Do not treat these images as optical observations. No pretrained generator or private imagery is distributed here.

## Run on a full scene

Use Python 3.11 or 3.12 from the repository root. Create a virtual environment, activate it and run the following commands.

```sh
python -m pip install -r requirements-inference.txt
python thermal_rgb.py scene_B10.TIF scene_B11.TIF outputs/run01 --weights checkpoints/pix2pix_gen_best.pth
```

Supply two distinct, aligned Level-1 bands from the same acquisition, B10 first. Use a new output directory. Positive valid pixels in each band are independently stretched between the 2nd and 98th percentiles. Full scenes are read into memory. Use a GPU when available.

- `raw.tif` contains the RGB prediction. `color.tif` is a brighter display rendering with smoothed and amplified color differences.
- Both are losslessly compressed 16-bit RGB GeoTIFFs with the source grid, CRS and a validity mask. Keep any .msk sidecars. The higher bit depth preserves gradations and does not increase spatial detail.
- Each 256 × 256 tile contributes its central 192 × 192 pixels. Four passes offset by one pixel reduce decoder artifacts. Use `--fast` for one pass.
- For Colab, upload [IR_to_RGB.ipynb](IR_to_RGB.ipynb) and select GeoTIFF. The default Patches mode only exports 256 × 256 PNG samples. Inspect the notebook before mounting Drive.

## Get compatible weights

For the original generator, install `requirements.txt` and point `data.processed_dir` in [configs/config.yaml](configs/config.yaml) at your train and val folders. Use paired normalized 256 × 256 NPZ patches containing ir (B10/B11), rgb (B4/B3/B2) and nir (B5) in channels-last order. Split scenes before tiling. Use an empty checkpoint directory to avoid resuming a previous run.

```sh
python training/train_pix2pix.py
```

The default best generator is `checkpoints/pix2pix_gen_best.pth`. Only load trusted checkpoints. [Fine_Tune.ipynb](Fine_Tune.ipynb) can refine an existing generator. The separate thermal transfer pipeline below uses different weights.

## Quality check

On 12 sampled validation patches from one development run, single-pass RGB MAE was 0.16445 and four-pass RGB MAE was 0.16356. Chroma MAE fell from 0.00736 to 0.00629. These are exploratory results on private data, with no independent test-set claim. Errors use normalized raw predictions, excluding pixels with both IR channels zero. Chroma subtracts the mean across channels at each pixel. A lower error can still look muted.

Run `python -m unittest discover -s tests` for synthetic checks without weights. See [CONTRIBUTING.md](CONTRIBUTING.md) for quality checks and reporting guidelines.

## License status

No project license has been selected. Public visibility alone does not grant an open-source license. Third-party software, model weights and imagery retain their own terms.

---

# Optional thermal transfer experiments

This separate training path includes experimental cloud estimation. Skip it for native two-band prediction.

## 1. Prepare

Run from this directory. Edit configs/config.yaml first. Paths are relative to this project. Set data.raw_dir to the parent containing one folder per Landsat 8/9 Collection 2 Level-1 scene. Each needs matching, aligned *_B2.TIF, *_B3.TIF, *_B4.TIF, *_B5.TIF, *_B10.TIF, *_B11.TIF and *_QA_PIXEL.TIF. Use the supplied 256 patch size, stride 256 and x4 scale. Keep data.processed_dir empty for a fresh run.

    python -m pip install -r requirements.txt
    python preprocessing/preprocess.py
    python train_transfer.py

The sorted scene split reserves the last 20% for validation. Check both splits contain completely clear patches and some patches with 1–60% QA cloud/shadow. Avoid duplicate or overlapping train and validation locations. Training needs substantial disk for compressed patches, including a thermal QA cache. Reduce transfer.batch to 1 if GPU memory is tight.

## 2. Reuse weights

Real-ESRGAN x4plus downloads automatically once with SHA-256 verification. If offline, put the original file at checkpoints/RealESRGAN_x4plus.pth before training.
https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth

Only this stage starts with public weights. The 23 RRDB blocks are frozen. The adapted two-band input and output layers and other outer convolutions learn from artificially downsampled thermal data. This is an experiment. Benchmark against native thermal input before claiming improvement. The model blends 25% reconstruction with 75% native input at the original grid size.

The thermal cloud detector learns from real QA masks, including shadows. The fill network learns by hiding clear pixels behind mask shapes from the same split. It has no radar, historical imagery or actual view through opaque clouds. Large cloud interiors can be especially unreliable. This uses a custom thermal network, without DSen2-CR weights.

Pix2Pix trains from scratch on the frozen upstream predictions for clear patches. Its loss includes RGB, chroma, adversarial and normalized index terms. Validation on clear patches cannot measure real cloud recovery. Use separately held-out cloudy and clear pairs for that.

Each stage saves its lowest validation loss weights in checkpoints/thermal_v1 as cloud.pth, sr.pth and color.pth. Keep all three together. Re-run train_transfer.py to resume at the last completed epoch. Completed stages with .done markers are skipped. For different data or settings choose a fresh transfer.directory. Keep previous weights for comparison.

## 3. Predict on a new scene

    python inference/predict.py "../FILES/new_scene"
    streamlit run app.py

Use a separate prediction folder containing only matching *_B10.TIF and *_B11.TIF with CRS. Optional B2/B3/B4 are for comparison only. Outputs appear in outputs. The estimated cloud map assigns 1 to a majority of weighted tile votes for occlusion, 0 to unflagged pixels and 255 to missing data. The thermal estimate is synthesized everywhere. The separate Clear optical view checkbox uses multi-date optical observations and needs QA and visible bands.

## Verification

    python -m unittest discover -s tests
    python smoke.py

The smoke test runs one CPU epoch per stage with temporary synthetic data and checks a thermal-only export. It uses the official download cache. Test checkpoints are temporary. It does not measure satellite accuracy.

## Existing processed/train and processed/val folders

[Open the processed-data notebook in Colab](https://colab.research.google.com/github/vinayyy7225/IR-RGB/blob/feature/thermal-transfer/Train_Processed.ipynb). Skip preprocessing for existing 256×256 NPZ files containing normalized ir, rgb and nir. This mode uses transfer.use_cloud=false and a separate checkpoint folder. For local inference copy sr.pth, color.pth and use_cloud.txt together, set transfer.directory to that folder and transfer.use_cloud to false. Clouds may remain in these images. To train cloud removal later, use the raw QA workflow above with a fresh output directory.

