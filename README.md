# IR-RGB • Thermal transfer training

Standalone Python 3.11/3.12 project. Extract into a new directory. These commands supersede the earlier ZIP and legacy notebook commands. Use a CUDA-enabled PyTorch installation for full training if available.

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
