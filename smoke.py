import torch, numpy as np, rasterio, yaml
from pathlib import Path
from preprocessing.preprocess import preprocess_scene,save_patches,load_config
from train_transfer import train
from thermal_transfer import Pipeline
torch.manual_seed(1)
import tempfile
from inference.predict import run_inference
folder = tempfile.TemporaryDirectory()
root=Path(folder.name)
root.mkdir(exist_ok=True)
cfg=load_config()
cfg['transfer'].update(directory=str(root/'models'),pretrained=cfg['transfer']['pretrained'],batch=1,cloud_epochs=1)
cfg['training'].update(epochs_sr=1,epochs_pix2pix=1)
cfg['data'].update(processed_dir=str(root))
(root/'config.yaml').write_text(yaml.safe_dump(cfg))
for i,s in enumerate(['train','val']):
    d=root/('raw'+s)
    d.mkdir(exist_ok=True)
    for b in ['B10','B11','B2','B3','B4','B5','QA_PIXEL']:
        a=np.random.default_rng(i).integers(5000,13000,(256,512),dtype=np.uint16)
        if b=='QA_PIXEL':
            a[:]=64
            a[50:120,290:400]=8
        with rasterio.open(d/f'x_{b}.TIF','w',driver='GTiff',height=256,width=512,dtype='uint16',count=1,crs='EPSG:32643',transform=rasterio.transform.from_origin(300000,10000,30,30)) as ds: ds.write(a,1)
    assert save_patches(s,*preprocess_scene(d,cfg),root/s,cfg)==1
train(cfg,'cpu')
with torch.no_grad():
    scene = root/'new'
    scene.mkdir()
    import shutil
    for file in d.glob("*_B1*.TIF"):
        shutil.copy(file, scene)
    result = run_inference(scene, output_path=root/'rgb.tif', config=cfg)
    assert result["psnr"] is None
    for key, bands in [("cloud_mask",1), ("output_tif",3)]:
        with rasterio.open(result[key]) as ds:
            assert ds.shape == (256,512) and ds.count == bands and ds.crs.to_epsg()==32643
    print("Synthetic transfer smoke test passed")
