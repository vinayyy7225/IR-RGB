"""Run after preprocessing. Skip finished stages, resume interrupted epochs."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from thermal_transfer import Clouds, ThermalSR, enhance, UNetGenerator
from models.pix2pix.model import PatchGANDiscriminator
from models.semantic.semantic_loss import SemanticIndexLoss
from utils.dataset import LandsatDataset
from preprocessing.preprocess import load_config, PROJECT_ROOT


class CloudPairs(Dataset):
    def __init__(self, folder, clean):
        self.files = sorted(folder.glob("*.npz"))
        self.clean = clean
        self.masks = []
        positive = total = 0
        for file in self.files:
            with np.load(file) as a:
                m = a["mask"]
                positive += int(m.sum())
                total += m.size
                if .01 <= m.mean() <= .6:
                    self.masks.append(file)
        if not self.masks:
            raise ValueError(f"{folder} needs partially cloudy patches (1–60% cloud)")
        self.weight = min(10., max(1., (total-positive)/positive))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        with np.load(self.files[i]) as a:
            ir = torch.from_numpy(a["ir"]).permute(2,0,1).float()
            label = torch.from_numpy(a["mask"])[None]
        # Hold out clear pixels under a real QA shape for supervised inpainting.
        j = np.random.randint(len(self.masks)) if self.clean.is_train else i % len(self.masks)
        with np.load(self.masks[j]) as a:
            mask = torch.from_numpy(a["mask"])[None]
        return ir, label, self.clean[i % len(self.clean)]["ir_hr"], mask


def save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def train(config, device):
    opts = config["transfer"]
    root = PROJECT_ROOT / opts["directory"]
    root.mkdir(parents=True, exist_ok=True)
    data = PROJECT_ROOT / config["data"]["processed_dir"]
    clean = [LandsatDataset(data / s, i == 0) for i,s in enumerate(("train","val"))]
    if not all(len(d) for d in clean):
        raise ValueError("Need clear training and validation patches. Check the scene split and QA.")
    use_cloud = opts.get("use_cloud", True)
    cloud = [CloudPairs(data / ("cloud_"+s), d) for s,d in zip(("train","val"), clean)] if use_cloud else []
    if use_cloud:
        pos = torch.tensor(cloud[0].weight, device=device)
    else:
        print("Training SR and color only. No cloud correction.")
    semantic = SemanticIndexLoss()
    weights = config["models"]["pix2pix"]
    models = {"cloud": Clouds(), "sr": ThermalSR(), "color": UNetGenerator()}
    epochs = [opts["cloud_epochs"], config["training"]["epochs_sr"], config["training"]["epochs_pix2pix"]]
    if not use_cloud:
        del models["cloud"]
        epochs = epochs[1:]
    mode = root / "use_cloud.txt"
    if mode.exists() and mode.read_text() != str(use_cloud):
        raise ValueError("Use a separate checkpoint directory for each mode")
    mode.write_text(str(use_cloud))
    for (stage, model), end in zip(models.items(), epochs):
        best = root / (stage+".pth")
        resume = root / (stage+"_resume.pth")
        marker = root / (stage+".done")
        if marker.exists() and best.exists():
            model.load_state_dict(torch.load(best, map_location="cpu", weights_only=True))
            model.to(device).eval().requires_grad_(False)
            continue
        if stage == "sr":
            model.initialize(PROJECT_ROOT / opts["pretrained"])
        model.to(device)
        disc = PatchGANDiscriminator().to(device) if stage == "color" else None
        lr = 1e-5 if stage == "sr" else config["training"]["lr"]
        opt = torch.optim.Adam(filter(lambda p:p.requires_grad, model.parameters()), lr=lr, betas=(.5,.999))
        if disc is not None:
            dopt = torch.optim.Adam(disc.parameters(), lr=lr, betas=(.5,.999))
        start, minimum = 0, float("inf")
        if resume.exists():
            ck = torch.load(resume, map_location="cpu", weights_only=True)
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            start, minimum = ck["epoch"], ck["best"]
            if disc is not None:
                disc.load_state_dict(ck["disc"])
                dopt.load_state_dict(ck["dopt"])
            del ck
        for epoch in range(start, end):
            for training, ds in zip((True, False), cloud if stage=="cloud" else clean):
                model.train(training)
                total = 0.
                loader = DataLoader(ds, batch_size=opts["batch"], shuffle=training)
                for batch in tqdm(loader, desc=f"{stage} {epoch+1}/{end} {'train' if training else 'val'}"):
                    opt.zero_grad(set_to_none=True)
                    with torch.set_grad_enabled(training):
                        if stage == "cloud":
                            x, label, y, mask = [t.to(device) for t in batch]
                            detect = F.binary_cross_entropy_with_logits(model.detect(x), label.float(), pos_weight=pos)
                            pred, _ = model(y, mask)
                            loss = detect + 5*(pred-y).abs().sum()/(2*mask.sum().clamp_min(1))
                        else:
                            x = batch["ir_hr"].to(device)
                            if stage == "sr":
                                loss = F.l1_loss(model(batch["ir_lr"].to(device)), x)
                            else:
                                with torch.no_grad():
                                    if use_cloud:
                                        x, _ = models["cloud"](x)
                                    x = enhance(models["sr"], x)
                                y = batch["rgb"].to(device)
                                pred = model(x)
                                diff = pred-y
                                chroma = (diff-diff.mean(1, keepdim=True)).abs().mean()
                                loss = weights["lambda_l1"]*diff.abs().mean() + 30*chroma
                                if training:
                                    disc.requires_grad_(True)
                                    dopt.zero_grad(set_to_none=True)
                                    real = disc(torch.cat([x,y],1))
                                    fake = disc(torch.cat([x,pred.detach()],1))
                                    (.5*((real-.9).square().mean()+fake.square().mean())).backward()
                                    dopt.step()
                                    disc.requires_grad_(False)
                                    adv = (disc(torch.cat([x,pred],1))-1).square().mean()
                                    loss = loss + adv + weights["lambda_semantic"]*semantic(pred,y,batch["nir"].to(device))
                        if not torch.isfinite(loss):
                            raise ValueError(f"Non-finite {stage} loss")
                        if training:
                            loss.backward()
                            opt.step()
                        total += loss.item()*len(x)
                score = total/len(ds)
            print(stage, "validation loss", score)
            if score < minimum:
                minimum = score
                save(model.state_dict(), best)
            state = dict(epoch=epoch+1, model=model.state_dict(), opt=opt.state_dict(), best=minimum)
            if disc is not None:
                state.update(disc=disc.state_dict(), dopt=dopt.state_dict())
            save(state, resume)
        model.load_state_dict(torch.load(best, map_location="cpu", weights_only=True))
        model.eval().requires_grad_(False)
        marker.write_text(str(minimum))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    train(load_config(args.config), "cuda" if torch.cuda.is_available() else "cpu")
