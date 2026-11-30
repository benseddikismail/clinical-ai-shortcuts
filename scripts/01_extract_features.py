"""Extract frozen DINOv2 ViT-B/14 image embeddings for every image and 6 test-time views.

Views (all diagnosis-preserving): identity, hflip, vflip, rot90, rot180, rot270.
Pixel-level views are passed through the encoder (never applied post-encoding).
Also records raw acquisition properties (width, height, file size) for the confound audit.

Output: data/features/dinov2_vitb14.npz with
  feats [N, V, D] float16, img_id [N], width, height, filesize
"""
import sys, time
from pathlib import Path
import numpy as np
import torch, timm
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.v2 as T

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.cda.data import load_metadata

IMG_DIR = ROOT / "data/raw/hf/all_images"
OUT = ROOT / "data/features/dinov2_vitb14.npz"
VIEWS = ["id", "hflip", "vflip", "rot90", "rot180", "rot270"]


def find_paths(ids):
    index = {p.name: p for p in IMG_DIR.rglob("*.png")}
    missing = [i for i in ids if i not in index]
    assert not missing, f"{len(missing)} images missing, e.g. {missing[:3]}"
    return [index[i] for i in ids]


class DS(Dataset):
    def __init__(self, paths):
        self.paths = paths
        self.tf = T.Compose([T.ToImage(), T.Resize(256, antialias=True), T.CenterCrop(224),
                             T.ToDtype(torch.float32, scale=True),
                             T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        im = Image.open(self.paths[i]).convert("RGB")
        w, h = im.size
        x = self.tf(im)
        views = torch.stack([x, x.flip(-1), x.flip(-2), x.rot90(1, (-2, -1)),
                             x.rot90(2, (-2, -1)), x.rot90(3, (-2, -1))])
        return views, w, h, self.paths[i].stat().st_size


def main():
    d = load_metadata()
    paths = find_paths(d["img_id"].tolist())
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True,
                              num_classes=0, img_size=224).eval().to(dev)
    dl = DataLoader(DS(paths), batch_size=16, num_workers=8)
    feats, W, H, S = [], [], [], []
    t0 = time.time()
    with torch.no_grad():
        for b, (v, w, h, s) in enumerate(dl):
            B, V = v.shape[:2]
            f = model(v.flatten(0, 1).to(dev)).float().cpu().view(B, V, -1)
            feats.append(f.half().numpy()); W += w.tolist(); H += h.tolist(); S += s.tolist()
            if b % 20 == 0:
                print(f"{(b+1)*16}/{len(paths)}  {time.time()-t0:.0f}s", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, feats=np.concatenate(feats), img_id=d["img_id"].values,
                        width=np.array(W), height=np.array(H), filesize=np.array(S), views=VIEWS)
    print("saved", OUT, np.concatenate(feats).shape)


if __name__ == "__main__":
    main()
