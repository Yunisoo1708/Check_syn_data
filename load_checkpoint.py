import sys
from pathlib import Path

import Bio.PDB  # noqa: F401  keep the installed Biopython (the old shared libs folder had a broken copy)

# NCFlow's code and the Boltz copy that matches it, both copied into this project
NCFLOW = Path(__file__).parent / "ncflow_pipeline"
sys.path[:0] = [str(NCFLOW / "libs"), str(NCFLOW / "ncflow")]

import torch
from easydict import EasyDict
from model.af3 import AF3Transformer
from utils.ema import ExponentialMovingAverage

WEIGHTS = Path(__file__).parent / "checkpoints" / "weights"

device = 'cuda' if torch.cuda.is_available() else 'cpu'

def load_ncflow(name="base", device="cpu"):
    """name: 'base', 'plinder', 'pubchem' or 'conf'."""
    # weights_only=True stays on; EasyDict is the one extra type we allow
    with torch.serialization.safe_globals([EasyDict]):
        ckpt = torch.load(WEIGHTS / f"{name}.pth", map_location='cpu', weights_only=True)
    #In each ".pth": Contains "config", "state_dict", "ema", "optimizer". Important: "state_dict" (dictionary) (ex: 'weigth': tensor) contains parameter. Btw this is only applicable for torch saved module. (.pth can holds other python object)
    model = AF3Transformer(**ckpt["config"]["model"]) # Trick ** turns each keys inside a dict into an argument. AF3Transformer(**settings) = AF3Transformer(s_in=19, z_in=6, s_dim=128, z_dim=64)
    state = {k.removeprefix("module."): v for k, v in ckpt["state_dict"].items()}
    model.load_state_dict(state)

    # NCFlow predicts with the averaged (EMA) weights; conf.pth has none
    if "ema" in ckpt:
        ema = ExponentialMovingAverage(model.parameters(), decay=ckpt["ema"]["decay"])
        ema.load_state_dict(ckpt["ema"])
        ema.copy_to(model.parameters())

    return model.to(device).eval(), ckpt["config"] #'config' contains the setting for the whole training process. ckpt = {
   # 'config': {
   #     'data':  {...},                      # dataset settings
   #     'train': {'ema': 0.999, ...},        # training settings
  #      'model': {'s_in': 19, 'z_in': 6, ...},   # network settings
    #},
   # 'state_dict': {...},
   # ...}


if __name__ == "__main__":
    model, config = load_ncflow("base")
    print("Loaded base:", sum(p.numel() for p in model.parameters()), "parameters")

    # Dummy forward pass: 1 molecule, 20 atoms
    B, N = 1, 20
    s = torch.zeros(B, N, 19)
    x = torch.randn(B, N, 3)
    z = torch.zeros(B, N, N, 6)
    mask = torch.ones(B, N)
    with torch.no_grad():
        out = model(s, x, z, mask)
    print("Output shape:", tuple(out.shape), "all finite:", torch.isfinite(out).all().item())
