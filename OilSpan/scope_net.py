"""Estimate a partition law with local and global bottleneck evidence.
The gate of the marked readout is trained separately on the incident slabs.
"""

import numpy as np
import torch
from graph_context import NodeContext


def unit(x):
    x = np.asarray(x, float)
    return 0.55 * np.log((x + 0.5) / (255.5 - x))


class NoHead(torch.nn.Module):
    def forward(self, v):
        return v.new_zeros((v.shape[0], 5))


def build(cfg, st):
    ne = len(st["en"]) + (len(st["cut"][0]) if st["cut"] else 0) + cfg["features"]
    m = NodeContext(
        len(st["xn"]),
        ne,
        h=cfg["hidden"],
        depth=cfg["depth"],
        encoder="gatshare",
        node_skip=1,
        form=cfg["form"],
        vision=cfg["vision"],
        skip=0,
        prior=1,
        combine=cfg["law"],
    )
    if cfg["form"] == "none":
        m.fhead = NoHead()
        del m.fmix
    return m.to(cfg["device"])


def decorate(ds, cfg, st, b):
    evidence = torch.as_tensor(np.concatenate([d["merge"] for d in ds]), device=cfg["device"])
    mu = torch.as_tensor(st["mean"], device=evidence.device)
    sd = torch.as_tensor(st["scale"], device=evidence.device)
    x = ((evidence - mu) / sd).clamp(-4.0, 4.0)
    if cfg["scope"] == "inside":
        x = x[:, [0, 0, 2, 2]]
    elif cfg["scope"] == "outside":
        x = x[:, [1, 1, 3, 3]]
    elif cfg["scope"] == "absent":
        x = x * 0.0
    elif cfg["scope"] != "both":
        raise ValueError(cfg["scope"])
    if cfg["features"] == 2:
        assert cfg["scope"] in ("outside", "absent")
        x = x[:, [1, 3]]
    b["e"] = torch.cat((b["e"], x), 1)
    col = int(cfg["scope"] == "outside")
    if cfg["scope"] != "absent":
        if cfg["anchor"] == "both":
            b["shift"] = 0.5 * (b["shift"] + evidence[:, col])
        elif cfg["anchor"] == "mesh":
            b["shift"] = evidence[:, col]
        elif cfg["anchor"] == "none":
            b["shift"] = b["shift"] * 0.0
        else:
            raise ValueError(cfg["anchor"])
    if cfg.get("context") == "off":
        # A depth-zero model keeps the pointwise residual but receives no neighbours.
        assert cfg["depth"] == 0
    return b
