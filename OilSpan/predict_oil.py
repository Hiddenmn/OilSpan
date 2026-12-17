"""OilSpan inference from observed sections. No training data, archive, hidden planes or field IDs."""

from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import torch
from threadpoolctl import threadpool_limits
import graph
import patches
import levels
import forest
import all_pairs
import scope_net
import slab
import model
import balance

NAMES = ["Film", "Corner", "Droplet", "Column", "Cluster"]
SEEDS = (23, 67, 109)


def measured(obs, pitch, marked=False):
    a = np.asarray(obs)
    if a.ndim != 3 or len(a) < 2 or a.shape[1] != a.shape[2] or min(a.shape) < 1:
        raise ValueError(
            "Expected observed planes only, shape (m,width,width), at least two planes."
        )
    if pitch < 1 or int(pitch) != pitch:
        raise ValueError("Use the positive integer spacing in native voxels.")
    if marked:
        if not np.isin(a, np.arange(8)).all():
            raise ValueError("Use codes 0 to 2 outside oil and 3 through 7 for the five forms.")
        a = np.where(a >= 3, a, 0).astype("u1")
    else:
        if not np.isin(a, [0, 1]).all():
            raise ValueError("Use binary 0/1 masks or specify --marked.")
        a = np.where(a, 3, 0).astype("u1")
    d = graph.extract(a, int(pitch))
    ids = graph.label_slices(a)[0].astype("i") - 1
    if not marked:
        d["form"].fill(0.0)
    if len(d["ij"]):
        d["node_patch"], d["edge_patch"] = patches.getpatch(d, a)
        t = levels.level(d, levels.sdf_prob(a >= 3, int(pitch)))
        i, j = np.sort(d["ij"].astype("i8"), axis=1).T
        v = t[i * (2 * len(d["a"]) - 1 - i) // 2 + j - i - 1]
        log = scope_net.unit(v)
        # The two whole-field features are selected from the common training layout.
        d["merge"] = np.column_stack((log, log, v / 255.0, v / 255.0)).astype("f")
    return d, ids


def trained(root, key, seed, device):
    p = root / (key + "_" + str(seed) + ".pt")
    hashes = json.loads((root / "files.json").read_text())
    expected = next(t["sha256"] for t in hashes if t["file"] == p.name)
    if hashlib.sha256(p.read_bytes()).hexdigest() != expected:
        raise ValueError("Weight checksum mismatch: " + p.name)
    z = torch.load(p, map_location="cpu", weights_only=True)
    cfg = dict(z["config"], device=device)
    st = {k: v.numpy() if isinstance(v, torch.Tensor) else v for k, v in z["stats"].items()}
    if key == "link":
        if cfg["scope"] not in ("outside", "absent"):
            raise ValueError("Expected a whole-field estimator or its merge-level ablation")
        net = scope_net.build(cfg, st)
    else:
        net = slab.build(st, cfg, device)
    net.load_state_dict(z["weights"])
    for part in net.modules():
        part.full_eval = True
    return net.eval(), cfg, st


def posterior(d, risk, kind, mass, device):
    from pivot import Search

    if kind == "forms" and mass is None:
        raise ValueError("For a matrix question supply --marked.")
    independent = all(not np.any(t[:, 1:]) for t in risk)
    if independent:
        from forest_sweep import Sweep

        s = Sweep(d, risk, mass)
        j, value = s.best(kind)
    else:
        s = Search(d, risk, mass, gpu=device.startswith("cuda"))
        j, value, _ = s.scan(names=[kind], block=24, mode="sources")[kind]
    if j < 0:
        return dict(question=np.array([-1, -1]), expected_gain=0.0)
    slope = s.slope(j) if independent else s.forecast(j)[1]
    a, b = s.q.T
    after = np.stack([np.eye(len(d["a"]))] * 2)
    for y in [0, 1]:
        answer = np.clip(s.p + (y - s.p[j]) * slope, 0.0, 1.0)
        after[y, a, b] = answer
        after[y, b, a] = answer
    out = dict(
        question=s.q[j],
        link_probability=float(s.p[j]),
        expected_gain=float(value),
        pair_given_answer=after,
    )
    if mass is not None:
        out["matrix_given_answer"] = mass.T @ after @ mass
    return out


def identical_edges(b):
    """Identify exact repetitions of all ordered inputs to the pointwise link network.

    A vectorized GEMM can round two identical rows differently near the end of a
    batch. This is harmless in a smooth readout but can change a spanning tree.
    Resolve only exact input duplicates, before the stable edge sort. Never
    merge distinct descriptors based on closeness of their outputs.
    """
    e = b["e"].detach().cpu().numpy()
    unique = {}
    same = []
    for h, row in enumerate(e):
        key = row.tobytes()
        if key in unique:
            same.append((h, unique[key]))
        else:
            unique[key] = h
    if not same:
        return None
    eligible = np.unique(np.asarray(same).ravel())
    edges = b["ij"][eligible].cpu().numpy()
    v, where = np.unique(edges, return_inverse=True)
    where = where.reshape(edges.shape)
    x = b["x"][v].cpu().numpy()
    z = b["shift"][eligible].cpu().numpy()
    px = b["npix"][v].cpu().numpy() if "npix" in b else None
    py = b["epix"][eligible].cpu().numpy() if "epix" in b else None
    node = [(a.tobytes(), px[i].tobytes() if px is not None else b"") for i, a in enumerate(x)]
    first = {}
    order = np.arange(len(e))
    for j, (a, c) in enumerate(where):
        i = eligible[j]
        key = (
            node[a],
            node[c],
            e[i].tobytes(),
            z[j].tobytes(),
            py[j].tobytes() if py is not None else b"",
        )
        order[i] = first.setdefault(key, i)
    return order


class OilSpan:
    def __init__(self, weights="weights", device="auto", marked=True, seeds=SEEDS):
        if len(seeds) != 3 or len(set(seeds)) != 3:
            raise ValueError("Provide three distinct seeds")
        self.device = (
            ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else str(device)
        )
        self.marked = marked
        torch.set_float32_matmul_precision("highest")
        if self.device.startswith("cuda"):
            torch.backends.cudnn.allow_tf32 = False
        self.links = [trained(Path(weights), "link", s, self.device) for s in seeds]
        self.forms = (
            [trained(Path(weights), "form", s, self.device) for s in seeds] if marked else []
        )

    @torch.inference_mode()
    def field(self, obs, pitch):
        d, ids = measured(obs, pitch, self.marked)
        n = len(d["a"])
        z = d["pos"][:, 0]
        if not n:
            raise ValueError("No visible oil. Connectivity of an oil pair is undefined.")
        rs = []
        p = np.eye(n)
        if len(d["ij"]):
            for net, cfg, st in self.links:
                batch = scope_net.decorate([d], cfg, st, model.pack([d], st, self.device))
                _, risk, _ = net(batch)
                array = risk.cpu().numpy()
                if cfg.get("context") == "off" and cfg["depth"] == 0:
                    take = identical_edges(batch)
                    if take is not None:
                        array = array[take]
                rs.append(array)
            probs = np.mean([all_pairs.calculate(d["ij"], risk, z)[0] for risk in rs], axis=0)
            ii, jj = np.triu_indices(n, 1)
            p[ii, jj] = probs
            p[jj, ii] = probs
        else:
            rs = [np.empty((0, 5), "f") for _ in self.links]
        w = forest.area_weight(d)
        out = dict(
            pitch=int(pitch),
            island_map=ids,
            centres=d["pos"],
            area=d["a"],
            pair=p,
            weights=w,
            section_connectivity=float(w @ p @ w),
            candidate=d["ij"],
            load=np.stack(rs),
        )
        crop = None
        if self.marked:
            seen = np.rint(d["a"][:, None].astype(float) * d["form"])
            assert (seen.sum(1) == d["a"]).all()
            vectors = []
            for net, cfg, st in self.forms:
                b = slab.batch([d], st, self.device)
                amount, pi, _ = net(b)
                m = (b["prior"] * amount).reshape(n, 2, 1)
                vectors.append((m * pi.view(n, 2, 5)).sum(1).cpu().double().numpy())
            raw = np.mean(vectors, axis=0)
            interior = raw.sum(1, keepdims=True) * (
                0.75 * balance.fractions(raw) + 0.25 * balance.fractions(seen)
            )
            crop = (interior, seen)
            out.update(names=np.array(NAMES), measured_form=d["form"])
        return d, out, crop

    def predict(self, observations, pitch, match="auto", ask=None):
        """A list of fields from a single scan. Input dimensions per field are plane, y, x."""
        observations = list(observations)
        if match == "auto":
            match = "none" if len(observations) == 1 else "scan"
        if match not in ("scan", "field", "none"):
            raise ValueError(match)
        if ask not in (None, "pairs", "forms", "sum"):
            raise ValueError(ask)
        if ask == "forms" and not self.marked:
            raise ValueError("The form objective needs marked planes.")
        records = [self.field(x, pitch) for x in observations]
        if not records:
            raise ValueError("No fields supplied")
        valid = [m for d, _, m in records if len(d["a"]) >= 2]
        if self.marked and match == "scan" and valid:
            weights = balance.fit(*(np.vstack(x) for x in zip(*valid)))
        else:
            weights = None
        for d, out, crop in records:
            mass = None
            if self.marked:
                q, f = crop
                adj = balance.fit(q, f) if match == "field" else weights
                if adj is not None:
                    q = balance.apply(q, adj)
                mass = q + f
                mass /= mass.sum()
                u = mass.T @ out["pair"] @ mass
                out.update(
                    island_form_shares=mass,
                    connected_forms=u,
                    volume_connectivity=float(u.sum()),
                    multipliers=np.ones(5) if adj is None else adj,
                    matching=match,
                )
            if ask:
                if len(d["a"]) < 2 or not len(d["ij"]):
                    out.update(question=np.array([-1, -1]), expected_gain=0.0)
                else:
                    out.update(posterior(d, out["load"], ask, mass, self.device))
        return [out for _, out, _ in records]


def main(o):
    sources = sorted(o.input.glob("*.npy")) if o.input.is_dir() else [o.input]
    if not sources:
        raise ValueError("Supply a numpy .npy array or a directory of arrays from one scan.")
    net = OilSpan(o.weights, o.device, o.marked, o.seeds)
    observations = [np.load(p, allow_pickle=False) for p in sources]
    if o.skip_empty:
        select = [
            i
            for i, a in enumerate(observations)
            if not (
                a.ndim == 3
                and a.shape[0] >= 2
                and a.shape[1] == a.shape[2]
                and a.shape[1] > 0
                and (np.isin(a, [0, 1, 2]).all() if o.marked else np.all(a == 0))
            )
        ]
        for i, p in enumerate(sources):
            if i not in select:
                print(json.dumps(dict(field=p.name, status="no visible oil")), flush=True)
        observations = [observations[i] for i in select]
        sources = [sources[i] for i in select]
        if not sources:
            return
    outputs = net.predict(observations, o.pitch, o.match, o.ask)
    o.output.mkdir(exist_ok=True, parents=True)
    for path, r in zip(sources, outputs, strict=True):
        dst = o.output / (path.stem + ".npz")
        np.savez_compressed(dst, **r)
        print(
            json.dumps(
                dict(
                    field=path.name,
                    islands=len(r["area"]),
                    section_connectivity=r["section_connectivity"],
                    volume_connectivity=r.get("volume_connectivity"),
                    file=str(dst),
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--pitch", type=int, required=True)
    p.add_argument("--output", type=Path, default=Path("predictions"))
    p.add_argument("--weights", type=Path, default=Path("weights"))
    p.add_argument("--marked", action="store_true")
    p.add_argument("--seeds", type=int, nargs=3, default=SEEDS)
    p.add_argument("--device", default="auto")
    p.add_argument(
        "--skip-empty",
        action="store_true",
        help="report fields without visible oil and omit their predictions",
    )
    p.add_argument(
        "--match",
        choices=["auto", "scan", "field", "none"],
        default="auto",
        help="auto: no adjustment for one field, common form multipliers for multiple fields",
    )
    p.add_argument("--ask", choices=["pairs", "forms", "sum"])
    torch.set_num_threads(2)
    with threadpool_limits(1):
        main(p.parse_args())
