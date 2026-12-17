"""Check the numerical cells of the anonymous manuscript against independent field summaries."""

from pathlib import Path
import json, re, sys
from collections import defaultdict
import pandas as pd
import numpy as np

if not __debug__:
    raise RuntimeError("Run without the -O flag so assertions are enabled.")
if len(sys.argv) != 2:
    raise SystemExit("Usage: python verify_tables.py OUTPUT_DIRECTORY_FROM_SUMMARIZE")
D = Path(__file__).resolve().parent
REP = Path(sys.argv[1])
T = D / "paper_values/tables"


def read(x):
    return pd.read_csv(REP / (x + ".csv"))


def base(x):
    return pd.read_csv(D / "benchmark" / (x + ".csv"))


def obs(x):
    a = pd.read_csv(D / "observations" / (x + ".csv"))
    if "field" in a and x not in ["census"]:
        a = a.merge(loc[["part", "field", "rock", "region"]], on=["part", "field"], validate="m:1")
    return a


loc = base("locations")
stack = ["P", "B1", "K"]
folds = ["P", "HP", "HB", "HK"]
reg = ["centre", "rim", "held", "corners"]
regtitles = ["Centre", "Outer", "Omission", "Corners"]
keys = ["part", "field"]
bc = ["trees", "unet", "maximin", "resunet"]
q = read("paired").fillna({"condition": ""})


def pair(f, g, c, v=2, cond=""):
    t = q[
        (q.family == f)
        & (q.region == g)
        & (q.control == c)
        & (q.length == v)
        & (q.condition == cond)
    ]
    assert len(t) == 1, (f, g, c, v, cond, len(t))
    return t.iloc[0]


def ci(row):
    return (row.low, row.high)


def wins(row):
    return f"{row.wins}/{row.blocks}"


errors = []
N = defaultdict(int)


def lines(n):
    name = "compact_" + n if n not in ["spacing", "noise", "paired_maps"] else n
    s = (T / (name + ".tex")).read_text(encoding="utf8")
    rows = [
        [
            x.strip().replace("$-$", "-").replace("$", "").replace("\\%", "%")
            for x in row[:-2].split("&")
        ]
        for row in s.splitlines()
        if "&" in row and row.strip().endswith("\\\\")
    ]
    return rows


def vals(n, rows):
    raw = lines(n)
    if len(raw) != len(rows):
        errors.append(f"{n} row count {len(raw)} != {len(rows)}")
    for i, (a, b) in enumerate(zip(raw, rows)):
        assert len(a) >= len(b), (n, i, a, b)
        for j, (s, x) in enumerate(zip(a[-len(b) :], b, strict=True)):
            if x is None:
                if s not in {"", "--"}:
                    errors.append((n, i, j, s, x))
                continue
            if isinstance(x, str):
                if s != x:
                    errors.append((n, i, j, s, x))
                N[n] += 1
                continue
            if isinstance(x, (list, tuple)):
                s = s.lstrip("[").rstrip("]").split(", ")
                assert len(s) == len(x), (n, s, x)
            else:
                s, x = [s], [x]
            for h, z in zip(s, x, strict=True):
                N[n] += 1
                if h.startswith("<"):
                    if not float(z) < float(h[1:]):
                        errors.append((n, i, j, h, z))
                    continue
                try:
                    target = float(h.replace(",", ""))
                except ValueError:
                    errors.append((n, i, j, h, z))
                    continue
                tol = 0.50000001 * 10 ** (-len(h.split(".")[1])) + 1.0e-12 if "." in h else 1.0e-10
                if not np.isfinite(z) or abs(target - z) > tol:
                    errors.append((n, i, j, h, float(z)))


# Primary tables
census = read("census")
vals("fields", [[r.depths, r.eligible, r.n, r.n_pairs, r.p_pairs] for r in census.itertuples()])
main = []
for g in reg:
    for i, c in enumerate(bc):
        b = pair("main", g, c)
        main.append(
            [
                b.other,
                b.ours if not i else None,
                b.effect,
                ci(b),
                wins(b),
                b.adjusted,
                pair("main", g, c, 3).adjusted,
            ]
        )
vals("main", main)

rock_compare = []
for family, region, control, model_name, loc_label in [
    ("extensions", "held", "gat", "GATv2", "Centre"),
    ("extensions", "held", "gps", "GPS", ""),
    ("main", "held", "resunet", "Residual", ""),
    ("extensions", "held", "mixture", "Mixture", ""),
    ("new_seeds", "held", "resunet", "Residual, refit", ""),
    ("new_seeds", "held", "mixture", "Mixture, refit", ""),
    ("windows", "rim", "resenc", "Residual", "Outer"),
    ("windows", "rim", "mixture", "Mixture", ""),
]:
    r = pair(family, region, control)
    rock_compare.append(
        [loc_label, model_name, r.ours, r.other, *r[stack], 100 * r.fraction, r.adjusted]
    )
tail = obs("windows").query("test=='end'")
assert len(tail) == 190
end = tail.groupby("rock")[["C", "resenc", "mixture"]].mean().loc[stack]
for key, label in [("resenc", "Residual"), ("mixture", "Mixture")]:
    m0 = end.C.mean()
    m1 = end[key].mean()
    rock_compare.append(
        [
            "End" if key == "resenc" else "",
            label,
            m0,
            m1,
            *(end[key] - end.C),
            100 * (1 - m0 / m1),
            None,
        ]
    )
vals("transfer_rocks", rock_compare)


def scores(group, names):
    lines = []
    for c in names:
        a = []
        for g in reg[:2]:
            b = pair(group, g, c)
            a.extend([b.other, b.effect, b.adjusted])
        lines.append(a)
    return lines


variants = ["no_crops", "island_only", "contact_only", "no_level", "local", "direct"]
alternatives = ["observed", "no_messages", "self", "no_forms", "no_measured_share", "no_match"]
captions = {
    "no_crops": "Neither crop",
    "island_only": "No contact crop",
    "contact_only": "No island crop",
    "no_level": "No merge level",
    "local": "Local loss only",
    "direct": "Direct edges only",
    "observed": "Observed fractions",
    "no_messages": "No messages",
    "self": "Self messages",
    "no_forms": "No input forms",
    "no_measured_share": "No measured share",
    "no_match": "No lateral match",
    "both": "Direct and observed",
}
tested = []
expanded = []
for endpoint, family, ablated in [
    ("B", "omission_links", variants),
    ("C", "omission_matrix", variants + alternatives + ["both"]),
]:
    key = endpoint + "_"
    for i, label in enumerate(ablated):
        c = key + label
        b = pair(family, "held", c)
        expanded.append(
            [
                captions[label],
                b.other,
                b.effect,
                b.P,
                b.B1,
                b.K,
                ci(b),
                b.adjusted,
                pair(family, "held", c, 3).adjusted,
            ]
        )
        if endpoint == "C" and label != "direct" and label not in alternatives:
            continue
        local = (
            "links" if endpoint == "B" else ("links_to_matrix" if label == "direct" else "forms")
        )
        ts = [pair(local, g, c) for g in ["centre", "rim"]] + [b]
        if label == ("no_crops" if endpoint == "B" else "direct"):
            fullname = r"\emph{Full, B}" if endpoint == "B" else r"\emph{Full, \mathcal E}"
            tested.append([fullname] + [x for t in ts for x in (t.ours, None, None)])
        tested.append([captions[label]] + [x for t in ts for x in (t.other, t.effect, t.adjusted)])
vals("changes", tested)
vals("omit_components", expanded)
full_scores = re.findall(
    r"Complete model ([0-9.]+)", (T / "compact_omit_components.tex").read_text(encoding="utf8")
)
assert len(full_scores) == 2
for label, score in zip(["B_main", "C_main"], full_scores, strict=True):
    mean = obs("omission_modules").groupby("rock")[label].mean().mean()
    assert f"{mean:.5f}" == score
    N["omit_components"] += 1

# Each complete omission run selects a checkpoint separately on the source rocks.
changed = {"link": 0, "form": 0}
for fold in ("HP", "HB", "HK"):
    rows = []
    for pth in (D / "weights" / fold, D.parent / "ComparisonWeights" / "omission" / fold / "main"):
        obj = json.loads((pth / "files.json").read_text(encoding="utf8"))
        rows.append({(r["file"].split("_")[0], int(r["seed"])): int(r["epoch"]) for r in obj})
    for task in changed:
        for seed in (23, 67, 109):
            changed[task] += int(rows[0][task, seed] != rows[1][task, seed])
assert changed == {"link": 6, "form": 1}
N["omission_checkpoints"] += len(changed)

path_rows = []
path_mass = (
    obs("path_rules")
    .groupby(["region", "rock"])[["total_route", "total_forest", "total_threshold"]]
    .mean()
    .groupby(level=0)
    .mean()
)
for g, label in zip(reg, regtitles, strict=True):
    for x, rule in zip(
        ["forest", "route", "threshold"], [r"\alg{}", "Best product", "Threshold"], strict=True
    ):
        rv = [label if x == "forest" else "", rule, path_mass.loc[g, "total_" + x]]
        for measure in ("B", "C"):
            if x == "forest":
                rv.extend([pair("path_rules", g, measure + "_threshold").ours, None, None, None])
            else:
                w = pair("path_rules", g, measure + "_" + x)
                rv.extend(
                    [
                        w.other,
                        w.effect,
                        w.adjusted,
                        pair("path_rules", g, measure + "_" + x, 3).adjusted,
                    ]
                )
        path_rows.append(rv)
vals("path_rules", path_rows)
vals("joineffects", scores("links_to_matrix", ["C_" + k for k in variants]))
vals(
    "formeffects",
    scores(
        "fractions",
        [
            "mark_" + k
            for k in ["fixed", "tuned", "nobridge", "local1self", "local1blind", "noquarter", "raw"]
        ],
    ),
)
response_table = []
for mtr in ["mae", "sq"]:
    family = "matrix_update_" + mtr
    for grid, title in zip(reg, regtitles, strict=True):
        orig = pair(family, grid, "prior_" + mtr)
        direct = pair(family, grid, mtr + "_direct")
        b = pair(family, grid, mtr + "_incident")
        assert max(abs(orig.ours - b.ours), abs(direct.ours - b.ours)) < 1e-12
        response_table.append(
            [
                title,
                orig.other,
                direct.other,
                b.other,
                b.ours,
                (b.other - b.ours) * 1e4,
                (b.low * 1e4, b.high * 1e4),
                b.adjusted,
                pair(family, grid, mtr + "_incident", 3).adjusted,
            ]
        )
vals("matrix_response", response_table)
replacement = []
for method in bc + ["OilSpan"]:
    line = []
    for g in reg:
        b = pair("endpoints_only", g, "product", 2, method)
        c = pair("endpoints_only", g, "product", 3, method)
        line.extend([1000 * (b.other - b.ours), b.adjusted, c.adjusted])
    replacement.append(line)
vals("endpoints", replacement)


df = read("single_search").set_index(["region", "policy"])
vals(
    "trace",
    [
        [r.cost, r.planes, 100 * r.proved, r.condition, r.project, r.both]
        for g in reg[:2]
        for p in ["uncertainty", "unet", "weighted", "pairs"]
        for r in [df.loc[g, p]]
    ],
)
vals(
    "paired_maps",
    [[sum(obs("delineations").rock == r.rock), *r[2:]] for r in read("delineations").itertuples()],
)
rows = []
for f in folds:
    a = base("epochs").query("fold==@f and run=='original'").sort_values("seed")
    b = base("thresholds").query("fold==@f and selected").set_index("method")
    rows.append(
        [
            *[[int(v) for v in a[x]] for x in ["link", "form", "resunet"]],
            *[b.loc[k, "level"] for k in ["unet", "maximin", "resunet"]],
        ]
    )
vals("epochs", rows)
fixed = pd.read_csv(D / "benchmark/bounds.csv").set_index(["region", "rock", "weights"])
rows = []
for g in reg[:2]:
    for k in stack:
        a, b = fixed.loc[g, k, "section"], fixed.loc[g, k, "model"]
        rows.append(
            [
                a.B,
                a.true_links,
                a.separate,
                a.pooled,
                b.true_links,
                b.separate,
                b.pooled,
                b.triangle_bound,
                b.estimate,
            ]
        )
vals("fixed_forms", rows)
for suffix, fam, algs in [
    ("U", "single_matrix", ["near", "distance", "tree", "gat5", "gps5", "mark", "maxim", "resenc"]),
    (
        "B",
        "single_pair",
        ["sdf", "vol", "clvol", "gat2", "gps2", "gat5", "gps5", "mark", "maxim", "resenc"],
    ),
]:
    rows = []
    for x in algs + ["ours"]:
        cells = []
        for g in reg:
            t = pair(fam, g, suffix + "_" + (algs[0] if x == "ours" else x))
            cells.extend([t.ours, None] if x == "ours" else [t.other, t.adjusted])
        rows.append(cells)
    vals("independent_" + suffix, rows)
a = loc.merge(obs("individual").drop(columns=["rock", "region"]), on=keys, validate="1:1")
cols = ["B_clvol", "B_resenc", "B", "field_error", *bc, "band_error"]
rows = []
for g in reg:
    t = a[a.region == g].groupby("rock")[cols].mean().loc[stack]
    rows.extend(t.to_numpy().tolist() + [list(t.mean())])
vals("combined", rows)
cols = ["field_error", "band_error", "stack_error", "earlier_stack", "res_stack", "trees_stack"]
v = a.groupby(["region", "rock"])[cols].mean().groupby("region").mean()
vals(
    "extent", [[*v.loc[g], t.other, t.adjusted] for g in reg for t in [pair("shrink", g, "tuned")]]
)
a = read("per_seed").set_index("region")
b = read("main_means").set_index("region")
vals(
    "seeds",
    [
        [
            *a.loc[g, ["pair_23", "pair_67", "pair_109"]],
            b.loc[g, "B"],
            *a.loc[g, ["seed_23", "seed_67", "seed_109"]],
            b.loc[g, "band_error"],
        ]
        for g in reg
    ],
)
m = obs("validation_mixtures").set_index(["fold", "mode"])
vals(
    "weights",
    [
        [x.best, x.w64, x.w96, x.w128, x.w160, x.w192, x.one, x.error]
        for f in folds
        for mode in ["direct", "matched"]
        for x in [m.loc[f, mode]]
    ],
)
p = q[
    (q.length == 2) & q.family.isin(["main", "extensions"]) & (q.control != "mixture_single")
].sort_values("p")
assert len(p) == 32
joint = pd.Series(
    np.clip(np.maximum.accumulate(p.p.to_numpy() * np.arange(len(p), 0, -1)), 0.0, 1.0),
    index=p.index,
)
rows = []
for g in reg:
    for k in ["lateral", "gat", "gps", "mixture", "mixture_single"]:
        t = pair("extensions", g, k)
        rows.append(
            [
                t.other,
                t.ours,
                t.effect,
                ci(t),
                t.adjusted,
                pair("extensions", g, k, 3).adjusted,
                joint.get(t.name, None),
            ]
        )
vals("extra", rows)
rows = []
for tag, alt in [
    ("lateral_pair", "alt_brier_gat"),
    ("lateral_pair", "alt_brier_gps"),
    ("level_mixture", "U_resenc"),
    ("level_mixture", "resunet"),
]:
    cells = []
    for g in reg:
        t = pair(tag, g, alt)
        cells.extend([t.other, t.adjusted])
    rows.append(cells)
vals("otherextra", rows)
x = read("lateral_sensitivity").set_index(["region", "ref"])
vals(
    "transverse",
    [
        [pair("main", g, k).effect, t.min_delete, t.max_delete, ci(t)]
        for g in reg
        for k in bc
        for t in [x.loc[g, k]]
    ],
)
x = read("composition").set_index(["region", "method"])
vals(
    "totals",
    [
        [
            t.total,
            pair("sums", g, "total_" + k).adjusted if k != "OilSpan" else None,
            read("sums").set_index("region").loc[g, "mixed_" + k],
            pair("sums", g, "mixed_" + k).adjusted if k != "OilSpan" else None,
            t.cancellation,
            t.tv,
            t.endpoints,
            t.covariance,
            t.spread,
        ]
        for g in reg
        for k in bc + ["OilSpan"]
        for t in [x.loc[g, k]]
    ],
)

x = read("contacts").set_index(["region", "rule"])
vals(
    "contacts",
    [
        [
            t.reference_change,
            t.trees,
            t.unet,
            t.maximin,
            t.resunet,
            t.OilSpan,
            pair("contacts", g, "resunet", cond=k).adjusted,
        ]
        for g in reg
        for k in ["diagonal", "one_voxel_opening"]
        for t in [x.loc[g, k]]
    ],
)
vals(
    "repeats",
    [
        [
            r.ours,
            r.other,
            100 * r.fraction,
            ci(r),
            r.adjusted,
            pair("new_seeds", g, k, v=3).adjusted,
        ]
        for g in reg
        for k in ["resunet", "mixture"]
        for r in [pair("new_seeds", g, k)]
    ],
)
a = obs("windows")
rows = []
for z in ["rim", "wide", "end"]:
    t = a[a.test == z]
    cols = ["C", "resenc", "mixture"]
    for k in stack:
        r = t[t.rock == k]
        rows.append([len(r), r.d.iloc[0] + 1, r.w.iloc[0], *r[cols].mean()])
    rows.append([len(t), None, None, *t.groupby("rock")[cols].mean().mean()])
vals("windows", rows)
vals(
    "window_tests",
    [
        [t.effect, t.fraction * 100, ci(t), wins(t), t.adjusted, pair("windows", g, k, 3).adjusted]
        for g in ["rim", "wide"]
        for k in ["resenc", "mixture"]
        for t in [pair("windows", g, k)]
    ],
)
a = obs("context")
rows = []
for k in stack:
    t = a[a.rock == k]
    wide = obs("windows").query("test=='wide' and rock==@k")
    rows.append(
        [
            100 * (1 - wide.same_square / wide.all_pairs).mean(),
            100 * (1 - wide.local_pairs / wide.same_square).mean(),
            t.n_same.sum(),
            t.n_turn.sum(),
            t.n_touch.sum(),
            *t[["small_local", "wide_local", "small_full", "wide_full"]].mean(),
        ]
    )
vals("return", rows)
rows = []
a = read("split")
for g in reg[:2]:
    t = (
        a[a.region == g]
        .set_index("rock")
        .loc[stack, ["ws", "zs", "wp", "zp", "gs", "obs_vol", "gv"]]
    )
    rows.extend(t.to_numpy().tolist() + [list(t.mean())])
vals("attribution", rows)
a = obs("density")
rows = []
for k in stack + ["Mean"]:
    for m in [3, 5, 9]:
        t = a[(a.m == m) & (a.rate == 0) & (a.common >= 2)]
        t = t if k == "Mean" else t[t.rock == k]
        rows.append(
            [
                len(t) if m == 3 else None,
                m,
                t.step.iloc[0] if k != "Mean" else None,
                *t.groupby("rock")[["fixed", "err", "nearest", "gamma"]].mean().mean(),
            ]
        )
vals("spacing", rows)
rows = []
for k in stack + ["Mean"]:
    t = a[(a.m == 5) & ((a.rock == k) | (k == "Mean"))]
    t = t.groupby(["rate", "rock"])[["noise", "err", "measured"]].mean().groupby("rate").mean()
    rows.append([*list(100 * t.noise.loc[[10, 25]]), *t.err, *t.measured])
vals("noise", rows)
vals(
    "noise_res",
    [
        [t.ours, t.other, t.effect, ci(t), t.adjusted]
        for name in ["3 sections / 0%", "9 sections / 0%", "5 sections / 10%", "5 sections / 25%"]
        for t in [pair("density", "centre", "res", 2, name)]
    ],
)
rows = []
mix = read("mixing").set_index(["method", "stage", "term"])
a = read("stages").set_index(["method", "stage"])
for mode in ["truth", "measured", "OilSpan"]:
    prev = None
    for stage in ["Oil", "WI", "NPI-006", "NPI-012"]:
        t = a.loc[mode, stage] * 100
        rows.append(
            [
                t.total,
                t.mixed,
                t.independent,
                *[
                    100 * mix.loc[(mode, stage, name), "value"]
                    for name in ["same_field", "between", "within"]
                ],
                t.mixed - prev if prev is not None else None,
                (t.minimum, t.maximum) if prev is not None else None,
            ]
        )
        prev = t.mixed
vals("sequence", rows)
t = read("binary").set_index("setting")
vals(
    "binary",
    [
        [
            *t.loc[
                g,
                [
                    "fields",
                    "sdf_B",
                    "vol_B",
                    "clvol_B",
                    "gat",
                    "gps",
                    "prior",
                    "err",
                    "vol_t",
                    "vol_b",
                    "pairs_t",
                    "pairs_b",
                ],
            ]
        ]
        for g in obs("other_masks").setting.unique()
    ],
)
a = obs("answers")
p = a[a.policy == "pairs"].copy()
p["worse"] = 100 * (p.B > p.prior_B + 1e-12)
w = p.groupby(["region", "rock"]).worse.mean().groupby("region").mean()
vals(
    "answers",
    [
        [r.prior_B, r.direct, r.touch, r.B, t.effect, ci(t), t.adjusted, w[g]]
        for g in reg
        for r in [read("answers").set_index("region").loc[g]]
        for t in [pair("answers", g, "touch")]
    ],
)
a = read("policies").set_index(["region", "policy"])
rows = []
for g in reg:
    for k in ["uncertainty", "variance", "weighted", "unet", "pairs", "sum", "forms"]:
        if k == "unet" and g not in reg[:2]:
            continue
        t = a.loc[g, k]
        rows.append(
            [
                t.direct,
                t.touch,
                t.B,
                pair("choices", g, k + "_B").adjusted if k not in ["unet", "pairs"] else None,
                t.total,
                t.mae,
            ]
        )
vals("policies", rows)
rows = []
for g in reg:
    col = []
    for k in ["prior_vsq", "prior_sq", "prior_mae"]:
        t = pair("answer_matrix", g, k)
        col.extend([t.other, t.ours, t.adjusted])
    rows.append(col)
vals("response", rows)
a = read("joints").set_index(["region", "policy"])
b = read("fallback").set_index(["region", "policy"])
s = read("selected").set_index(["region", "policy"])
p = read("policies").set_index(["region", "policy"])
rows = []
co = []
lim = []
for k, gl in [("pairs", reg), ("unet", reg[:2])]:
    for g in gl:
        t, r, u, h = a.loc[g, k], b.loc[g, k], s.loc[g, k], p.loc[g, k]
        for predictor in ["resnet", "binary", "larger", "B"]:
            if predictor in ["larger", "binary"] and g not in reg[:2]:
                continue
            if predictor == "B":
                cells = [h.prior_B, t.direct, t.touch, t.B, r.fallback, None]
            else:
                cells = [t[predictor + "_" + s] for s in ["prior", "direct", "incident"]] + [
                    t[predictor],
                    r[predictor + "_fallback"],
                    pair("same_observation", g, predictor, 2, k).adjusted
                    if predictor != "larger"
                    else None,
                ]
            rows.append(cells)
        co.append(
            [
                t.B,
                *[
                    z
                    for j in ["clip", "tree", "fixed"]
                    for z in [t[j], pair("joint_rule", g, j, 2, k).adjusted]
                ],
            ]
        )
        lim.append(
            [u["count"], u.prob, u.observed, t.free, t.free4, t.minimum, t.middle, t.maximum]
        )
vals("sameanswer", rows)
vals("couple", co)
vals("limits", lim)
a = read("quartets").set_index("region")
j = obs("joints")
vals(
    "quartet",
    [
        [
            j[j.region == g].four.count(),
            100 * t.violated,
            t.four,
            *[
                z
                for k in ["product", "projected", "residual"]
                for z in [t[k], pair("four", g, k).adjusted]
            ],
        ]
        for g in reg[:2]
        for t in [a.loc[g]]
    ],
)
a = read("searches").query("allowance==4").set_index(["region", "rule"])
rows = []
for g in reg[:2]:
    for k in ["repeat", "single", "variance", "nine"]:
        u = a.loc[g, "repeat" if k == "nine" else k]
        t = pair("area", g, k) if k != "repeat" else None
        rows.append(
            ([4, 4, u.nine] if k == "nine" else [u.actual, u.planes, u.after])
            + ([t.effect, ci(t), t.adjusted] if t is not None else [None, None, None])
        )
vals("area", rows)


# Native grid origins, crop dimensions and label codes (the inline first table).
def crop_record(labels):
    desc = []
    grids = pd.read_csv(D / "benchmark/grids.csv", dtype={"codes": str}).set_index("stack")
    for key in labels.split():
        x = grids.loc[key]
        assert x.height == x.width
        desc.append([f"{x.z0},{x.y0},{x.x0}", f"{x.depth:,}", str(x.width), x.codes])
    assert all(x == desc[0] for x in desc)
    return desc[0]


data = (
    (T.parent / "data.tex")
    .read_text(encoding="utf8")
    .split("\\label{tab:crops}")[1]
    .split("\\bottomrule")[0]
    .split("\\midrule")[1]
)
raw = [[t.strip() for t in s[:-2].split("&")][-4:] for s in data.splitlines() if s.endswith("\\\\")]
assert len(raw) == 13
for row, label in zip(
    raw,
    [
        "Oil WI NPI-006 NPI-012",
        "bentheimer_core1",
        "wf1_base",
        "wf1_middle",
        "wf1_top",
        "B",
        "B2",
        "K1",
        "K2",
        "K3",
        "WW MW",
        "S001 S208 S416",
        "NA_W NA_I NA_S NACA_W NACA_I NACA_S",
    ],
    strict=True,
):
    got = crop_record(label)
    if row != got:
        errors.append(("crops", label, row, got))
    N["crops"] += 6
# Article stage claims.
v = read("mixing").query("method=='truth' and stage=='NPI-006'").set_index("term")
t = read("mixing").query("method=='OilSpan' and stage=='NPI-006'").set_index("term")
assert np.allclose(
    100 * v.loc[["mixed", "independent", "same_field", "between", "within"], "change"],
    [-4.70, -6.89, -5.56, -1.33, -0.86],
    rtol=0,
    atol=0.005,
)
assert abs(100 * t.loc["within", "change"] + 0.79) < 0.005
assert abs(100 * t.loc["mixed", "change"] + 4.84) < 0.005
assert abs(100 * v.loc["within", "minimum"] + 1.09) < 0.005
assert abs(100 * v.loc["within", "maximum"] + 0.55) < 0.005
for k, value in [("truth", 0.85), ("OilSpan", 1.26)]:
    s1 = read("stages").query("method==@k").set_index("stage")
    assert abs((s1.loc["NPI-006", "total"] - s1.loc["WI", "total"]) * 100 - value) < 0.005
for g, f, c in [("WI", 8.23, 67.53), ("NPI-006", 2.19, 72.60)]:
    a = read("mixing").query("method=='truth' and stage==@g").set_index("term")
    if "film" in a.index:
        assert np.allclose(100 * a.loc[["film", "cluster"], "value"], [f, c], rtol=0, atol=0.005)
# Samples, split and train/validation buffers.
tr = base("training")
assert len(tr) == 9360
tr["last"] = tr.section0 + tr.depth - 1
assert tr[tr.part.isin(["tr8", "tr4", "tr16", "aug"])].edges.gt(0).sum() == 4552
assert tr[tr.part == "tr8"].last.max() == 461 and tr[tr.part == "va8"].section0.min() == 494
assert tr[tr.part == "va8"].last.max() == 592 and loc.query("part=='te8'").section0.min() == 625
for rock in ["P", "B", "K"]:
    train = tr[tr.part == "fo" + rock + "t"]
    val = tr[tr.part == "fo" + rock + "v"]
    assert len(train) == 1440 and (
        val.groupby("stack").section0.min() - train.groupby("stack")["last"].max()
    ).min() >= (33 if rock == "P" else 65)
assert len(loc) == 3370 and len(loc[loc.region != "held"]) == 2862
x = loc.query("region=='centre'").sort_values(["stack", "section0", "row0", "col0"])
y = loc.query("region=='held'").sort_values(["stack", "section0", "row0", "col0"])
pd.testing.assert_frame_equal(
    x.iloc[:, 4:12].reset_index(drop=True), y.iloc[:, 4:12].reset_index(drop=True)
)
assert x.groupby("rock").size().to_dict() == {"P": 288, "B1": 52, "K": 168}
assert loc.query("rock=='K' and region=='corners'").islands.le(5).sum() == 52
assert base("locations").groupby("region").size().loc[reg].tolist() == [508, 2002, 508, 352]


# Figure numbers, proof-related statistics and prose.
def fig(name):
    return pd.read_csv(D / "paper_values/figures" / (name + ".csv"))


def close(x, y, d):
    np.testing.assert_allclose(x, y, atol=0.5000001 * 10 ** (-d), rtol=0)


t = fig("turn_shares")
for k, a in [("count", [29.8, 33.8, 35.2]), ("area", [9.1, 14.2, 17.1])]:
    close(t.loc[t.weight == k, "share"], a, 1)
r = read("routes").query("rock=='B1'").set_index("method")
close(
    r.loc[["any", "interval", "forward", "forest"], "brier"],
    [0.00564, 0.01630, 0.01787, 0.00567],
    5,
)
s = fig("sections_frequency").set_index("mark")
assert s.N.sum() == 17340 and s.loc["Droplet", "N"] == 7243 and s.loc["Droplet", "Cluster"] == 2259
t = fig("composition_cells")
close(
    t[(t.row == "Column") & (t.column == "Cluster")].sort_values("source").connected * 10000,
    [45.3, 1.1, 54.1],
    1,
)
f = fig("gain_cells")
t = read("cell_gains")
a = f.set_index(["panel", "form_1", "form_2"]).gain_per_1000.sort_index()
b = t[t.region != "corners"].set_index(["region", "first", "second"]).gain.sort_index()
assert list(a.index) == list(b.index)
close(a.to_numpy(), 1000 * b.to_numpy(), 5)
for g, want in zip(reg[:3], [78, 64, 82]):
    t = b.loc[g]
    close(t.xs("Cluster", level=1).sum() / t.sum() * 100, want, 0)
s = obs("questions")
assert (
    len(s) == 2862
    and s.valid.sum() == 1684401
    and s.visits.sum() == 30643
    and s.disagreement.abs().max() < 3e-11
)
close([s.old.sum(), s.new.sum()], [27.87, 3.47], 2)
s = read("binary").set_index("setting")
assert s.fields.sum() == 1849 and len(s) == 11
for key, limits in [("vol", [1.6, 23.7]), ("pairs", [3.7, 48.2])]:
    gains = 100 * (1 - s[key + "_b"] / s[key + "_t"])
    assert (gains > 0).all()
    close([gains.min(), gains.max()], limits, 1)
oil = fig("gas_oil").set_index("setting").loc[s.index]
np.testing.assert_array_equal(oil.number, s.fields)
for choice, col in [("vol", "vol"), ("pairs", "graph")]:
    close(100 * (1 - s[choice + "_b"] / s[choice + "_t"]), oil[col], 6)
    assert oil[col].idxmax() == "K"
wi = loc.query("part=='te8' and stack=='WI' and section0==625")
assert len(wi) == 16 and wi.islands.min() >= 2
ans = obs("answers").query("part=='te8' and policy=='pairs' and field in @wi.field")
assert len(ans) == 16 and ans.observed.sum() == 10
close(
    [wi.B.mean(), wi.band_error.mean(), ans.B.mean(), ans.mae.mean()],
    [0.018947, 0.113348, 0.006653, 0.108180],
    6,
)
close(s.loc["S margin", "section_err"], 0.00334, 5)
close(s.loc["R initial", "section_err"], 0.417, 3)
s = read("composition").pivot(index="region", columns="method", values="tv")
close((100 - 100 * s.OilSpan / s.resunet).loc[reg[:2]], [8.7, 10.3], 1)
a = obs("answers")
for g, win in zip(["centre", "rim"], [0.046, 0.015]):
    r = read("policies").query("region==@g and policy=='forms'").iloc[0]
    close(1 - r.mae / r.prior_mae, win, 3)
r = a.query("region=='rim' and rock=='K'").groupby("policy").mean(numeric_only=True)
close(100 * (1 - r.loc["pairs", "B"] / r.loc["pairs", "prior_B"]), 78, 0)
assert 0 < 1 - r.loc["forms", "mae"] / r.loc["forms", "prior_mae"] < 0.01
for g in reg:
    for k, increase in [("resunet", [9.5, 9.9, 8.8]), ("mixture", [8.7, 9.4, 8.3])]:
        if g != "corners":
            close(
                100 * pair("main" if k == "resunet" else "extensions", g, k).fraction,
                increase[reg.index(g)],
                1,
            )

for term, expected in [
    ("endpoints", [0.008, 0.000, 0.002, 1.000]),
    ("covariance", [0.005, 0.024, 0.079, 1.000]),
    ("spread", [0.001, 0.000, 0.006, 1.000]),
]:
    for g, value in zip(reg, expected):
        close(pair("association", g, term + "_resunet").adjusted, value, 3)
for g, value in zip(reg[:3], [23.8, 17.0, 16.0]):
    close(100 * pair("association", g, "spread_resunet").fraction, value, 1)
new = base("new_seeds")
assert np.array_equal(loc[keys], new[keys])
byrock = []
for region, title in zip(reg, regtitles, strict=True):
    for rock in stack:
        rid = (loc.region == region) & (loc.rock == rock)
        line = [title if rock == stack[0] else "", rock, int(rid.sum())]
        for sample, family in ((loc, "main"), (new, "new_seeds")):
            line.extend(
                [
                    sample.loc[rid, "band_error"].mean(),
                    sample.loc[rid, "resunet"].mean(),
                    pair(family, region, "resunet")[rock],
                ]
            )
        byrock.append(line)
vals("byrock", byrock)
for i, (g, v) in enumerate(zip(reg[:3], [8.7, 9.1, 7.2], strict=True)):
    close(100 * pair("new_seeds", g, "resunet").fraction, v, 1)
    assert pair("new_seeds", g, "resunet", v=3).adjusted * (1 if g == "rim" else -1) < (
        0.05 if g == "rim" else -0.05
    )
for rock, v in zip(stack, [0.00988, -0.00042, 0.01006], strict=True):
    close(pair("new_seeds", "held", "resunet")[rock], v, 5)
for g, values in [("centre", [0.00168, 0.00302]), ("corners", [0.00868, 0.01872])]:
    for term, value in zip(["band_error", "resunet"], values, strict=True):
        close(abs(loc[term] - new[term])[loc.region == g].median(), value, 5)
again = read("retraining").set_index("region").band_error
for i, (g, v) in enumerate(zip(reg, [0.07830, 0.26887, 0.08430, 0.55306], strict=True)):
    close(again[g], v, 5)
    if i < 3:
        close(100 * (1 - again[g] / pair("main", g, "resunet").other), [9.6, 9.7, 8.7][i], 1)
epochs = base("epochs")
for c, n in [("link", 1), ("form", 12)]:
    assert (
        epochs.pivot(index=["fold", "seed"], columns="run", values=c).diff(axis=1)["retraining"]
        == 0
    ).sum() == n
for c in ["thresholds", "threshold_mixture"]:
    a = base(c)
    b = base("seeds_137_181_223/" + c)
    if c == "thresholds":
        a = a.query("selected and method=='resunet'").rename(columns={"level": "best"})
        b = b.query("selected").rename(columns={"level": "best"})
    assert (
        a.set_index("fold").loc[folds, "best"].tolist()
        == b.set_index("fold").loc[folds, "best"].tolist()
    )
# Links versus composition, label support and changes over matched fields.
e = read("exchange").set_index("region")
vals(
    "exchange",
    [
        [
            e.loc[g, pre + "_" + col]
            for pre in ("fitted", "fixed")
            for col in ("graph", "distance", "residual", "known")
        ]
        for g in reg
    ],
)
rows = []
for g in reg:
    for c in ["distance", "residual"]:
        r = pair("swap_matrix", g, "fitted_" + c)
        close(r.effect, e.loc[g, "fitted_" + c] - e.loc[g, "fitted_graph"], 10)
        rows.append([r.P, r.B1, r.K, r.effect, ci(r), wins(r), r.adjusted])
vals("swaps", rows)
no = read("no_anchors").set_index(["region", "rock"])
change = read("relabel").set_index(["region", "rock"])
rows = []
for g in reg:
    for rock in ["B1", "K"]:
        a = no.loc[(g, rock)]
        b = change.loc[(g, rock)]
        rows.append(
            [
                f"{int(a.kept)}/{int(a['size'])}",
                a.band_error,
                a.resunet,
                a.mixture,
                b.band_error_input,
                b.mixture_input,
                b.band_error_both,
                b.mixture_both,
            ]
        )
vals("anchors", rows)
a = read("origins").set_index("rock").loc[["B1", "K"]]
assert a.sections.tolist() == [900, 2850] and a.flagged.tolist() == [144, 144]
assert a.regions.tolist() == [2959, 3221] and a.changed_regions.tolist() == [1071, 1656]
assert a.pixels.tolist() == [4993733, 3339463] and a.total.tolist() == [47670123, 131772731]
close((100 * a.pixels / a.total).values, [10.48, 2.53], 2)
close((100 * a.changed / a.total).values, [2.23, 1.04], 2)
a = read("support").set_index(["region", "rock"])
rows = []
for g in ["centre", "rim", "corners"]:
    for k in stack:
        x = a.loc[g, k]
        assert x.unreachable == 0 and x.unreachable_weight == 0
        rows.append(
            [
                x.positive,
                f"{int(x.affected)}/{int(x.groups)}",
                f"{int(x.absent)}/{int(x.fields)}",
                x.miss3,
                x.miss4,
                x.miss5,
                x.miss6,
                x.miss7,
                x.loss,
                x.maximum,
            ]
        )
vals("missing", rows)
sup = (
    a.reset_index()
    .query("rock=='mean' and region!='held'")
    .set_index("region")
    .loc[["centre", "rim", "corners"]]
)
assert sup.positive.sum() == 261648 and sup.absent.tolist() == [0, 9, 100]
close(sup.loss.iloc[-1], 0.0813, 4)
t = read("reweight").set_index(["method", "region", "stage", "term"])
rows = []
for z in ["NPI-006", "NPI-012"]:
    for method, k in [
        ("truth", "centre"),
        ("measured", "centre"),
        ("OilSpan", "centre"),
        ("OilSpan", "held"),
        ("mixture", "held"),
    ]:
        a = t.loc[method, k, z, "mixed"]
        b = t.loc[method, k, z, "within"]
        rows.append(
            [
                100 * a.delta_total,
                100 * a.change,
                100 * a.local,
                100 * a.weight,
                100 * a.uniform,
                a.fall,
                100 * b.local,
                100 * b.weight,
            ]
        )
vals("reweight", rows)
close(rows[3][:2], [1.07, -4.83], 2)
close(rows[0][:2], [0.85, -4.70], 2)
t = read("updates").set_index("region")
rows = []
for g in reg:
    z = pair("answer_change", g, "removed_graph")
    a = t.loc[g]
    rows.append(
        [
            a.prior_B,
            a.B,
            a.prior_B - a.B,
            a.resnet_prior,
            a.resnet,
            a.resnet_prior - a.resnet,
            z.effect,
            ci(z),
            z.adjusted,
        ]
    )
vals("updates", rows)
u = read("proxy").set_index(["region", "policy"])
rows = []
for g in reg:
    for k in ["forms", "pairs", "weighted"]:
        a = u.loc[g, k]
        rows.append(
            [
                1e4 * a.exp_form,
                1e4 * a.proxy_difference,
                1e4 * a.interaction,
                1e4 * a.measured_change,
                a.gain_abs,
                a.gain_pair,
            ]
        )
vals("proxy", rows)
close([-100 * rows[i][2] / rows[i][1] for i in [0, 3]], [12, 40], 0)
overview, individual, inference = [], [], []
means = read("transfer_means").set_index(["phase", "policy", "method"])
counts = read("transfer_counts").set_index(["phase", "scan"])
scans = read("transfer_scans").set_index(["phase", "scan", "policy", "method"])
tests = read("transfer_test").set_index(["phase", "policy", "length"])
assert counts.fields.eq(324).all()
phases = ["drainage", "imbibition"]
for phase, n in zip(phases, [1119, 1131]):
    assert counts.loc[phase].eligible.sum() == n
    assert counts.loc[phase][["empty", "single", "eligible"]].sum(axis=1).eq(324).all()
    for policy in ["vol", "graph"]:
        for method in ["graph", "vol", "clvol", "sdf"]:
            e = means.loc[phase, policy, method]
            assert e.n == n
            overview.append(
                [
                    1000 * e.before,
                    1000 * e.incident,
                    1000 * e.full,
                    1000 * (e.before - e.full),
                    1000 * (e.incident - e.full),
                    e.disjoint,
                ]
            )
        for length in (2, 3):
            z = tests.loc[phase, policy, length]
            assert z.blocks == 36 // length
            assert abs(z.gain - means.loc[phase, policy, "graph"].extra) < 1e-11
            inference.append(
                [
                    length,
                    f"{int(z.wins)}/{int(z.blocks)}",
                    1000 * z.gain,
                    (1000 * z.low, 1000 * z.high),
                    z.adjusted,
                ]
            )
    for scan in sorted(counts.loc[phase].index):
        n = counts.loc[phase, scan]
        row = [scan, n["empty"], n.single, n.eligible]
        for policy in ["vol", "graph"]:
            z = scans.loc[phase, scan, policy, "graph"]
            assert z.n == n.eligible
            row.extend([z.asked, z.positive, 1000 * (z.incident - z.full), z.worse])
        individual.append(row)
vals("transfer", overview)
vals("hydrogen", individual)
vals("hydrogen_tests", inference)
t = pd.read_csv(D / "observations/transfer.csv")
t = t.query('method=="graph"').copy()
t["block"] = 1 + t.layer // 2
t["saved"] = 1000 * (t.incident - t.full)
k = t.groupby(["phase", "block", "policy"]).saved.mean().unstack()
fi = fig("gas_blocks").set_index(["phase", "block"])
assert fi.index.equals(k.index)
for method in ["vol", "graph"]:
    close(k[method].values, fi[method].values, 6)
case = fig("gas_area")
for scan, gas, prob, question in [(7, 24762, 0.166, 3467), (10, 16707, 0.327, 1218)]:
    z = case[case.scan == scan]
    assert z.section.tolist() == [999, 1007, 1015, 1023, 1031]
    assert z[["body1", "body2", "other"]].to_numpy().sum() == gas
    r = t.query("field==274 and scan==@scan and policy=='graph'").iloc[0]
    assert r.answer == 0 and r.question == question and z.question.eq(question).all()
    close(r.probability, prob, 3)
    close(z.probability.values, np.full(5, r.probability), 6)
assert (tests.wins == tests.blocks).all()
assert tests.loc[(slice(None), slice(None), 2), "adjusted"].max() < 0.001
close(tests.loc[(slice(None), slice(None), 3), "adjusted"].to_numpy(), 0.002, 3)
assert scans.xs("graph", level="method").extra.min() > 0
assert means.extra.min() > 0
assert means.groupby(["phase", "policy"]).full.apply(lambda row: row.idxmin()[2] == "graph").all()
sub = read("transfer_inside").set_index(["phase", "policy", "method"])
for ph, n, pcts, inner in [
    ("drainage", 996, [39.5, 45.7], [0.00650, 0.00766]),
    ("imbibition", 1006, [60.4, 62.6], [0.00291, 0.00314]),
]:
    for ps, frac, inside in zip(["vol", "graph"], pcts, inner):
        close(means.loc[ph, ps, "graph"].percent, frac, 1)
        assert sub.loc[ph, ps, "graph"].n == n
        close(sub.loc[ph, ps, "graph"].extra, inside, 5)
close(means.loc["drainage", "vol", "graph"][["incident", "full"]].to_numpy(), [0.01632, 0.00988], 5)
close(
    means.loc["imbibition", "vol", "graph"][["incident", "full"]].to_numpy(), [0.00508, 0.00201], 5
)
assert [means.loc["drainage", ps, "graph"].worse for ps in ["vol", "graph"]] == [112, 57]
single = read("paired")
by = ["region", "length", "control"]
fp = single.loc[single.family == "precision"].set_index(by).sort_index()
mixed = single.loc[single.family == "main"].set_index(by).sort_index()
assert len(fp) == 32 and fp.index.is_unique and fp.index.equals(mixed.index)
assert fp.index.get_level_values("length").isin([2, 3]).all()
np.testing.assert_allclose(fp.ours, mixed.ours, rtol=0, atol=1e-12)
np.testing.assert_array_equal(np.sign(fp.effect), np.sign(mixed.effect))
np.testing.assert_array_equal(fp.adjusted < 0.05, mixed.adjusted < 0.05)
single_gas = read("precision_transfer")
assert len(single_gas) == 16 and not single_gas.duplicated(["phase", "policy", "method"]).any()
for (phase, rule), part in single_gas.groupby(["phase", "policy"]):
    assert part.method.nunique() == 4 and part.changed.nunique() == 1
    assert part.n.eq(1119 if phase == "drainage" else 1131).all()
    assert part.changed.eq(0 if rule == "graph" else (1 if phase == "drainage" else 2)).all()
    assert part.loc[part.full.idxmin(), "method"] == "graph"
    assert part.loc[part.full_mixed.idxmin(), "method"] == "graph"
assert abs(single_gas.full - single_gas.full_mixed).max() < 4.1e-6
print(f"Checked {sum(N.values())} entries in {len(N)} groups. Mismatches: {len(errors)}")
if errors:
    print(errors[:18])
if errors:
    raise SystemExit(1)
