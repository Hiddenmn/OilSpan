"""Recalculate the OilSpan comparisons, figures and inference checks from field observations.

Requires no weights or image archive. Use verify_benchmark.py for raw-image replay.
"""

import argparse
from functools import lru_cache
from pathlib import Path
from threadpoolctl import threadpool_limits

import numpy as np
import pandas as pd
from verify_benchmark import exact_p

ROOT = Path(__file__).resolve().parent
ID = ["part", "field"]
ROCKS = ("P", "B1", "K")
ORDER = ("centre", "rim", "held", "corners")
NAMES = ["Film", "Corner", "Droplet", "Column", "Cluster"]
PRIMARY = ["trees", "unet", "maximin", "resunet"]
BASE = pd.read_csv(ROOT / "benchmark/locations.csv")
LOOK = BASE[ID + ["rock", "stack", "depth", "pitch", "region"]]
TRIANGLE = ["u%d%d" % (i, j) for i, j in zip(*np.triu_indices(5), strict=True)]


def observations(tag, add=True):
    frame = pd.read_csv(ROOT / "observations" / (tag + ".csv"))
    if not add:
        return frame
    z = frame.merge(LOOK, how="left", on=ID, validate="m:1")
    assert not z.region.isna().any(), tag
    return z


def matrices(tab):
    x = tab[TRIANGLE].to_numpy()
    i, j = np.triu_indices(5)
    full = np.zeros((len(x), 5, 5))
    full[:, i, j] = full[:, j, i] = x
    return full


def average(frame, groups, metrics):
    means = frame.groupby(groups + ["rock"])[metrics].mean()
    return means.groupby(level=list(range(len(groups)))).mean().reset_index()


def adjust(p):
    p = np.asarray(p)
    order = np.argsort(p)
    result = np.empty_like(p)
    result[order] = np.minimum(1.0, np.maximum.accumulate(np.arange(len(p), 0, -1) * p[order]))
    return result


@lru_cache(maxsize=12)
def frequencies(layout):
    """Keep the order of the depth and location resamples in the original analysis."""
    generator = np.random.default_rng(66000)
    counts = []
    for n, sites in layout:
        counts.append(generator.multinomial(n, np.full(n, 1.0 / n), 30000).astype(float))
        generator.multinomial(sites, np.full(sites, 1.0 / sites), 30000)
    return counts


def compare(records, group, control, refs, frame, condition="", lengths=(2,)):
    """Compute paired spatial effects before grouping the p values into families."""
    assert frame[ID].duplicated().sum() == 0
    assert set(frame.rock) == set(ROCKS)
    v = frame[[control] + list(refs)]
    assert np.isfinite(v).all().all(), (group, condition)
    means = frame.groupby("rock")[[control] + list(refs)].mean()
    delta = means[list(refs)].sub(means[control], axis=0)
    mean = means.mean()
    if "row0" not in frame and group != "windows":
        frame = frame.merge(BASE[ID + ["row0", "col0"]], on=ID, validate="1:1")
    for k in lengths:
        pieces = []
        layout = []
        stats = []
        for rock in ROCKS:
            sub = frame[frame.rock == rock]
            pitch = sub.pitch.unique().item()
            z = ((sub.depth - sub.depth.min()) // (4 * pitch + 1)).to_numpy()
            count = max(1, (int(z.max()) + 1) // k)
            blocks = np.minimum(count - 1, z // k)
            sums = np.zeros((count, len(refs)))
            np.add.at(sums, blocks, sub[list(refs)].to_numpy() - sub[[control]].to_numpy())
            pieces.append(sums / len(sub) / 3.0)
            cols = ["y", "x"] if group == "windows" else ["row0", "col0"]
            layout.append((count, len(sub[cols].drop_duplicates())))
            stats.append((sums, np.bincount(blocks, minlength=count)))
        draws = []
        for (totals, n), mult in zip(stats, frequencies(tuple(layout)), strict=True):
            denom = mult @ n
            if not np.all(denom > 0):
                raise ValueError("Empty depth draw")
            draws.append((mult @ totals) / denom[:, None])
        low, high = np.quantile(np.mean(draws, axis=0), [0.025, 0.975], axis=0)
        effects = np.concatenate(pieces)
        np.testing.assert_allclose(effects.sum(0), delta.mean(), atol=1.0e-12)
        for j, r in enumerate(refs):
            effect = mean[r] - mean[control]
            records.append(
                dict(
                    family=group,
                    region=frame.region.unique().item(),
                    condition=condition,
                    model=control,
                    control=r,
                    length=k,
                    fields=len(frame),
                    ours=mean[control],
                    other=mean[r],
                    effect=effect,
                    fraction=effect / mean[r],
                    low=low[j],
                    high=high[j],
                    blocks=len(effects),
                    # A rank-one prediction can change by a rounding unit under re-pairing.
                    wins=int((effects[:, j] > 1.0e-14).sum()),
                    p=exact_p(effects[:, j]),
                    **{rock: delta.loc[rock, r] for rock in ROCKS},
                )
            )


def evaluate_matrices(records, out):
    tab = observations("matrices", False)
    truth = tab.query("method=='truth'").set_index(ID).loc[pd.MultiIndex.from_frame(BASE[ID])]
    target = matrices(truth)
    methods = ["OilSpan"] + PRIMARY
    metrics = BASE.copy()
    us = {}
    decomposition = []
    given = target / target.sum((1, 2), keepdims=True)

    def centre(c):
        marginal = c.sum(2)
        return marginal, c - marginal[:, :, None] * marginal[:, None, :]

    frequencies, covariance = centre(given)
    assert np.linalg.eigvalsh(covariance).min() > -1e-10
    extra = ["endpoints", "covariance", "spread"]
    for method in methods:
        x = tab[tab.method == method].set_index(ID).loc[truth.index]
        u = us[method] = matrices(x)
        key = "band_error" if method == "OilSpan" else method
        np.testing.assert_allclose(np.abs(u - target).sum((1, 2)), BASE[key], atol=3.0e-7, rtol=0)
        diff = u - target
        positive = np.maximum(diff, 0.0).sum((1, 2))
        negative = np.maximum(-diff, 0.0).sum((1, 2))
        mass = u.sum((1, 2), keepdims=True)
        if np.min(mass) <= 0 or np.min(u) < -1.0e-10 or np.max(mass) > 1 + 1.0e-6:
            raise ValueError(f"Invalid distribution for {method}")
        components = BASE[["rock", "region"]].copy()
        components["method"] = method
        components["matrix"] = abs(diff).sum((1, 2))
        components["total"] = abs(positive - negative)
        components["cancellation"] = 2 * np.minimum(positive, negative)
        components["tv"] = 0.5 * abs(u / mass - given).sum((1, 2))
        marg, cov = centre(u / mass)
        # This replacement preserves the connected fraction and each endpoint marginal.
        independent = mass * marg[:, :, None] * marg[:, None, :]
        np.testing.assert_allclose(independent.sum(2), u.sum(2), rtol=0, atol=1e-12)
        np.testing.assert_allclose(independent.sum(1), u.sum(1), rtol=0, atol=1e-12)
        np.testing.assert_allclose(u - independent, mass * cov, rtol=0, atol=1e-12)
        diagnostic = BASE.copy()
        diagnostic["joint"] = np.abs(diff).sum((1, 2))
        diagnostic["product"] = np.abs(independent - target).sum((1, 2))
        for _, grid in diagnostic.groupby("region"):
            compare(
                records,
                "endpoints_only",
                "joint",
                ["product"],
                grid,
                condition=method,
                lengths=(2, 3),
            )
        error = cov - covariance
        components["endpoints"] = 0.5 * abs(marg - frequencies).sum(1)
        components["covariance"] = np.linalg.norm(error, axis=(1, 2))
        components["spread"] = abs(np.trace(error, axis1=1, axis2=2))
        for term in extra:
            metrics[term + "_" + method] = components[term]
        np.testing.assert_allclose(
            components.matrix, components.total + components.cancellation, atol=1.0e-12
        )
        decomposition.append(components)
        metrics["total_" + method] = abs(diff.sum((1, 2)))
        metrics["mixed_" + method] = abs(diff.sum((1, 2)) - np.trace(diff, axis1=1, axis2=2))
    assert np.min(np.linalg.eigvalsh(us["OilSpan"])) >= -1e-9
    gains = np.abs(us["resunet"] - target) - np.abs(us["OilSpan"] - target)
    rows = []
    for region, fg in metrics.groupby("region"):
        for part in ["total_", "mixed_"]:
            compare(records, "sums", part + "OilSpan", [part + k for k in PRIMARY], fg)
        for term in extra:
            compare(records, "association", term + "_OilSpan", [term + "_resunet"], fg)
        cells = np.mean([gains[t.index].mean(0) for _, t in fg.groupby("rock")], 0)
        np.testing.assert_allclose(
            cells.sum(),
            fg.groupby("rock")[["resunet", "band_error"]].mean().mean().diff().iloc[1] * (-1.0),
            atol=1e-8,
        )
        for i, j in zip(*np.triu_indices(5), strict=True):
            rows.append(
                dict(
                    region=region,
                    first=NAMES[i],
                    second=NAMES[j],
                    gain=cells[i, j] * (2 - (i == j)),
                )
            )
    out["composition"] = average(
        pd.concat(decomposition),
        ["region", "method"],
        ["matrix", "total", "cancellation", "tv", *extra],
    )
    out["cell_gains"] = pd.DataFrame(rows)
    alternate = []
    for convention, raw in observations("contacts", False).groupby("method"):
        raw = raw.set_index(ID)
        assert raw.index.is_unique and len(raw) == len(truth)
        shifted = matrices(raw.loc[truth.index])
        v = LOOK.copy()
        v["rule"] = convention
        v["reference_change"] = abs(target - shifted).sum((1, 2))
        v["reference_total"] = shifted.sum((1, 2))
        for method in methods:
            v[method] = abs(us[method] - shifted).sum((1, 2))
        for _, fg in v.groupby("region"):
            compare(records, "contacts", "OilSpan", ["resunet"], fg, condition=convention)
        alternate.append(v)
    out["contacts"] = average(
        pd.concat(alternate), ["region", "rule"], ["reference_change", "reference_total", *methods]
    )
    out["sums"] = average(
        metrics, ["region"], [s + t for s in ["total_", "mixed_"] for t in methods]
    )


def arithmetic(records, out):
    """Recalculate primary contrasts with single precision in the volume networks."""
    x = observations("precision")
    assert len(x) == len(BASE) and not x.duplicated(ID).any()
    x = x.merge(BASE[ID + ["trees", "band_error", "row0", "col0"]], on=ID, validate="1:1")
    assert (
        x[PRIMARY + ["mixture"]].ge(0).all().all() and x[PRIMARY + ["mixture"]].le(2.0).all().all()
    )
    for _, a in x.groupby("region"):
        compare(records, "precision", "band_error", PRIMARY, a, lengths=(2, 3))
    out["precision"] = average(x, ["region"], ["band_error", *PRIMARY, "mixture"])
    saved = observations("transfer", False)
    saved = saved[saved.islands >= 2]
    ids = ["scan", "field", "policy", "method"]
    f = observations("precision_transfer", False)
    assert len(f) == len(saved)
    f = f.merge(
        saved[ids + ["phase", "question", "answer", "before", "incident", "full"]],
        on=ids,
        suffixes=("", "_mixed"),
        validate="1:1",
    )
    assert len(f) == len(saved)
    f["changed"] = f.question.ne(f.question_mixed)
    assert f.groupby(ids[:3]).question.nunique().eq(1).all()
    assert f.groupby(ids[:3]).answer.nunique().eq(1).all()
    assert f.loc[~f.changed, "answer"].eq(f.answer_mixed[~f.changed]).all()
    assert not f.loc[f.policy == "graph", "changed"].any()
    assert (
        f[["before", "incident", "full"]].ge(0).all().all()
        and f[["before", "incident", "full"]].le(1.0 + 1e-12).all().all()
    )
    cols = ["before", "incident", "full", "before_mixed", "incident_mixed", "full_mixed"]
    comp = f.groupby(["phase", "policy", "method"])
    out["precision_transfer"] = (
        comp[cols]
        .mean()
        .join(comp.changed.sum())
        .join(comp["field"].count().rename("n"))
        .reset_index()
    )


def path_rules(records, out):
    """Change the path rule while keeping learned scores and the form estimates fixed."""
    a = observations("path_rules")
    assert len(a) == len(BASE) and not a.duplicated(ID).any()
    a = a.merge(BASE[ID + ["B", "band_error"]], on=ID, validate="1:1")
    np.testing.assert_allclose(
        a[["B_forest", "C_forest"]], a[["B", "band_error"]], atol=2e-6, rtol=0
    )
    x = observations("matrices", False).query("method=='OilSpan'").set_index(ID)
    mass = matrices(x.loc[pd.MultiIndex.from_frame(a[ID])]).sum((1, 2))
    np.testing.assert_allclose(a.total_forest, mass, atol=2e-6, rtol=0)
    totals = ["total_forest", "total_route", "total_threshold"]
    assert (np.diff(a[totals].to_numpy(), axis=1) >= -1e-12).all()
    for key in ["B", "C"]:
        for _, grid in a.groupby("region"):
            compare(
                records,
                "path_rules",
                key + "_forest",
                [key + "_route", key + "_threshold"],
                grid,
                lengths=(2, 3),
            )
    out["path_rules"] = average(a, ["region"], totals)


def omission_modules(records, out):
    """Estimate the effect of each removal against the full fit trained in the same run."""
    a = observations("omission_modules")
    assert len(a) == 508 and a.region.eq("held").all() and not a.duplicated(ID).any()
    terms = ["no_crops", "island_only", "contact_only", "no_level", "local", "direct"]
    forms = ["self", "no_forms", "no_messages", "observed", "no_measured_share", "no_match", "both"]
    fields = ["B_" + c for c in terms] + ["C_" + c for c in terms + forms]
    assert a[fields + ["B_main", "C_main"]].ge(0).all().all()
    compare(records, "omission_links", "B_main", fields[:6], a, lengths=(2, 3))
    compare(records, "omission_matrix", "C_main", fields[6:], a, lengths=(2, 3))
    out["omission_rocks"] = a.groupby("rock")[["B_main", "C_main", *fields]].mean().reset_index()


def matrix_answers(records, out):
    """Read out the same answer on either side of the two questioned islands."""
    a = observations("matrix_update")
    assert len(a) == 3370 and not a.duplicated(ID).any()
    saved = (
        observations("answers", False)
        .query("policy=='forms'")
        .set_index(ID)
        .loc[pd.MultiIndex.from_frame(a[ID])]
    )
    assert np.array_equal(saved["query"], a["query"])
    assert np.array_equal(saved["observed"], a["observed"])
    for key in ["prior_mae", "prior_sq", "mae", "sq"]:
        np.testing.assert_allclose(a[key], saved[key], atol=2e-6, rtol=2e-6)
    assert (a["query"].lt(0)).sum() == 24
    cols = []
    for name in ("mae", "sq"):
        ref = ["prior_" + name, name + "_direct", name + "_incident"]
        cols += ref + [name]
        for _, part in a.groupby("region"):
            compare(records, "matrix_update_" + name, name, ref, part, lengths=(2, 3))
        none = a[a["query"] < 0]
        for k in ref:
            np.testing.assert_allclose(none[k], none[name], atol=1e-12)
    assert a[cols].ge(0).all().all()
    # Triangle inequality between the incident and complete readout, field by field.
    assert (abs(a.mae_incident - a.mae) <= a.movement_disjoint + 1e-12).all()
    out["matrix_update"] = average(a, ["region"], cols + ["movement_disjoint"])


def experimental(records, out):
    scores = BASE.merge(pd.read_csv(ROOT / "benchmark/extra_controls.csv"), on=ID, validate="1:1")
    assert len(scores) == 3370
    for _, a in scores.groupby("region"):
        compare(records, "main", "band_error", PRIMARY, a, lengths=(2, 3))
        compare(
            records,
            "extensions",
            "band_error",
            ["lateral", "gat", "gps", "mixture"],
            a,
            lengths=(2, 3),
        )
        compare(records, "extensions", "field_error", ["mixture_single"], a, lengths=(2, 3))
    names = [
        "B",
        "field_error",
        "band_error",
        "stack_error",
        *PRIMARY,
        "lateral",
        "gat",
        "gps",
        "mixture",
        "mixture_single",
    ]
    out["by_specimen"] = scores.groupby(["region", "rock"])[names].mean().reset_index()
    out["main_means"] = average(scores, ["region"], names)
    changes = observations("ablations", False).merge(BASE, on=ID, validate="1:1")
    for _, a in changes.groupby("region"):
        terms = ["no_crops", "island_only", "contact_only", "no_level", "local", "direct"]
        compare(records, "links", "B", ["B_" + k for k in terms], a)
        compare(records, "links_to_matrix", "band_error", ["C_" + k for k in terms], a)
        compare(
            records,
            "forms",
            "band_error",
            [
                "C_" + k
                for k in [
                    "self",
                    "no_forms",
                    "no_messages",
                    "observed",
                    "no_measured_share",
                    "no_match",
                ]
            ],
            a,
        )
    mixes = observations("mixtures", False).merge(BASE, on=ID, validate="1:1")
    for region, a in mixes.groupby("region"):
        compare(records, "shrink", "band_error", ["tuned"], a)
        if region in ("centre", "rim"):
            marks = [
                "mark_" + k
                for k in [
                    "tuned",
                    "fixed",
                    "raw",
                    "noquarter",
                    "local1self",
                    "local1blind",
                    "nobridge",
                ]
            ]
            compare(
                records, "fractions", "mark_local1", marks, a.dropna(subset=marks + ["mark_local1"])
            )
    out["per_seed"] = average(
        mixes, ["region"], [k + str(i) for k in ("seed_", "pair_") for i in (23, 67, 109)]
    )
    ind = observations("individual")
    out["individual"] = average(ind, ["region"], list(ind.columns[2:-5]))
    joined = ind.merge(
        scores[ID + ["field_error", "B", "mixture", "mixture_single", "resunet"]],
        on=ID,
        validate="1:1",
    )
    for _, g in joined.groupby("region"):
        compare(records, "single_matrix", "field_error", [k for k in ind if k.startswith("U_")], g)
        compare(records, "single_pair", "B", [k for k in ind if k.startswith("B_")], g)
        compare(records, "lateral_pair", "B", ["alt_brier_gat", "alt_brier_gps"], g)
        compare(records, "level_mixture", "mixture", ["resunet"], g)
        compare(records, "level_mixture", "mixture_single", ["U_resenc"], g)
    cross = observations("split")
    for _, g in cross.groupby("region"):
        for candidate, reference in (("wp", "ws"), ("zp", "zs"), ("zs", "ws"), ("zp", "wp")):
            compare(records, "attribution", candidate, [reference], g, condition=candidate)
    out["split"] = (
        cross.groupby(["region", "rock"])[
            ["ws", "wp", "zs", "zp", "gs", "obs_vol", "gv", "wbase", "wper", "zbase", "zper"]
        ]
        .mean()
        .reset_index()
    )
    for label in ["retraining", "new_seeds"]:
        file = ROOT / "benchmark" / (label + ".csv")
        if not file.exists():
            continue
        run = pd.read_csv(file).merge(LOOK, on=ID, validate="1:1")
        assert len(run) == len(BASE)
        if label == "new_seeds":
            for _, g in run.groupby("region"):
                compare(records, label, "band_error", ["resunet", "mixture"], g, lengths=(2, 3))
        out[label] = average(
            run, ["region"], [x for x in ("band_error", "B", "resunet", "mixture") if x in run]
        )


def connection_swap(tests, out):
    frame = observations("exchange")
    np.testing.assert_allclose(frame.b_known, 0.0, atol=1.0e-10)
    matched = frame.merge(BASE[ID + ["B", "band_error"]], on=ID, validate="1:1")
    assert len(matched) == len(BASE)
    np.testing.assert_allclose(matched.B, matched.b_graph, atol=2.0e-6, rtol=0)
    np.testing.assert_allclose(matched.band_error, matched.fitted_graph, atol=2.0e-6, rtol=0)
    assert (frame.missing_mass <= frame.fitted_graph + 1.0e-10).all()
    cols = [k for k in frame if k.startswith(("fitted_", "b_", "observed_", "fixed_"))]
    cols += ["missing_mass", "missing_pair", "missing_bodies", "positive", "unreachable"]
    out["exchange"] = average(frame, ["region"], cols)
    out["exchange_rock"] = frame.groupby(["region", "rock"])[cols].mean().reset_index()
    supp = []
    for region, g in frame.groupby("region"):
        # Each fixed-mass comparison changes only the matrix of pair probabilities.
        compare(
            tests,
            "swap_matrix",
            "fitted_graph",
            ["fitted_distance", "fitted_residual"],
            g,
            lengths=(2, 3),
        )
        compare(tests, "swap_pairs", "b_graph", ["b_distance", "b_residual"], g, lengths=(2, 3))
        compare(
            tests,
            "swap_mass",
            "fitted_graph",
            ["fixed_graph", "fixed_distance", "fixed_residual", "fixed_known"],
            g,
            lengths=(2, 3),
        )
        for label, sub in [("mean", g), *list(g.groupby("rock"))]:
            mass = sub.groupby("rock").missing_mass.mean().mean()
            reached = sub.groupby("rock").unreachable.mean().mean()

            def count(x):
                return int(x.sum())

            supp.append(
                dict(
                    region=region,
                    rock=label,
                    fields=len(sub),
                    positive=count(sub.n_positive),
                    unreachable=count(sub.n_unreachable),
                    unreachable_weight=reached,
                    absent=count(sub.missing_forms > 0),
                    loss=mass,
                    maximum=sub.missing_mass.max(),
                    groups=len(sub[["stack", "depth"]].drop_duplicates()),
                    affected=len(
                        sub.loc[sub.missing_forms > 0, ["stack", "depth"]].drop_duplicates()
                    ),
                    omitted=count(sub.missing_forms),
                    **{k: count(sub[k]) for k in ["miss3", "miss4", "miss5", "miss6", "miss7"]},
                )
            )
    out["support"] = pd.DataFrame(supp)

    # Positive gain means that the answer removed more Brier loss in the graph.
    chosen = observations("joints")
    chosen = chosen.loc[chosen.policy == "pairs"].copy()
    chosen["removed_graph"] = chosen.prior_B - chosen.B
    chosen["removed_residual"] = chosen.resnet_prior - chosen.resnet
    chosen["remaining_gap"] = chosen.resnet - chosen.B
    chosen["initial_gap"] = chosen.resnet_prior - chosen.prior_B
    chosen["change_gap"] = chosen.removed_graph - chosen.removed_residual
    np.testing.assert_allclose(
        chosen.change_gap, chosen.remaining_gap - chosen.initial_gap, atol=1.0e-12
    )
    out["updates"] = average(
        chosen,
        ["region"],
        [
            "prior_B",
            "resnet_prior",
            "B",
            "resnet",
            "removed_graph",
            "removed_residual",
            "remaining_gap",
            "initial_gap",
            "change_gap",
        ],
    )
    for _, g in chosen.groupby("region"):
        compare(tests, "answer_change", "removed_residual", ["removed_graph"], g, lengths=(2, 3))


def anchor_checks(out):
    origin = pd.read_csv(ROOT / "benchmark/origins.csv")
    entries = pd.read_csv(ROOT / "benchmark/templates.csv")
    origin["rock"] = np.where(origin["stack"].eq("bentheimer_core1"), "B1", "K")
    checks = []
    for rock, tab in origin.groupby("rock"):
        c = entries[entries["stack"].isin(tab["stack"])]
        assert tab.anchor.sum() == c.area.sum()
        checks.append(
            dict(
                rock=rock,
                sections=len(tab),
                flagged=int((tab.anchor > 0).sum()),
                total=tab.oil.sum(),
                pixels=c.area.sum(),
                regions=len(c),
                changed=c.loc[c.original != c.local, "area"].sum(),
                changed_regions=int((c.original != c.local).sum()),
            )
        )
    out["origins"] = pd.DataFrame(checks)
    score = BASE.merge(pd.read_csv(ROOT / "benchmark/extra_controls.csv"), on=ID, validate="1:1")
    score = score[score.rock.ne("P")].copy()
    mask = {
        key: tab.set_index("section").anchor.sort_index() for key, tab in origin.groupby("stack")
    }
    all_clear = []
    for row in score.itertuples():
        v = mask[row.stack].loc[row.section0 : row.section0 + 4 * row.pitch]
        assert len(v) == 4 * row.pitch + 1
        all_clear.append(v.max() == 0)
    score["clean"] = all_clear
    # An entire lateral set is retained or removed together.
    assert score.groupby(["stack", "section0", "region"]).clean.nunique().max() == 1
    rows = []
    for (region, rock), g in score.groupby(["region", "rock"]):
        h = g[g.clean]
        rows.append(
            dict(
                region=region,
                rock=rock,
                size=len(g),
                kept=len(h),
                **{col: h[col].mean() for col in ("band_error", "resunet", "mixture", "trees")},
            )
        )
    out["no_anchors"] = pd.DataFrame(rows)
    alt = observations("relabel", False)
    changed = score.merge(alt, on=ID, validate="1:1")
    assert len(changed) == len(score)
    names = ["band_error", "resunet", "mixture"]
    for k in names:
        for suffix in ("_input", "_both"):
            take = changed.clean
            np.testing.assert_allclose(
                changed.loc[take, k], changed.loc[take, k + suffix], rtol=0, atol=1.0e-12
            )
    cols = names + [k + s for s in ["_input", "_both"] for k in names]
    out["relabel"] = changed.groupby(["region", "rock"])[cols].mean().reset_index()
    checks = []
    for key, selected in (
        ("no_anchor", changed[changed.clean]),
        ("input", changed),
        ("both", changed),
    ):
        use = selected.copy()
        suffix = "" if key == "no_anchor" else "_" + key
        # Include P without modification for a like-for-like three-specimen mean.
        candidates = use[ID + ["region", "rock"] + [k + suffix for k in names]]
        candidates = candidates.rename(columns={k + suffix: k for k in names})
        main = BASE.merge(
            pd.read_csv(ROOT / "benchmark/extra_controls.csv"), on=ID, validate="1:1"
        ).query("rock=='P'")
        frame = pd.concat([main[candidates.columns], candidates], ignore_index=True)
        check = average(frame, ["region"], names)
        check["sensitivity"] = key
        checks.append(check)
    out["relabel_means"] = pd.concat(checks, ignore_index=True)


def reweight(out):
    """Partition a change across fixed positions into local shifts and changing weights."""
    columns = ["stack", "depth", "row0", "col0"]
    single = observations("matrices", False)
    mixture = observations("sequence_mixture", False).assign(method="mixture")
    values = pd.concat(
        [single[single.method.isin(["truth", "OilSpan", "resunet"])], mixture], ignore_index=True
    )
    table = BASE[BASE.part.isin(["te8", "foPe"])].merge(values, on=ID, validate="1:m")
    assert len(table) == 2 * 288 * 4
    recorded = observations("stages", False).query("group!='Oil' and method!='truth'").copy()
    recorded["x"] += 192
    recorded["y"] += 192
    recorded = recorded.rename(columns=dict(group="stack", z="depth", x="col0", y="row0"))
    observed = table.query("method=='truth' and region=='centre'").drop(
        columns=TRIANGLE + ["method"]
    )
    observed = observed.merge(recorded, on=columns, validate="1:m")
    filt = table.query("region=='centre' and method=='OilSpan'").sort_values(columns)
    np.testing.assert_allclose(
        matrices(filt),
        matrices(observed.query("method=='OilSpan'").sort_values(columns)),
        atol=2.0e-6,
        rtol=0,
    )
    combined = pd.concat([table, observed.query("method=='measured'")], ignore_index=True)

    def fields(m):
        w = m.sum((1, 2))
        assert w.min() > 0
        v = m / w[:, None, None]
        pi = v.sum(2)
        mixed = 1.0 - np.trace(v, axis1=1, axis2=2)
        diversity = 1.0 - np.sum(pi**2, axis=1)
        return w, np.stack([mixed, diversity, diversity - mixed, pi[:, 0], pi[:, 4]])

    def split(a, b):
        w, x = fields(a)
        t, y = fields(b)
        p = w / w.sum()
        q = t / t.sum()
        total = y @ q - x @ p
        local = (y - x) @ ((p + q) / 2)
        weight = ((x + y) / 2) @ (q - p)
        np.testing.assert_allclose(local + weight, total, atol=1.0e-13, rtol=0)
        return dict(
            initial=x @ p,
            final=y @ q,
            change=total,
            local=local,
            weight=weight,
            start_weights=(y - x) @ p,
            end_weights=(y - x) @ q,
            uniform=(y - x).mean(1),
            fall=(y < x).sum(1),
            initial_total=w.mean(),
            final_total=t.mean(),
            delta_total=(t - w).mean(),
        )

    rows = []
    for (region, method), sub in combined.groupby(["region", "method"]):
        prior = None
        for stage in ["WI", "NPI-006", "NPI-012"]:
            t = sub.loc[sub["stack"] == stage].sort_values(columns)
            assert len(t) == 96
            xyz = t[columns[1:]].to_numpy()
            u = matrices(t)
            if prior is not None:
                a, index = prior
                np.testing.assert_array_equal(index, xyz)
                parts = split(a, u)
                depths = xyz[:, 0]
                drop = [split(a[depths != k], u[depths != k]) for k in np.unique(depths)]
                for key in ("local", "weight", "change"):
                    samples = np.stack([d[key] for d in drop])
                    parts[key + "_low"] = samples.min(0)
                    parts[key + "_high"] = samples.max(0)
                for i, term in enumerate(["mixed", "diversity", "within", "film", "cluster"]):
                    entry = dict(region=region, method=method, stage=stage, term=term)
                    entry.update({k: v[i] if np.ndim(v) else v for k, v in parts.items()})
                    rows.append(entry)
            prior = (u, xyz)
    combined = pd.DataFrame(rows)
    target = combined.query("method=='truth'")
    for _, t in target.groupby(["stage", "term"]):
        np.testing.assert_allclose(t.change, t.change.iloc[0], atol=1.0e-12, rtol=0)
    out["reweight"] = combined


def waterflood(out):
    tab = observations("stages", False)
    rows = []
    parts = []
    for method, sub in tab.groupby("method"):
        last = None
        previous = None
        for stage in ["Oil", "WI", "NPI-006", "NPI-012"]:
            t = sub.loc[sub.group == stage].sort_values(["z", "y", "x"])
            assert len(t) == 96
            u = matrices(t)
            depths = np.unique(t.z)

            def stats(m):
                a = m.mean(0)
                return [a.sum(), 1.0 - a.trace() / a.sum(), 1.0 - ((a.sum(1) / a.sum()) ** 2).sum()]

            def decompose(m):
                # Among connected pairs the probability of choosing field j is
                # proportional to its total, as in the pooled stage statistic.
                _, mixed, null = stats(m)
                level = m.sum((1, 2))
                assert (level > 0).all()
                p = level / level.sum()
                marginal = m.sum(2) / level[:, None]
                same_field = 1.0 - p @ np.sum(marginal**2, axis=1)
                between = null - same_field
                within = same_field - mixed
                # Independent cross-check of both variance components.
                np.testing.assert_allclose(
                    between, p @ np.sum((marginal - p @ marginal) ** 2, axis=1), atol=1e-13
                )
                cov = m / level[:, None, None] - marginal[:, :, None] * marginal[:, None, :]
                assert np.linalg.eigvalsh(cov).min() > -1.0e-10
                np.testing.assert_allclose(within, p @ np.trace(cov, axis1=1, axis2=2), atol=1e-13)
                return np.array([mixed, null, same_field, between, within, *(p @ marginal)])

            total, share, independent = stats(u)
            values = decompose(u)
            leave = np.stack([decompose(u[t.z != k]) for k in depths])
            for j, term in enumerate(
                [
                    "mixed",
                    "independent",
                    "same_field",
                    "between",
                    "within",
                    "film",
                    "corner",
                    "droplet",
                    "column",
                    "cluster",
                ]
            ):
                part = dict(method=method, stage=stage, term=term, value=values[j])
                if previous is not None:
                    change = leave[:, j] - previous[1][:, j]
                    part.update(
                        change=values[j] - previous[0][j],
                        minimum=change.min(),
                        maximum=change.max(),
                    )
                parts.append(part)
            previous = (values, leave)
            by = np.array([stats(u[t.z == k])[1] for k in depths])
            omit = np.array([stats(u[t.z != k])[1] for k in depths])
            row = dict(
                method=method, stage=stage, total=total, mixed=share, independent=independent
            )
            if last is not None:
                row.update(
                    down=int((by < last[0]).sum()),
                    minimum=(omit - last[1]).min(),
                    maximum=(omit - last[1]).max(),
                )
            last = (by, omit)
            rows.append(row)
    out["stages"] = pd.DataFrame(rows)
    out["mixing"] = pd.DataFrame(parts)


def proxy_check(out):
    q = observations("answers")
    g = q.merge(observations("proxy", False), on=ID + ["policy"], validate="1:1")
    assert len(g) == len(q)
    np.testing.assert_allclose(
        g.proxy_before - g.proxy_after, g.proxy_difference, atol=1.0e-12, rtol=0
    )
    np.testing.assert_allclose(
        g.proxy_difference + g.interaction, g.measured_change, atol=1.0e-12, rtol=0
    )
    np.testing.assert_allclose(g.prior_sq - g.sq, g.measured_change, atol=2.0e-6, rtol=0)
    assert (g.interaction.abs() <= 2 * np.sqrt(g.representation * g.movement) + 1.0e-12).all()
    g["gain_pair"] = g.prior_B - g.B
    g["gain_abs"] = g.prior_mae - g.mae
    cols = [
        "exp_form",
        "proxy_before",
        "proxy_after",
        "proxy_difference",
        "interaction",
        "measured_change",
        "representation",
        "movement",
        "exp_pairs",
        "gain_pair",
        "gain_abs",
    ]
    out["proxy"] = average(g, ["region", "policy"], cols)
    out["proxy_rock"] = g.groupby(["region", "rock", "policy"])[cols].mean().reset_index()


def decisions(records, out):
    proxy_check(out)
    queries = observations("answers")
    out["policies"] = average(
        queries,
        ["region", "policy"],
        [
            "prior_B",
            "direct",
            "touch",
            "B",
            "prior_mae",
            "mae",
            "prior_sq",
            "sq",
            "prior_total",
            "total",
            "prior_vsq",
            "vsq",
            "exp_pairs",
            "exp_form",
            "exp_sum",
        ],
    )
    a = queries[queries.policy == "pairs"].copy()
    out["answers"] = average(a, ["region"], ["prior_B", "direct", "touch", "B", "exp_pairs"])
    # eligible is a count of candidates. A missing question has query = -1.
    assert ((a["query"] >= 0) == (a.eligible > 0)).all()
    selected = queries[(queries["query"] >= 0) & queries.policy.isin(["pairs", "unet"])]
    assert selected.observed.isin([0, 1]).all() and selected.prob.between(0.0, 1.0).all()
    out["selected"] = average(selected, ["region", "policy"], ["observed", "prob"]).merge(
        selected.groupby(["region", "policy"]).size().rename("count").reset_index(),
        on=["region", "policy"],
    )
    for p in ["weighted", "uncertainty", "variance", "sum", "forms"]:
        b = queries[queries.policy == p].set_index(ID)
        a[p + "_B"] = b.loc[pd.MultiIndex.from_frame(a[ID]), "B"].to_numpy()
        for s in ["vsq"] if p == "sum" else ["sq", "mae"] if p == "forms" else []:
            a[p + "_" + s] = b.loc[pd.MultiIndex.from_frame(a[ID]), s].to_numpy()
    for _, t in a.groupby("region"):
        compare(records, "answers", "B", ["direct", "touch", "prior_B"], t)
        compare(
            records,
            "choices",
            "B",
            [p + "_B" for p in ["weighted", "uncertainty", "variance", "sum", "forms"]],
            t,
        )
        for col in ["sum_vsq", "forms_sq", "forms_mae"]:
            s = col.split("_")[1]
            compare(records, "answer_matrix", col, ["prior_" + s, s], t)
    joints = observations("joints")
    for (region, policy), t in joints.groupby(["region", "policy"]):
        names = ["resnet"]
        if region in ("centre", "rim"):
            names.append("binary")
        compare(records, "same_observation", "B", names, t, policy)
        compare(records, "joint_rule", "B", ["clip", "tree", "fixed"], t, policy)
        if len(names) == 2 and policy == "pairs":
            compare(
                records,
                "four",
                "four",
                ["product", "projected", "residual"],
                t.dropna(subset=["four"]),
            )
    out["joints"] = average(
        joints,
        ["region", "policy"],
        [
            "B",
            "clip",
            "tree",
            "fixed",
            "resnet_prior",
            "resnet",
            "binary_prior",
            "binary",
            "direct",
            "touch",
            "resnet_direct",
            "resnet_incident",
            "binary_direct",
            "binary_incident",
            "larger_prior",
            "larger_direct",
            "larger_incident",
            "larger",
            "minimum",
            "middle",
            "maximum",
            "free",
            "free4",
        ],
    )
    q4 = joints.dropna(subset=["four"])
    out["quartets"] = average(
        q4, ["region"], ["four", "product", "projected", "residual", "violated"]
    )
    out["fallback"] = (
        joints.groupby(["region", "policy"])[
            ["fallback", "resnet_fallback", "binary_fallback", "larger_fallback"]
        ]
        .sum(min_count=1)
        .reset_index()
    )
    single = observations("one_search")
    out["single_search"] = average(
        single, ["region", "policy"], ["cost", "planes", "proved", "condition", "project", "both"]
    )
    multi = observations("several_searches")
    out["searches"] = average(
        multi, ["region", "rule", "allowance"], ["actual", "planes", "prior", "after", "nine"]
    )
    for src, label, mode, col, primary, refs in [
        (single, "single_trace", "policy", "both", "pairs", ["weighted", "uncertainty", "unet"]),
        (multi.query("allowance==4"), "area", "rule", "after", "repeat", ["single", "variance"]),
    ]:
        t = src[src[mode] == primary].copy()
        for name in refs:
            q = src[src[mode] == name].set_index(ID)
            t[name] = q.loc[pd.MultiIndex.from_frame(t[ID]), col].to_numpy()
        for _, g in t.groupby("region"):
            compare(records, label, col, refs + (["project"] if mode == "policy" else ["nine"]), g)
    q = observations("questions")
    out["timings"] = pd.DataFrame(
        [
            {
                "fields": len(q),
                "candidates": q.candidates.sum(),
                "valid": q.valid.sum(),
                "visited": q.visits.sum(),
                "old_s": q.old.sum(),
                "new_s": q.new.sum(),
                "max_difference": q.disagreement.abs().max(),
            }
        ]
    )


def geometry(records, out):
    win = observations("windows", False).rename(
        columns={"s": "pitch", "z": "depth", "test": "region"}
    )
    win["field"] = np.arange(len(win))
    win["part"] = win["region"]
    for group, t in win.groupby("region"):
        if group != "end":
            compare(records, "windows", "C", ["resenc", "mixture"], t, lengths=(2, 3))
    out["windows"] = average(win, ["region"], ["C", "resenc", "mixture"])
    c = observations("context")
    np.testing.assert_array_equal(c[["n_same", "n_turn", "n_touch", "n_diff"]].sum(axis=1), c.pairs)
    out["contexts"] = average(
        c, ["region"], ["small_local", "wide_local", "small_full", "wide_full"]
    )
    out["contexts"]["pairs"] = c.pairs.sum()
    out["contexts"]["connected"] = (c.pairs - c.n_diff).sum()
    out["contexts"]["detours"] = (c.n_touch + c.n_turn).sum()
    out["contexts"]["on_plane"] = c.n_touch.sum()
    wide = win[win.region == "wide"].copy()
    wide["across"] = 1 - wide.same_square / wide.all_pairs
    wide["detour"] = 1 - wide.local_pairs / wide.same_square
    fractions = wide.groupby("rock")[["across", "detour"]].mean()
    detours = c.groupby("rock")[["small_pos_turn", "wide_pos_turn", "mass_turn"]].sum()
    assert (detours.mass_turn > 0).all()
    prob = detours[["small_pos_turn", "wide_pos_turn"]].div(detours.mass_turn, axis=0)
    scores = c.groupby("rock")[["small_local", "wide_local", "small_full", "wide_full"]].mean()
    counts = c.groupby("rock")[["n_same", "n_turn", "n_touch"]].sum()
    out["cuts"] = pd.concat([fractions, counts, scores, prob], axis=1).reset_index()
    d = observations("density")
    out["density"] = average(d[(d.common >= 2) & (d.rate == 0)], ["m"], ["err", "res", "fixed"])
    out["label_noise"] = average(d[d.m == 5], ["rate"], ["err", "res", "noise"])
    for (m, r), t in d.groupby(["m", "rate"]):
        if r == 0 and m == 5:
            continue
        x = t if m == 5 else t[t.common >= 2]
        view = (
            x.groupby(ID, as_index=False)[["err", "res"]].mean().merge(LOOK, on=ID, validate="1:1")
        )
        compare(records, "density", "err", ["res"], view, f"{m} sections / {r}%")
    a = observations("other_masks", False)
    assert len(a) == 1849 and not a.duplicated(["group", "z", "y", "x", "s", "w"]).any()
    for rule, number in (("pairs", 1841), ("vol", 1849)):
        ask, ans = a[rule + "_q"], a[rule + "_answer"]
        assert ((ask >= -1) & (ask < a.n * (a.n - 1) // 2)).all()
        assert ans.isin([-1, 0, 1]).all() and (ask.eq(-1) == ans.eq(-1)).all()
        assert int(ask.ge(0).sum()) == number
        for name in ("_d", "_t", "_b"):
            np.testing.assert_allclose(
                a.loc[ask < 0, rule + name], a.loc[ask < 0, "prior"], atol=1e-12
            )
    out["binary"] = (
        a.groupby("setting")[
            [
                "sdf_B",
                "vol_B",
                "clvol_B",
                "gat",
                "gps",
                "prior",
                "err",
                "section_err",
                "pairs_d",
                "pairs_t",
                "pairs_b",
                "vol_d",
                "vol_t",
                "vol_b",
            ]
        ]
        .mean()
        .reset_index()
    )
    out["binary"]["fields"] = a.groupby("setting").size().reindex(out["binary"].setting).to_numpy()
    for prefix in ("vol", "pairs"):
        av = out["binary"]
        av[prefix + "_extra"] = av[prefix + "_t"] - av[prefix + "_b"]
        av[prefix + "_reduction"] = 100 * av[prefix + "_extra"] / av[prefix + "_t"]
    rev = (
        observations("reversals")
        .groupby(["rock", "method"])[
            ["n_direct", "n_back", "n_beyond", "positive", "back", "outside"]
        ]
        .sum()
        .reset_index()
    )
    rev["connected"] = rev.n_direct + rev.n_back
    rev["count_fraction"] = rev.n_back / rev.connected
    rev["weight_fraction"] = rev.back / rev.positive
    rev["excursion_count"] = rev.n_beyond / rev.connected
    rev["excursion_weight"] = rev.outside / rev.positive
    out["reversals"] = rev
    g = observations("routes")
    out["routes"] = (
        g.groupby(["rock", "method"])[["brier", "loss_straight", "loss_bend", "loss_out"]]
        .mean()
        .reset_index()
    )


def reference_tables(out):
    fields = observations("census", False)
    assert fields[ID].duplicated().sum() == 0
    included = fields.n.ge(2)
    assert (fields.n_pairs == fields.n * (fields.n - 1) // 2).all()
    by = ["part", "sample"]
    tab = fields.assign(empty=fields.n.eq(0), singleton=fields.n.eq(1), eligible=included)
    groups = tab.groupby(by, sort=False)
    census = groups[["empty", "singleton", "eligible"]].sum()
    census["fields"] = groups.size()
    census["depths"] = groups.z.nunique()
    for key, g in groups:
        if key[1].startswith("K,"):
            census.loc[key, "depths"] = len(g[["group", "z"]].drop_duplicates())
    counts = fields[included].groupby(by)[["n", "n_pairs", "p_pairs"]].sum()
    out["census"] = census.join(counts).reset_index()
    paired = observations("delineations")
    out["delineations"] = (
        paired.groupby("rock")[
            [
                "dice",
                "in_marked",
                "in_archive",
                "different_mass",
                "disagree",
                "vol",
                "archive",
                "gap",
            ]
        ]
        .mean()
        .reset_index()
    )
    bins = average(
        observations("calibration"),
        ["region", "method", "bin"],
        ["mass", "forecast", "observed", "score"],
    )
    np.testing.assert_allclose(bins.groupby(["region", "method"]).mass.sum(), 1.0)
    bins["p"] = bins.forecast / bins.mass
    bins["rate"] = bins.observed / bins.mass
    bins["gap"] = abs(bins.forecast - bins.observed)
    out["calibration"] = bins
    out["lateral_sensitivity"] = observations("lateral_sensitivity", False)


def independent_check(out):
    t = observations("transfer", False)
    ids = ["scan", "field"]
    visits = t.drop_duplicates(ids)
    assert sorted(t.scan.unique().tolist()) == list(range(7, 29, 3))
    assert visits.groupby("scan").size().eq(324).all()
    np.testing.assert_array_equal(visits.field.to_numpy(), np.tile(np.arange(324), 8))
    np.testing.assert_array_equal(visits.z, 9 + 33 * (visits.field // 9))
    np.testing.assert_array_equal(visits.y, 160 + 160 * (visits.field % 9 // 3))
    np.testing.assert_array_equal(visits.x, 160 + 160 * (visits.field % 3))
    np.testing.assert_array_equal(visits.layer, visits.field // 9)
    np.testing.assert_array_equal(t.phase.eq("drainage"), t.scan.isin([7, 13, 19, 25]))
    assert (visits.islands >= 0).all()
    g = t[t.islands >= 2].copy()
    assert g.groupby(ids).size().eq(8).all()
    assert not g.duplicated(ids + ["policy", "method"]).any()
    assert g.groupby(ids + ["policy"]).question.nunique().eq(1).all()
    assert g.groupby(ids + ["policy"]).answer.nunique().eq(1).all()
    assert g.groupby(ids + ["method"]).before.nunique().eq(1).all()
    absent = g.question.lt(0)
    assert g.loc[absent, "answer"].eq(-1).all()
    assert (g.loc[absent, "full"] == g.loc[absent, "before"]).all()
    assert (g.loc[absent, "incident"] == g.loc[absent, "before"]).all()
    assert g.loc[~absent, "answer"].isin([0, 1]).all()
    assert (g.question < g.eligible).all()
    assert np.isfinite(g[["before", "incident", "full"]]).all().all()
    g["drop"] = g.before - g.full
    g["extra"] = g.incident - g.full
    g["asked"] = ~absent
    g["positive"] = g.answer.eq(1)
    g["worse"] = g.extra < -1.0e-12
    out["transfer_counts"] = (
        visits.groupby(["phase", "scan"])
        .agg(
            fields=("field", "size"),
            empty=("islands", lambda v: (v == 0).sum()),
            single=("islands", lambda v: (v == 1).sum()),
            eligible=("islands", lambda v: (v >= 2).sum()),
            total=("islands", "sum"),
            inside=("outside", lambda v: (v == 0).sum()),
        )
        .reset_index()
    )
    metrics = ["before", "incident", "full", "drop", "extra"]

    def means(d, keys):
        group = d.groupby(keys)
        av = group[metrics].mean()
        av["n"] = group.size()
        av["percent"] = 100 * av.extra / av.incident
        return av.join(group[["asked", "positive", "disjoint", "worse"]].sum()).reset_index()

    out["transfer_means"] = means(g, ["phase", "policy", "method"])
    out["transfer_inside"] = means(g.query("outside == 0"), ["phase", "policy", "method"])
    out["transfer_scans"] = means(g, ["phase", "scan", "policy", "method"])
    out["transfer_depth"] = means(g, ["phase", "layer", "policy", "method"])
    rows = []
    focus = g[g.method == "graph"].copy()
    for step in (2, 3):
        n = 36 // step
        focus["block"] = focus.layer // step
        rng = np.random.default_rng(70810 + step)
        freq = rng.multinomial(n, np.full(n, 1 / n), size=30000)
        for phase in ["drainage", "imbibition"]:
            for policy in ["vol", "graph"]:
                part = focus[(focus.phase == phase) & (focus.policy == policy)]
                h = part.groupby("block").extra.agg(["size", "sum"]).reindex(range(n), fill_value=0)
                denom = freq @ h["size"]
                a = np.asarray(freq @ h["sum"])
                ok = denom > 0
                lo, hi = np.quantile(a[ok] / denom[ok], [0.025, 0.975])
                pieces = h["sum"].to_numpy() / h["size"].sum()
                assert abs(pieces.sum() - part.extra.mean()) < 1e-12
                rows.append(
                    dict(
                        phase=phase,
                        policy=policy,
                        length=step,
                        blocks=n,
                        occupied=(h["size"] > 0).sum(),
                        wins=(pieces > 1.0e-14).sum(),
                        gain=pieces.sum(),
                        low=lo,
                        high=hi,
                        p=exact_p(pieces),
                    )
                )
    r = pd.DataFrame(rows)
    r["adjusted"] = r.groupby("length").p.transform(adjust)
    out["transfer_test"] = r


def report():
    results, tests = {}, []
    reference_tables(results)
    experimental(tests, results)
    matrix_answers(tests, results)
    omission_modules(tests, results)
    path_rules(tests, results)
    arithmetic(tests, results)
    evaluate_matrices(tests, results)
    waterflood(results)
    reweight(results)
    connection_swap(tests, results)
    anchor_checks(results)
    independent_check(results)
    geometry(tests, results)
    decisions(tests, results)
    tab = pd.DataFrame(tests)
    tab["adjusted"] = tab.groupby(["family", "length"]).p.transform(adjust)
    cmp = tab[(tab.family == "main") & (tab.length == 2)].set_index(["region", "control"])
    ref = pd.read_csv(ROOT / "benchmark" / "comparisons.csv").set_index(["region", "model"])
    np.testing.assert_allclose(
        cmp[["ours", "other", "effect", "low", "high", "p", "adjusted"]],
        ref.loc[cmp.index, ["ours", "other", "effect", "low", "high", "p", "holm"]],
        atol=1.0e-10,
    )
    results["paired"] = tab
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, help="Write all derived tables to a new directory.")
    args = p.parse_args()
    with threadpool_limits(1):
        out = report()
    for title in [
        "main_means",
        "stages",
        "contexts",
        "answers",
        "windows",
        "retraining",
        "new_seeds",
    ]:
        if title in out:
            print(title)
            print(out[title].round(6).to_string(index=False))
    if args.output:
        args.output.mkdir(exist_ok=False, parents=True)
        for title, v in out.items():
            v.to_csv(args.output / (title + ".csv"), index=False)
        print(len(out), "tables written to", args.output)
