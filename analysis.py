"""Select ACSIncome models on validation data, then evaluate the frozen selections."""

import argparse
import csv
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np


FAMILIES = ("logistic", "tree")
TOLERANCES = (0.005, 0.01, 0.02)
GROUPS = (1, 2)  # ACS SEX codes: 1 = male, 2 = female.
BOOTSTRAP_REPS = 1000
BOOTSTRAP_SEED = 43
PRIMARY = "all_1pp"


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_predictions(path, ids):
    rows = read_rows(path)
    expected = {"row_id", "y", "sex", *ids}
    if not rows or set(rows[0]) != expected:
        raise ValueError(f"{path.name} must contain row_id, y, sex and the candidate IDs")
    row_ids = [r["row_id"] for r in rows]
    if len(set(row_ids)) != len(rows):
        raise ValueError(f"{path.name} has duplicate row identifiers")
    y = np.array([int(r["y"]) for r in rows])
    sex = np.array([int(r["sex"]) for r in rows])
    pred = np.array([[int(r[mid]) for mid in ids] for r in rows])
    if not np.isin(pred, [0, 1]).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Predictions and labels must be binary")
    if not np.isin(sex, GROUPS).all():
        raise ValueError("Expected ACS SEX values 1 and 2")
    if any(not ((sex == g) & (y == label)).any() for g in GROUPS for label in (0, 1)):
        raise ValueError("Each sex-by-label stratum must contain observations")
    return row_ids, y, sex, pred.astype(np.uint8)


def candidate_list(out):
    rows = read_rows(out / "candidates.csv")
    if not rows:
        raise ValueError("Empty candidate table")
    ids = [r["model_id"] for r in rows]
    families = [r["family"] for r in rows]
    if len(set(ids)) != len(ids) or set(families) != set(FAMILIES):
        raise ValueError("Expected unique candidate IDs and logistic/tree model families")
    return ids, families


def selection_counts(y, sex, pred):
    """Common integer denominators keep exact ties and inclusive boundaries reproducible."""
    pos, neg = int(sum(y)), int(len(y) - sum(y))
    tp = pred[y == 1].sum(axis=0, dtype=np.int64)
    tn = (1 - pred[y == 0]).sum(axis=0, dtype=np.int64)
    group_pos = [(sex == group) & (y == 1) for group in GROUPS]
    tp1, tp2 = [pred[m].sum(axis=0, dtype=np.int64) for m in group_pos]
    n1, n2 = [int(m.sum()) for m in group_pos]
    return tp * neg + tn * pos, 2 * pos * neg, np.abs(tp1 * n2 - tp2 * n1)


def select(accuracy_num, denominator, gap_num, indices, tolerance):
    eligible = np.array(indices, dtype=int)
    a = int(eligible[np.argmax(accuracy_num[eligible])])
    limit = Fraction(str(tolerance))
    loss = accuracy_num[a] - accuracy_num[eligible]
    pool = eligible[loss * limit.denominator <= denominator * limit.numerator]
    b = int(pool[np.argmin(gap_num[pool])])
    return a, b, pool


def make_settings(y, sex, pred, ids, families):
    numerators, denom, gaps = selection_counts(y, sex, pred)
    settings = {}
    for family in ("all", *FAMILIES):
        indices = [i for i, f in enumerate(families) if family == "all" or f == family]
        for tolerance in TOLERANCES:
            a, b, pool = select(numerators, denom, gaps, indices, tolerance)
            settings[f"{family}_{100 * tolerance:g}pp"] = {
                "family": family, "tolerance": tolerance, "a": ids[a], "b": ids[b],
                "pool": [ids[i] for i in pool], "pool_size": len(pool),
            }
    return settings


def selection_inputs(out):
    return {
        name: hashlib.sha256((out / name).read_bytes()).hexdigest()
        for name in ("candidates.csv", "validation_predictions.csv")
    }


def freeze_selection(output_dir):
    out = Path(output_dir)
    ids, families = candidate_list(out)
    _, y, sex, pred = read_predictions(out / "validation_predictions.csv", ids)
    frozen = {
        "selection_inputs_sha256": selection_inputs(out),
        "settings": make_settings(y, sex, pred, ids, families),
    }
    path = out / "frozen_selection.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != frozen:
        raise ValueError("Frozen selection differs; use a new results directory for a new experiment")
    write_json(path, frozen)
    return frozen


def group_masks(y, sex):
    return {(g, t): (sex == g) & (y == t) for g in GROUPS for t in (0, 1)}


def means_by_stratum(matrix, masks):
    return {key: matrix[mask].mean(axis=0) for key, mask in masks.items()}


def model_metrics(rates, counts):
    """rates[g,t] is P(model predicts 1 | sex=g, y=t), possibly per bootstrap draw."""
    tpr = sum(counts[g, 1] * rates[g, 1] for g in GROUPS) / sum(counts[g, 1] for g in GROUPS)
    fpr = sum(counts[g, 0] * rates[g, 0] for g in GROUPS) / sum(counts[g, 0] for g in GROUPS)
    return {
        "accuracy": (tpr + 1 - fpr) / 2,
        "tpr_sex1": rates[1, 1], "tpr_sex2": rates[2, 1],
        "fpr_sex1": rates[1, 0], "fpr_sex2": rates[2, 0],
        "tpr_gap": np.abs(rates[1, 1] - rates[2, 1]),
        "fpr_gap": np.abs(rates[1, 0] - rates[2, 0]),
    }


def per_model(y, sex, pred):
    masks = group_masks(y, sex)
    return model_metrics(means_by_stratum(pred, masks), {k: int(m.sum()) for k, m in masks.items()})


def individual_indicators(pred, a, b, pool):
    return pred[:, a] != pred[:, b], (pred[:, pool] != pred[:, [a]]).any(axis=1)


def make_observables(pred, ids, selections):
    """Collect all per-row indicators once so intervals use the same paired resamples."""
    columns = [pred]
    by_setting = {}
    lookup = {mid: i for i, mid in enumerate(ids)}
    for i, (key, setting) in enumerate(selections.items()):
        a, b = lookup[setting["a"]], lookup[setting["b"]]
        pool = [lookup[mid] for mid in setting["pool"]]
        disagreement, ambiguity = individual_indicators(pred, a, b, pool)
        columns.extend([disagreement[:, None], ambiguity[:, None]])
        by_setting[key] = (a, b, pool, len(ids) + 2 * i, len(ids) + 2 * i + 1)
    return np.hstack(columns), by_setting


def bootstrap_strata(matrix, masks):
    """Resample joint prediction patterns within strata, equivalent to paired row resampling."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    rates = {}
    for key, mask in masks.items():
        patterns, frequencies = np.unique(matrix[mask], axis=0, return_counts=True)
        n = int(mask.sum())
        repeats = rng.multinomial(n, frequencies / n, size=BOOTSTRAP_REPS)
        rates[key] = (repeats.astype(float) @ patterns.astype(float)) / n
    return rates


def setting_metrics(rates, counts, indices):
    a, b, pool, disagreement, ambiguity = indices
    per_model_rates = model_metrics(rates, counts)
    metrics = {}
    for name, values in per_model_rates.items():
        metrics[f"a_{name}"] = values[..., a]
        metrics[f"b_{name}"] = values[..., b]
        metrics[f"delta_{name}"] = values[..., b] - values[..., a]
    gaps = per_model_rates["tpr_gap"][..., pool]
    metrics["pool_min_gap"] = gaps.min(axis=-1)
    metrics["pool_max_gap"] = gaps.max(axis=-1)
    metrics["pool_width"] = metrics["pool_max_gap"] - metrics["pool_min_gap"]
    for name, idx in (("disagreement", disagreement), ("ambiguity", ambiguity)):
        count = sum(counts.values())
        metrics[name] = sum(n * rates[k][..., idx] for k, n in counts.items()) / count
        for group in GROUPS:
            cells = [(group, t) for t in (0, 1)]
            group_n = sum(counts[k] for k in cells)
            metrics[f"{name}_sex{group}"] = sum(counts[k] * rates[k][..., idx] for k in cells) / group_n
    return metrics


def change_counts(y, sex, pred, indices):
    a, b, pool, _, _ = indices
    first, second = pred[:, a], pred[:, b]
    different, ambiguous = individual_indicators(pred, a, b, pool)
    rows = []
    for g in ("all", *GROUPS):
        for label in ("all", 0, 1):
            m = np.ones(len(y), dtype=bool)
            if g != "all":
                m &= sex == g
            if label != "all":
                m &= y == label
            rows.append({
                "sex": g, "label": label, "n": int(sum(m)),
                "a0_b1": int(np.sum(m & (first == 0) & (second == 1))),
                "a1_b0": int(np.sum(m & (first == 1) & (second == 0))),
                "disagreement_n": int(np.sum(m & different)), "ambiguity_n": int(np.sum(m & ambiguous)),
            })
    return rows


def plot_candidates(out, ids, families, selected, test):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(6.25, 3.05), layout="constrained")
    x, y = test["accuracy"] * 100, test["tpr_gap"] * 100
    pool = [ids.index(mid) for mid in selected["pool"]]
    handles = []
    for family, shape, color, label in (
        ("logistic", "o", "#087F8C", "Logistic regression"), ("tree", "^", "#475582", "Decision tree"),
    ):
        idx = [i for i in pool if families[i] == family]
        if idx:
            ax.scatter(x[idx], y[idx], marker=shape, color=color, s=32, alpha=0.78, lw=0.3, zorder=3)
            handles.append(Line2D([], [], marker=shape, color=color, lw=0, label=label, markersize=6))
    for role, shape, color, size in (("a", "s", "#A4371B", 145), ("b", "D", "#292422", 100)):
        i = ids.index(selected[role])
        ax.scatter(x[i], y[i], s=size, marker=shape, facecolors="none", edgecolors=color, lw=1.5, zorder=4)
        handles.append(Line2D([], [], marker=shape, lw=0, markerfacecolor="none", markeredgecolor=color,
                              label=f"{role.upper()} ({ids[i]})", markersize=7))
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.015), borderaxespad=0,
              ncol=len(handles), frameon=False, fontsize=8, handletextpad=0.12, columnspacing=1.1)
    ax.set(xlabel="Test balanced accuracy (%)", ylabel="Absolute test TPR gap (pp)")
    ax.grid(color="#D9DFE1", linewidth=0.6, alpha=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.margins(x=0.12, y=0.16)
    if ax.get_ylim()[0] < 0:
        ax.set_ylim(bottom=0)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    fig.savefig(out / "figure.pdf", metadata={"CreationDate": None})
    fig.savefig(out / "figure.png", dpi=220)
    plt.close(fig)


def analyze(output_dir):
    out = Path(output_dir)
    ids, families = candidate_list(out)
    selection = json.loads((out / "frozen_selection.json").read_text(encoding="utf-8"))
    if selection["selection_inputs_sha256"] != selection_inputs(out):
        raise ValueError("Validation inputs have changed since selection was frozen")
    settings = selection["settings"]
    vid, vy, vg, vp = read_predictions(out / "validation_predictions.csv", ids)
    tid, y, sex, pred = read_predictions(out / "test_predictions.csv", ids)
    if set(vid).intersection(tid):
        raise ValueError("Detected overlap between test and validation row IDs")
    if make_settings(vy, vg, vp, ids, families) != settings:
        raise ValueError("Stored model selections are inconsistent with validation predictions")
    val_model, test_model = per_model(vy, vg, vp), per_model(y, sex, pred)
    model_rows, selected_rows = [], []
    for split, stats in (("validation", val_model), ("test", test_model)):
        for i, mid in enumerate(ids):
            row = {"model_id": mid, "family": families[i], "split": split,
                   **{k: float(v[i]) for k, v in stats.items()}}
            model_rows.append(row)
            for role in ("a", "b"):
                if mid == settings[PRIMARY][role]:
                    selected_rows.append({"role": role.upper(), **row})
    write_rows(out / "all_model_metrics.csv", model_rows)
    write_rows(out / "selected_models.csv", selected_rows)

    matrix, indexed = make_observables(pred, ids, settings)
    masks = group_masks(y, sex)
    counts = {k: int(mask.sum()) for k, mask in masks.items()}
    rates = means_by_stratum(matrix, masks)
    bootstrap = bootstrap_strata(matrix, masks)
    interval_rows, sensitivity_rows, summaries = [], [], {}
    for key, selection_info in settings.items():
        point = {k: float(v) for k, v in setting_metrics(rates, counts, indexed[key]).items()}
        samples = setting_metrics(bootstrap, counts, indexed[key])
        intervals = {k: np.quantile(v, [0.025, 0.975]).tolist() for k, v in samples.items()}
        for metric, ci in intervals.items():
            interval_rows.append({"setting": key, "metric": metric, "estimate": point[metric], "lo": ci[0], "hi": ci[1]})
        summaries[key] = {**selection_info, "metrics": point, "intervals": intervals}
        sensitivity_rows.append({
            "setting": key, "family": selection_info["family"], "tolerance": selection_info["tolerance"],
            "pool_size": selection_info["pool_size"], "a": selection_info["a"], "b": selection_info["b"], **point,
        })
    change_rows = change_counts(y, sex, pred, indexed[PRIMARY])
    write_rows(out / "sensitivity.csv", sensitivity_rows)
    write_rows(out / "intervals.csv", interval_rows)
    write_rows(out / "changes_by_sex_label.csv", change_rows)
    group_counts = []
    for split, labels, groups in (("validation", vy, vg), ("test", y, sex)):
        group_counts.extend({"split": split, "sex": g, "y": t, "n": int(m.sum())}
                            for (g, t), m in group_masks(labels, groups).items())
    write_rows(out / "group_counts.csv", group_counts)
    result = {"primary": summaries[PRIMARY], "settings": summaries, "primary_changes": change_rows,
              "bootstrap_reps": BOOTSTRAP_REPS, "bootstrap_seed": BOOTSTRAP_SEED,
              "selected_models": selected_rows, "group_counts": group_counts}
    write_json(out / "results.json", result)
    plot_candidates(out, ids, families, settings[PRIMARY], test_model)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "analyze"))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    (freeze_selection if args.stage == "freeze" else analyze)(args.out)
