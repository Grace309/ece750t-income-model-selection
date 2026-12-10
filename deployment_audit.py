"""Freeze a validation-matched threshold, then audit a model switch on fresh households."""

import argparse
import json
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from folktables.acs import adult_filter
from threadpoolctl import threadpool_limits

from analysis import PRIMARY, per_model, selection_inputs
from run_study import ARCHIVE_HASH, FEATURES, MEMBER, census_archive, sha256, write_json


GROUPS = (1, 2)
DESIGNS = ("random", "by_sex", "disagreement")
BUDGETS = (100, 200, 500)
REPEATS = 500
SEED = 20261203


def matched_threshold(scores, target):
    """Inclusive thresholds preserve tied scores. Include the all-negative decision."""
    values = np.unique(np.append(scores, [0.5, np.nextafter(max(scores), np.inf)]))
    counts = len(scores) - np.searchsorted(np.sort(scores), values, side="left")
    i = np.lexsort((-values, abs(values - 0.5), abs(counts - target)))[0]
    return float(values[i]), int(counts[i])


def scores_for(fitted, mid, frame):
    transforms, models = fitted
    family, estimator = models[mid]
    return estimator.predict_proba(transforms[family].transform(frame[FEATURES]))[:, 1]


def freeze(source, out, raw, fitted):
    original = json.loads((source / "frozen_selection.json").read_text())
    if original["selection_inputs_sha256"] != selection_inputs(source):
        raise ValueError("Original validation inputs have changed.")
    selected = original["settings"][PRIMARY]
    val = pd.read_csv(source / "validation_predictions.csv")
    split = pd.read_csv(source / "split_membership.csv")
    if set(val.row_id) != set(split.loc[split.split == "validation", "row_id"]):
        raise ValueError("Validation IDs differ from the split manifest.")
    scores = {}
    for role in ("a", "b"):
        mid = selected[role]
        scores[role] = scores_for(fitted, mid, raw.loc[val.row_id])
        if not np.array_equal(scores[role] >= 0.5, val[mid]):
            raise ValueError(f"Validation predictions differ for {mid}.")
    target = int(sum(scores["b"] >= 0.5))
    threshold, matched = matched_threshold(scores["a"], target)
    protocol = {
        "a": selected["a"], "b": selected["b"], "source_sha256": ARCHIVE_HASH,
        "split_sha256": sha256(source / "split_membership.csv"),
        "fitted_sha256": sha256(source / "fitted.joblib"),
        "validation_n": len(val), "validation_b_positive": target,
        "validation_adjusted_a_positive": matched, "adjusted_a_threshold": threshold,
        "threshold_rule": "Closest B positive count on validation, then closest to 0.5, then higher threshold; inclusive.",
        "cohort": "All eligible people in the source archive with no original-sample household ID.",
        "estimand": "1000 times net additional false negatives (B minus A) divided by total people in each sex group.",
        "designs": list(DESIGNS), "budgets": list(BUDGETS), "replicates": REPEATS, "seed": SEED,
        "allocation": "Uniform people; equal sex quotas; same sex quotas proportional to the two disagreement directions within sex. Without replacement.",
        "primary_comparison": "Sex-specific sampling RMSE at 200 labels; curves at 100, 200 and 500.",
        "threshold_comparison": "A, adjusted A and B: positive rate, group TPR/FPR, absolute gaps, BA and pairwise disagreements on the same people.",
    }
    path = out / "protocol.json"
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError("A different protocol already exists. Choose a new output directory.")
    write_json(path, protocol)
    return protocol


def score_cohort(raw, split, fitted, protocol, out):
    if split.row_id.duplicated().any() or len(split) != 20_000:
        raise ValueError("Unexpected original split manifest.")
    old_households = raw.loc[split.row_id, "SERIALNO"]
    eligible = adult_filter(raw)
    people = eligible.loc[~eligible.SERIALNO.isin(old_households)]
    if people.index.isin(split.row_id).any() or people.SERIALNO.isna().any():
        raise ValueError("Invalid household holdout.")
    a = scores_for(fitted, protocol["a"], people)
    b = scores_for(fitted, protocol["b"], people)
    records = pd.DataFrame({"row_id": people.index, "sex": people.SEX,
                            "a": a >= 0.5, "adjusted_a": a >= protocol["adjusted_a_threshold"],
                            "b": b >= 0.5, "y": people.PINCP > 50000}, index=people.index).astype(int)
    records.to_csv(out / "cohort.csv", index=False)
    write_json(out / "cohort_info.json", {"people": len(people), "households": people.SERIALNO.nunique(),
                                         "eligible_before_exclusion": len(eligible),
                                         "cohort_sha256": sha256(out / "cohort.csv")})


def sampling_cells(sex, direction, design, budget):
    """Build all sampling allocations from group and predicted labels only."""
    if design == "random":
        return [(np.arange(len(sex)), budget)]
    cells = []
    for g in GROUPS:
        group = np.flatnonzero(sex == g)
        quota = budget // 2
        if design == "by_sex":
            cells.append((group, quota))
            continue
        down = group[direction[group] == 1]
        up = group[direction[group] == -1]
        if quota >= len(down) + len(up):
            cells.extend((rows, len(rows)) for rows in (down, up) if len(rows))
            spare = quota - len(down) - len(up)
            if spare:
                cells.append((group[direction[group] == 0], spare))
            continue
        n_down = round(quota * len(down) / (len(down) + len(up)))
        lower = max(int(bool(len(down))), quota - len(up))
        upper = min(len(down), quota - int(bool(len(up))))
        n_down = min(max(n_down, lower), upper)
        cells.extend((rows, n) for rows, n in ((down, n_down), (up, quota - n_down)) if len(rows))
    if sum(n for _, n in cells) != budget or any(not 0 < n <= len(rows) for rows, n in cells):
        raise ValueError("Invalid label allocation.")
    return cells


def simulate_audits(frame, budgets=None):
    sex = frame.sex.to_numpy()
    direction = (frame.a - frame.b).to_numpy()
    y = frame.y.to_numpy()
    group_n = np.array([(sex == g).sum() for g in GROUPS])
    draws, summary = [], []
    for budget in BUDGETS if budgets is None else budgets:
        for design_index, design in enumerate(DESIGNS):
            cells = sampling_cells(sex, direction, design, budget)
            rng = np.random.default_rng([SEED, budget, design_index])
            estimates = np.zeros((REPEATS, len(GROUPS)))
            for repeat in range(REPEATS):
                for rows, sample_n in cells:
                    sampled = rng.choice(rows, size=sample_n, replace=False)
                    contribution = y[sampled] * direction[sampled]
                    totals = np.bincount(sex[sampled], weights=contribution, minlength=3)[1:3]
                    estimates[repeat] += (len(rows) / sample_n) * totals
            estimates *= 1000 / group_n
            for j, g in enumerate(GROUPS):
                # Full labels are opened here for evaluation of the sampling design.
                outcome = (sex == g) * direction * y
                truth = 1000 * outcome.sum() / group_n[j]
                variance = sum(len(rows)**2 * (1 - n / len(rows)) * outcome[rows].var(ddof=1) / n
                               for rows, n in cells if n < len(rows))
                delta = estimates[:, j] - truth
                summary.append(dict(budget=budget, design=design, sex=g, people=group_n[j],
                                    truth=truth, bias=delta.mean(), mae=abs(delta).mean(),
                                    rmse=np.sqrt(np.mean(delta**2)), exact_sd=1000*np.sqrt(variance)/group_n[j]))
                draws.extend(dict(budget=budget, design=design, sex=g, draw=i,
                                  estimate=est) for i, est in enumerate(estimates[:, j], 1))
    return pd.DataFrame(draws), pd.DataFrame(summary)


def plot_audit(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # Sized for about 0.6 of the report's text width so that fonts print near 8 pt.
    with plt.rc_context({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8}):
        fig, axes = plt.subplots(1, 2, sharey=True, figsize=(4.4, 1.9), layout="constrained")
        styles = zip(DESIGNS, ("Random", "Equal sex quotas", "Targeted disagreements"),
                     ("#294c73", "#995221", "#08756b"), ("o", "^", "s"))
        for design, label, color, marker in styles:
            for axis, g, title in zip(axes, GROUPS, ("Male-coded records", "Female-coded records")):
                sub = summary[(summary.design == design) & (summary.sex == g)]
                axis.plot(sub.budget, sub.rmse, label=label, color=color, marker=marker, lw=1.4, ms=3.5)
                axis.set(title=title, xticks=BUDGETS, xlabel="Labels checked")
                axis.grid(axis="y", alpha=.23)
                axis.set_ylim(bottom=0)
        axes[0].set_ylabel("RMSE per 1,000 people")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside upper center", ncol=3, frameon=False,
                   handlelength=1.6, columnspacing=1.2)
        fig.savefig(path / "audit_rmse.pdf", metadata={"CreationDate": None})
        fig.savefig(path / "audit_rmse.png", dpi=250)
        plt.close(fig)


def group_order_summary(draws, summary):
    """Post hoc comparison of paired group estimates against the finite-cohort ordering."""
    truth = summary.set_index(["budget", "design", "sex"]).truth
    rows = []
    for (budget, design), group in draws.groupby(["budget", "design"], sort=False):
        estimates = group.pivot(index="draw", columns="sex", values="estimate")[[1, 2]]
        if estimates.isna().any().any():
            raise ValueError("Each audit draw must contain estimates for both groups.")
        difference = estimates[1] - estimates[2]
        tolerance = 1e-9  # net misses per 1,000; allow for floating-point equality
        counts = {"male": int((difference > tolerance).sum()),
                  "female": int((difference < -tolerance).sum()),
                  "tie": int((difference.abs() <= tolerance).sum())}
        reference = truth[budget, design, 1] - truth[budget, design, 2]
        ordering = "tie" if abs(reference) <= tolerance else ("male" if reference > 0 else "female")
        rows.append(dict(budget=budget, design=design, draws=len(estimates), reference=ordering,
                         male_higher=counts["male"], female_higher=counts["female"], ties=counts["tie"],
                         correct=counts[ordering], correct_fraction=counts[ordering]/len(estimates)))
    return pd.DataFrame(rows)


def analyze(path, out):
    if sha256(path / "cohort.csv") != json.loads((path / "cohort_info.json").read_text())["cohort_sha256"]:
        raise ValueError("Scored cohort differs from its manifest.")
    frame = pd.read_csv(path / "cohort.csv")
    roles = ["a", "adjusted_a", "b"]
    rates = pd.DataFrame(per_model(frame.y.to_numpy(), frame.sex.to_numpy(), frame[roles].to_numpy()), index=roles)
    rates["positive_rate"] = frame[roles].mean().to_numpy()
    rates.rename_axis("model").to_csv(out / "threshold_metrics.csv")
    pairs = []
    for first, second in (("a", "b"), ("a", "adjusted_a"), ("adjusted_a", "b")):
        for g, group in (("all", frame), ("1", frame[frame.sex == 1]), ("2", frame[frame.sex == 2])):
            diff = group[first] - group[second]
            corrected = ((diff != 0) & (group[second] == group.y)).sum()
            introduced = ((diff != 0) & (group[second] != group.y)).sum()
            pairs.append(dict(first=first, second=second, sex=g, people=len(group),
                              positive_to_negative=(diff == 1).sum(), negative_to_positive=(diff == -1).sum(),
                              disagreement=(diff != 0).sum(), errors_corrected=corrected,
                              errors_introduced=introduced, net_additional_errors=introduced-corrected))
    pd.DataFrame(pairs).to_csv(out / "threshold_pairs.csv", index=False)
    draws, summary = simulate_audits(frame)
    draws.to_csv(out / "audit_draws.csv", index=False)
    summary.to_csv(out / "audit_summary.csv", index=False)
    group_order_summary(draws, summary).to_csv(out / "audit_group_order.csv", index=False)
    plot_audit(summary, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "score", "analyze"])
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path(".acs-cache"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage == "analyze":
        analyze(args.input, args.out)
        return
    trained = json.loads((args.input / "trained.json").read_text())
    if sha256(args.input / "fitted.joblib") != trained["fitted.joblib"]:
        raise ValueError("Fitted models differ from training record.")
    fitted = joblib.load(args.input / "fitted.joblib")
    columns = [*FEATURES, "SEX", "PINCP", "PWGTP", "SERIALNO"]
    with zipfile.ZipFile(census_archive(args.cache)) as z, z.open(MEMBER) as stream:
        raw = pd.read_csv(stream, usecols=columns, dtype={"SERIALNO": str})
    if args.stage == "freeze":
        freeze(args.input, args.out, raw, fitted)
    else:
        locked = args.out / "protocol.json"
        if not locked.exists():
            raise ValueError("Freeze the validation protocol before scoring.")
        protocol = freeze(args.input, args.out, raw, fitted)
        score_cohort(raw, pd.read_csv(args.input / "split_membership.csv"), fitted, protocol, args.out)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
