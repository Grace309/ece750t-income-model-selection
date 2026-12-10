"""Repeat the fixed 200-check audit on every original validation-eligible pair."""

import argparse
from itertools import combinations
import json
from pathlib import Path
import zipfile

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from analysis import PRIMARY, selection_inputs
from deployment_audit import DESIGNS, GROUPS, REPEATS, SEED, group_order_summary, scores_for, simulate_audits
from run_study import FEATURES, MEMBER, census_archive, sha256, write_json


BUDGET = 200
GAP_CUTS = (2, 5)
GAP_BANDS = ("under_2", "2_to_under_5", "at_least_5")


def prepare(models, reference, out, cache):
    selection = json.loads((models / "frozen_selection.json").read_text())
    if selection["selection_inputs_sha256"] != selection_inputs(models):
        raise ValueError("Original model-selection inputs changed.")
    primary = selection["settings"][PRIMARY]
    pool = sorted(primary["pool"], reverse=True)
    if len(pool) != len(set(pool)) or len(pool) != 8:
        raise ValueError("Expected the eight original eligible models.")
    ref_protocol = json.loads((reference / "protocol.json").read_text())
    cohort_hash = sha256(reference / "cohort.csv")
    if (cohort_hash != json.loads((reference / "cohort_info.json").read_text())["cohort_sha256"]
            or (primary["a"], primary["b"]) != (ref_protocol["a"], ref_protocol["b"])):
        raise ValueError("The cohort or original A/B pair differs from the audited reference.")
    protocol = dict(pool=pool, pair_order="Higher configuration ID to lower ID once per unordered pair",
                    directions="Signed net increase in missed high earners per 1,000 members, second minus first",
                    budget=BUDGET, draws=REPEATS, designs=list(DESIGNS), seed=SEED,
                    gap_cut_points_per_1000=list(GAP_CUTS), band_summary="Equally weighted mean of pair accuracies",
                    tie_tolerance_per_1000=1e-9, cohort_sha256=cohort_hash,
                    small_cells="If disagreements exhaust a group quota, check them all and fill with agreements",
                    status="Exploratory extension on the previously scored same-year California cohort")
    lock = out / "protocol.json"
    if lock.exists() and json.loads(lock.read_text()) != protocol:
        raise ValueError("Existing protocol differs. Use another output directory.")
    write_json(lock, protocol)
    fitted_path = models / "fitted.joblib"
    if sha256(fitted_path) != json.loads((models / "trained.json").read_text())["fitted.joblib"]:
        raise ValueError("Fitted model checksum mismatch.")
    fitted = joblib.load(fitted_path)
    with zipfile.ZipFile(census_archive(cache)) as archive, archive.open(MEMBER) as stream:
        raw = pd.read_csv(stream, usecols=list(dict.fromkeys([*FEATURES, "SEX", "PINCP"])))
    cohort = pd.read_csv(reference / "cohort.csv", index_col="row_id")
    if not cohort.index.is_unique:
        raise ValueError("Duplicate reference row IDs.")
    people = raw.loc[cohort.index]
    if not (np.array_equal(people.SEX, cohort.sex) and np.array_equal(people.PINCP > 50000, cohort.y)):
        raise ValueError("Source labels or groups differ from the reference cohort.")
    preds = pd.DataFrame({mid: (scores_for(fitted, mid, people) >= 0.5).astype(int) for mid in pool},
                         index=cohort.index)
    for role in ("a", "b"):
        if not np.array_equal(preds[primary[role]], cohort[role]):
            raise ValueError(f"Reference predictions differ for {role}.")
    preds.to_csv(out / "eligible_predictions.csv")


def denominators(cohort):
    rows = []
    for first, second in (("a", "b"), ("a", "adjusted_a"), ("adjusted_a", "b")):
        for g, group in cohort.groupby("sex"):
            positives = int(group.y.sum())
            missed = int(((group[first] - group[second]) * group.y).sum())
            rows.append(dict(first=first, second=second, sex=g, people=len(group), high_earners=positives,
                             net_misses=missed, per_1000_people=1000*missed/len(group),
                             per_1000_high_earners=1000*missed/positives))
    return pd.DataFrame(rows)


def analyze(source, reference, out):
    protocol = json.loads((source / "protocol.json").read_text())
    if (sha256(reference / "cohort.csv") != protocol["cohort_sha256"] or protocol["budget"] != BUDGET
            or protocol["gap_cut_points_per_1000"] != list(GAP_CUTS) or protocol["draws"] != REPEATS
            or protocol["designs"] != list(DESIGNS) or protocol["seed"] != SEED):
        raise ValueError("Cohort or simulation settings differ from the recorded protocol.")
    cohort = pd.read_csv(reference / "cohort.csv", index_col="row_id")
    predictions = pd.read_csv(source / "eligible_predictions.csv", index_col="row_id")
    pool = protocol["pool"]
    if (not predictions.index.equals(cohort.index) or list(predictions.columns) != pool
            or not predictions.isin([0, 1]).all().all()):
        raise ValueError("Eligible predictions do not match the reference records and model IDs.")
    results = []
    for first, second in combinations(pool, 2):
        pair = cohort[["sex", "y"]].assign(a=predictions[first], b=predictions[second])
        draws, summary = simulate_audits(pair, budgets=(BUDGET,))
        order = group_order_summary(draws, summary)
        truth = summary.drop_duplicates("sex").set_index("sex").truth
        gap = float(truth[1] - truth[2])
        band = GAP_BANDS[np.searchsorted(GAP_CUTS, abs(gap), side="right")]
        results.append(order.assign(first=first, second=second, truth_male=truth[1], truth_female=truth[2],
                                    signed_gap=gap, absolute_gap=abs(gap), band=band))
    pairs = pd.concat(results, ignore_index=True)
    # The focal pair must reconstruct its previously published 200-label results.
    baseline = json.loads((reference / "protocol.json").read_text())
    focal = pairs[(pairs["first"] == baseline["a"]) & (pairs.second == baseline["b"])]
    old = pd.read_csv(reference / "audit_group_order.csv")
    columns = ["design", "correct", "ties", "male_higher", "female_higher", "draws"]
    pd.testing.assert_frame_equal(focal[columns].reset_index(drop=True),
                                  old.loc[old.budget == BUDGET, columns].reset_index(drop=True))
    pairs.to_csv(out / "pair_results.csv", index=False)
    bands = pairs.groupby(["band", "design"]).correct_fraction.agg(
        pairs="count", mean_correct="mean", min_correct="min", max_correct="max").reset_index()
    bands.to_csv(out / "gap_bands.csv", index=False)
    denominators(cohort).to_csv(out / "denominators.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "analyze"))
    parser.add_argument("--input", type=Path, required=True, help="Main model outputs for prepare; pair inputs for analyze")
    parser.add_argument("--reference", type=Path, required=True, help="Original deployment_audit output directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path(".acs-cache"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        if args.stage == "prepare":
            prepare(args.input, args.reference, args.out, args.cache)
        else:
            analyze(args.input, args.reference, args.out)
