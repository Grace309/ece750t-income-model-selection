"""Reproduce the California ACSIncome model selection experiment."""

import argparse
import hashlib
import itertools
import json
import os
import platform
import shutil
import tempfile
import urllib.request
import warnings
import zipfile
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from folktables import ACSIncome
from folktables.acs import adult_filter
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits


SOURCE = "https://www2.census.gov/programs-surveys/acs/data/pums/2018/1-Year/csv_pca.zip"
ARCHIVE_HASH = "6194ade52892ddb0e41903f7d3b49399842f08eeebd42e6b19ee8e417affbf79"
MEMBER = "psam_p06.csv"
SEED = 42
NUMERIC = ["AGEP", "WKHP"]
FEATURES = [col for col in ACSIncome.features if col != "SEX"]
CATEGORICAL = [col for col in FEATURES if col not in NUMERIC]


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, content):
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")


def census_archive(cache):
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / "csv_pca.zip"
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=cache, suffix=".zip", delete=False) as file:
            partial = Path(file.name)
        try:
            with urllib.request.urlopen(SOURCE, timeout=180) as response, partial.open("wb") as file:
                shutil.copyfileobj(response, file)
            if sha256(partial) != ARCHIVE_HASH:
                raise ValueError("The Census download differs from the frozen archive.")
            os.replace(partial, path)
        finally:
            partial.unlink(missing_ok=True)
    if sha256(path) != ARCHIVE_HASH:
        raise ValueError(f"Unexpected SHA-256 for {path}; check the official source.")
    return path


def prepare_sample(archive, out):
    columns = list(dict.fromkeys([*ACSIncome.features, "PINCP", "PWGTP", "SERIALNO", "SPORDER"]))
    with zipfile.ZipFile(archive) as z, z.open(MEMBER) as stream:
        raw = pd.read_csv(stream, usecols=columns, dtype={"SERIALNO": str})
    if raw.duplicated(["SERIALNO", "SPORDER"]).any():
        raise ValueError("Source contains duplicate person identifiers.")
    eligible = adult_filter(raw)
    sample = eligible.sample(n=20_000, replace=False, random_state=SEED).copy()
    # Row ID is the zero-based data row in the checksummed Census CSV.
    sample.index.name = "row_id"
    sample["y"] = (sample.PINCP > 50_000).astype("uint8")
    if set(sample.SEX.unique()) != {1, 2}:
        raise ValueError("Unexpected recorded sex codes.")
    strata = sample.SEX.astype(str) + "_" + sample.y.astype(str)
    train, other = train_test_split(sample.index, test_size=8000, stratify=strata, random_state=SEED)
    validation, test = train_test_split(other, test_size=4000, stratify=strata.loc[other],
                                        random_state=SEED)
    partitions = {"train": train, "validation": validation, "test": test}
    manifest = pd.concat([pd.DataFrame({"row_id": rows, "split": name})
                          for name, rows in partitions.items()], ignore_index=True)
    if len(manifest) != 20_000 or manifest.row_id.nunique() != 20_000:
        raise ValueError("Incomplete or overlapping partitions.")
    manifest.to_csv(out / "split_membership.csv", index=False)
    counts = manifest.join(sample[["SEX", "y"]], on="row_id").groupby(["split", "SEX", "y"]).size()
    if len(counts) != 12 or counts.min() < 1:
        raise ValueError("An evaluation stratum is empty.")
    counts.rename("people").to_csv(out / "strata.csv")
    metadata = {"source": SOURCE, "source_sha256": ARCHIVE_HASH, "source_member": MEMBER,
                "raw_records": len(raw), "eligible_records": len(eligible), "sample_size": len(sample),
                "seed": SEED, "numeric": NUMERIC, "categorical": CATEGORICAL,
                "split_manifest_sha256": sha256(out / "split_membership.csv"),
                "python": platform.python_version(),
                "packages": {p: version(p) for p in
                             ["folktables", "numpy", "pandas", "scipy", "scikit-learn", "matplotlib"]}}
    write_json(out / "dataset.json", metadata)
    return {name: sample.loc[rows].copy() for name, rows in partitions.items()}


def make_transformer(family):
    numeric = [SimpleImputer(strategy="median")]
    if family == "logistic":
        numeric.append(StandardScaler())
    categories = make_pipeline(SimpleImputer(strategy="constant", fill_value=-1),
                               OneHotEncoder(handle_unknown="ignore"))
    return ColumnTransformer([("numeric", make_pipeline(*numeric), NUMERIC),
                              ("categorical", categories, CATEGORICAL)], sparse_threshold=1.0)


def candidates():
    weights = (None, "balanced")
    for c, weight in itertools.product((0.001, 0.01, 0.1, 1, 10, 100), weights):
        yield "logistic", dict(C=c, class_weight=weight, penalty="l2", solver="liblinear",
                               max_iter=3000, tol=1e-8, random_state=SEED)
    for depth, leaf, weight, seed in itertools.product((2, 4, 6, 8, 12), (10, 30, 100), weights, (0, 1, 2)):
        yield "tree", dict(max_depth=depth, min_samples_leaf=leaf, class_weight=weight, random_state=seed)


def prediction_table(frame, predictions):
    metadata = pd.DataFrame({"row_id": frame.index, "y": frame.y.to_numpy(),
                             "sex": frame.SEX.to_numpy()})
    return pd.concat([metadata, pd.DataFrame(predictions)], axis=1)


def classify(model, matrix):
    return (model.predict_proba(matrix)[:, 1] >= 0.5).astype("uint8")


def train_phase(out, cache):
    if any(out.iterdir()):
        raise FileExistsError(f"Choose an empty --out directory for a new run: {out}")
    frames = prepare_sample(census_archive(cache), out)
    train, validation = frames["train"], frames["validation"]
    transforms, x_train, x_val = {}, {}, {}
    for family in ("logistic", "tree"):
        transforms[family] = make_transformer(family)
        x_train[family] = transforms[family].fit_transform(train[FEATURES])
        x_val[family] = transforms[family].transform(validation[FEATURES])
    models, predictions, records = {}, {}, []
    for num, (family, params) in enumerate(candidates(), 1):
        model_id = f"M{num:03d}"
        cls = LogisticRegression if family == "logistic" else DecisionTreeClassifier
        estimator = cls(**params)
        record = {"model_id": model_id, "family": family, "parameters": json.dumps(params, sort_keys=True)}
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                estimator.fit(x_train[family], train.y)
            predictions[model_id] = classify(estimator, x_val[family])
        except Exception as error:
            record.update(status="failed", detail=str(error))
            pd.DataFrame([*records, record]).to_csv(out / "candidates.csv", index=False)
            raise
        record["status"] = "fit"
        records.append(record)
        models[model_id] = (family, estimator)
    pd.DataFrame(records).to_csv(out / "candidates.csv", index=False)
    prediction_table(validation, predictions).to_csv(out / "validation_predictions.csv", index=False)
    # These locally created files are needed only between training and scoring.
    joblib.dump((transforms, models), out / "fitted.joblib", compress=3)
    test = frames["test"][FEATURES + ["SEX", "y"]]
    test.to_csv(out / "heldout.csv", index=True)
    write_json(out / "trained.json", {name: sha256(out / name) for name in
               ("candidates.csv", "validation_predictions.csv", "fitted.joblib", "heldout.csv")})
    print(f"Fitted {len(models)} configurations and saved their validation predictions.", flush=True)


def evaluate_phase(out):
    from analysis import analyze, freeze_selection
    for name, digest in json.loads((out / "trained.json").read_text()).items():
        if sha256(out / name) != digest:
            raise ValueError(f"Training-phase file changed: {name}")
    freeze_selection(out)
    transforms, models = joblib.load(out / "fitted.joblib")
    test = pd.read_csv(out / "heldout.csv", index_col="row_id")
    x_test = {f: t.transform(test[FEATURES]) for f, t in transforms.items()}
    predictions = {m: classify(e, x_test[f]) for m, (f, e) in models.items()}
    prediction_table(test, predictions).to_csv(out / "test_predictions.csv", index=False)
    analyze(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("reproduced"))
    parser.add_argument("--cache", type=Path, default=Path(".acs-cache"))
    parser.add_argument("--stage", choices=["all", "train", "evaluate"], default="all")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if set(FEATURES) & {"SEX", "PINCP", "PWGTP", "SPORDER", "SERIALNO"}:
        raise ValueError("Identifier, group, weight, or target entered model features.")
    with threadpool_limits(limits=1):
        if args.stage in ("all", "train"):
            train_phase(args.out, args.cache)
        if args.stage in ("all", "evaluate"):
            evaluate_phase(args.out)


if __name__ == "__main__":
    main()
