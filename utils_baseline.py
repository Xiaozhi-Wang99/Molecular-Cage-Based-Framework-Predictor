import json
from sklearn.neighbors import KNeighborsClassifier
import argparse
import gc
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from torch import nn
from torch.nn import functional as F


class DNNModel1(nn.Module):
    def __init__(self, dropout=0.3):
        super(DNNModel1, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.linear1 = nn.Linear(6150, 1024)
        self.linear2 = nn.Linear(1024, 128)
        self.linear3 = nn.Linear(128, 32)
        self.linear4 = nn.Linear(32, 2)

    def forward(self, x):
        x = F.relu(self.linear1(x.float()))
        x = self.dropout(x)
        x = F.relu(self.linear2(x))
        x = self.dropout(x)
        x = F.relu(self.linear3(x))
        x = self.dropout(x)
        x = self.linear4(x)
        return x


class DNNModel2(nn.Module):
    def __init__(self, dropout=0.3):
        super(DNNModel2, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.linear1 = nn.Linear(6150, 1024)
        self.linear2 = nn.Linear(1024, 256)
        self.linear3 = nn.Linear(256, 32)
        self.linear4 = nn.Linear(32, 2)

    def forward(self, x):
        x = F.relu(self.linear1(x.float()))
        x = self.dropout(x)
        x = F.relu(self.linear2(x))
        x = self.dropout(x)
        x = F.relu(self.linear3(x))
        x = self.dropout(x)
        x = self.linear4(x)
        return x


class PLSDA:
    def __init__(self, n_components, coef, intercept):
        self.n_components = n_components
        self.coef_ = coef.copy()
        self.intercept_ = float(intercept)
        self.classes_ = np.array([0, 1])

    def decision_function(self, x):
        return np.asarray(x) @ self.coef_ + self.intercept_ - 0.5

    def predict(self, x):
        return (self.decision_function(x) >= 0).astype(int)


ROOT = Path(__file__).resolve().parent
COLS = ["LA", "LB", "V"]
METALS = set("Co Zn Ni Fe Mn Mg Cr Zr Ce Cu K Ag".split())
GEN = GetMorganGenerator(radius=3, fpSize=2048)
COOH = Chem.MolFromSmarts("[#6][CX3](=O)[OX2H1]")   #[#6] random C


def parse(frame, external):
    text = frame[COLS + ["M"]].apply(lambda col: col.fillna("").astype(str).str.strip())
    smiles = pd.unique(text[COLS].values.ravel())
    mol = {s: Chem.MolFromSmiles(s) if s else None for s in smiles}
    fp = {s: GEN.GetFingerprintAsNumPy(m) for s, m in mol.items() if m is not None}
    status = pd.Series("ok", index=frame.index)
    status.loc[~text[COLS].isin(fp.keys()).all(axis=1)] = "invalid_smiles"
    if external:
        status.loc[~text.M.isin(METALS)] = "unsupported_metal"
        for role, keys in [("L", COLS[:2]), ("V", COLS[2:])]:
            detector = joblib.load(ROOT / "model" / f"Ligand_{role}_lof_model.joblib")
            unique = pd.unique(text.loc[status == "ok", keys].values.ravel())
            rejected = set()
            for j in range(0, len(unique), 128):
                group = unique[j : j + 128]
                x = np.stack([fp[s] for s in group]).astype(bool)
                if hasattr(detector, "feature_names_in_"):
                    x = pd.DataFrame(x, columns=detector.feature_names_in_)
                rejected.update(group[detector.predict(x) == -1])
            status.loc[(status == "ok") & text[keys].isin(rejected).any(axis=1)] = "out_of_domain"
        valid = {
            s for s, m in mol.items() if m is not None and len(m.GetSubstructMatches(COOH)) == 2
        }
        status.loc[(status == "ok") & ~text[COLS[:2]].isin(valid).all(axis=1)] = "cooh_rule"
    elif not status.eq("ok").all():
        raise ValueError("Invalid test SMILES")
    return (text, mol, fp, status)


def blocks(n):
    for i in range(0, n, 1024):
        yield slice(i, min(i + 1024, n))


def restore(z, s):
    bits = np.unpackbits(z["bits"][s], axis=1)
    x = np.empty((len(bits), 6150), dtype=np.float32)
    x[:, :6144] = np.where(bits, z["one"], z["zero"])
    x[:, 6144:] = z["metal"][s]
    return x


def read(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def load_knn(path):
    z = read(path)
    x = np.empty((len(z["labels"]), 6150), dtype=np.float32)
    for s in blocks(len(x)):
        x[s] = restore(z, s)
    return KNeighborsClassifier(**json.loads(z["params"].item())).fit(x, z["labels"])


def load_baseline(folder, task, name, device):
    scaler = joblib.load(folder / "Classification_standard_scaler.joblib")
    if name == "DNN":
        model = (DNNModel1 if task == 1 else DNNModel2)()
        model.load_state_dict(torch.load(folder / "DNN.pt", map_location="cpu", weights_only=True))
        model.to(device).eval()
    elif name == "PLSDA":
        import sys


        legacy = "utils_classical_plsda"
        added = legacy not in sys.modules
        sys.modules.setdefault(legacy, sys.modules[__name__])
        try:
            model = joblib.load(folder / "PLSDA.joblib")
        finally:
            if added:
                sys.modules.pop(legacy, None)
    elif name == "KNN" and (folder / "KNN.npz").exists():
        model = load_knn(folder / "KNN.npz")
    else:
        model = joblib.load(folder / f"{name}.joblib")
    return (model, scaler)


def baseline(bundle, text, mol, fp, metal, device):
    model, scaler = bundle
    x = np.column_stack([np.stack([fp[s] for s in text[k]]) for k in COLS] + [metal])
    x = np.asfortranarray(x, dtype=np.float32)
    if hasattr(scaler, "feature_names_in_"):
        x = pd.DataFrame(x, columns=scaler.feature_names_in_)
    x = scaler.transform(x)
    if isinstance(model, nn.Module):
        return torch.cat(
            [
                model(torch.from_numpy(x[j : j + 128]).to(device)).argmax(1).cpu()
                for j in range(0, len(x), 128)
            ]
        ).numpy()
    if hasattr(model, "kneighbors"):
        chunks = []
        for j in range(0, len(x), 1024):
            chunks.append(model.predict(x[j : j + 1024]))
            print(f"KNN {min(j + 1024, len(x))}/{len(x)}", flush=True)
        return np.concatenate(chunks)
    return model.predict(x)


@torch.inference_mode()
def evaluate(name, task, source, dest, load, infer, previous=None):
    device = "cuda" if name in ("DNN", "PCCGCN") and torch.cuda.is_available() else "cpu"
    bundle = load(ROOT / "model" / f"Model{task}", task, name, device)
    if device == "cuda":
        torch.cuda.synchronize()
    start = perf_counter()
    data = ROOT / "data" / f"Model{task}"
    frame = pd.read_csv(source or data / "X_test.csv", dtype=str, keep_default_na=False)
    if frame.empty:
        raise ValueError("Empty input")
    text, mol, fp, status = parse(frame, source is not None)
    eligible = None
    if task == 2 and source is not None:
        first = frame.get("label1", pd.Series("", index=frame.index))
        first = pd.to_numeric(first, errors="coerce")
        eligible = first.eq(1)
    if previous is not None:
        if not frame.equals(previous[0]):
            raise ValueError("Input changed between tasks")
        gate = previous[1]
        if task == 2 and "label2" in frame:
            labeled = frame["label2"].str.strip().ne("") & first.notna()
            gate = gate.where(~labeled, first)
        status.loc[status.eq("ok") & gate.eq(0)] = "no_cage"
    labels = pd.Series(pd.NA, index=frame.index, dtype="Int64")
    labels.loc[status.isin(["cooh_rule", "no_cage"])] = 0
    selected = text.loc[status == "ok"]
    if len(selected):
        elements = pd.read_csv(ROOT / "data/elemental_descriptors.csv").set_index("Symbol")
        metal = elements.loc[selected.M].iloc[:, :6].to_numpy(dtype=np.float32)
        labels.loc[selected.index] = infer(bundle, selected, mol, fp, metal, device)
    output = frame.copy()
    output["status"] = status
    output[f"pred_label{task}"] = labels
    target = f"label{task}"
    accuracy = None
    evaluated = 0
    if source is None:
        truth = pd.read_csv(data / "y_test.csv").iloc[:, 0]
        if len(truth) != len(labels) or labels.isna().any() or truth.isna().any():
            raise ValueError("Invalid test data")
        output[target] = truth
    if target in output:
        values = output[target].astype("string").str.strip()
        truth = pd.to_numeric(values, errors="coerce")
        invalid = values.notna() & values.ne("") & ~truth.isin([0, 1])
        if invalid.any():
            raise ValueError(f"{target} must contain 0, 1 or blanks")
        valid = labels.notna() & truth.notna()
        if eligible is not None:
            valid &= eligible & status.eq("ok")
        evaluated = int(valid.sum())
        if evaluated:
            accuracy = float(labels[valid].eq(truth[valid]).mean())
    output.to_csv(dest / f"{name}_{task}.csv", index=False)
    elapsed = perf_counter() - start
    row = dict(model=name, task=task, samples=len(frame), seconds=elapsed)
    if target in output:
        row["evaluated"] = evaluated
    if accuracy is not None:
        row["accuracy"] = accuracy
    print(row, flush=True)
    return (row, (frame, labels))


def run(names, load, infer, tag):
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--models", nargs="+", choices=names, default=names)
    args = parser.parse_args()
    dest = args.out or ROOT / "results" / ("custom" if args.input else "test") / tag
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in args.models:
        previous = None
        for task in (1, 2):
            print(f"{name} task {task}", flush=True)
            row, previous = evaluate(
                name, task, args.input, dest, load, infer, previous if args.input else None
            )
            rows.append(row)
            pd.DataFrame(rows).to_csv(dest / "summary.csv", index=False)
            gc.collect()
