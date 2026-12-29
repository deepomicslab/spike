"""Fit Spike from a local Visium archive and predict at held-out source coordinates."""
from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path
import zipfile

import numpy as np
import torch

from perturb.models import fit_stage1, fit_stage2
from perturb.spatial import (
    ROLES, build_flux_contrasts, compute_channel_flux_matrix, make_contrasts, rebuild,
)

FIT_KEYS = tuple((split, role) for split in ("train", "validation") for role in ROLES)
PREDICT_KEY = ("test", "source")


def read_archive(path):
    """Read observed profiles, spot coordinates and channel names in a common order."""
    with zipfile.ZipFile(path) as archive:
        def records(name):
            with archive.open(name) as stream:
                return list(csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig")))

        rows = records("spots.csv")
        spots = {r["spot_id"]: r for r in rows}
        if len(spots) != len(rows):
            raise ValueError("Repeated spot identifier")
        catalog = records("graphs_5000/lr_identity_order.csv")
        if not catalog or any(int(r["lr_id"]) != i for i, r in enumerate(catalog)):
            raise ValueError("Channel IDs must start at zero and follow file order")
        pairs = [(r["ligand"].upper(), r["receptor"].upper()) for r in catalog]
        data, genes, used = {}, None, set()
        for key in (*FIT_KEYS, PREDICT_KEY):
            split, role = key
            name = f"expression/5000/{split}.{role}.npz"
            with np.load(io.BytesIO(archive.read(name)), allow_pickle=False) as arrays:
                x = arrays["x"].astype(np.float32)
                ids = arrays["ids"].astype(str)
                names = arrays["genes"].astype(str)
            if genes is None:
                genes = names
            if not np.array_equal(genes, names) or x.shape != (len(ids), len(genes)):
                raise ValueError(f"Inconsistent feature order or matrix dimensions in {name}")
            if len(ids) != len(set(ids)) or not used.isdisjoint(ids):
                raise ValueError(f"Repeated spot in {name}")
            used.update(ids)
            if any((spots[i]["split"], spots[i]["role"]) != key for i in ids):
                raise ValueError(f"Split or condition mismatch in {name}")
            xy = np.array([[float(spots[i][c]) for c in ("x", "y")] for i in ids])
            if len(x) <= 20 or not np.isfinite(xy).all() or not np.isfinite(x).all():
                raise ValueError(f"Expected finite profiles and at least 21 spots in {name}")
            if (x < 0).any() or (x.sum(axis=1) <= 0).any():
                raise ValueError(f"Expected nonnegative, nonempty log-normalized profiles in {name}")
            data[key] = (x, xy)
    return data, genes, pairs, ids


def fit_predict(data, genes, pairs, seed=42, steps=200):
    """Refit the training groups, contrasts and both model stages on the supplied split."""
    if steps <= 0 or steps % 10:
        raise ValueError("steps must be a positive multiple of 10")
    x, flux = {}, {}
    for key in (*FIT_KEYS, PREDICT_KEY):
        matrix, xy = data[key]
        edges, attributes = rebuild(matrix, xy, pairs, genes, percentile=98, k=20)
        x[key] = torch.from_numpy(matrix)
        flux[key] = torch.from_numpy(compute_channel_flux_matrix(
            len(matrix), edges, attributes, len(pairs)
        ))

    group = make_contrasts({key: data[key] for key in FIT_KEYS}, genes)
    if not group["mask"].any():
        raise ValueError("Select more than 1,000 genes to leave target genes for contrast fitting")
    lr = build_flux_contrasts(
        *(item.numpy() for k in FIT_KEYS for item in (x[k], flux[k])), genes, group["mask"]
    )
    contrasts = [group["mask"], *(group[f"{s}_{r}"] for s, r in FIT_KEYS), *lr]
    profiles = [x[key] for key in FIT_KEYS]
    first = fit_stage1(*profiles, seed=seed, steps=steps)
    second = fit_stage2(
        first, *profiles, flux["train", "source"], flux["validation", "source"],
        *map(torch.from_numpy, contrasts), seed=seed, steps=steps,
    )
    with torch.no_grad():
        hidden, base = first.encode_and_logit(x[PREDICT_KEY])
        prediction, _ = second(base, hidden, flux[PREDICT_KEY])
    if not torch.isfinite(prediction).all():
        raise FloatingPointError("Non-finite prediction")
    return prediction.numpy()


def train_archive(archive, save, *, seed=42, steps=200):
    """Train on one processed section pair and save predictions in test-source order."""
    output = Path(save).expanduser()
    if output.suffix != ".npz":
        raise ValueError("Use a .npz path for the predictions")
    if output.exists():
        raise FileExistsError(f"Choose a new output path to preserve {output}")
    data, genes, pairs, ids = read_archive(Path(archive).expanduser())
    prediction = fit_predict(data, genes, pairs, seed, steps)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        np.savez_compressed(stream, prediction=prediction, ids=ids, genes=genes)
    print(f"Saved {len(ids)} spots × {len(genes)} genes to {output.resolve()}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Processed Visium ZIP")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=200, help="Updates per stage, in multiples of 10")
    parser.add_argument("--save", type=Path, default=Path("outputs/predictions.npz"),
                        help="New NPZ file for predicted expression, spot IDs and genes")
    args = parser.parse_args()
    torch.set_num_threads(1)
    train_archive(args.archive, args.save, seed=args.seed, steps=args.steps)


if __name__ == "__main__":
    main()
