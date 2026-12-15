"""Compare GraphSAGE variants or train the matched node-wise MLP on OAEI Conference.

Run `uv run --frozen python -m src.runners.gnn_hierarchy --mlp` to train only
the MLP controls and write results/gnn-hierarchy/mlp.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
import torch.nn.functional as F

from src.data_loader import load_alignments, load_taxonomies
from src.matchers.hierarchy import HierarchyEncoder, topology
from src.runners.gnn import _match
from src.runners.hierarchy_evaluation import THRESHOLDS, evaluate_fold, folds
from src.taxonomy import Alignment, TaxonMatch, Taxonomy

DATA = Path("data/processed/oaei")
OUT = Path("results/gnn-hierarchy")
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
REWIRES = (11, 23, 47)
SEED = 42
EPOCHS = 60
NEGATIVES = 3
DROPOUT = 0.5
LR = 0.003
WEIGHT_DECAY = 0.0001


@dataclass
class Nodes:
    ids: dict[str, list[str]]
    spans: dict[str, slice]
    indices: dict[str, dict[str, int]]

    @classmethod
    def from_taxonomies(cls, taxes: dict[str, Taxonomy]) -> Nodes:
        ids = {name: sorted(taxes[name].nodes) for name in sorted(taxes)}
        indices = {}
        spans = {}
        offset = 0
        for name, keys in ids.items():
            spans[name] = slice(offset, offset + len(keys))
            indices[name] = {node: i for i, node in enumerate(keys, offset)}
            offset += len(keys)
        return cls(ids, spans, indices)


def name_features(
    taxes: dict[str, Taxonomy], nodes: Nodes, path: Path
) -> np.ndarray:
    """Store frozen name vectors together with their exact input and model identity."""
    labels = [
        (name, key, taxes[name].nodes[key].name)
        for name, keys in nodes.ids.items()
        for key in keys
    ]
    identity = hashlib.sha256(
        json.dumps([MODEL, REVISION, labels]).encode()
    ).hexdigest()
    if path.exists():
        with np.load(path, allow_pickle=False) as cache:
            if cache["identity"].item() != identity:
                raise ValueError(
                    f"{path}: model or ordered node names do not match"
                )
            return cache["features"]

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL, revision=REVISION, device="cpu")
    names, inverse = np.unique(
        [text for _, _, text in labels], return_inverse=True
    )
    encoded = model.encode(
        names.tolist(), show_progress_bar=False, convert_to_numpy=True
    )
    features = encoded[inverse].astype(np.float32, copy=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        np.savez(stream, features=features, identity=identity)
    return features


@dataclass
class Samples:
    source: torch.Tensor
    target: torch.Tensor
    negative: torch.Tensor


def training_samples(
    train: Sequence[Alignment], nodes: Nodes, epochs: int, device: torch.device
) -> Samples:
    """Sample three distinct non-gold targets per positive per epoch using training labels only."""
    rng = random.Random(SEED)
    sources, targets, negatives = [], [], []
    for alignment in train:
        gold = defaultdict(set)
        for source, target in alignment.as_pairs():
            gold[source].add(nodes.indices[alignment.target][target])
        span = nodes.spans[alignment.target]
        for source, matches in sorted(gold.items()):
            pool = [
                i for i in range(span.start, span.stop) if i not in matches
            ]
            for target in sorted(matches):
                sources.append(nodes.indices[alignment.source][source])
                targets.append(target)
                negatives.append(
                    [rng.sample(pool, NEGATIVES) for _ in range(epochs)]
                )
    neg = np.asarray(negatives, dtype=np.int64).transpose(1, 0, 2).copy()
    return Samples(
        torch.tensor(sources, device=device),
        torch.tensor(targets, device=device),
        torch.from_numpy(neg).to(device),
    )


def fit(
    x: torch.Tensor,
    ops: tuple[torch.Tensor, ...],
    first: tuple[torch.Tensor, ...],
    samples: Samples,
    depth: int,
) -> tuple[torch.Tensor, int]:
    """One full-batch Adam step per epoch; all graphs share one encoder."""
    torch.manual_seed(SEED)
    model = HierarchyEncoder(x.shape[1], depth, DROPOUT).to(x.device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
    )
    for negative in samples.negative.unbind():
        optimizer.zero_grad(set_to_none=True)
        z = F.normalize(model(x, ops, first), dim=1)
        source = z[samples.source]
        positive_score = (source * z[samples.target]).sum(-1)
        negative_score = (source[:, None] * z[negative]).sum(-1)
        loss = (
            1 - positive_score
        ).square().mean() + negative_score.square().mean()
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        z = F.normalize(model(x, ops, first), dim=1)
    return z, sum(p.numel() for p in model.parameters())


def predict(
    z: torch.Tensor, nodes: Nodes, source: str, target: str
) -> Alignment:
    scores = (z[nodes.spans[source]] @ z[nodes.spans[target]].T).cpu().numpy()
    return _match(scores, nodes.ids[source], nodes.ids[target], source, target)


def summarize(rows: list[dict]) -> dict:
    return {
        mode: {
            key: fmean(row[mode][key] for row in rows)
            for key in ("precision", "recall", "f1")
        }
        for mode in ("raw", "calibrated")
    }


def _graph_variants(
    taxes: dict[str, Taxonomy], nodes: Nodes, device: torch.device, audit: dict
) -> Iterator[tuple[dict, tuple[torch.Tensor, ...]]]:
    """Build only the current rewiring's operators, shared by both depths."""
    for seed in (None, *REWIRES):
        graphs = [topology(taxes[name], seed) for name in nodes.ids]
        audit["original" if seed is None else str(seed)] = {
            name: g[2] for name, g in zip(nodes.ids, graphs, strict=True)
        }
        parent = torch.block_diag(*(g[0] for g in graphs)).to(device)
        child = torch.block_diag(*(g[1] for g in graphs)).to(device)
        for directed in (False, True):
            ops = (parent, child) if directed else ((parent + child) * 0.5,)
            yield (
                {
                    "kind": "GraphSAGE",
                    "rewire_seed": seed,
                    "directed": directed,
                },
                ops,
            )


def run(
    device: torch.device,
    epochs: int,
    limit: int,
    feature_file: Path,
    *,
    mlp: bool = False,
) -> dict:
    taxes = load_taxonomies(DATA)
    gold = [
        Alignment(
            a["source"], a["target"], [TaxonMatch(**m) for m in a["matches"]]
        )
        for a in load_alignments(DATA / "alignments.json")
    ]
    gold.sort(key=lambda a: (a.source, a.target))
    if (
        len(taxes) != 7
        or len({frozenset((a.source, a.target)) for a in gold}) != len(gold)
        or len(gold) != 21
    ):
        raise ValueError(
            "Expected seven Conference ontologies and all 21 distinct reference pairs"
        )
    pair_names = [f"{a.source}↔{a.target}" for a in gold]
    split = folds(len(gold), seed=SEED)[:limit]
    nodes = Nodes.from_taxonomies(taxes)
    features = name_features(taxes, nodes, feature_file)
    x = torch.from_numpy(features).to(device)
    train_sets = [
        training_samples([gold[i] for i in train], nodes, epochs, device)
        for train, _, _ in split
    ]
    runs = []
    audit = {}
    if mlp:
        variants = [({"kind": "MLP"}, ())]
    else:
        normalized = F.normalize(x, dim=1)
        baseline = [
            predict(normalized, nodes, a.source, a.target) for a in gold
        ]
        rows = [
            evaluate_fold(
                [(baseline[i], gold[i]) for i in val],
                baseline[test],
                gold[test],
            )
            for _, val, test in split
        ]
        runs.append(
            {
                "kind": "MiniLM",
                "parameters": 0,
                "macro": summarize(rows),
                "folds": rows,
            }
        )
        variants = _graph_variants(taxes, nodes, device, audit)

    for config, ops in variants:
        first = tuple(op @ x for op in ops)
        for depth in (1, 2):
            rows = []
            for (_, val, test), samples in zip(split, train_sets, strict=True):
                z, params = fit(x, ops, first, samples, depth)
                valid = [
                    (
                        predict(z, nodes, gold[i].source, gold[i].target),
                        gold[i],
                    )
                    for i in val
                ]
                predicted = predict(
                    z, nodes, gold[test].source, gold[test].target
                )
                rows.append(evaluate_fold(valid, predicted, gold[test]))
            macro = summarize(rows)
            runs.append(
                {
                    **config,
                    "depth": depth,
                    "parameters": params,
                    "macro": macro,
                    "folds": rows,
                }
            )
            label = (
                "MLP"
                if mlp
                else (
                    f"seed={config['rewire_seed']} directed={config['directed']}"
                )
            )
            print(
                f"{label} layers={depth} F1={macro['raw']['f1']:.4f} "
                f"calibrated={macro['calibrated']['f1']:.4f}",
                flush=True,
            )
    files = sorted(DATA.glob("*.json"))
    return {
        "protocol": {
            "model": MODEL,
            "revision": REVISION,
            "feature_sha256": hashlib.sha256(features).hexdigest(),
            "data_sha256": {
                f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                for f in files
            },
            "seed": SEED,
            "rewires": [] if mlp else REWIRES,
            "epochs": epochs,
            "negatives_per_positive": NEGATIVES,
            "dropout": DROPOUT,
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "thresholds": THRESHOLDS,
            "optimizer": "full-batch Adam",
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "sentence_transformers": version("sentence-transformers"),
            "device": torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else "cpu",
        },
        "splits": [
            {
                "train": [pair_names[i] for i in train],
                "validation": [pair_names[i] for i in val],
                "test": pair_names[test],
            }
            for train, val, test in split
        ],
        "graphs": audit,
        "runs": runs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--features", type=Path, default=OUT / "name-features.npz"
    )
    parser.add_argument(
        "--mlp",
        action="store_true",
        help="Train only the two matched MLP controls, without graph operators.",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--fold-limit", type=int, default=21)
    args = parser.parse_args()
    if args.epochs < 1 or not 1 <= args.fold_limit <= 21:
        parser.error("expected positive epochs and one to 21 test folds")
    graph_file = OUT / "experiment.json"
    mlp_file = OUT / "mlp.json"
    default = mlp_file if args.mlp else graph_file
    output = args.output or default
    other = graph_file if args.mlp else mlp_file
    if output.resolve() == other.resolve():
        parser.error(
            "choose an output that does not overwrite the other experiment"
        )
    if (
        args.epochs != EPOCHS or args.fold_limit != 21
    ) and output.resolve() == default.resolve():
        parser.error("specify --output for a nonstandard run")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    result = run(
        torch.device(args.device),
        args.epochs,
        args.fold_limit,
        args.features,
        mlp=args.mlp,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            result, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        )
        + "\n"
    )
    print(
        f"Saved {len(result['runs'])} conditions × {len(result['splits'])} folds to {output}"
    )


if __name__ == "__main__":
    main()
