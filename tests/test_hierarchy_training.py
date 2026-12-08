"""Training negatives must respect both ontology boundaries and all known targets."""

import torch

from src.runners.gnn_hierarchy import Nodes, training_samples
from src.taxonomy import Alignment, TaxonMatch, TaxonNode, Taxonomy


def test_training_rows_use_local_non_gold_targets_without_replacement():
    taxes = {
        name: Taxonomy(name, name, {key: TaxonNode(key, key) for key in keys})
        for name, keys in [
            ("a", ["x", "y"]),
            ("b", ["a", "b", "c", "d", "e", "f"]),
            ("c", ["unseen"]),
        ]
    }
    nodes = Nodes.from_taxonomies(taxes)
    alignment = Alignment(
        "a",
        "b",
        [TaxonMatch("x", "c"), TaxonMatch("x", "a"), TaxonMatch("y", "b")],
    )
    samples = training_samples([alignment], nodes, 4, torch.device("cpu"))
    ax, ay = (nodes.indices["a"][k] for k in ("x", "y"))
    b = nodes.indices["b"]
    gold = {ax: {b["a"], b["c"]}, ay: {b["b"]}}
    assert set(zip(samples.source.tolist(), samples.target.tolist())) == {
        (source, target) for source in gold for target in gold[source]
    }
    for epoch in samples.negative.tolist():
        for source, negatives in zip(
            samples.source.tolist(), epoch, strict=True
        ):
            assert len(set(negatives)) == 3
            assert set(negatives) <= set(b.values()) - gold[source]
    replay = training_samples([alignment], nodes, 4, torch.device("cpu"))
    assert torch.equal(samples.negative, replay.negative)
