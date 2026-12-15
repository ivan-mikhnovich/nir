"""Controls for direction, topology and depth in the hierarchy experiment."""

import math

import pytest
import torch

from src.matchers.gnn import SiameseGraphSAGE
from src.matchers.hierarchy import HierarchyEncoder, topology


def test_operators_use_receiving_rows_and_legacy_normalization(taxonomy):
    tax = taxonomy(
        {
            "leaf": ["mid", "mid"],
            "root": [],
            "mid": ["root"],
            "solo": ["absent", "solo"],
        }
    )
    p, c, audit = topology(tax, None)
    ids, adjacency = tax.to_adjacency()
    assert ids == ["leaf", "mid", "root", "solo"]
    k = 2 / math.sqrt(6)
    expected = torch.tensor(
        [[0.5, k, 0, 0], [0, 1 / 3, k, 0], [0, 0, 0.5, 0], [0, 0, 0, 1]]
    )
    torch.testing.assert_close(p, expected)
    torch.testing.assert_close(c, expected.T)
    torch.testing.assert_close((p + c) / 2, adjacency)
    assert audit["edges"] == 2 and audit["replaced"] == audit["swaps"] == 0


def _links(parent_operator):
    mask = parent_operator > 0
    mask.fill_diagonal_(False)
    return mask


def test_rewire_preserves_named_node_degrees_and_audits_actual_replacements(
    taxonomy,
):
    graph = {"isolate": []}
    for i in range(10):
        graph[f"r{i}"] = []
        graph[f"m{i}"] = [f"r{i}", f"r{(i + 1) % 10}"]
        graph[f"l{i}"] = [f"m{i}"]
    p0, _, observed = topology(taxonomy(graph), None)
    p, c, audit = topology(taxonomy(graph), 17)
    before, after = _links(p0), _links(p)
    assert audit["edges"] == after.sum().item() == before.sum().item()
    assert audit["replaced"] == (before & ~after).sum().item() > 0
    assert audit["swaps"] > 0
    assert audit["edge_hash"] != observed["edge_hash"]
    assert not (after & after.T).any()
    for dim in (0, 1):
        assert torch.equal(before.sum(dim), after.sum(dim))
    assert torch.equal((before | before.T).sum(1), (after | after.T).sum(1))
    torch.testing.assert_close(p.diag(), p0.diag())
    torch.testing.assert_close(c, p.T)

    # Seeded results must not depend on parser traversal order.
    reverse = {node: list(reversed(graph[node])) for node in reversed(graph)}
    p_repeat, _, repeated = topology(taxonomy(reverse), 17)
    assert repeated == audit and torch.equal(p_repeat, p)


@pytest.mark.parametrize(
    "graph", [{"a": [], "b": []}, {"a": [], "b": ["a"], "c": ["a"], "d": []}]
)
def test_unswappable_graph_records_no_change(taxonomy, graph):
    tax = taxonomy(graph)
    p0, _, orig = topology(tax, None)
    p, _, null = topology(tax, 1)
    assert null["replaced"] == null["swaps"] == 0
    assert null["edge_hash"] == orig["edge_hash"] and torch.equal(p, p0)


@pytest.mark.parametrize("depth", [1, 2])
def test_control_has_nir_capacity_initialization_and_numerical_output(
    taxonomy, depth
):
    tax = taxonomy({"a": [], "b": ["a"], "c": []})
    _, adj = tax.to_adjacency()
    x = torch.arange(-6, 6, dtype=torch.float32).reshape(3, 4)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(101)
        model = HierarchyEncoder(4, depth, dropout=0.25)
        torch.manual_seed(101)
        reference = SiameseGraphSAGE(4, 4, 4, depth, dropout=0.25)
        assert sum(p.numel() for p in model.parameters()) == sum(
            p.numel() for p in reference.parameters()
        )
        for param, ref in zip(
            model.parameters(), reference.parameters(), strict=True
        ):
            torch.testing.assert_close(param, ref, rtol=0, atol=0)
        # Same masks check that the residual sits inside the dropout, too.
        torch.manual_seed(202)
        expected = reference.encode(x, adj)
        torch.manual_seed(202)
        torch.testing.assert_close(model(x, (adj,)), expected)
        # With identical messages, assigning half the rows to each direction
        # must neither add parameters nor silently discard an output channel.
        torch.manual_seed(202)
        torch.testing.assert_close(model(x, (adj, adj)), expected)


@pytest.mark.parametrize("depth", [1, 2])
def test_mlp_is_nodewise_and_matches_the_full_self_only_network(depth):
    x = torch.arange(-6, 6, dtype=torch.float32).reshape(3, 4)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = HierarchyEncoder(4, depth, dropout=0).eval()
    with torch.no_grad():
        encoded = model(x, ())
        # Neighbours cannot affect the output, even through the second block.
        torch.testing.assert_close(encoded[:1], model(x[:1], ()))
        identity = torch.eye(len(x))
        torch.testing.assert_close(encoded, model(x, (identity, identity)))


def test_directed_two_hop_propagation_and_frozen_first_messages(taxonomy):
    tax = taxonomy({"a": [], "b": ["a"], "c": ["b"]})
    p, c, _ = topology(tax, None)
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    model = HierarchyEncoder(2, 2, dropout=0)
    with torch.no_grad():
        # Identity projection of the two neighbour channels, with a different
        # scale per layer to distinguish an untied second hop from repetition.
        identity = torch.eye(2)
        for gain, layer in enumerate(model.gnn_layers, start=1):
            layer.linear_self.weight.zero_()
            layer.linear_self.bias.zero_()
            layer.linear_neigh.weight.copy_(gain * identity)
            layer.linear_neigh.bias.zero_()
            layer.linear_out.weight.zero_()
            layer.linear_out.weight[:, 2:].copy_(identity)
            layer.linear_out.bias.zero_()
        model.output_proj.weight.copy_(identity)
        model.output_proj.bias.zero_()

    first = (p @ x, c @ x)
    h = x + torch.cat((first[0][:, :1], first[1][:, 1:]), dim=1)
    expected = h + 2 * torch.cat((p @ h[:, :1], c @ h[:, 1:]), dim=1)
    torch.testing.assert_close(model(x, (p, c)), expected)
    torch.testing.assert_close(
        model(x, (p, c), first_messages=first), expected
    )
