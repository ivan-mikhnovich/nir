"""Directed hierarchy controls for the GraphSAGE alignment experiment."""

from __future__ import annotations

import hashlib
import json
import random

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..taxonomy import Taxonomy
from .gnn import GraphSAGELayer


def topology(tax: Taxonomy, seed: int | None) -> tuple[Tensor, Tensor, dict]:
    """Return parent- and child-receiving-row operators in sorted node order.

    ``parents @ x`` takes messages from each row node's parents; ``children``
    does the converse. Their mean is the symmetric normalized adjacency. As
    in Taxonomy.to_adjacency, missing endpoints are ignored and each node has
    exactly one self-loop, independent of any explicit self-parent assertion.
    Reciprocal subclass links are not an oriented simple graph.
    """
    ids = sorted(tax.nodes)
    index = {name: i for i, name in enumerate(ids)}
    original = {
        (index[p], i)
        for i, child in enumerate(ids)
        for p in tax.nodes[child].parents
        if p in index and p != child
    }
    if any((v, u) in original for u, v in original):
        raise ValueError(f"reciprocal parent links in {tax.name}")

    edges = sorted(original)
    attempts = swaps = replaced = 0
    if seed is not None and len(edges) >= 2:
        rng = random.Random(json.dumps([seed, tax.name, tax.namespace]))
        present = original.copy()
        # Fixed proposal budget, not an unbounded wait for accepted swaps.
        # Sampling with replacement includes no-op steps, even for matchings.
        attempts = 20 * len(edges)
        for _ in range(attempts):
            i, j = rng.randrange(len(edges)), rng.randrange(len(edges))
            a, b = edges[i]
            c, d = edges[j]
            if a == c or b == d or a == d or c == b:
                continue
            if (
                (a, d) in present
                or (c, b) in present
                or (d, a) in present
                or (b, c) in present
            ):
                continue
            present.remove(edges[i])
            present.remove(edges[j])
            edges[i], edges[j] = (a, d), (c, b)
            present.update((edges[i], edges[j]))
            swaps += 1
        replaced = len(original - present)
        edges.sort()

    # Symmetric normalization uses the same undirected degrees on both sides.
    ends = torch.tensor(edges, dtype=torch.long, device="cpu").reshape(-1, 2)
    scale = (
        (torch.bincount(ends.flatten(), minlength=len(ids)) + 1)
        .to(torch.float32)
        .rsqrt()
    )
    parents = scale.square().diag()
    src, dst = ends.unbind(dim=1)
    parents[dst, src] = 2 * scale[dst] * scale[src]
    canonical = json.dumps(
        [(ids[u], ids[v]) for u, v in edges], separators=(",", ":")
    )
    audit = {
        "seed": seed,
        "edges": len(edges),
        "attempts": attempts,
        "swaps": swaps,
        "replaced": replaced,
        "edge_hash": hashlib.sha256(canonical.encode()).hexdigest(),
    }
    return parents, parents.T, audit


class _HierarchyLayer(GraphSAGELayer):
    def forward(self, x: Tensor, messages: tuple[Tensor, ...]) -> Tensor:
        neigh = self.linear_neigh
        if len(messages) == 1:
            branches = (neigh(messages[0]),)
        else:
            # Both modes use every neighbour weight and bias exactly once.
            wp, wc = neigh.weight.chunk(2, dim=0)
            bp, bc = neigh.bias.chunk(2, dim=0)
            branches = (
                F.linear(messages[0], wp, bp),
                F.linear(messages[1], wc, bc),
            )
        combined = F.relu(torch.cat((self.linear_self(x), *branches), dim=-1))
        return self.dropout(x + F.relu(self.linear_out(combined)))


class HierarchyEncoder(nn.Module):
    """One shared taxonomy encoder, with untied residual layers at depth two."""

    def __init__(self, width: int, depth: int, dropout: float):
        super().__init__()
        if width <= 0 or width % 2:
            raise ValueError("width must be positive and even")
        if depth not in (1, 2):
            raise ValueError("depth must be one or two")
        self.gnn_layers = nn.ModuleList(
            _HierarchyLayer(width, width, dropout) for _ in range(depth)
        )
        self.output_proj = nn.Linear(width, width)

    def forward(
        self,
        x: Tensor,
        ops: tuple[Tensor, ...],
        first_messages: tuple[Tensor, ...] | None = None,
    ) -> Tensor:
        """Use () for the node-wise MLP, (undirected,) or (parents, children)."""
        if len(ops) > 2:
            raise ValueError("expected at most two graph operators")
        if first_messages is not None and len(first_messages) != len(ops):
            raise ValueError("expected one cached first message per operator")
        for layer in self.gnn_layers:
            if not ops:
                # Two projections of the same row form a single 2×width MLP
                # hidden layer. Keep the graph model's exact initialization.
                messages = (x,)
            elif first_messages is not None:
                messages = first_messages
            else:
                messages = tuple(op @ x for op in ops)
            x = layer(x, messages)
            first_messages = None
        return self.output_proj(x)
