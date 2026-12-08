"""Modelled training-step time of a partition, and a partitioner minimising it.

The partition study fitted the measured 4-GPU step time of 14 partitions of
``global_hierarchical_graph`` (hidden 256) with

    time = constant + a * span + b * traffic

where, with W(p, s), u(s), x(s) and H(p, s) as in ``costs.py``,

    span    = sum_s u(s) max_p W(p, s)       edge and node updates on the
                                             critical path of one step
    traffic = max_p sum_s x(s) H(p, s)       halo node copies received by the
                                             busiest GPU

``ModelBands`` searches partitions made of longitude bands whose borders may
differ between layers (grid and every mesh level): one set of borders per
layer balances the work of that layer's edge sets, which is what span
measures, while borders that stay close across layers keep inter-layer halos
small. The borders start from cost-balanced longitude bands and are moved
node by node (pattern search) while the modelled time falls, from several
rotations of the band pattern.
"""

# Standard library
from dataclasses import dataclass
from typing import Dict, List, Optional

# Third-party
import numpy as np

# Local
from .costs import NODE_UPDATE_COST, CostModel, node_weights

# Fit on all 14 measured partitions (six strategies and eight synthetic
# partitions; jobs 6088, 6104, 6116 and 6133), message-passing
# implementation, 4 x GTX 1080 Ti, hidden 256, batch 2, one AR step.
DEFAULT_STEP_TIME = {
    "constant_ms": 86.8,
    "span_us": 0.83,
    "traffic_us": 0.55,
    "source": "partition study fit on 14 partitions (jobs 6088, 6104, "
    "6116, 6133), global_hierarchical_graph, hidden 256, 4 GPUs",
}


def step_time_coefficients(model: CostModel) -> Dict[str, float]:
    """The cost model's ``step_time`` section, or the study's fit."""
    return {**DEFAULT_STEP_TIME, **(model.step_time or {})}


@dataclass
class StepTerms:
    span: float  # updates per step on the critical path
    span_ideal: float  # span of a perfectly balanced split
    traffic: float  # halo node copies of the busiest GPU per step
    time_ms: float  # modelled step time


def step_terms(graph, owners, k, model: CostModel) -> StepTerms:
    """Span, traffic and modelled time of ``owners`` (one array per layer)."""
    c = step_time_coefficients(model)
    span = ideal = 0.0
    traffic = np.zeros(k)
    for es in graph.edge_sets:
        work = _work(graph, es, owners[es.dst], k)
        span += model.uses[es.name] * work.max()
        ideal += model.uses[es.name] * work.mean()
        traffic += model.exchanges[es.name] * _halo(
            es.edge_index, owners[es.src], owners[es.dst], k,
            len(graph.layers[es.src]),
        )
    traffic = float(traffic.max())
    time_ms = (
        c["constant_ms"] + c["span_us"] * 1e-3 * span
        + c["traffic_us"] * 1e-3 * traffic
    )
    return StepTerms(float(span), float(ideal), traffic, float(time_ms))


def _work(graph, es, dst_owners, k):
    """W(p, s): edges received plus NODE_UPDATE_COST per receiver node."""
    edges = np.bincount(dst_owners[es.edge_index[1]], minlength=k)
    return edges + NODE_UPDATE_COST * np.bincount(dst_owners, minlength=k)


def _halo(edge_index, src_owners, dst_owners, k, n_src):
    """H(p, s): distinct senders outside p with an edge into p."""
    receiving = dst_owners[edge_index[1]]
    cut = src_owners[edge_index[0]] != receiving
    mark = np.zeros(n_src * k, dtype=bool)
    mark[edge_index[0, cut] * k + receiving[cut]] = True
    return mark.reshape(n_src, k).sum(axis=0)


def _longitude(xyz):
    return np.arctan2(xyz[:, 1], xyz[:, 0])


class _BandSearch:
    """Pattern search over per-layer band borders for one band origin.

    Nodes of layer l are sorted by longitude east of ``origin`` (latitude
    breaks ties); ``cuts[l]`` holds k + 1 positions in that order, and the
    nodes between cuts[l][q] and cuts[l][q + 1] form band q.
    """

    def __init__(self, graph, model, k, origin, borders):
        self.graph, self.k = graph, k
        coefficients = step_time_coefficients(model)
        self.a = coefficients["span_us"] * 1e-3
        self.b = coefficients["traffic_us"] * 1e-3
        self.sets = graph.edge_sets
        self.uses = np.array([model.uses[es.name] for es in self.sets])
        self.exchanges = np.array(
            [model.exchanges[es.name] for es in self.sets]
        )
        self.order, self.rank, self.cuts = [], [], []
        for layer in graph.layers:
            angle = np.mod(_longitude(layer.xyz) - origin, 2 * np.pi)
            order = np.lexsort((layer.lon_lat[:, 1], angle))
            rank = np.empty(len(order), dtype=np.int64)
            rank[order] = np.arange(len(order))
            inner = np.searchsorted(angle[order], np.sort(borders))
            self.order.append(order)
            self.rank.append(rank)
            self.cuts.append(np.concatenate([[0], inner, [len(order)]]))
        # Prefix sums of per-node work in band order, per edge set
        self.prefix = []
        for es in self.sets:
            n = len(graph.layers[es.dst])
            work = (
                np.bincount(es.edge_index[1], minlength=n) + NODE_UPDATE_COST
            )
            self.prefix.append(
                np.concatenate([[0.0], np.cumsum(work[self.order[es.dst]])])
            )
        self.owners = [self._owners(i) for i in range(len(graph.layers))]
        self.halo = np.array([self._set_halo(i) for i in range(len(self.sets))])

    def _owners(self, layer):
        return np.searchsorted(
            self.cuts[layer][1:-1], self.rank[layer], side="right"
        )

    def _set_halo(self, i, owners=None):
        es = self.sets[i]
        owners = self.owners if owners is None else owners
        return _halo(
            es.edge_index, owners[es.src], owners[es.dst], self.k,
            len(self.graph.layers[es.src]),
        )

    def _span(self, cuts):
        return sum(
            u * np.diff(p[cuts[es.dst]]).max()
            for u, p, es in zip(self.uses, self.prefix, self.sets)
        )

    def cost(self, cuts=None, halo=None):
        cuts = self.cuts if cuts is None else cuts
        halo = self.halo if halo is None else halo
        traffic = (self.exchanges[:, None] * halo).sum(axis=0).max()
        return self.a * self._span(cuts) + self.b * traffic

    def _try(self, layer, j, position):
        """Cost with cut j of ``layer`` at ``position``, and its halo."""
        cuts = list(self.cuts)
        cuts[layer] = self.cuts[layer].copy()
        cuts[layer][j] = position
        owners = list(self.owners)
        owners[layer] = np.searchsorted(
            cuts[layer][1:-1], self.rank[layer], side="right"
        )
        halo = self.halo.copy()
        for i, es in enumerate(self.sets):
            if layer in (es.src, es.dst):
                halo[i] = self._set_halo(i, owners)
        return self.cost(cuts, halo), cuts, owners, halo

    def run(self, max_evaluations=4000):
        best = self.cost()
        steps = {
            (layer, j): max(1, len(self.order[layer]) // (16 * self.k))
            for layer in range(len(self.order))
            for j in range(1, self.k)
        }
        evaluations = 0
        while evaluations < max_evaluations and max(steps.values()) >= 1:
            for (layer, j), step in steps.items():
                if step < 1:
                    continue
                moved = False
                for sign in (1, -1):
                    cuts = self.cuts[layer]
                    position = cuts[j] + sign * step
                    if not cuts[j - 1] < position < cuts[j + 1]:
                        continue
                    cost, *state = self._try(layer, j, position)
                    evaluations += 1
                    if cost < best - 1e-12:
                        best = cost
                        self.cuts, self.owners, self.halo = state
                        moved = True
                        break
                if not moved:
                    steps[(layer, j)] = step // 2
        return best


def model_bands(
    graph, k, model: CostModel, rotations: int = 4,
    max_evaluations: int = 4000,
) -> List[np.ndarray]:
    """Per-layer longitude bands minimising the modelled step time.

    Every rotation starts from cost-balanced longitude bands with the band
    origin turned by 1 / (rotations * k) of a full circle; the best result
    over all rotations is returned.
    """
    # Local
    from .partition import LongitudeBands

    model.check(graph)
    weights = np.concatenate(node_weights(graph, model))
    xyz = np.concatenate([layer.xyz for layer in graph.layers])
    lon = _longitude(xyz)
    best_cost, best_owners = np.inf, None
    for r in range(rotations):
        bands = LongitudeBands(k).fit(xyz, weights)
        origin = bands.offset + 2 * np.pi * r / (rotations * k)
        # Equal-weight borders measured from this origin
        angle = np.mod(lon - origin, 2 * np.pi)
        order = np.argsort(angle, kind="stable")
        cumulative = np.cumsum(weights[order])
        cut = np.searchsorted(
            cumulative, cumulative[-1] * np.arange(1, k) / k
        )
        borders = angle[order][np.minimum(cut, len(order) - 1)]
        search = _BandSearch(graph, model, k, origin, borders)
        cost = search.run(max_evaluations)
        if cost < best_cost:
            best_cost, best_owners = cost, search.owners
    return [np.asarray(o, dtype=np.int64) for o in best_owners]
