"""Modelled training-step time of a partition, and a partitioner minimising it.

The partition study fitted the measured 4-GPU step time of 14 partitions of
``global_hierarchical_graph`` (hidden 256) with

    time = constant + a * span + b * traffic

where, with W(p, s), u(s), x(s) and H(p, s) as in ``costs.py``,

    span    = sum_s u(s) max_p W(p, s)       edge and node updates on the
                                             critical path of one step
    traffic = max_p sum_s x(s) H(p, s)       halo node copies received by the
                                             busiest GPU

``model_bands`` searches partitions made of longitude bands whose borders may
differ between layers (grid and every mesh level): one set of borders per
layer balances the work of that layer's edge sets, which is what span
measures, while borders that stay close across layers keep inter-layer halos
small. The borders start from cost-balanced longitude bands and are moved
node by node (pattern search) while the modelled time falls, from several
rotations of the band pattern. ``model_refined`` then moves single nodes
between partitions while a smoothed version of the modelled time falls; it
can balance several edge sets that share receivers (e.g. grid-to-mesh and
mesh-to-mesh edges into mesh 0), which one set of borders per layer cannot.
"""

# Standard library
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional

# Third-party
import numpy as np

# Local
from .costs import CostModel, node_weights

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
        work = _work(model, es, owners[es.dst], k)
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


def _work(model, es, dst_owners, k):
    """W(p, s): weighted edges received plus weighted receiver nodes."""
    e, v = model.work_weights(es.name)
    edges = np.bincount(dst_owners[es.edge_index[1]], minlength=k)
    return e * edges + v * np.bincount(dst_owners, minlength=k)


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
            e, v = model.work_weights(es.name)
            work = e * np.bincount(es.edge_index[1], minlength=n) + v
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


class _Refiner:
    """Single-node moves between partitions with exact incremental span and
    halo bookkeeping.

    Per edge set s it keeps W[s] (k,), H[s] (k,) and count[s][u][p], the
    number of edges of s from sender u into partition p. Moves are accepted
    when they lower a smoothed objective (log-sum-exp instead of max, scale
    ``temperature`` in ms) so that partitions just below the maximum also
    feel the pressure; the best partition under the exact objective is kept.
    """

    def __init__(self, graph, model, k, owners, temperature):
        c = step_time_coefficients(model)
        self.a, self.b = c["span_us"] * 1e-3, c["traffic_us"] * 1e-3
        self.k, self.graph, self.tau = k, graph, temperature
        self.owners = [np.asarray(o, dtype=np.int64).copy() for o in owners]
        self.sets = graph.edge_sets
        self.u = np.array([model.uses[es.name] for es in self.sets], float)
        self.x = np.array([model.exchanges[es.name] for es in self.sets], float)
        n_sets = len(self.sets)
        self.W = np.zeros((n_sets, k))
        self.H = np.zeros((n_sets, k))
        self.node_work = []  # per set: work of each receiver node
        self.incoming = []  # per set: receiver -> list of senders
        self.count = []  # per set: (n_src, k) edges from sender into p
        self.as_dst = defaultdict(list)  # layer -> sets it receives
        self.as_src = defaultdict(list)  # layer -> sets it sends
        for i, es in enumerate(self.sets):
            n_dst = len(graph.layers[es.dst])
            n_src = len(graph.layers[es.src])
            src, dst = es.edge_index
            e, v = model.work_weights(es.name)
            work = e * np.bincount(dst, minlength=n_dst) + v
            self.node_work.append(work)
            self.W[i] = np.bincount(self.owners[es.dst], work, minlength=k)
            order = np.argsort(dst, kind="stable")
            split = np.cumsum(np.bincount(dst, minlength=n_dst))[:-1]
            self.incoming.append(np.split(src[order], split))
            count = np.zeros((n_src, k), dtype=np.int64)
            np.add.at(count, (src, self.owners[es.dst][dst]), 1)
            self.count.append(count)
            remote = count > 0
            remote[np.arange(n_src), self.owners[es.src]] = False
            self.H[i] = remote.sum(axis=0)
            self.as_dst[es.dst].append(i)
            self.as_src[es.src].append(i)

    def _smooth(self, W, H):
        span = self.u @ _lse(W, self.tau / self.a)
        traffic = _lse(self.x @ H, self.tau / self.b)
        return self.a * span + self.b * traffic

    def exact(self, W=None, H=None):
        W = self.W if W is None else W
        H = self.H if H is None else H
        return self.a * (self.u @ W.max(axis=1)) + self.b * (self.x @ H).max()

    def _delta(self, layer, v, q):
        """Changed rows of W and H if node v of ``layer`` moves to q."""
        p = self.owners[layer][v]
        dW, dH = {}, defaultdict(lambda: np.zeros(self.k))
        for i in self.as_dst[layer]:
            row = np.zeros(self.k)
            w = self.node_work[i][v]
            row[p], row[q] = -w, w
            dW[i] = row
            src_owner = self.owners[self.sets[i].src]
            count = self.count[i]
            senders, repeats = np.unique(self.incoming[i][v], return_counts=True)
            for s, r in zip(senders, repeats):
                if count[s, p] == r and src_owner[s] != p:
                    dH[i][p] -= 1
                if count[s, q] == 0 and src_owner[s] != q:
                    dH[i][q] += 1
        for i in self.as_src[layer]:
            count = self.count[i]
            if count[v, p] > 0:
                dH[i][p] += 1
            if count[v, q] > 0:
                dH[i][q] -= 1
        return dW, dH

    def _apply(self, layer, v, q, dW, dH):
        p = self.owners[layer][v]
        for i, row in dW.items():
            self.W[i] += row
        for i, row in dH.items():
            self.H[i] += row
        for i in self.as_dst[layer]:
            for s in self.incoming[i][v]:
                self.count[i][s, p] -= 1
                self.count[i][s, q] += 1
        self.owners[layer][v] = q

    def _neighbour_parts(self):
        """(layer, node, other partition) for every node with an edge to or
        from another partition."""
        moves = set()
        for es in self.sets:
            src, dst = es.edge_index
            ps, pd = self.owners[es.src][src], self.owners[es.dst][dst]
            cut = np.flatnonzero(ps != pd)
            moves.update(zip([es.dst] * len(cut), dst[cut].tolist(), ps[cut].tolist()))
            moves.update(zip([es.src] * len(cut), src[cut].tolist(), pd[cut].tolist()))
        return sorted(moves)

    def run(self, passes, seed=0):
        rng = np.random.default_rng(seed)
        best = self.exact()
        best_owners = [o.copy() for o in self.owners]
        current = self._smooth(self.W, self.H)
        for _ in range(passes):
            moves = self._neighbour_parts()
            rng.shuffle(moves)
            accepted = 0
            for layer, v, q in moves:
                if self.owners[layer][v] == q:
                    continue
                dW, dH = self._delta(layer, v, q)
                W, H = self.W.copy(), self.H.copy()
                for i, row in dW.items():
                    W[i] += row
                for i, row in dH.items():
                    H[i] += row
                value = self._smooth(W, H)
                if value < current - 1e-9:
                    self._apply(layer, v, q, dW, dH)
                    current = value
                    accepted += 1
                    exact = self.exact()
                    if exact < best - 1e-9:
                        best = exact
                        best_owners = [o.copy() for o in self.owners]
            if accepted == 0:
                break
        return best, best_owners


def _lse(values, scale):
    """Smooth maximum along the last axis: scale * log sum exp(v / scale)."""
    values = np.asarray(values, dtype=float)
    top = values.max(axis=-1, keepdims=True)
    return (top + scale * np.log(np.exp((values - top) / scale).sum(
        axis=-1, keepdims=True))).squeeze(-1)


def model_refined(
    graph, k, model: CostModel, rotations: int = 4, passes: int = 8,
    temperature: float = 0.05,
) -> List[np.ndarray]:
    """``model_bands`` followed by single-node refinement (see _Refiner)."""
    owners = model_bands(graph, k, model, rotations)
    _, owners = _Refiner(graph, model, k, owners, temperature).run(passes)
    return owners
