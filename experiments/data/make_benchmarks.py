"""Writes the node-classification benchmarks of graphs.BENCHMARKS to experiments/data; the pipeline only reads the
CSV files. Source: the geom-gcn files (Pei et al., 2020), as PyG reads them (duplicate edges removed). Graph: the
component of Topping et al. (2022, github.com/jctops/understanding-oversquashing), which Tori et al. (2025) also use:
from the smallest node not yet assigned, the nodes reachable along out-edges, and the largest such set; then the
undirected graph on it without self-loops, nodes relabeled in increasing order. Tori et al. report the directed
edges inside the component, self-loops included; the node counts below are theirs.

    python experiments/data/make_benchmarks.py
"""
import os
import urllib.request

import numpy as np

GEOM = "https://raw.githubusercontent.com/graphdml-uiuc-jlu/geom-gcn/"
COMMIT = {"chameleon": "f1fc0d14b3b019c562737240d06ec83b07d16a8f", "squirrel": "f1fc0d14b3b019c562737240d06ec83b07d16a8f"}
SETS = {"texas": ("texas", 135, "WebKB Texas"), "cornell": ("cornell", 140, "WebKB Cornell"),
        "wisconsin": ("wisconsin", 184, "WebKB Wisconsin"), "chameleon": ("chameleon", 832, "Wikipedia Chameleon"),
        "squirrel": ("squirrel", 2186, "Wikipedia Squirrel"), "actor": ("film", 4388, "Actor (film)")}
HERE = os.path.dirname(os.path.abspath(__file__))


def fetch(geom_name, file):
    url = f"{GEOM}{COMMIT.get(geom_name, 'master')}/new_data/{geom_name}/{file}"
    with urllib.request.urlopen(url) as fh:
        return fh.read().decode().split("\n")


def component(n, e):
    out = [[] for _ in range(n)]
    for r, c in e:
        out[r].append(c)
    remaining, comps = set(range(n)), []
    while remaining:
        start = min(remaining)
        visited, queued = set(), {start}
        while queued:
            cur = queued.pop()
            visited.add(cur)
            queued.update(v for v in out[cur] if v not in visited and v not in queued)
        comps.append(visited)
        remaining -= visited
    return np.array(sorted(max(comps, key=len)))


def main():
    for file, (geom_name, nodes, label) in SETS.items():
        n0 = len([r for r in fetch(geom_name, "out1_node_feature_label.txt")[1:] if r.strip()])
        rows = [r.split("\t") for r in fetch(geom_name, "out1_graph_edges.txt")[1:] if r.strip()]
        e0 = np.unique(np.array(rows, dtype=np.int64), axis=0)
        keep = component(n0, e0)
        assert len(keep) == nodes, (file, len(keep), nodes)
        remap = -np.ones(n0, np.int64)
        remap[keep] = np.arange(len(keep))
        e = remap[e0]
        e = e[(e[:, 0] >= 0) & (e[:, 1] >= 0) & (e[:, 0] != e[:, 1])]
        e = np.unique(np.sort(e, axis=1), axis=0)
        with open(os.path.join(HERE, f"{file}.csv"), "w", encoding="utf-8") as fh:
            fh.write(f"# {label} (geom-gcn, Pei et al. 2020), undirected; the component of Topping et al. (2022), "
                     f"{nodes} nodes, as in Tori et al. (2025); written by make_benchmarks.py\n")
            fh.writelines(f"{u},{v}\n" for u, v in e)
        print(f"{file}: {nodes} nodes, {len(e)} edges")


if __name__ == "__main__":
    main()
