from typing import Any, Protocol
from itertools import combinations

import numpy as np
import networkx as nx

from src.plotting.graphs import plot_graph, plot_network_via_plotly
from src.common import AnyNxGraph 


class CentralityMeasure(Protocol):
    def __call__(self, G: AnyNxGraph) -> dict[Any, float]:
        ...


def closeness_centrality(G: AnyNxGraph) -> dict[Any, float]:
    centrality = {}
    for v in G:
        lengths = nx.single_source_shortest_path_length(G, v)
        lengths_sum = sum(lengths.values())
        if lengths_sum > 0 and len(G) > 1:
            centrality[v] = (len(lengths) - 1) / lengths_sum
        else:
            centrality[v] = 0.0
    return centrality


def betweenness_centrality(G: AnyNxGraph) -> dict[Any, float]: 
    centrality = {node: 0.0 for node in G}
    nodes = list(G)
    for s, t in combinations(nodes, 2):
        try:
            paths = list(nx.all_shortest_paths(G, source=s, target=t))
            num_paths = len(paths)
            for path in paths:
                for node in path[1 : -1]:
                    centrality[node] += 1.0 / num_paths
        except nx.NetworkXNoPath:
            continue
    if len(nodes) > 2:
        scale = 1.0 / ((len(nodes) - 1) * (len(nodes) - 2) / 2)
        centrality = {k: v * scale for k, v in centrality.items()}
    return centrality


def eigenvector_centrality(G: AnyNxGraph) -> dict[Any, float]: 
    nodes = list(G)
    A = nx.to_numpy_array(G, nodelist=nodes, dtype=float)
    n = len(nodes)
    x = np.ones(n)
    for _ in range(1000):
        x_last = x.copy()
        x = A @ x
        norm = np.linalg.norm(x)
        if norm == 0:
            return {node: 0.0 for node in nodes}
        x /= norm
        if np.linalg.norm(x - x_last) < 1e-6:
            break
    centrality = {node: float(x[i]) for i, node in enumerate(nodes)}
    return centrality


def plot_centrality_measure(G: AnyNxGraph, measure: CentralityMeasure) -> None:
    values = measure(G)
    if values is not None:
        plot_graph(G, node_weights=values, figsize=(14, 8), name=measure.__name__)
    else:
        print(f"Implement {measure.__name__}")


if __name__ == "__main__":
    G = nx.karate_club_graph()
    
    plot_centrality_measure(G, closeness_centrality)
    plot_centrality_measure(G, betweenness_centrality)
    plot_centrality_measure(G, eigenvector_centrality)

