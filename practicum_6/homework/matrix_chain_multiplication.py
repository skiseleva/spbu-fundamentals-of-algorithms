from pathlib import Path
from typing import Any, Union

import numpy as np
import networkx as nx

from src.plotting.graphs import plot_graph
from src.common import AnyNxGraph


class MatrixChainMultiplication:
    def __init__(self) -> None:

        pass

    def run(
        self,
        matrices: list[dict[str, Union[str, tuple[int, int]]]]
    ) -> tuple[AnyNxGraph, Any]:
        num_matrices = len(matrices)
        dimensions = [matrices[0]["shape"][0]]
        for m in matrices:
            dimensions.append(m["shape"][1])
        min_cost = [[0] * num_matrices for _ in range(num_matrices)]
        split_point = [[0] * num_matrices for _ in range(num_matrices)]

        for chain_length in range(2, num_matrices + 1):
            for i in range(num_matrices - chain_length + 1):
                j = i + chain_length - 1
                min_cost[i][j] = float("inf")
                for k in range(i, j):
                    cost = min_cost[i][k] + min_cost[k + 1][j] + dimensions[i] * dimensions[k + 1] * dimensions[j + 1]
                    if cost < min_cost[i][j]:
                        min_cost[i][j] = cost
                        split_point[i][j] = k

        G = nx.Graph()

        def build_tree(i: int, j: int) -> Any:
            if i == j:
                name = matrices[i]["matrix_name"]
                G.add_node(name)
                return name
            else:
                split = split_point[i][j]
                left = build_tree(i, split)
                right = build_tree(split + 1, j)
                node_id = f"({left}{right})"
                G.add_node(node_id)
                G.add_edge(node_id, left)
                G.add_edge(node_id, right)
                return node_id

        root = build_tree(0, num_matrices - 1)
        return G, root


if __name__ == "__main__":

    test_matrices = [
        {
            "matrix_name": "A",
            "shape": (2, 3),
        },
        {
            "matrix_name": "B",
            "shape": (3, 10),
        },
        {
            "matrix_name": "C",
            "shape": (10, 20),
        },
        {
            "matrix_name": "D",
            "shape": (20, 3),
        },
    ]

    mcm = MatrixChainMultiplication()
    matmul_tree, root = mcm.run(test_matrices)

    plot_graph(matmul_tree)

