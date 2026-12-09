from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Tuple

import pytest

from search_lib import BFS
from search_lib.core import Action, Problem, State
from problems.hanoi import Hanoi
from strategies import UCS, AStar, GraphSearch
from tests.helpers import resolver

EDGES: Dict[str, Dict[str, float]] = {
    "A": {"B": 1, "C": 5}, "B": {"A": 1, "D": 1},
    "C": {"A": 5, "G": 1}, "D": {"B": 1, "G": 1}, "G": {"C": 1, "D": 1},
}
H_ADMISSIVEL: Dict[str, float] = {"A": 3, "B": 2, "C": 1, "D": 1, "G": 0}


@dataclass(frozen=True)
class Node(State):
    name: str


class Go(Action):
    def __init__(self, dest: str):
        self.dest = dest

    def apply(self, state: State) -> Optional[Tuple[State, float]]:
        cost = EDGES.get(state.name, {}).get(self.dest) if isinstance(state, Node) else None
        return None if cost is None else (Node(self.dest), float(cost))


class WeightedGraph(Problem):
    def __init__(self, goal: str = "G", h: Optional[Mapping[str, float]] = None):
        self.goal, self._h = goal, h or {}

    def actions(self, state: State) -> List[Action]:
        return [Go(d) for d in EDGES.get(state.name, {})] if isinstance(state, Node) else []

    def is_goal(self, state: State) -> bool:
        return isinstance(state, Node) and state.name == self.goal

    def heuristic(self, state: State) -> float:
        return self._h.get(state.name, 0.0) if isinstance(state, Node) else 0.0


def test_bfs_nao_otimo_vs_ucs_e_astar() -> None:
    assert resolver(BFS(WeightedGraph()), Node("A")).cost == 6.0
    p = WeightedGraph(h=H_ADMISSIVEL)
    assert resolver(UCS(p), Node("A")).cost == 3.0
    assert resolver(AStar(p), Node("A")).cost == 3.0
    assert AStar(p).search(Node("A")).metrics.nodes_expanded <= UCS(p).search(Node("A")).metrics.nodes_expanded


def test_astar_heuristica_parametro_e_inconsistente() -> None:
    p = WeightedGraph()
    node = resolver(AStar(p, heuristic=lambda s: H_ADMISSIVEL[s.name]), Node("A"))  # type: ignore[attr-defined]
    assert node.cost == 3.0
    h_inc = {"A": 0.0, "B": 2.0, "C": 0.0, "D": 0.0, "G": 0.0}
    assert resolver(AStar(WeightedGraph(h=h_inc)), Node("A")).cost == 3.0


def test_sem_solucao_e_objetivo_inicial() -> None:
    p = WeightedGraph(goal="Z")
    for strat in (UCS(p), AStar(p), GraphSearch(p, "bfs")):
        assert strat.search(Node("A")).solution_node is None
    assert resolver(UCS(WeightedGraph()), Node("G")).cost == 0.0


def test_graph_search_bfs_dfs_e_modo_invalido() -> None:
    assert resolver(GraphSearch(WeightedGraph(), "bfs"), Node("A")).depth == 2
    assert resolver(GraphSearch(WeightedGraph(), "dfs"), Node("A")).state == Node("G")
    with pytest.raises(ValueError):
        GraphSearch(WeightedGraph(), "xyz")


def test_hanoi_4_discos_e_astar_vs_ucs() -> None:
    p = Hanoi(n_disks=4)
    assert resolver(GraphSearch(p, "bfs"), p.initial_state).depth == 15
    assert resolver(UCS(p), p.initial_state).cost == 15.0
    assert resolver(AStar(p), p.initial_state).cost == 15.0
    assert AStar(p).search(p.initial_state).metrics.nodes_expanded <= UCS(p).search(p.initial_state).metrics.nodes_expanded
