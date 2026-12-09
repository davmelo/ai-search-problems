from dataclasses import dataclass
from typing import List, Optional, Tuple

from search_lib.core import Action, Problem, State

_ROADS = [
    ("Oradea", "Zerind", 71), ("Oradea", "Sibiu", 151), ("Zerind", "Arad", 75),
    ("Arad", "Sibiu", 140), ("Arad", "Timisoara", 118), ("Timisoara", "Lugoj", 111),
    ("Lugoj", "Mehadia", 70), ("Mehadia", "Drobeta", 75), ("Drobeta", "Craiova", 120),
    ("Craiova", "Rimnicu Vilcea", 146), ("Craiova", "Pitesti", 138), ("Sibiu", "Fagaras", 99),
    ("Sibiu", "Rimnicu Vilcea", 80), ("Rimnicu Vilcea", "Pitesti", 97), ("Fagaras", "Bucharest", 211),
    ("Pitesti", "Bucharest", 101), ("Bucharest", "Giurgiu", 90), ("Bucharest", "Urziceni", 85),
    ("Urziceni", "Hirsova", 98), ("Urziceni", "Vaslui", 142), ("Hirsova", "Eforie", 86),
    ("Vaslui", "Iasi", 92), ("Iasi", "Neamt", 87),
]

ROMANIA_GRAPH: dict[str, dict[str, int]] = {}
for a, b, cost in _ROADS:
    ROMANIA_GRAPH.setdefault(a, {})[b] = cost
    ROMANIA_GRAPH.setdefault(b, {})[a] = cost

# Distância em linha reta até Bucharest (heurística clássica do AIMA)
SLD_TO_BUCHAREST = {
    "Arad": 366, "Bucharest": 0, "Craiova": 160, "Drobeta": 242,
    "Eforie": 161, "Fagaras": 176, "Giurgiu": 77, "Hirsova": 151,
    "Iasi": 226, "Lugoj": 244, "Mehadia": 241, "Neamt": 234,
    "Oradea": 380, "Pitesti": 100, "Rimnicu Vilcea": 193, "Sibiu": 253,
    "Timisoara": 329, "Urziceni": 80, "Vaslui": 199, "Zerind": 374,
}


# 1) Estado
@dataclass(frozen=True)
class RomaniaState(State):
    """Cidade atual onde o agente está no mapa da Romênia."""
    city: str


# 2) Ação
class MoveToCity(Action):
    """Move da cidade atual para a cidade `dst` usando o custo da estrada."""

    def __init__(self, dst: str):
        self.dst = dst

    def apply(self, state: State) -> Optional[Tuple[State, float]]:
        if not isinstance(state, RomaniaState):
            return None
        cost = ROMANIA_GRAPH.get(state.city, {}).get(self.dst)
        if cost is None:
            return None
        return RomaniaState(self.dst), float(cost)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, MoveToCity) and self.dst == other.dst

    def __hash__(self) -> int:
        return hash(self.dst)

    def __repr__(self) -> str:
        return f"MOVER({self.dst})"


# 3) Problema
class Romania(Problem):
    """Mapa da Romênia: caminho de menor custo entre duas cidades."""

    def __init__(self, start: str = "Arad", goal: str = "Bucharest"):
        if start not in ROMANIA_GRAPH or goal not in ROMANIA_GRAPH:
            raise ValueError("Cidades inválidas.")
        self.initial_state = RomaniaState(start)
        self.goal = RomaniaState(goal)

    def is_goal(self, state: State) -> bool:
        return state == self.goal

    def actions(self, state: State) -> List[Action]:
        if not isinstance(state, RomaniaState):
            return []
        return [MoveToCity(d) for d in ROMANIA_GRAPH.get(state.city, {})]

    def heuristic(self, state: State) -> float:
        if not isinstance(state, RomaniaState) or self.goal.city != "Bucharest":
            return 0.0
        return float(SLD_TO_BUCHAREST.get(state.city, 0.0))
