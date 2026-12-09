import pytest

from search_lib import BFS
from strategies import UCS, AStar
from problems.romania import ROMANIA_GRAPH, SLD_TO_BUCHAREST, MoveToCity, Romania, RomaniaState
from tests.helpers import resolver


def test_ucs_e_astar_acham_solucao_otima() -> None:
    problem = Romania()
    assert resolver(UCS(problem), problem.initial_state).cost == 418
    assert resolver(AStar(problem), problem.initial_state).cost == 418
    assert resolver(AStar(problem, heuristic=None), problem.initial_state).cost == 418


def test_bfs_acha_solucao_nao_otima() -> None:
    """BFS minimiza passos (3), mas resulta em custo maior (450 vs 418)."""
    node = resolver(BFS(Romania()), RomaniaState("Arad"))
    assert node.depth == 3
    assert node.cost == 450


@pytest.mark.parametrize("strategy", [BFS, UCS, AStar])
def test_caminho_leva_ao_objetivo(strategy) -> None:
    problem = Romania()
    node = resolver(strategy(problem), problem.initial_state)
    state, total = problem.initial_state, 0.0
    for action in node.get_path():
        result = action.apply(state)
        assert result is not None
        state, cost = result
        total += cost
    assert problem.is_goal(state) and total == node.cost


def test_acoes_invalidas_e_construtor() -> None:
    problem = Romania()
    assert MoveToCity("Bucharest").apply(problem.initial_state) is None
    assert MoveToCity("Sibiu").apply(RomaniaState("Atlantis")) is None
    assert problem.actions(RomaniaState("Atlantis")) == []
    assert problem.heuristic(RomaniaState("Atlantis")) == 0.0
    with pytest.raises(ValueError):
        Romania(start="Atlantis", goal="Bucharest")


def test_apply_nao_altera_estado_original() -> None:
    state = Romania().initial_state
    result = MoveToCity("Timisoara").apply(state)
    assert state == RomaniaState("Arad")
    assert result == (RomaniaState("Timisoara"), 118.0)


def test_heuristica_admissivel_e_consistente() -> None:
    assert Romania().heuristic(RomaniaState("Bucharest")) == 0.0
    assert Romania(start="Arad", goal="Sibiu").heuristic(RomaniaState("Arad")) == 0.0
    for city in ROMANIA_GRAPH:
        p = Romania(start=city, goal="Bucharest")
        assert p.heuristic(p.initial_state) <= resolver(UCS(p), p.initial_state).cost
    for a, vizinhos in ROMANIA_GRAPH.items():
        for b, custo in vizinhos.items():
            assert SLD_TO_BUCHAREST[a] <= custo + SLD_TO_BUCHAREST[b]


def test_grafo_simetrico_20_cidades() -> None:
    assert len(ROMANIA_GRAPH) == 20
    assert set(SLD_TO_BUCHAREST) == set(ROMANIA_GRAPH)
    for a, vizinhos in ROMANIA_GRAPH.items():
        for b, custo in vizinhos.items():
            assert ROMANIA_GRAPH[b][a] == custo
