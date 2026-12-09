import pytest

from search_lib import DLS
from problems.hanoi import Hanoi
from problems.infinite import InfiniteNumbers, IntState, Op
from strategies import UCS, AStar, GraphSearch
from tests.helpers import resolver


@pytest.mark.parametrize("target,passos", [(1, 0), (10, 4), (25, 6), (-5, 2)])
def test_passos_minimos_conhecidos(target: int, passos: int) -> None:
    problem = InfiniteNumbers(target)
    inicial = problem.initial_state
    assert resolver(GraphSearch(problem, "bfs"), inicial).depth == passos
    assert resolver(UCS(problem), inicial).cost == passos
    assert resolver(AStar(problem), inicial).cost == passos


def test_caminho_leva_ao_objetivo() -> None:
    problem = InfiniteNumbers(25)
    node = resolver(AStar(problem), problem.initial_state)
    state = problem.initial_state
    for action in node.get_path():
        result = action.apply(state)
        assert result is not None
        state = result[0]
    assert problem.is_goal(state)


def test_custos_diferentes_bfs_nao_otimo() -> None:
    ops = (Op("add", 1, cost=1.0), Op("mul", 2, cost=5.0))
    problem = InfiniteNumbers(target=8, ops=ops)
    inicial = problem.initial_state
    # BFS acha 1->2->4->8 (3 passos, custo 11); UCS e A* acham sete somas +1 (custo 7).
    assert resolver(GraphSearch(problem, "bfs"), inicial).cost == 11
    assert resolver(UCS(problem), inicial).cost == 7
    assert resolver(AStar(problem), inicial).cost == 7


def test_espaco_ilimitado_e_dls_sem_solucao() -> None:
    problem = InfiniteNumbers(target=10)
    mul, state = Op("mul", 2), problem.initial_state
    for _ in range(40):
        res = mul.apply(state)
        assert res is not None
        state = res[0]
    assert state == IntState(2**40)

    # Partindo de 1 só com +2 não existe par; DLS para pelo limite.
    unreachable = InfiniteNumbers(target=4, ops=(Op("add", 2),))
    assert DLS(unreachable, depth_limit=8).search(unreachable.initial_state).solution_node is None


def test_apply_invalido_e_imutavel() -> None:
    estado = IntState(6)
    assert Op("add", 4).apply(estado) == (IntState(10), 1.0)
    assert Op("add", 1).apply(Hanoi(2).initial_state) is None
    assert estado == IntState(6)
    with pytest.raises(ValueError):
        Op("pow", 2)


def test_heuristica_zero_e_admissivel() -> None:
    problem = InfiniteNumbers(target=10)
    assert problem.heuristic(problem.goal) == 0.0
    for v in range(-2, 16):
        real = resolver(UCS(InfiniteNumbers(10, start=v)), IntState(v)).cost
        assert problem.heuristic(IntState(v)) <= real
