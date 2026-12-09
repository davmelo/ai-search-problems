import pytest

from search_lib import BFS, DFS
from strategies import UCS, AStar
from problems.n_queens import NQueens, PlaceQueen, QueensState
from tests.helpers import resolver


def sem_ataques(queens: tuple[int, ...]) -> bool:
    for i in range(len(queens)):
        for j in range(i + 1, len(queens)):
            if queens[i] == queens[j] or abs(queens[i] - queens[j]) == j - i:
                return False
    return True


def test_construtor_rejeita_n_invalido() -> None:
    for n in (0, -1):
        with pytest.raises(ValueError):
            NQueens(n)


def test_apply_conflitos_e_imutabilidade() -> None:
    state = QueensState((0,), 4)
    assert PlaceQueen(0).apply(state) is None
    assert PlaceQueen(1).apply(state) is None
    assert PlaceQueen(4).apply(state) is None
    assert PlaceQueen(2).apply(state) == (QueensState((0, 2), 4), 1.0)
    assert state == QueensState((0,), 4)


def test_actions_e_is_goal() -> None:
    problem = NQueens(4)
    assert problem.actions(QueensState((0,), 4)) == [PlaceQueen(2), PlaceQueen(3)]
    assert problem.actions(QueensState((0, 2), 4)) == []
    solucao = QueensState((1, 3, 0, 2), 4)
    assert problem.is_goal(solucao) and not NQueens(8).is_goal(solucao)


def test_heuristica_zero_admissivel_e_consistente() -> None:
    problem = NQueens(4)
    assert problem.heuristic(QueensState((1, 3, 0, 2), 4)) == 0.0
    assert problem.heuristic(problem.initial_state) == 4.0
    for st in (problem.initial_state, QueensState((0,), 4)):
        for a in problem.actions(st):
            res = a.apply(st)
            assert res is not None
            novo, custo = res
            assert problem.heuristic(st) <= custo + problem.heuristic(novo)


@pytest.mark.parametrize("n,esperado", [(1, 1), (2, 0), (3, 0), (4, 2), (8, 92)])
def test_contagem_de_solucoes(n: int, esperado: int) -> None:
    problem = NQueens(n)

    def enumerar(st: QueensState):
        if problem.is_goal(st):
            return [st]
        achadas = []
        for a in problem.actions(st):
            res = a.apply(st)
            assert res is not None
            achadas.extend(enumerar(res[0]))  # type: ignore[arg-type]
        return achadas

    todas = enumerar(problem.initial_state)
    assert len(todas) == esperado and all(sem_ataques(s.queens) for s in todas)


def test_busca_valida_e_sem_solucao() -> None:
    for strategy in (BFS, DFS, UCS, AStar):
        for n in (4, 8):
            problem = NQueens(n)
            node = resolver(strategy(problem), problem.initial_state)
            assert node.depth == n and node.cost == float(n)
            assert isinstance(node.state, QueensState) and sem_ataques(node.state.queens)
    for n in (2, 3):
        problem = NQueens(n)
        assert AStar(problem).search(problem.initial_state).solution_node is None
