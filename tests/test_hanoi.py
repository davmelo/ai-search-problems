import pytest

from search_lib import BFS, DLS
from problems.hanoi import Hanoi, HanoiState, MoveDisk
from tests.helpers import resolver


@pytest.mark.parametrize("n", [1, 2, 3])
def test_bfs_acha_solucao_otima(n: int) -> None:
    problem = Hanoi(n_disks=n)
    node = resolver(BFS(problem), problem.initial_state)
    assert node.depth == node.cost == 2**n - 1


def test_dls_limite_otimo_e_curto() -> None:
    problem = Hanoi(n_disks=3)
    assert resolver(DLS(problem, depth_limit=7), problem.initial_state).depth == 7
    assert DLS(problem, depth_limit=6).search(problem.initial_state).solution_node is None


def test_caminho_leva_ao_objetivo() -> None:
    problem = Hanoi(n_disks=3)
    node = resolver(BFS(problem), problem.initial_state)
    state = problem.initial_state
    for action in node.get_path():
        result = action.apply(state)
        assert result is not None
        state = result[0]
    assert problem.is_goal(state)


def test_quatro_pinos_reduz_solucao() -> None:
    # Com 4 pinos e 3 discos, o ótimo cai de 7 para 5 passos.
    problem = Hanoi(n_disks=3, n_pegs=4)
    assert resolver(BFS(problem), problem.initial_state).depth == 5


def test_acao_invalida_e_imutabilidade() -> None:
    state = Hanoi(n_disks=3).initial_state
    copia = HanoiState(state.pegs)
    assert MoveDisk(1, 2).apply(state) is None      # origem vazia
    assert MoveDisk(0, 0).apply(state) is None      # mesmo pino
    first = MoveDisk(0, 1).apply(state)
    assert first is not None
    assert MoveDisk(0, 1).apply(first[0]) is None   # disco maior sobre menor
    assert state == copia


def test_heuristica_zero_e_admissivel() -> None:
    problem = Hanoi(n_disks=3)
    assert problem.heuristic(problem.goal) == 0.0
    assert problem.heuristic(problem.initial_state) <= 2**3 - 1
