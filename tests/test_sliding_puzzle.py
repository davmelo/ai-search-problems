import pytest

from strategies import AStar, GraphSearch
from problems.sliding_puzzle import SlidingAction, SlidingPuzzle, SlidingState
from tests.helpers import resolver

GOAL_3x3 = (1, 2, 3, 4, 5, 6, 7, 8, 0)
ONE_STEP_3x3 = (1, 2, 3, 4, 5, 6, 7, 0, 8)
ONE_STEP_4x4 = tuple(range(1, 15)) + (0, 15)
ONE_STEP_4x3 = tuple(range(1, 11)) + (0, 11)


@pytest.mark.parametrize("rows,cols,steps,seed", [(3, 3, 5, 42), (3, 3, 8, 7), (4, 4, 6, 1), (4, 3, 6, 10)])
def test_astar_resolve_tamanhos(rows: int, cols: int, steps: int, seed: int) -> None:
    problem = SlidingPuzzle.random_instance(rows=rows, cols=cols, steps=steps, seed=seed)
    node = resolver(AStar(problem), problem.initial_state)
    assert node.depth <= steps


def test_solucao_1_passo_e_caminho_valido() -> None:
    for rows, cols, initial in ((3, 3, ONE_STEP_3x3), (4, 4, ONE_STEP_4x4), (4, 3, ONE_STEP_4x3)):
        p = SlidingPuzzle(initial, rows=rows, cols=cols)
        assert resolver(AStar(p), p.initial_state).depth == 1

    problem = SlidingPuzzle.random_instance(rows=4, cols=3, steps=5, seed=13)
    node = resolver(AStar(problem), problem.initial_state)
    state = problem.initial_state
    for action in node.get_path():
        res = action.apply(state)
        assert res is not None
        state = res[0]  # type: ignore[assignment]
    assert problem.is_goal(state)


def test_graph_search_bfs_resolve() -> None:
    problem = SlidingPuzzle.random_instance(rows=3, cols=3, steps=4, seed=1)
    assert resolver(GraphSearch(problem, "bfs"), problem.initial_state).depth <= 4


def test_acoes_invalidas_e_imutabilidade() -> None:
    top_left = SlidingState((0, 1, 2, 3, 4, 5, 6, 7, 8), 3, 3)
    bot_right = SlidingState(GOAL_3x3, 3, 3)
    assert SlidingAction("DOWN").apply(top_left) is None
    assert SlidingAction("RIGHT").apply(top_left) is None
    assert SlidingAction("UP").apply(bot_right) is None
    assert SlidingAction("LEFT").apply(bot_right) is None
    assert SlidingAction("DIAGONAL").apply(top_left) is None

    state = SlidingState(ONE_STEP_3x3, 3, 3)
    res = SlidingAction("RIGHT").apply(state)
    assert res is not None and res[0] is not state and state.board == ONE_STEP_3x3


def test_heuristicas_zero_admissivel_e_dominancia() -> None:
    for rows, cols, steps, seed in ((3, 3, 8, 5), (4, 3, 6, 8), (4, 4, 5, 3)):
        p = SlidingPuzzle.random_instance(rows=rows, cols=cols, steps=steps, seed=seed)
        assert p.heuristic(p.goal) == 0.0 and p.misplaced_tiles(p.goal) == 0.0
        real = resolver(AStar(p), p.initial_state).cost
        h_man = p.manhattan_distance(p.initial_state)
        h_mis = p.misplaced_tiles(p.initial_state)
        assert 0.0 <= h_mis <= h_man <= real

    # Caso 4x3: peça 11 deslocada 1 passo -> Manhattan exato = 1.0 (custo real = 1)
    p_4x3 = SlidingPuzzle(ONE_STEP_4x3, rows=4, cols=3)
    assert p_4x3.manhattan_distance(p_4x3.initial_state) == 1.0


def test_caso_sem_solucao_paridade() -> None:
    # Em grade 2x2 (12 estados alcançáveis), trocar 1 e 2 torna o objetivo inalcançável.
    impossible = SlidingPuzzle((2, 1, 3, 0), rows=2, cols=2)
    assert GraphSearch(impossible, "bfs").search(impossible.initial_state).solution_node is None


def test_construtor_rejeita_invalido() -> None:
    with pytest.raises(ValueError):
        SlidingPuzzle((1, 2, 3, 4, 5, 6, 7, 8), rows=3, cols=3)
    with pytest.raises(ValueError):
        SlidingPuzzle((1, 1, 2, 3, 4, 5, 6, 7, 8), rows=3, cols=3)
    with pytest.raises(ValueError):
        SlidingPuzzle((0,), rows=1, cols=1)
