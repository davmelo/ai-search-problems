import pytest

from search_lib import BFS, DLS
from search_lib.core import SearchStrategy, State
from problems.rubik_2x2 import FACE_ORDER, RotateFace, Rubik2x2, RubikState
from strategies import AStar, GraphSearch, UCS
from tests.helpers import resolver


def mover(state: RubikState, move: str) -> RubikState:
    res = RotateFace(move).apply(state)
    assert res is not None
    next_state, cost = res
    assert isinstance(next_state, RubikState) and cost == 1.0
    return next_state


@pytest.mark.parametrize("strategy_type", [UCS, AStar, GraphSearch])
def test_solucao_otima_e_caminho(strategy_type: type[SearchStrategy]) -> None:
    initial = mover(mover(RubikState(), "R"), "U")
    problem = Rubik2x2(initial_state=initial)
    node = resolver(strategy_type(problem), initial)
    assert node.cost == node.depth == 2
    assert node.get_path() == [RotateFace("U'"), RotateFace("R'")]
    state: State = initial
    for action in node.get_path():
        res = action.apply(state)
        assert res is not None
        state = res[0]
    assert problem.is_goal(state)


def test_giros_conhecidos_inversas_e_cantos() -> None:
    expected_r = (0, 2, 0, 2, 1, 1, 1, 1, 2, 3, 2, 3, 3, 5, 3, 5, 4, 4, 4, 4, 0, 5, 0, 5)
    assert mover(RubikState(), "R").stickers == expected_r

    original = mover(mover(RubikState(), "R"), "U")
    for face in FACE_ORDER:
        assert mover(mover(original, face), face + "'") == original
        assert mover(original, face + "2") == mover(mover(original, face), face)

    corners = ((3, 4, 9), (2, 8, 17), (0, 16, 21), (1, 20, 5), (13, 11, 6), (12, 19, 10), (14, 23, 18), (15, 7, 22))
    pieces = lambda st: {frozenset(st.stickers[i] for i in c) for c in corners}
    st = RubikState()
    for m in ("R", "U'", "F", "D2", "L'", "B"):
        st = mover(st, m)
        assert pieces(st) == pieces(RubikState())


def test_acoes_restritas_sem_solucao() -> None:
    problem = Rubik2x2(initial_state=mover(RubikState(), "R"), allowed_moves=("U", "U'"))
    assert AStar(problem).search(problem.initial_state).solution_node is None


def test_objetivo_personalizado_e_dls() -> None:
    goal = mover(RubikState(), "R2")
    problem = Rubik2x2(initial_state=RubikState(), goal=goal, allowed_moves=("R2",))
    assert resolver(BFS(problem), problem.initial_state).cost == 1
    assert resolver(DLS(problem, depth_limit=1), problem.initial_state).cost == 1
    assert DLS(problem, depth_limit=0).search(problem.initial_state).solution_node is None


def test_acao_invalida_imutabilidade_e_eq_hash() -> None:
    state = RubikState()
    assert RotateFace("R").apply(State()) is None
    mover(state, "R")
    assert state == RubikState()
    assert RotateFace("R") == RotateFace("R") and hash(RotateFace("R")) == hash(RotateFace("R"))
    assert RotateFace("R") != RotateFace("R'")
    with pytest.raises(ValueError):
        RotateFace("X")


def test_heuristica_zero_e_admissivel() -> None:
    problem = Rubik2x2()
    assert problem.heuristic(problem.goal) == 0.0
    st = mover(mover(problem.goal, "R"), "U")
    assert 0.0 < problem.heuristic(st) <= resolver(UCS(problem), st).cost
