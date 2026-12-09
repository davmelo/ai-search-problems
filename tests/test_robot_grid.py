import pytest

from search_lib import BFS, DLS
from search_lib.core import SearchStrategy, State
from problems.robot_grid import Direction, RobotAction, RobotGrid, RobotState
from strategies import AStar, GraphSearch, UCS
from tests.helpers import resolver


@pytest.mark.parametrize("strategy_type", [UCS, AStar, GraphSearch])
def test_solucao_otima_e_caminho(strategy_type: type[SearchStrategy]) -> None:
    problem = RobotGrid(3, 2, initial_state=RobotState(0, 0, Direction.EAST))
    node = resolver(strategy_type(problem), problem.initial_state)
    assert node.cost == node.depth == 4
    assert node.get_path() == [RobotAction(n, 3, 2) for n in ("forward", "forward", "right", "forward")]
    state: State = problem.initial_state
    for action in node.get_path():
        res = action.apply(state)
        assert res is not None
        state = res[0]
    assert problem.is_goal(state)


def test_objetivo_com_direcao_final() -> None:
    problem = RobotGrid(
        3, 2, initial_state=RobotState(0, 0, Direction.EAST),
        goal=RobotState(2, 1, Direction.WEST), require_goal_direction=True,
    )
    assert resolver(AStar(problem), problem.initial_state).cost == 5
    assert not problem.is_goal(RobotState(2, 1, Direction.SOUTH))


def test_obstaculos_e_caso_sem_solucao() -> None:
    problem = RobotGrid(3, 2, initial_state=RobotState(0, 0, Direction.EAST), goal=RobotState(2, 0), obstacles=[(1, 0)])
    assert resolver(UCS(problem), problem.initial_state).cost == 7
    blocked = RobotGrid(3, 1, obstacles=[(1, 0)])
    assert AStar(blocked).search(blocked.initial_state).solution_node is None


def test_acoes_personalizadas_e_dls() -> None:
    problem = RobotGrid(2, 1, initial_state=RobotState(0, 0, Direction.EAST), allowed_actions=("forward",))
    assert resolver(BFS(problem), problem.initial_state).cost == 1
    assert resolver(DLS(problem, depth_limit=1), problem.initial_state).cost == 1
    assert DLS(problem, depth_limit=0).search(problem.initial_state).solution_node is None


def test_acao_invalida_imutabilidade_e_eq_hash() -> None:
    state = RobotState(1, 1)
    assert RobotAction("forward", 2, 2).apply(RobotState(0, 0)) is None
    assert RobotAction("forward", 2, 2, [(1, 0)]).apply(RobotState(0, 0, Direction.EAST)) is None
    RobotAction("left", 3, 3).apply(state)
    assert state == RobotState(1, 1)

    a1 = RobotAction("left", 3, 3, [(1, 0), (2, 0)])
    a2 = RobotAction("left", 3, 3, [(2, 0), (1, 0)])
    assert a1 == a2 and hash(a1) == hash(a2) and len({a1, a2}) == 1
    assert a1 != RobotAction("right", 3, 3, [(1, 0), (2, 0)])


def test_heuristica_zero_e_admissivel() -> None:
    problem = RobotGrid(2, 2, require_goal_direction=True)
    assert problem.heuristic(problem.goal) == 0.0
    assert problem.heuristic(State()) == 0.0
    for x in range(2):
        for y in range(2):
            for d in Direction:
                st = RobotState(x, y, d)
                assert 0 <= problem.heuristic(st) <= resolver(UCS(problem), st).cost
