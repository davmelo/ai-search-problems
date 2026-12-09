from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Optional, Tuple

from search_lib.core import Action, Problem, State


# 1) Estado
@dataclass(frozen=True)
class SlidingState(State):
    """Tabuleiro linear (row-major); 0 representa o espaço vazio."""

    board: Tuple[int, ...]
    rows: int
    cols: int


# 2) Ação
_DELTA: dict[str, Tuple[int, int]] = {
    "UP": (1, 0),
    "DOWN": (-1, 0),
    "LEFT": (0, 1),
    "RIGHT": (0, -1),
}


@dataclass(frozen=True)
class SlidingAction(Action):
    """Desliza uma peça adjacente para o espaço vazio (`UP`, `DOWN`, `LEFT`, `RIGHT`)."""

    direction: str

    def apply(self, state: State) -> Optional[Tuple[State, float]]:
        if not isinstance(state, SlidingState) or self.direction not in _DELTA:
            return None

        rows, cols = state.rows, state.cols
        blank = state.board.index(0)
        br, bc = divmod(blank, cols)
        dr, dc = _DELTA[self.direction]
        pr, pc = br + dr, bc + dc

        if not (0 <= pr < rows and 0 <= pc < cols):
            return None

        piece = pr * cols + pc
        new_board = list(state.board)
        new_board[blank], new_board[piece] = new_board[piece], new_board[blank]
        return SlidingState(tuple(new_board), rows, cols), 1.0


# 3) Problema
class SlidingPuzzle(Problem):
    """Quebra-cabeça deslizante parametrizável (ex.: 3x3, 4x4, 4x3)."""

    def __init__(self, initial: Tuple[int, ...], rows: int = 3, cols: int = 3) -> None:
        if rows <= 0 or cols <= 0 or rows * cols < 2:
            raise ValueError("Dimensões inválidas (mínimo 2 células positivas).")
        total = rows * cols
        if len(initial) != total or sorted(initial) != list(range(total)):
            raise ValueError(f"Tabuleiro deve conter exatamente os valores 0..{total - 1}.")

        self.initial_state = SlidingState(initial, rows, cols)
        self.goal = SlidingState(tuple(range(1, total)) + (0,), rows, cols)
        self._rows = rows
        self._cols = cols
        # Posição-objetivo pré-calculada para evitar buscas O(N) na heurística
        self._goal_coords = tuple(
            divmod(v - 1, cols) if v > 0 else (0, 0) for v in range(total)
        )
        self._all_actions = [SlidingAction(d) for d in ("UP", "DOWN", "LEFT", "RIGHT")]

    def actions(self, state: State) -> List[Action]:
        if not isinstance(state, SlidingState) or state.rows != self._rows or state.cols != self._cols:
            return []
        return [a for a in self._all_actions if a.apply(state) is not None]

    def is_goal(self, state: State) -> bool:
        return isinstance(state, SlidingState) and state == self.goal

    def heuristic(self, state: State) -> float:
        """Heurística padrão: distância de Manhattan."""
        return self.manhattan_distance(state)

    def misplaced_tiles(self, state: State) -> float:
        """Conta peças fora do lugar (excluindo o 0). Admissível."""
        if not isinstance(state, SlidingState) or state.rows != self._rows or state.cols != self._cols:
            return 0.0
        goal_board = self.goal.board
        return float(sum(1 for i, v in enumerate(state.board) if v != 0 and v != goal_board[i]))

    def manhattan_distance(self, state: State) -> float:
        """Soma das distâncias |Δrow| + |Δcol| de cada peça até o alvo. Admissível."""
        if not isinstance(state, SlidingState) or state.rows != self._rows or state.cols != self._cols:
            return 0.0
        total = 0.0
        for i, v in enumerate(state.board):
            if v == 0:
                continue
            rt, ct = self._goal_coords[v]
            rc, cc = divmod(i, self._cols)
            total += abs(rc - rt) + abs(cc - ct)
        return total

    @staticmethod
    def random_instance(
        rows: int = 3, cols: int = 3, steps: int = 10, seed: Optional[int] = None
    ) -> "SlidingPuzzle":
        """Gera instância resolvível partindo do objetivo por random walk sem volta imediata."""
        rng = random.Random(seed)
        goal_board = tuple(range(1, rows * cols)) + (0,)
        puzzle = SlidingPuzzle(goal_board, rows, cols)
        current = puzzle.goal
        oposto = {"UP": "DOWN", "DOWN": "UP", "LEFT": "RIGHT", "RIGHT": "LEFT"}
        ultima: Optional[str] = None

        for _ in range(steps):
            valid = [a for a in puzzle._all_actions if a.apply(current) is not None]
            candidatas = [a for a in valid if a.direction != oposto.get(ultima or "")] or valid
            action = rng.choice(candidatas)
            ultima = action.direction
            result = action.apply(current)
            assert result is not None
            current = result[0]  # type: ignore[assignment]

        return SlidingPuzzle(current.board, rows, cols)
