import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from search_lib.core import Action, Problem, State


# 1) Estado
@dataclass(frozen=True)
class IntState(State):
    """Um inteiro sem limite superior ou inferior (espaço infinito)."""
    value: int


# 2) Ação
class Op(Action):
    """Operação aritmética sobre o valor: 'add' (+k), 'mul' (*k) ou 'sub' (-k)."""

    KINDS = ("add", "mul", "sub")

    def __init__(self, kind: str, k: int, cost: float = 1.0):
        if kind not in self.KINDS or cost <= 0:
            raise ValueError("Operação ou custo inválido.")
        self.kind = kind
        self.k = k
        self.cost = cost

    def apply(self, state: State) -> Optional[Tuple[State, float]]:
        if not isinstance(state, IntState):
            return None
        v = state.value
        if self.kind == "add":
            new_value = v + self.k
        elif self.kind == "mul":
            new_value = v * self.k
        else:
            new_value = v - self.k
        return IntState(new_value), self.cost

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Op) and (self.kind, self.k, self.cost) == (other.kind, other.k, other.cost)

    def __hash__(self) -> int:
        return hash((self.kind, self.k, self.cost))

    def __repr__(self) -> str:
        symbol = {"add": "+", "mul": "*", "sub": "-"}[self.kind]
        return f"({symbol}{self.k})"


DEFAULT_OPS: Tuple[Op, ...] = (Op("add", 1), Op("mul", 2), Op("sub", 3))


# 3) Problema
class InfiniteNumbers(Problem):
    """Alcançar `target` a partir de `start` aplicando operações aritméticas."""

    def __init__(self, target: int, start: int = 1, ops: Optional[Sequence[Op]] = None):
        self.ops: Tuple[Op, ...] = tuple(ops) if ops is not None else DEFAULT_OPS
        if not self.ops:
            raise ValueError("É preciso ao menos uma operação.")
        self.target = target
        self.initial_state = IntState(start)
        self.goal = IntState(target)

        # Constantes pré-calculadas para estimativa admissível na heurística
        self._min_cost = min(op.cost for op in self.ops)
        max_mul = max((op.k for op in self.ops if op.kind == "mul"), default=1)
        max_add = max((op.k for op in self.ops if op.kind == "add"), default=0)
        self._growth = max(max_mul, 1 + max_add)
        self._max_sub = max((op.k for op in self.ops if op.kind == "sub"), default=0)

    def actions(self, state: State) -> List[Action]:
        return list(self.ops)

    def is_goal(self, state: State) -> bool:
        return state == self.goal

    def heuristic(self, state: State) -> float:
        """Estimativa admissível do custo mínimo restante até `target`."""
        if not isinstance(state, IntState) or state.value == self.target:
            return 0.0
        v, steps = state.value, 0
        if v > self.target and self._max_sub > 0:
            steps = math.ceil((v - self.target) / self._max_sub)
        elif 1 <= v < self.target and self._growth >= 2:
            reach = v
            while reach < self.target:
                reach *= self._growth
                steps += 1
        return steps * self._min_cost
