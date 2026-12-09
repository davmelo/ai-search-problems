import heapq
import itertools
import time
from typing import Callable, Optional

from search_lib.core import (
    Problem,
    SearchMetrics,
    SearchNode,
    SearchResult,
    SearchStrategy,
    State,
)

Heuristic = Callable[[State], float]


class AStar(SearchStrategy):
    """A* em grafo: ordena por f(n) = g(n) + h(n) e reabre caminhos mais baratos."""

    def __init__(self, problem: Problem, heuristic: Optional[Heuristic] = None):
        super().__init__(problem)
        self.heuristic = heuristic if heuristic is not None else problem.heuristic

    def search(self, initial_state: State) -> SearchResult:
        start = time.perf_counter()
        metrics = SearchMetrics()
        counter = itertools.count()  # desempate estável; evita comparar nós

        # 1) Heap de tuplas (f, h, id, nó) + dicionário best_cost de menor g(n)
        root = SearchNode(initial_state)
        metrics.nodes_generated += 1
        h0 = self.heuristic(initial_state)
        frontier = [(h0, h0, next(counter), root)]
        best_cost = {initial_state: 0.0}
        metrics.max_frontier_size = 1

        while frontier:
            _, _, _, node = heapq.heappop(frontier)

            # 2) Descarta entradas obsoletas e testa objetivo só na expansão (garante ótimo)
            if node.cost > best_cost.get(node.state, float("inf")):
                continue

            metrics.nodes_expanded += 1
            if self.problem.is_goal(node.state):
                metrics.execution_time = time.perf_counter() - start
                return SearchResult(solution_node=node, metrics=metrics)

            # 3) Atualiza best_cost se achar caminho mais barato (funciona até com h inconsistente)
            for action in self.problem.actions(node.state):
                result = action.apply(node.state)
                if result is None:
                    continue
                next_state, step_cost = result
                new_cost = node.cost + step_cost
                if new_cost >= best_cost.get(next_state, float("inf")):
                    continue

                best_cost[next_state] = new_cost
                child = SearchNode(next_state, node, action, new_cost)
                h = self.heuristic(next_state)
                heapq.heappush(frontier, (new_cost + h, h, next(counter), child))
                metrics.nodes_generated += 1
                metrics.max_frontier_size = max(metrics.max_frontier_size, len(frontier))

        metrics.execution_time = time.perf_counter() - start
        return SearchResult(solution_node=None, metrics=metrics)


class UCS(AStar):
    """Busca de Custo Uniforme: caso particular do A* com h(n) = 0."""

    def __init__(self, problem: Problem):
        super().__init__(problem, heuristic=lambda state: 0.0)
