"""Benchmark comparativo dos 7 problemas (tabela no terminal e resultados.csv)."""

import csv
from pathlib import Path
from typing import Callable, List, Tuple

from search_lib import BFS, DFS, DLS
from search_lib.core import Problem, SearchStrategy
from problems import hanoi, infinite, n_queens, robot_grid, romania, rubik_2x2, sliding_puzzle
from strategies import UCS, AStar, GraphSearch


def _rubik_2_giros() -> rubik_2x2.Rubik2x2:
    s1 = rubik_2x2.RotateFace("R").apply(rubik_2x2.RubikState())
    assert s1 is not None
    s2 = rubik_2x2.RotateFace("U").apply(s1[0])
    assert s2 is not None and isinstance(s2[0], rubik_2x2.RubikState)
    return rubik_2x2.Rubik2x2(initial_state=s2[0])


# 1) Casos representativos dos 7 problemas
def montar_casos() -> List[Tuple[str, Problem, str, Callable[[Problem], SearchStrategy]]]:
    h3, h4p, h4d = hanoi.Hanoi(3, 3), hanoi.Hanoi(3, 4), hanoi.Hanoi(4, 3)
    rom = romania.Romania("Arad", "Bucharest")
    p3 = sliding_puzzle.SlidingPuzzle.random_instance(3, 3, steps=20, seed=42)
    p43 = sliding_puzzle.SlidingPuzzle.random_instance(4, 3, steps=12, seed=10)
    p44 = sliding_puzzle.SlidingPuzzle.random_instance(4, 4, steps=10, seed=1)
    q8 = n_queens.NQueens(8)
    rob = robot_grid.RobotGrid(3, 2, robot_grid.RobotState(0, 0, robot_grid.Direction.EAST), robot_grid.RobotState(2, 0), [(1, 0)])
    rub = _rubik_2_giros()
    inf_c = infinite.InfiniteNumbers(8, start=1, ops=(infinite.Op("add", 1, 1.0), infinite.Op("mul", 2, 5.0)))
    inf_i = infinite.InfiniteNumbers(4, start=1, ops=(infinite.Op("add", 2),))

    return [
        ("Hanoi (3d, 3p)", h3, "BFS (lib)", lambda p: BFS(p)),
        ("Hanoi (3d, 3p)", h3, "DLS lim=6 (lib)", lambda p: DLS(p, 6)),
        ("Hanoi (3d, 4p)", h4p, "BFS (lib)", lambda p: BFS(p)),
        ("Hanoi (4d, 3p)", h4d, "GraphSearch(bfs)", lambda p: GraphSearch(p, "bfs")),
        ("Hanoi (4d, 3p)", h4d, "A*", lambda p: AStar(p)),
        ("Romenia (Arad->Buc)", rom, "BFS (lib)", lambda p: BFS(p)),
        ("Romenia (Arad->Buc)", rom, "UCS", lambda p: UCS(p)),
        ("Romenia (Arad->Buc)", rom, "A*", lambda p: AStar(p)),
        ("Sliding 3x3 (20 steps)", p3, "A* (Misplaced)", lambda p: AStar(p, p3.misplaced_tiles)),
        ("Sliding 3x3 (20 steps)", p3, "A* (Manhattan)", lambda p: AStar(p)),
        ("Sliding 4x3 (12 steps)", p43, "A* (Manhattan)", lambda p: AStar(p)),
        ("Sliding 4x4 (10 steps)", p44, "A* (Manhattan)", lambda p: AStar(p)),
        ("8-Rainhas (n=8)", q8, "DFS (lib)", lambda p: DFS(p)),
        ("8-Rainhas (n=8)", q8, "BFS (lib)", lambda p: BFS(p)),
        ("8-Rainhas (n=8)", q8, "A*", lambda p: AStar(p)),
        ("Robo Grid (3x2 obst)", rob, "GraphSearch(bfs)", lambda p: GraphSearch(p, "bfs")),
        ("Robo Grid (3x2 obst)", rob, "UCS", lambda p: UCS(p)),
        ("Robo Grid (3x2 obst)", rob, "A*", lambda p: AStar(p)),
        ("Rubik 2x2 (2 giros)", rub, "GraphSearch(bfs)", lambda p: GraphSearch(p, "bfs")),
        ("Rubik 2x2 (2 giros)", rub, "UCS", lambda p: UCS(p)),
        ("Rubik 2x2 (2 giros)", rub, "A*", lambda p: AStar(p)),
        ("Infinito (1->8, *2=5)", inf_c, "GraphSearch(bfs)", lambda p: GraphSearch(p, "bfs")),
        ("Infinito (1->8, *2=5)", inf_c, "UCS", lambda p: UCS(p)),
        ("Infinito (1->8, *2=5)", inf_c, "A*", lambda p: AStar(p)),
        ("Infinito (1->4 so +2)", inf_i, "DLS lim=8 (lib)", lambda p: DLS(p, 8)),
    ]


# 2) Execução das buscas e coleta das métricas
def executar_benchmark() -> List[dict[str, object]]:
    linhas: List[dict[str, object]] = []
    for nome, prob, est, factory in montar_casos():
        res = factory(prob).search(prob.initial_state)  # type: ignore[attr-defined]
        no, m = res.solution_node, res.metrics
        linhas.append({
            "Problema": nome, "Estrategia": est, "Achou": "Sim" if no else "Nao",
            "Passos": no.depth if no else "-", "Custo": f"{no.cost:.1f}" if no else "-",
            "Nos Exp.": m.nodes_expanded, "Max. Front.": m.max_frontier_size,
            "Tempo (ms)": f"{m.execution_time * 1000:.2f}",
        })
    return linhas


# 3) Impressão da tabela bruta e exportação para resultados.csv
def main() -> None:
    linhas = executar_benchmark()
    cols = ["Problema", "Estrategia", "Achou", "Passos", "Custo", "Nos Exp.", "Max. Front.", "Tempo (ms)"]
    w = {c: max(len(c), *(len(str(r[c])) for r in linhas)) for c in cols}
    print(" | ".join(c.ljust(w[c]) for c in cols))
    print(" | ".join("-" * w[c] for c in cols))
    for r in linhas:
        print(" | ".join(str(r[c]).ljust(w[c]) for c in cols))

    with Path("resultados.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(linhas)


if __name__ == "__main__":
    main()
