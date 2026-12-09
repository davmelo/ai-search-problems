from search_lib.core import SearchNode, SearchStrategy, State


def resolver(strategy: SearchStrategy, inicial: State) -> SearchNode:
    """Executa a busca e garante que uma solução foi encontrada."""
    node = strategy.search(inicial).solution_node
    assert node is not None, "a busca deveria ter encontrado solução"
    return node
