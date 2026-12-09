# Problemas de Busca para a `search_lib` (Opção C)

Modelagem de 7 problemas clássicos de IA e testes estruturados para validar a biblioteca `search_lib` (`State`, `Action`, `Problem`, `SearchStrategy`).

## Setup Rápido
```bash
git clone https://github.com/davmelo/ai-search-problems.git
cd ai-search-problems
git clone https://github.com/GustavoFelipeM/search_lib.git search_lib_repo

python -m venv .venv
source .venv/Scripts/activate   # Windows Git Bash (ou .venv\Scripts\Activate.ps1)
pip install -e ./search_lib_repo pytest
```

## Execução e Validação
```bash
pytest -v               # roda os testes estruturados dos 7 problemas e estratégias
python run_benchmark.py # gera tabela comparativa no terminal e salva resultados.csv
```

## Estrutura do Projeto
- `problems/`: `sliding_puzzle.py`, `romania.py`, `n_queens.py`, `robot_grid.py`, `rubik_2x2.py`, `hanoi.py`, `infinite.py`
- `strategies/`: `graph_search.py` (BFS/DFS sem repetição) e `best_first.py` (UCS e A*)
- `tests/`: `helpers.py` e um arquivo `test_<problema>.py` enxuto para cada módulo
- `run_benchmark.py`: executa instâncias-chave dos 7 problemas, exibe tabela bruta e exporta `resultados.csv`
- `search_lib_repo/`: biblioteca base da outra equipe (não modificada)

## Convenções
- Estados são `@dataclass(frozen=True)` imutáveis e hasháveis.
- `Action.apply(state)` retorna `(novo_estado, custo)` ou `None` quando inválida.
