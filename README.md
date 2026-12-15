# Problemas de Busca para a `search_lib` (Opção C)

Modelagem de 7 problemas clássicos de IA e testes estruturados para validar a biblioteca `search_lib` (`State`, `Action`, `Problem`, `SearchStrategy`).

## Setup Rápido
```bash
git clone https://github.com/davmelo/ai-search-problems.git
cd ai-search-problems
git clone https://github.com/GustavoFelipeM/search_lib.git search_lib_repo
git -C search_lib_repo checkout 8f119b0

python -m venv .venv
source .venv/Scripts/activate   # Windows Git Bash (ou .venv\Scripts\Activate.ps1)
pip install -e ./search_lib_repo pytest
```

> **Compatibilidade da `search_lib` (Importante):** este projeto foi desenvolvido e validado integralmente sobre a versão da biblioteca até o commit **`8f119b0`** (versão já incluída em `search_lib_repo/` no arquivo ZIP entregue). A equipe da `search_lib` publicou alterações posteriores no repositório (inclusive mudanças recentes próximas à entrega da 3ª VA) que alteram a compatibilidade com esta base e fazem parte dos testes falharem caso seja utilizado o `HEAD` mais novo. Para reproduzir os **67 testes** e o benchmark corretamente via `git clone`, fixe o checkout no commit `8f119b0` conforme acima.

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
