# PRRCP — Trabalho 3 de Métodos Exatos

O projeto resolve o Problema de Recobrimento de Rotas com Coleta de Prêmios (PRRCP). A rota é um ciclo de custo mínimo que visita todos os vértices obrigatórios, arrecada o prêmio mínimo e cobre cada vértice de `W` por meio de um cobridor opcional listado em `R_w`. Cada trecho da rota corresponde a uma aresta existente no grafo.

## Preparação

Abra o terminal na pasta `XMCO02-trabalho3`. Use Python 3.10 ou superior e instale as dependências:

```bash
python --version
python -m pip install "mip==2.0.2" pandas matplotlib
```

O Python-MIP é usado pelo modelo inteiro com o solver CBC. O pandas e o matplotlib são usados para gerar o relatório experimental.

## 1. `gerador_instancia.py` — gerar uma instância

```bash
python gerador_instancia.py
```

O comando cria ou sobrescreve `instancia_teste.json` com 30 vértices, esparsidade de geração de 70% e semente 1. Se já tiver uma instância que deseja usar, passe o caminho dela aos scripts seguintes.

Para criar uma instância de 12 vértices para testar a força bruta:

```bash
python -c "from gerador_instancia import gerar_instancia; gerar_instancia(12, 0.2, 0.5, 0.3, 0.7, seed=1, arquivo_saida='instancia_pequena.json')"
```

Os valores depois de `12` são as proporções de `T`, `R` e `W`, seguidas da esparsidade de geração.

## 2. `solver.py` — resolver pelo modelo inteiro

```bash
python solver.py
```

O script lê `instancia_teste.json` e imprime o custo, o prêmio, os opcionais visitados e a rota. Para escolher outro arquivo de entrada, limitar o tempo e salvar o resultado em JSON, use a função `resolver_prrcp`:

```bash
python -c "import json; from pathlib import Path; from solver import carregar_instancia, resolver_prrcp; dados = carregar_instancia('instancia_teste.json'); solucao, info = resolver_prrcp(dados, tempo_limite=60, retornar_info=True); Path('solucao_exata.json').write_text(json.dumps(solucao, indent=2), encoding='utf-8'); print(info)"
```

O diagnóstico mostra se houve ótimo comprovado, limite de tempo ou inviabilidade. Se o solver terminar sem uma rota viável, o arquivo `solucao_exata.json` contém `null`.

## 3. `heuristica.py` — rodar a gulosa local ou o GRASP

```bash
python heuristica.py --instancia instancia_teste.json --metodo gulosa --seed 1 --saida solucao_gulosa.json
python heuristica.py --instancia instancia_teste.json --metodo grasp --seed 1 --iteracoes 50 --alpha-rcl 0.3 --tempo-limite 60 --saida solucao_grasp.json
```

O primeiro comando usa a construção gulosa seguida de busca local. O segundo usa o GRASP com até 50 iterações e limite de tempo de 60 segundos. Use `--verbose` para acompanhar as melhorias de custo e `--estrategia melhor` para escolher a melhor melhora em cada vizinhança. Se o método terminar sem encontrar uma rota viável, o arquivo de saída contém `null`.

## 4. `verificador.py` — conferir a viabilidade de uma solução

```bash
python verificador.py --instancia instancia_teste.json --solucao solucao_exata.json
python verificador.py --instancia instancia_teste.json --solucao solucao_grasp.json
python verificador.py --autoteste
```

`--instancia` recebe o JSON do grafo e `--solucao` recebe o JSON produzido por um dos métodos para **a mesma instância**. Se o repositório já tiver `solucao.json`, use esse nome em `--solucao` após confirmar a qual instância ele pertence. O utilitário confere a rota, as arestas, o prêmio, a cobertura e o custo recalculado. O código de saída é `0` para solução viável e `1` para solução rejeitada ou ausente.

## 5. `forca_bruta.py` — obter e conferir ótimos de instâncias pequenas

Primeiro, gere `instancia_pequena.json` como na seção 1. Em seguida:

```bash
python forca_bruta.py --instancia instancia_pequena.json
python forca_bruta.py --validar --n-instancias 50 --seed-inicial 0
```

O primeiro comando exibe a solução ótima da instância pequena em JSON. O segundo gera 50 instâncias pequenas, compara o custo ótimo da força bruta com o do solver inteiro e salva eventuais divergências em `divergencias/seed_X.json`. Para rodar um teste mais rápido, use `--n-instancias 5`.

Prefira usar instâncias com até 14 vértices. O tempo cresce exponencialmente. O script rejeita `|R| > 14` ou `|T| + |R| > 18`.

## 6. `experimentos.py` — executar a bateria e gerar o relatório

Para testar o fluxo com uma família, uma semente e uma pasta de resultados própria:

```bash
python experimentos.py rodar --familias 20 --seeds 1 --tempo-limite-exato 10 --tempo-limite-heuristica 5 --iteracoes-grasp 10 --pasta-resultados resultados_teste
python experimentos.py relatorio --pasta-resultados resultados_teste
```

Para rodar as 50 instâncias da configuração padrão e gerar os arquivos do artigo:

```bash
python experimentos.py rodar
python experimentos.py relatorio
```

A bateria usa cinco sementes por família, 600 segundos por execução do modelo inteiro e 60 segundos por execução do GRASP. Em `instancias/`, as famílias `20`, `30`, `50` e `100` usam proporções 20/50/30. Nas seis famílias de 200 vértices, o nome codifica as proporções na ordem `T_R_W`. Por exemplo, `200_20_30_50` significa 20% de obrigatórios, 30% de opcionais e 50% de vértices a cobrir.

O script reutiliza arquivos em `instancias/<familia>/seed_<s>.json` e grava uma linha por execução em `resultados/resultados.csv`. Para retomar, repita o comando. Combinações de família, semente e método já registradas são puladas. Use outra pasta de resultados para repetir as mesmas combinações com novos limites ou parâmetros do GRASP. Se alterar os parâmetros de geração, use também outra pasta de instâncias ou outro nome de família.

| Saída padrão | Conteúdo |
| --- | --- |
| `resultados/resultados.csv` | Status, tempo, custo, prêmio, viabilidade, cota inferior, gaps e referência da comparação |
| `resultados/resumo.csv` | Médias, desvios padrão e contagens por família e método |
| `resultados/resumo.tex` | Tabela LaTeX para o artigo. Requer o pacote `booktabs` |
| `resultados/figuras/` | Gráficos PNG de tempo por tamanho, gap médio por família e distribuição dos gaps |
| `resultados/analise.txt` | Parágrafo com os principais resultados da bateria |

No CSV, `ref=otimo` indica comparação com o ótimo comprovado. `ref=melhor_conhecida` indica comparação com a solução viável que o exato encontrou dentro do prazo. Nesse segundo caso, um valor negativo indica que a heurística encontrou uma rota mais barata que a referência. Sem duas soluções viáveis para comparar, o gap fica em branco.
