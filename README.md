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

Para criar uma instância pequena de 12 vértices, útil para testes rápidos do solver e da heurística:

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

Para validar o modelo, rode os testes. Eles cobrem corte de subciclos, inviabilidade e três instâncias com ótimo calculado à mão (prêmio mínimo, cobertura de `W` e subciclo formado só por opcionais):

```bash
python teste_modelo.py
```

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

## 5. `experimentos.py` — executar a bateria e gerar o relatório

### Rodar os quatro experimentos com as instâncias existentes

Cada experimento executa o solver exato e o GRASP nos mesmos arquivos JSON. Os resultados usados no trabalho ficam nas pastas abaixo.

| Experimento | Variação | Instâncias | Pasta de resultados |
| --- | --- | ---: | --- |
| 1 | Número de vértices, de 50 a 500 | 10 | `resultados_exp1/` |
| 2 | Esparsidade, de 0% a 90%, com 200 vértices | 10 | `resultados_exp2/` |
| 3 | `ALPHA` da instância, de 0,1 a 1,0, com 200 vértices | 10 | `resultados_exp3/` |
| 4 | Proporções de `T`, `R` e `W`, com 200 vértices | 6 | `resultados_exp4/` |

No **PowerShell**, na raiz do projeto, cole o bloco inteiro para executar os quatro experimentos. Para rodar apenas um, troque `(1, 2, 3, 4)` por uma tupla de um elemento, como `(4,)`.

```powershell
@'
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from experimentos import Opcoes, gerar_relatorio, rodar_experimentos

for numero in (1, 2, 3, 4):
    origem = Path(f"instancias/Experimento{numero}")
    resultados = Path(f"resultados_exp{numero}")
    quantidade = 6 if numero == 4 else 10
    familias = []

    with TemporaryDirectory() as temporario:
        pasta_instancias = Path(temporario)
        for i in range(1, quantidade + 1):
            arquivo = origem / f"instancia{i}.json"
            dados = json.loads(arquivo.read_text(encoding="utf-8"))
            config = dados["config"]

            if numero == 1:
                nome = str(dados["N"])
            elif numero == 2:
                nome = f"esparsidade_{config['ESPARSIDADE']:.1f}"
            elif numero == 3:
                nome = f"alpha_{config['ALPHA']:.1f}"
            else:
                proporcoes = "_".join(
                    f"{100 * config[campo]:.0f}"
                    for campo in ("PROP_T", "PROP_R", "PROP_W")
                )
                nome = f"{dados['N']}_{proporcoes}"

            pasta_familia = pasta_instancias / nome
            pasta_familia.mkdir()
            copyfile(arquivo, pasta_familia / "seed_1.json")
            familias.append({**config, "nome": nome})

        opcoes = Opcoes(
            pasta_instancias=pasta_instancias,
            pasta_resultados=resultados,
        )
        rodar_experimentos(familias, (1,), opcoes)

    gerar_relatorio(resultados)
'@ | python -
```

O bloco lê os JSONs já existentes em `instancias/Experimento1` a `instancias/Experimento4` e usa cópias temporárias no formato esperado pelo script. Os limites padrão são 600 segundos para o exato e 60 segundos para o GRASP por instância. O `ALPHA` do Experimento 3 vem do JSON. O parâmetro `alpha_rcl` do GRASP permanece no valor padrão.

Se a execução for interrompida, repita o bloco para retomar as combinações pendentes. Para refazer todas as medições, escolha um novo nome para a pasta de resultados no bloco. Para recriar somente os gráficos e as tabelas a partir do CSV, informe a pasta desejada, como no exemplo abaixo.

```bash
python experimentos.py relatorio --pasta-resultados resultados_exp4
```

Nos Experimentos 2, 3 e 4, o gráfico de tempo por tamanho tem um ponto por método porque `N=200` em todos os casos. Use as colunas `familia` e `tempo_s` do CSV para comparar os tempos entre configurações.

### Bateria padrão de 50 instâncias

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

O script reutiliza arquivos em `instancias/<familia>/seed_<s>.json` e grava uma linha por execução em `resultados_mip_grasp/resultados.csv`. Para retomar, repita o comando. Combinações de família, semente e método já registradas são puladas. Use outra pasta de resultados para repetir as mesmas combinações com novos limites ou parâmetros do GRASP. Se alterar os parâmetros de geração, use também outra pasta de instâncias ou outro nome de família.

### Arquivos de resultados

Cada pasta de resultados contém os arquivos abaixo.

| Arquivo | Conteúdo |
| --- | --- |
| `resultados.csv` | Status, tempo, custo, prêmio, viabilidade, cota inferior, gaps e referência da comparação |
| `resumo.csv` | Médias, desvios padrão e contagens por família e método |
| `resumo.tex` | Tabela LaTeX para o artigo. Requer o pacote `booktabs` |
| `figuras/` | Gráficos PNG de tempo por tamanho, gap médio por família e distribuição dos gaps |
| `analise.txt` | Parágrafo com os principais resultados da bateria |

No CSV, `ref=otimo` indica comparação com o ótimo comprovado. `ref=melhor_conhecida` indica comparação com a solução viável que o exato encontrou dentro do prazo. Nesse segundo caso, um valor negativo indica que a heurística encontrou uma rota mais barata que a referência. Sem duas soluções viáveis para comparar, o gap fica em branco.

Se uma heurística aparecer com `ref=otimo` e gap negativo, o resultado é inconsistente: nenhuma rota viável pode custar menos que o ótimo comprovado. A coluna `erro` recebe um aviso, e o relatório informa a contagem desses casos. Nesse caso, revise o modelo, o verificador ou a heurística.
