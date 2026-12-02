"""Gera instâncias reproduzíveis do PRRCP com pelo menos um ciclo viável."""

import json
from collections.abc import Iterable, Mapping
from itertools import pairwise
from math import ceil, isfinite
from pathlib import Path
from random import Random
from typing import Any


def _adicionar_aresta(
    G: list[list[int]], i: int, j: int, rng: Random, custo_min: int, custo_max: int,
) -> None:
    """Cria uma aresta simétrica só quando ela ainda não existe."""
    if i != j and G[i][j] == 0:
        G[i][j] = G[j][i] = rng.randint(custo_min, custo_max)


def _gerar_cobertura(
    G: list[list[int]], R: list[int], W: list[int], k: int,
    rng: Random, custo_min: int, custo_max: int,
) -> tuple[int, dict[str, list[int]]]:
    """Calcula um D comum que deixa pelo menos k cobridores por vértice de W."""
    for w in W:
        faltam = k - sum(G[i][w] > 0 for i in R)
        for _ in range(faltam):
            i = rng.choice([v for v in R if G[v][w] == 0])
            _adicionar_aresta(G, i, w, rng, custo_min, custo_max)

    D = max(sorted(G[i][w] for i in R if G[i][w] > 0)[k - 1] for w in W)
    return D, {str(w): [i for i in R if 0 < G[i][w] <= D] for w in W}


def _completar_ciclo(
    G: list[list[int]], ciclo: list[int], R_w: dict[str, list[int]],
    rng: Random, custo_min: int, custo_max: int,
) -> None:
    """Insere no ciclo os cobridores mais próximos para os vértices descobertos."""
    visitados = set(ciclo)
    for chave, cobridores in R_w.items():
        if not visitados.isdisjoint(cobridores):
            continue
        w = int(chave)
        i = min(cobridores, key=lambda v: (G[v][w], v))

        # Escolhe a posição com menos arestas novas e, em empate, menor
        # aumento estimado de custo. Uma aresta a criar custa até custo_max.
        def chave_posicao(pos: int) -> tuple[int, int]:
            """Prioriza a menor alteração na densidade do grafo."""
            a, b = ciclo[pos - 1], ciclo[pos]
            ai, ib = G[a][i], G[i][b]
            return (int(ai == 0) + int(ib == 0),
                    (ai or custo_max) + (ib or custo_max) - G[a][b])

        pos = min(range(len(ciclo)), key=chave_posicao)
        a, b = ciclo[pos - 1], ciclo[pos]
        _adicionar_aresta(G, a, i, rng, custo_min, custo_max)
        _adicionar_aresta(G, i, b, rng, custo_min, custo_max)
        ciclo.insert(pos, i)
        visitados.add(i)


def salvar_json(instancia: dict, arquivo_saida: str | Path) -> None:
    """Grava o JSON com uma linha por linha da matriz de adjacência."""
    linhas = ["{"]
    chaves = list(instancia)
    for indice, chave in enumerate(chaves):
        valor = instancia[chave]
        prefixo = "    " + json.dumps(chave) + ": "
        if chave == "G":
            linhas.append(prefixo + "[")
            for i, linha in enumerate(valor):
                virgula = "," if i < len(valor) - 1 else ""
                linhas.append("        " + json.dumps(linha) + virgula)
            linhas.append("    ]")
        else:
            partes = json.dumps(valor, ensure_ascii=False, indent=4).splitlines()
            linhas.append(prefixo + partes[0])
            linhas.extend("    " + parte for parte in partes[1:])
        if indice < len(chaves) - 1:
            linhas[-1] += ","
    linhas.append("}")
    Path(arquivo_saida).write_text("\n".join(linhas), encoding="utf-8")


def gerar_instancia(
    N: int, prop_t: float, prop_r: float, prop_w: float, esparsidade: float,
    custo_min: int = 1, custo_max: int = 30, premio_min: int = 10,
    premio_max: int = 100, alpha: float = 0.4, k_cobertura: int = 2,
    seed: int = 1, arquivo_saida: str | Path | None = None, verbose: bool = False,
) -> dict:
    """Gera a instância, repara a cobertura do ciclo e grava se solicitado."""
    proporcoes = (prop_t, prop_r, prop_w)
    if not all(isfinite(p) and 0 <= p <= 1 for p in proporcoes):
        raise ValueError("As proporções devem estar entre 0 e 1.")
    if abs(sum(proporcoes) - 1.0) > 1e-9:
        raise ValueError("As proporções de T, R e W devem somar 1.")
    if type(N) is not int or N < 4:
        raise ValueError("N deve ser um inteiro com pelo menos quatro vértices.")
    if not 0 <= esparsidade <= 1 or not 0 < alpha <= 1:
        raise ValueError("Use esparsidade em [0, 1] e alpha em (0, 1].")
    if not 1 <= custo_min <= custo_max or not 0 <= premio_min <= premio_max:
        raise ValueError("Use custos positivos e prêmios não negativos, com mínimo ≤ máximo.")

    n_t, n_r = round(N * prop_t), round(N * prop_r)
    n_w = N - n_t - n_r
    if n_w < 1 or n_t < 1 or n_t + n_r < 3:
        raise ValueError("É preciso ter |W| ≥ 1, |T| ≥ 1 e |T| + |R| ≥ 3.")
    if type(k_cobertura) is not int or not 1 <= k_cobertura <= n_r:
        raise ValueError("k_cobertura deve ser um inteiro entre 1 e |R|.")

    T = list(range(n_t))
    R = list(range(n_t, n_t + n_r))
    W = list(range(n_t + n_r, N))
    rng = Random(seed)
    premios = [0] * N
    for i in R:
        premios[i] = rng.randint(premio_min, premio_max)
    PRIZE = ceil(alpha * sum(premios))
    if PRIZE <= 0:
        raise ValueError("PRIZE precisa ser positivo.")

    # Mantém a sequência de sorteios original. O primeiro ciclo garante
    # prêmio e preserva a distribuição das arestas aleatórias subsequentes.
    ciclo = T.copy()
    acumulado = 0
    for i in sorted(R, key=premios.__getitem__, reverse=True):
        if acumulado >= PRIZE and len(ciclo) >= 3:
            break
        ciclo.append(i)
        acumulado += premios[i]
    rng.shuffle(ciclo)
    G = [[0] * N for _ in range(N)]
    for a, b in pairwise([*ciclo, ciclo[0]]):
        _adicionar_aresta(G, a, b, rng, custo_min, custo_max)

    # Preserva a cadeia de conectividade e o sorteio de arestas do original.
    vertices = list(range(N))
    rng.shuffle(vertices)
    for a, b in pairwise(vertices):
        _adicionar_aresta(G, a, b, rng, custo_min, custo_max)
    for i in range(N):
        for j in range(i + 1, N):
            if G[i][j] == 0 and rng.random() < 1.0 - esparsidade:
                _adicionar_aresta(G, i, j, rng, custo_min, custo_max)

    # D e R_w são calculados antes de reparar o ciclo. A reparação só
    # adiciona arestas em T ∪ R, logo as distâncias a W seguem iguais.
    D, R_w = _gerar_cobertura(G, R, W, k_cobertura, rng, custo_min, custo_max)
    _completar_ciclo(G, ciclo, R_w, rng, custo_min, custo_max)

    n_arestas = sum(G[i][j] > 0 for i in range(N) for j in range(i + 1, N))
    densidade_real = n_arestas / (N * (N - 1) // 2)
    instancia = {
        "N": N, "T": T, "R": R, "W": W, "G": G, "D": D,
        "premios": premios, "PRIZE": PRIZE, "R_w": R_w,
        "config": {
            "N": N, "PROP_T": prop_t, "PROP_R": prop_r, "PROP_W": prop_w,
            "ESPARSIDADE": esparsidade, "CUSTO_MIN": custo_min, "CUSTO_MAX": custo_max,
            "PREMIO_MIN": premio_min, "PREMIO_MAX": premio_max, "ALPHA": alpha,
            "K_COBERTURA": k_cobertura, "SEED": seed,
            "densidade_real": densidade_real, "n_arestas": n_arestas,
        },
    }
    if arquivo_saida is not None:
        salvar_json(instancia, arquivo_saida)
    if verbose:
        print(f"N={N} | T={n_t} | R={n_r} | W={n_w} | seed={seed}")
        print(f"Arestas={n_arestas} | densidade={densidade_real:.2%} | D={D} | PRIZE={PRIZE}")
        raiz = ciclo.index(T[0])
        rota = ciclo[raiz:] + ciclo[:raiz] + [T[0]]
        print("Ciclo viável:", " -> ".join(map(str, rota)))
        if arquivo_saida is not None:
            print(f"Instância salva em {arquivo_saida}.")
    return instancia


def gerar_lote(
    familias: Mapping[str, Mapping[str, Any]], seeds: Iterable[int], pasta: str | Path,
) -> list[Path]:
    """Grava pasta/familia/seed_X.json para cada combinação e devolve os caminhos.

    Cada família mapeia seu nome aos argumentos de gerar_instancia, exceto
    seed e arquivo_saida, definidos pelo lote.
    """
    sementes = tuple(seeds)
    destino = Path(pasta)
    caminhos: list[Path] = []
    for nome, parametros in familias.items():
        if not nome or nome in {".", ".."} or "/" in nome or "\\" in nome:
            raise ValueError(f"Nome de família inválido: {nome!r}.")
        if {"seed", "arquivo_saida"} & parametros.keys():
            raise ValueError("seed e arquivo_saida são definidos pelo lote.")
        diretorio = destino / nome
        diretorio.mkdir(parents=True, exist_ok=True)
        for seed in sementes:
            caminho = diretorio / f"seed_{seed}.json"
            gerar_instancia(**parametros, seed=seed, arquivo_saida=caminho)
            caminhos.append(caminho)
    return caminhos


if __name__ == "__main__":
    gerar_instancia(30, 0.20, 0.50, 0.30, 0.70,
                    arquivo_saida="instancia_teste.json", verbose=True)
