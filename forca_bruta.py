"""Resolve instâncias pequenas do PRRCP e compara o ótimo com o modelo PI."""

import argparse
import json
from collections.abc import Callable, Iterable
from importlib import import_module
from inspect import signature
from itertools import combinations, islice
from math import ceil, inf, isclose
from pathlib import Path
from random import Random
from time import perf_counter
from typing import TypedDict


class Solucao(TypedDict):
    """Representa uma rota fechada na raiz e seus valores calculados."""

    custo: float
    premio: int
    R_visitados: list[int]
    rota: list[int]


def _held_karp(
    vertices: list[int], g: list[list[int]], limite: int | float
) -> tuple[int, list[int]] | None:
    """Busca um ciclo hamiltoniano com custo estritamente menor que o limite."""
    raiz, demais = vertices[0], vertices[1:]
    completa = (1 << len(demais)) - 1

    # Cada estado (máscara, j) guarda o menor custo de sair da raiz,
    # visitar a máscara e terminar em j. A raiz fica fora da máscara.
    camada: dict[tuple[int, int], int] = {}
    anterior: dict[tuple[int, int], int] = {}
    for j, v in enumerate(demais):
        custo = g[raiz][v]
        if 0 < custo < limite:
            camada[1 << j, j] = custo
            anterior[1 << j, j] = -1

    # Pré-calculamos apenas transições com arestas existentes.
    vizinhos = [
        [(1 << k, k, g[v][outro]) for k, outro in enumerate(demais) if g[v][outro] > 0]
        for v in demais
    ]
    for _ in range(1, len(demais)):
        proxima: dict[tuple[int, int], int] = {}
        for (mascara, j), custo in camada.items():
            for bit, k, aresta in vizinhos[j]:
                if mascara & bit:
                    continue
                estado = (mascara | bit, k)
                novo = custo + aresta
                # Custos positivos permitem podar caminhos já caros demais.
                if novo < limite and novo < proxima.get(estado, inf):
                    proxima[estado] = novo
                    anterior[estado] = j
        if not proxima:
            return None
        camada = proxima

    # O caminho só define um ciclo se puder voltar diretamente à raiz.
    fim = -1
    melhor = limite
    for (_, j), custo in camada.items():
        retorno = g[demais[j]][raiz]
        if retorno > 0 and custo + retorno < melhor:
            fim, melhor = j, custo + retorno
    if fim == -1:
        return None

    # Removemos um bit por passo até chegar ao arco que saiu da raiz.
    inversa: list[int] = []
    mascara = completa
    while fim != -1:
        inversa.append(demais[fim])
        predecessor = anterior[mascara, fim]
        mascara ^= 1 << fim
        fim = predecessor
    return int(melhor), [raiz, *reversed(inversa), raiz]


def resolver_forca_bruta(dados: dict) -> Solucao | None:
    """Enumera subconjuntos de R e retorna um ótimo exato, se existir."""
    t, r = dados["T"], sorted(dados["R"])
    if len(r) > 14 or len(t) + len(r) > 18:
        raise ValueError("A força bruta requer |R| ≤ 14 e |T| + |R| ≤ 18.")

    # Uma interseção de máscaras basta para verificar a cobertura de cada w.
    bit_por_vertice = {v: 1 << j for j, v in enumerate(r)}
    r_w = {int(w): cobridores for w, cobridores in dados["R_w"].items()}
    mascaras_cobertura = [
        sum(bit_por_vertice[v] for v in set(r_w[w])) for w in dados["W"]
    ]
    premios, g = dados["premios"], dados["G"]
    melhor_custo: int | float = inf
    melhor_solucao: Solucao | None = None

    for mascara in range(1 << len(r)):
        opcionais = [v for v in r if mascara & bit_por_vertice[v]]
        premio = sum(premios[v] for v in opcionais)
        if premio < dados["PRIZE"]:
            continue
        if any(not (mascara & cobridores) for cobridores in mascaras_cobertura):
            continue
        vertices = t + opcionais
        if len(vertices) < 3:
            continue

        # Cada vértice do ciclo usa duas arestas. Somar as duas mais baratas
        # em cada vértice dá uma cota para duas vezes o custo do ciclo.
        dobro_cota = 0
        for v in vertices:
            incidentes = sorted(g[v][u] for u in vertices if g[v][u] > 0)
            if len(incidentes) < 2:
                break
            dobro_cota += incidentes[0] + incidentes[1]
        else:
            if dobro_cota >= 2 * melhor_custo:
                continue
            resultado = _held_karp(vertices, g, melhor_custo)
            if resultado is not None:
                melhor_custo, rota = resultado
                melhor_solucao = {
                    "custo": float(melhor_custo),
                    "premio": premio,
                    "R_visitados": opcionais,
                    "rota": rota,
                }

    return melhor_solucao


def _gerar_interna(n: int, esparsidade: float, alpha: float, seed: int) -> dict:
    """Gera uma instância pequena com proporções 20/50/30 antes do arredondamento."""
    rng = Random(seed)
    n_t, n_r = round(0.20 * n), round(0.50 * n)
    t = list(range(n_t))
    r = list(range(n_t, n_t + n_r))
    w = list(range(n_t + n_r, n))
    g = [[0] * n for _ in range(n)]
    pares = list(combinations(range(n), 2))

    # Reservamos dois vizinhos opcionais por w, como no gerador original.
    # As demais arestas são amostradas até atingir a densidade desejada.
    reservadas = {(i, j) for j in w for i in rng.sample(r, 2)}
    quantidade = round((1 - esparsidade) * len(pares))
    restantes = [par for par in pares if par not in reservadas]
    extras = rng.sample(restantes, max(0, quantidade - len(reservadas)))
    for a, b in sorted(reservadas.union(extras)):
        g[a][b] = g[b][a] = rng.randint(1, 30)

    # D é o menor raio comum que mantém ao menos dois cobridores por w.
    d = max(sorted(g[i][j] for i in r if g[i][j] > 0)[1] for j in w)
    premios = [rng.randint(10, 100) if i in r else 0 for i in range(n)]
    return {
        "N": n, "T": t, "R": r, "W": w, "G": g, "D": d,
        "premios": premios, "PRIZE": ceil(alpha * sum(premios)),
        "R_w": {str(j): [i for i in r if 0 < g[i][j] <= d] for j in w},
        "config": {"ESPARSIDADE": esparsidade, "ALPHA": alpha, "SEED": seed},
    }


def _selecionar_gerador() -> Callable[[int, float, float, int], dict]:
    """Usa o gerador real, com proporções 20/50/30, quando disponível."""
    try:
        modulo = import_module("gerador_instancia")
    except ModuleNotFoundError as erro:
        if erro.name != "gerador_instancia":
            raise
        return _gerar_interna

    gerar = getattr(modulo, "gerar_instancia", None)
    if not callable(gerar):
        return _gerar_interna

    def gerar_parametrizada(n: int, esparsidade: float, alpha: float, seed: int) -> dict:
        """Chama o gerador real com os parâmetros do caso atual."""
        return gerar(n, 0.20, 0.50, 0.30, esparsidade, alpha=alpha, seed=seed)

    return gerar_parametrizada

def validar_modelo(n_instancias: int = 50, seeds: Iterable[int] = range(50)) -> bool:
    """Compara os métodos e retorna True se todos os casos concordarem."""
    if n_instancias < 1:
        raise ValueError("Informe ao menos uma instância.")
    sementes = list(islice(seeds, n_instancias))
    if len(sementes) != n_instancias:
        raise ValueError("Forneça uma semente por instância.")

    # Só a validação cruzada depende do solver PI e do verificador.
    from solver import resolver_prrcp
    from verificador import verificar_instancia, verificar_solucao

    gerar = _selecionar_gerador()
    origem = "interno" if gerar is _gerar_interna else "parametrizado"
    print(f"Gerador {origem}. Tempos em segundos.")
    print(f"{'seed':>7} {'N':>3} {'custo_bf':>12} {'custo_pi':>12} "
          f"{'tempo_bf':>10} {'tempo_pi':>10} {'resultado':>10}")
    divergencias = inviaveis = 0
    for seed in sementes:
        rng = Random(seed)
        n = rng.randint(8, 14)
        dados = gerar(n, rng.uniform(0.3, 0.7), rng.uniform(0.3, 0.6), seed)
        erros_instancia = verificar_instancia(dados)
        if erros_instancia:
            raise ValueError(f"Instância gerada inválida para seed {seed}: {erros_instancia}")

        inicio = perf_counter()
        bf = resolver_forca_bruta(dados)
        tempo_bf = perf_counter() - inicio

        inicio = perf_counter()
        pi = resolver_prrcp(dados)
        tempo_pi = perf_counter() - inicio

        custo_bf = None if bf is None else bf["custo"]
        custo_pi = None if pi is None else pi["custo"]
        mesmo_custo = (
            custo_bf is not None and custo_pi is not None
            and isclose(custo_bf, custo_pi, abs_tol=1e-6, rel_tol=0)
        )
        ambos_ausentes = bf is None and pi is None
        erros = []
        for nome, solucao in (("BF", bf), ("PI", pi)):
            if solucao is not None:
                relatorio = verificar_solucao(dados, solucao)
                erros.extend(f"{nome}: {erro}" for erro in relatorio["erros"])
        ok = (ambos_ausentes or mesmo_custo) and not erros
        inviaveis += ambos_ausentes
        texto_bf = "—" if custo_bf is None else f"{custo_bf:.6g}"
        texto_pi = "—" if custo_pi is None else f"{custo_pi:.6g}"
        estado = "OK" if ok else "DIVERGE"
        print(f"{seed:>7} {dados['N']:>3} {texto_bf:>12} {texto_pi:>12} "
              f"{tempo_bf:>10.6f} {tempo_pi:>10.6f} {estado:>10}")
        if not ok:
            divergencias += 1
            pasta = Path("divergencias")
            pasta.mkdir(exist_ok=True)
            caminho = pasta / f"seed_{seed}.json"
            caminho.write_text(json.dumps(dados, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"  Instância salva em {caminho}.")
            for erro in erros:
                print(f"  {erro}")

    print(f"\nTotal: {n_instancias} | OK: {n_instancias - divergencias} | "
          f"Divergências: {divergencias} | Ambos sem solução: {inviaveis}")
    return divergencias == 0


def _main() -> int:
    """Resolve um JSON avulso ou executa a comparação por sementes."""
    parser = argparse.ArgumentParser(description=__doc__)
    modo = parser.add_mutually_exclusive_group(required=True)
    modo.add_argument("--instancia", type=Path, help="Resolve um arquivo JSON pela força bruta.")
    modo.add_argument("--validar", action="store_true", help="Compara com o solver PI.")
    parser.add_argument("--n-instancias", type=int, default=50, help="Número de casos da validação.")
    parser.add_argument("--seed-inicial", type=int, default=0, help="Primeira semente da validação.")
    args = parser.parse_args()
    try:
        if args.validar:
            sementes = range(args.seed_inicial, args.seed_inicial + args.n_instancias)
            return 0 if validar_modelo(args.n_instancias, sementes) else 1
        dados = json.loads(args.instancia.read_text(encoding="utf-8"))
        solucao = resolver_forca_bruta(dados)
        print(json.dumps(solucao, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, ImportError) as erro:
        parser.exit(1, f"Erro: {erro}\n")


if __name__ == "__main__":
    raise SystemExit(_main())
