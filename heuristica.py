"""Heurística gulosa, busca local em vizinhanças e GRASP para o PRRCP."""

import argparse
import json
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from heapq import heappop, heappush
from math import inf, isfinite
from pathlib import Path
from random import Random
from time import perf_counter
from typing import Literal, TypedDict


class Solucao(TypedDict):
    """Solução do PRRCP com a rota fechada na raiz."""

    custo: float
    premio: int
    R_visitados: list[int]
    rota: list[int]


Estrategia = Literal["primeira", "melhor"]
EPS = 1e-9


class _PrazoEncerrado(Exception):
    """Sinaliza o fim do orçamento de tempo dentro dos laços de busca."""


@dataclass
class _Instancia:
    """Pré-processa a adjacência de T ∪ R e a cobertura de W por máscaras."""

    g: list[list[int]]
    t: list[int]
    r: set[int]
    premios: list[int]
    minimo: int
    adj: dict[int, set[int]]
    cobertura: dict[int, int]
    todos_w: int

    @classmethod
    def preparar(cls, dados: dict, prazo: float) -> "_Instancia":
        """Mantém só as arestas permitidas para a construção e a busca local."""
        t, r, g = dados["T"], set(dados["R"]), dados["G"]
        vertices = set(t) | r
        adj: dict[int, set[int]] = {}
        for i in vertices:
            _checar_prazo(prazo)
            adj[i] = {j for j in vertices if i != j and g[i][j] > 0}
        cobertura = dict.fromkeys(vertices, 0)
        r_w = {int(w): lista for w, lista in dados["R_w"].items()}
        for indice, w in enumerate(dados["W"]):
            _checar_prazo(prazo)
            for v in r_w[w]:
                cobertura[v] |= 1 << indice
        return cls(g, t, r, dados["premios"], dados["PRIZE"],
                   adj, cobertura, (1 << len(dados["W"])) - 1)


def _checar_prazo(prazo: float) -> None:
    """Interrompe a busca assim que o prazo absoluto é atingido."""
    if perf_counter() >= prazo:
        raise _PrazoEncerrado


def custo_rota(dados: dict, rota: list[int]) -> int:
    """Soma os custos consecutivos de uma rota fechada sobre arestas reais."""
    if len(rota) < 4 or rota[0] != rota[-1]:
        raise ValueError("Informe um ciclo fechado com pelo menos três vértices.")
    g = dados["G"]
    custo = 0
    for a, b in zip(rota, rota[1:]):
        if not (0 <= a < len(g) and 0 <= b < len(g)) or g[a][b] <= 0:
            raise ValueError(f"Aresta inexistente na rota: ({a}, {b}).")
        custo += g[a][b]
    return custo


def _menor_caminho(
    inst: _Instancia, origem: int, destino: int, livres: set[int],
    prazo: float, proibir_direta: bool = False,
) -> list[int] | None:
    """Busca um caminho em que todos os intermediários são opcionais livres."""
    distancias = {origem: 0}
    anterior: dict[int, int] = {}
    fila = [(0, origem)]
    while fila:
        _checar_prazo(prazo)
        custo, atual = heappop(fila)
        if custo != distancias[atual]:
            continue
        if atual == destino:
            caminho = [destino]
            while caminho[-1] != origem:
                caminho.append(anterior[caminho[-1]])
            return caminho[::-1]
        for vizinho in inst.adj[atual]:
            if vizinho == destino:
                if proibir_direta and atual == origem:
                    continue
            elif vizinho not in livres:
                continue
            novo = custo + inst.g[atual][vizinho]
            if novo < distancias.get(vizinho, inf):
                distancias[vizinho] = novo
                anterior[vizinho] = atual
                heappush(fila, (novo, vizinho))
    return None


def _ciclo_inicial(
    inst: _Instancia, rng: Random, prazo: float, diversificar: bool,
) -> list[int] | None:
    """Procura um ciclo por T e usa opcionais intermediários se necessário."""
    raiz = inst.t[0]
    if len(inst.t) >= 3:
        # Primeiro tentamos ordens que usam apenas arestas diretas entre obrigatórios.
        # Nas tentativas aleatorizadas, escolhemos entre os vizinhos mais baratos.
        for tentativa in range(4):
            faltam = set(inst.t[1:])
            rota = [raiz]
            while faltam:
                _checar_prazo(prazo)
                atual = rota[-1]
                candidatos = inst.adj[atual] & faltam
                if len(faltam) == 1:
                    candidatos &= inst.adj[raiz]
                if not candidatos:
                    break
                if tentativa == 0 and not diversificar:
                    escolhido = min(candidatos, key=lambda v: (inst.g[atual][v], v))
                else:
                    ordem = sorted(candidatos, key=lambda v: (inst.g[atual][v], v))
                    escolhido = rng.choice(ordem[:3])
                rota.append(escolhido)
                faltam.remove(escolhido)
            if not faltam:
                return rota + [raiz]

    # Dijkstra decide quais opcionais entrarão na rota. Cada caminho é
    # expandido em arestas reais e os opcionais usados saem do conjunto livre.
    # Cada obrigatório só pode aparecer no seu trecho designado.
    ordem = inst.t[1:].copy()
    if not ordem:
        # Com uma única obrigação, forçamos três vértices ao fechar o ciclo.
        ordem = sorted(inst.adj[raiz] & inst.r, key=lambda v: (inst.g[raiz][v], v))
        if diversificar:
            rng.shuffle(ordem)
        for v in ordem:
            volta = _menor_caminho(inst, v, raiz, inst.r - {v}, prazo, True)
            if volta is not None:
                return [raiz, *volta]
        return None

    for tentativa in range(8):
        _checar_prazo(prazo)
        if tentativa > 0 or diversificar:
            rng.shuffle(ordem)
        rota = [raiz]
        livres = inst.r.copy()
        for destino in [*ordem, raiz]:
            caminho = _menor_caminho(
                inst, rota[-1], destino, livres, prazo,
                proibir_direta=destino == raiz and len(rota) == 2,
            )
            if caminho is None:
                break
            rota.extend(caminho[1:])
            livres.difference_update(caminho[1:])
        else:
            return rota
    return None


def _insercoes(
    inst: _Instancia, rota: list[int], livres: set[int], descobertos: int,
    fase_cobertura: bool, dupla: bool, prazo: float,
) -> Iterator[tuple[float, int, tuple[int, ...]]]:
    """Enumera inserções úteis com uma ou duas novas visitas consecutivas."""
    g, adj = inst.g, inst.adj
    for pos, (a, b) in enumerate(zip(rota, rota[1:]), start=1):
        _checar_prazo(prazo)
        if dupla:
            # Substitui a-b por a-i-j-b, com j como ponte entre i e b.
            depois_de_b = adj[b] & livres
            for i in sorted(adj[a] & livres):
                _checar_prazo(prazo)
                for j in sorted(adj[i] & depois_de_b):
                    cobertura = inst.cobertura[i] | inst.cobertura[j]
                    premio = inst.premios[i] + inst.premios[j]
                    ganho = (cobertura & descobertos).bit_count() if fase_cobertura else premio
                    if ganho > 0:
                        delta = g[a][i] + g[i][j] + g[j][b] - g[a][b]
                        yield delta / (ganho + EPS if fase_cobertura else ganho), pos, (i, j)
        else:
            for i in sorted(adj[a] & adj[b] & livres):
                ganho = ((inst.cobertura[i] & descobertos).bit_count()
                         if fase_cobertura else inst.premios[i])
                if ganho > 0:
                    delta = g[a][i] + g[i][b] - g[a][b]
                    yield delta / (ganho + EPS if fase_cobertura else ganho), pos, (i,)


def _escolher_insercao(
    candidatos: Iterator[tuple[float, int, tuple[int, ...]]],
    rng: Random, alpha: float | None, prazo: float,
) -> tuple[int, tuple[int, ...]] | None:
    """Seleciona o menor escore ou sorteia uniformemente dentro da RCL."""
    if alpha is None:
        escolhido = min(candidatos, default=None)
    else:
        # Cada vértice (ou par ordenado) entra na RCL uma única vez,
        # com o escore e a posição de sua inserção mais barata.
        melhores: dict[tuple[int, ...], tuple[float, int, tuple[int, ...]]] = {}
        for item in candidatos:
            novos = item[2]
            anterior = melhores.get(novos)
            if anterior is None or item < anterior:
                melhores[novos] = item
        if not melhores:
            return None
        lista = melhores.values()
        minimo = min(item[0] for item in lista)
        maximo = max(item[0] for item in lista)
        limite = minimo + alpha * (maximo - minimo)
        _checar_prazo(prazo)
        escolhido = rng.choice([item for item in lista if item[0] <= limite])
    return None if escolhido is None else (escolhido[1], escolhido[2])


def _estado(inst: _Instancia, rota: list[int]) -> tuple[int, int, int]:
    """Calcula prêmio, cobertura total e cobertura por pelo menos duas visitas."""
    premio = cobertos = multiplos = 0
    for v in rota[:-1]:
        premio += inst.premios[v]
        mascara = inst.cobertura[v]
        multiplos |= cobertos & mascara
        cobertos |= mascara
    return premio, cobertos, multiplos


def _construir(
    inst: _Instancia, rng: Random, alpha: float | None, prazo: float,
) -> list[int] | None:
    """Completa primeiro a cobertura e depois o prêmio do ciclo inicial."""
    rota = _ciclo_inicial(inst, rng, prazo, diversificar=alpha is not None)
    if rota is None:
        return None
    premio, cobertos, _ = _estado(inst, rota)
    livres = inst.r.difference(rota)
    while cobertos != inst.todos_w or premio < inst.minimo:
        _checar_prazo(prazo)
        descobertos = inst.todos_w & ~cobertos
        fase_cobertura = bool(descobertos)
        for dupla in (False, True):
            candidatos = _insercoes(inst, rota, livres, descobertos, fase_cobertura, dupla, prazo)
            escolha = _escolher_insercao(candidatos, rng, alpha, prazo)
            if escolha is not None:
                break
        else:
            return None
        pos, novos = escolha
        rota[pos:pos] = novos
        for v in novos:
            livres.remove(v)
            premio += inst.premios[v]
            cobertos |= inst.cobertura[v]
    return rota


# Cada movimento informa a variação de custo e os índices ou vértices afetados.
Movimento = tuple[int, int, int]


def _movimentos(
    tipo: int, inst: _Instancia, rota: list[int], livres: set[int],
    premio: int, multiplos: int, prazo: float,
) -> Iterator[Movimento]:
    """Gera somente movimentos viáveis e com redução estrita de custo."""
    g, adj = inst.g, inst.adj
    if tipo == 2:
        # A inversão preserva todas as arestas internas do segmento simétrico.
        # Os índices 1..len(rota)-2 excluem as duas posições da raiz.
        for i in range(1, len(rota) - 2):
            _checar_prazo(prazo)
            a, b = rota[i - 1], rota[i]
            for j in range(i + 1, len(rota) - 1):
                c, d = rota[j], rota[j + 1]
                if c in adj[a] and d in adj[b]:
                    delta = g[a][c] + g[b][d] - g[a][b] - g[c][d]
                    if delta < 0:
                        yield delta, i, j
        return

    for i in range(1, len(rota)):
        _checar_prazo(prazo)
        a, v = rota[i - 1], rota[i]
        if tipo == 3:
            # Uma inserção pode ser mais barata que a aresta direta porque
            # os custos não precisam obedecer à desigualdade triangular.
            for j in sorted(adj[a] & adj[v] & livres):
                delta = g[a][j] + g[j][v] - g[a][v]
                if delta < 0 and premio + inst.premios[j] >= inst.minimo:
                    yield delta, i, j
            continue
        if i == len(rota) - 1 or v not in inst.r:
            continue

        b = rota[i + 1]
        custo_antigo = g[a][v] + g[v][b]
        exclusivos = inst.cobertura[v] & ~multiplos
        premio_sem_v = premio - inst.premios[v]
        if tipo == 0:
            if len(rota) > 4 and not exclusivos and premio_sem_v >= inst.minimo and b in adj[a]:
                delta = g[a][b] - custo_antigo
                if delta < 0:
                    yield delta, i, v
        else:
            for j in sorted(adj[a] & adj[b] & livres):
                if exclusivos & ~inst.cobertura[j] or premio_sem_v + inst.premios[j] < inst.minimo:
                    continue
                delta = g[a][j] + g[j][b] - custo_antigo
                if delta < 0:
                    yield delta, i, j


def _busca_local(
    inst: _Instancia, rota: list[int], custo: int, prazo: float,
    estrategia: Estrategia, verbose: bool,
) -> int:
    """Aplica VND e preserva a última rota viável quando termina o tempo."""
    livres = inst.r.difference(rota)
    try:
        tipo = 0
        while tipo < 4:
            _checar_prazo(prazo)
            premio, _, multiplos = _estado(inst, rota)
            movimentos = _movimentos(tipo, inst, rota, livres, premio, multiplos, prazo)
            movimento = (next(movimentos, None) if estrategia == "primeira"
                         else min(movimentos, default=None))
            if movimento is None:
                tipo += 1
                continue
            delta, i, j = movimento
            if tipo == 0:
                livres.add(rota.pop(i))
            elif tipo == 1:
                livres.add(rota[i])
                rota[i] = j
                livres.remove(j)
            elif tipo == 2:
                rota[i:j + 1] = reversed(rota[i:j + 1])
            else:
                rota.insert(i, j)
                livres.remove(j)
            custo += delta
            if verbose:
                nomes = ("remoção", "troca", "2-opt", "inserção")
                print(f"Melhora por {nomes[tipo]} | custo {custo}", file=sys.stderr)
            tipo = 0
    except _PrazoEncerrado:
        pass
    return custo


def _solucao(dados: dict, inst: _Instancia, rota: list[int], custo: int) -> Solucao:
    """Monta o dicionário de saída e verifica a viabilidade antes de retorná-lo."""
    visitados = set(rota[:-1])
    opcionais = sorted(visitados & inst.r)
    premio, cobertos, _ = _estado(inst, rota)
    assert rota[0] == inst.t[0] and len(visitados) == len(rota) - 1
    assert set(inst.t) <= visitados <= inst.adj.keys()
    assert premio >= inst.minimo and cobertos == inst.todos_w
    assert custo_rota(dados, rota) == custo
    solucao: Solucao = {
        "custo": float(custo), "premio": premio, "R_visitados": opcionais, "rota": rota,
    }
    try:
        from verificador import verificar_solucao
    except ImportError:
        return solucao
    relatorio = verificar_solucao(dados, solucao)
    assert relatorio["viavel"], relatorio["erros"]
    return solucao


def heuristica_gulosa_local(
    dados: dict, seed: int = 0, *, estrategia: Estrategia = "primeira", verbose: bool = False,
) -> Solucao | None:
    """Constrói pela menor razão de inserção e melhora a rota com VND."""
    if estrategia not in ("primeira", "melhor"):
        raise ValueError("A estratégia deve ser 'primeira' ou 'melhor'.")
    inst = _Instancia.preparar(dados, inf)
    rota = _construir(inst, Random(seed), None, inf)
    if rota is None:
        if verbose:
            print("A construção gulosa não encontrou uma rota viável.", file=sys.stderr)
        return None
    custo = custo_rota(dados, rota)
    custo = _busca_local(inst, rota, custo, inf, estrategia, verbose)
    return _solucao(dados, inst, rota, custo)


def grasp(
    dados: dict, iteracoes: int = 50, alpha_rcl: float = 0.3,
    seed: int = 0, tempo_limite: float | None = None, *,
    estrategia: Estrategia = "primeira", verbose: bool = False,
) -> Solucao | None:
    """Repete construção com RCL e VND e devolve a melhor rota encontrada.

    O tempo limita a preparação e a busca. A conferência final da melhor
    rota é feita após encerrar a busca, inclusive quando o prazo é atingido.
    """
    inicio = perf_counter()
    if iteracoes < 0:
        raise ValueError("O número de iterações deve ser não negativo.")
    if not 0 <= alpha_rcl <= 1:
        raise ValueError("alpha_rcl deve estar entre 0 e 1.")
    if tempo_limite is not None and (not isfinite(tempo_limite) or tempo_limite < 0):
        raise ValueError("O limite de tempo deve ser finito e não negativo.")
    if estrategia not in ("primeira", "melhor"):
        raise ValueError("A estratégia deve ser 'primeira' ou 'melhor'.")

    prazo = inf if tempo_limite is None else inicio + tempo_limite
    rng = Random(seed)
    melhor_rota: list[int] | None = None
    melhor_custo: int | float = inf
    try:
        _checar_prazo(prazo)
        inst = _Instancia.preparar(dados, prazo)
        for tentativa in range(1, iteracoes + 1):
            _checar_prazo(prazo)
            rota = _construir(inst, rng, alpha_rcl, prazo)
            if rota is None:
                if verbose:
                    print(f"Iteração {tentativa} | construção sem rota viável", file=sys.stderr)
                continue
            custo = custo_rota(dados, rota)
            custo = _busca_local(inst, rota, custo, prazo, estrategia, verbose)
            if custo < melhor_custo:
                melhor_rota, melhor_custo = rota, custo
                if verbose:
                    print(f"Iteração {tentativa} | melhor custo GRASP {custo}", file=sys.stderr)
    except _PrazoEncerrado:
        pass
    if melhor_rota is None:
        return None
    return _solucao(dados, inst, melhor_rota, int(melhor_custo))


def _main() -> int:
    """Carrega uma instância JSON e escreve a solução no caminho indicado."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instancia", type=Path, required=True, help="Arquivo JSON de entrada.")
    parser.add_argument("--metodo", choices=("gulosa", "grasp"), default="grasp")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--iteracoes", type=int, default=50)
    parser.add_argument("--alpha-rcl", type=float, default=0.3)
    parser.add_argument("--tempo-limite", type=float, help="Limite do GRASP em segundos.")
    parser.add_argument("--saida", type=Path, help="Caminho do JSON de saída.")
    parser.add_argument("--estrategia", choices=("primeira", "melhor"), default="primeira")
    parser.add_argument("--verbose", action="store_true", help="Exibe as melhoras de custo.")
    args = parser.parse_args()
    try:
        dados = json.loads(args.instancia.read_text(encoding="utf-8"))
        if args.metodo == "gulosa":
            solucao = heuristica_gulosa_local(
                dados, args.seed, estrategia=args.estrategia, verbose=args.verbose,
            )
        else:
            solucao = grasp(
                dados, args.iteracoes, args.alpha_rcl, args.seed, args.tempo_limite,
                estrategia=args.estrategia, verbose=args.verbose,
            )
        saida = json.dumps(solucao, ensure_ascii=False, indent=2)
        if args.saida is None:
            print(saida)
        else:
            args.saida.write_text(saida + "\n", encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError) as erro:
        parser.exit(1, f"Erro: {erro}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
