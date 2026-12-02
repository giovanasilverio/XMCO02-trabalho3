"""Modelo inteiro do PRRCP com eliminação iterativa de subciclos no CBC."""

import json
import re
from collections import deque
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Literal, TypedDict, TypeVar, overload

import pulp


class Solucao(TypedDict):
    """Dados do ciclo viável obtido pelo solver."""

    custo: float
    premio: int
    R_visitados: list[int]
    rota: list[int]


Status = Literal["otimo", "limite_tempo", "inviavel"]


class Informacoes(TypedDict):
    """Diagnóstico do processo de resolução."""

    status: Status
    tempo: float
    iteracoes_subciclo: int
    gap_pct: float | None
    cota_inferior: float | None


Aresta = tuple[int, int]
_Chave = TypeVar("_Chave")
_TOL = 1e-6
_COTA_CBC = re.compile(
    r"^\s*Lower bound:\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)",
    re.MULTILINE | re.IGNORECASE,
)


def _resolver_rodada(
    prob: pulp.LpProblem, prazo: float | None, msg: bool, capturar: bool,
) -> tuple[bool, str]:
    """Executa o CBC com o tempo restante e, se necessário, lê seu log."""
    if not capturar:
        prob.solve(pulp.PULP_CBC_CMD(msg=msg))
        return True, ""
    with TemporaryDirectory(prefix="prrcp_cbc_") as diretorio:
        caminho = Path(diretorio) / "cbc.log"
        restante = None if prazo is None else prazo - perf_counter()
        if restante is not None and restante <= 0:
            return False, ""
        # logPath redireciona a saída completa do CBC também com msg=False.
        # Com msg=True no chamador, mostramos o log capturado após a rodada.
        prob.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=restante, logPath=str(caminho)))
        log = caminho.read_text(encoding="utf-8", errors="replace")
        if msg:
            print(log, end="")
        return True, log


def _selecionar_binarias(variaveis: dict[_Chave, pulp.LpVariable]) -> list[_Chave] | None:
    """Extrai as chaves selecionadas somente se todos os valores forem binários."""
    selecionadas = []
    for chave, variavel in variaveis.items():
        valor = variavel.varValue
        if valor is None or not isfinite(valor) or min(abs(valor), abs(valor - 1)) > _TOL:
            return None
        if valor > 0.5:
            selecionadas.append(chave)
    return selecionadas


def _checar_incumbente(
    visitados: list[int], arestas: list[Aresta], premio: int, minimo: int,
    R_visitados: list[int], cobridores: dict[int, set[int]],
) -> bool:
    """Confere grau, prêmio e cobertura do incumbente antes de extrair a rota."""
    graus = dict.fromkeys(visitados, 0)
    for a, b in arestas:
        if a not in graus or b not in graus:
            return False
        graus[a] += 1
        graus[b] += 1
    opcionais = set(R_visitados)
    return (
        len(visitados) >= 3
        and all(grau == 2 for grau in graus.values())
        and premio >= minimo
        and all(not opcionais.isdisjoint(lista) for lista in cobridores.values())
    )



def carregar_instancia(caminho_arquivo: str | Path) -> dict:
    """Carrega um arquivo JSON no formato do PRRCP."""
    with open(caminho_arquivo, "r", encoding="utf-8") as f:
        return json.load(f)


def componentes_conexos(vertices: list[int], arestas_ativas: list[Aresta]) -> list[set[int]]:
    """Encontra os componentes conexos usando BFS"""
    adj = {v: [] for v in vertices}
    for i, j in arestas_ativas:
        adj[i].append(j)
        adj[j].append(i)

    visitados = set()
    componentes = []

    for v in vertices:
        if v not in visitados:
            comp = set()
            fila = deque([v])
            visitados.add(v)
            while fila:
                atual = fila.popleft()
                comp.add(atual)
                for prox in adj[atual]:
                    if prox not in visitados:
                        visitados.add(prox)
                        fila.append(prox)
            componentes.append(comp)

    return componentes


def ordenar_ciclo(raiz: int, arestas_ativas: list[Aresta]) -> list[int]:
    """Ordena os vértices do ciclo a partir da raiz."""
    adj = {i: [] for i, _ in arestas_ativas} | {j: [] for _, j in arestas_ativas}
    for i, j in arestas_ativas:
        adj[i].append(j)
        adj[j].append(i)

    rota = [raiz]
    anterior = None
    atual = raiz

    while True:
        vizinhos = [v for v in adj[atual] if v != anterior]
        if not vizinhos:
            break
        prox = vizinhos[0]
        rota.append(prox)
        if prox == raiz:
            break
        anterior, atual = atual, prox

    return rota


@overload
def resolver_prrcp(
    dados: dict, msg_solver: bool = False, tempo_limite: float | None = None,
    retornar_info: Literal[False] = False,
) -> Solucao | None: ...


@overload
def resolver_prrcp(
    dados: dict, msg_solver: bool, tempo_limite: float | None, retornar_info: bool,
) -> Solucao | None | tuple[Solucao | None, Informacoes]: ...


@overload
def resolver_prrcp(
    dados: dict, msg_solver: bool = False, tempo_limite: float | None = None,
    *, retornar_info: Literal[True],
) -> tuple[Solucao | None, Informacoes]: ...


def resolver_prrcp(
    dados: dict, msg_solver: bool = False, tempo_limite: float | None = None,
    retornar_info: bool = False,
) -> Solucao | None | tuple[Solucao | None, Informacoes]:
    """Resolve o PRRCP com um orçamento de parede comum às rodadas do CBC.

    iteracoes_subciclo conta as chamadas ao CBC, incluindo a primeira.
    O gap é medido como porcentagem do custo da melhor rota conectada.
    Sem rota ou cota inferior disponível, gap_pct é None.
    """
    inicio = perf_counter()
    if tempo_limite is not None and (not isfinite(tempo_limite) or tempo_limite < 0):
        raise ValueError("tempo_limite deve ser finito e não negativo.")
    prazo = None if tempo_limite is None else inicio + tempo_limite
    rodadas = 0
    cota: float | None = None
    melhor: Solucao | None = None

    def encerrar(status: Status) -> Solucao | None | tuple[Solucao | None, Informacoes]:
        """Calcula os indicadores da resolução e preserva o retorno antigo."""
        if not retornar_info:
            return melhor
        gap = None
        if melhor is not None and cota is not None:
            gap = 100 * max(0.0, melhor["custo"] - cota) / melhor["custo"]
        info: Informacoes = {
            "status": status, "tempo": perf_counter() - inicio,
            "iteracoes_subciclo": rodadas, "gap_pct": gap, "cota_inferior": cota,
        }
        return melhor, info

    if tempo_limite == 0:
        return encerrar("limite_tempo")
    T = dados["T"]
    R = dados["R"]
    W = dados["W"]
    V = T + R
    G = dados["G"]
    premios = dados["premios"]
    PRIZE = dados["PRIZE"]
    R_w = {w: set(dados["R_w"][str(w)]) for w in W}

    u = T[0]  # raiz em T

    # Arestas apenas entre vértices de V com custo > 0
    E = []
    custo = {}
    for idx_i in range(len(V)):
        for idx_j in range(idx_i + 1, len(V)):
            i, j = V[idx_i], V[idx_j]
            if G[i][j] > 0:
                E.append((i, j))
                custo[(i, j)] = G[i][j]

    delta = {v: [] for v in V}
    for e in E:
        delta[e[0]].append(e)
        delta[e[1]].append(e)

    prob = pulp.LpProblem("PRRCP", pulp.LpMinimize)

    x = pulp.LpVariable.dicts("x", E, cat=pulp.LpBinary)
    y = pulp.LpVariable.dicts("y", R, cat=pulp.LpBinary)

    # (1) Objetivo
    prob += pulp.lpSum(custo[e] * x[e] for e in E)

    # (2) Total de arestas = |T| + sum y_i
    prob += pulp.lpSum(x[e] for e in E) == len(T) + pulp.lpSum(y[i] for i in R)

    # (3) Prêmio mínimo
    prob += pulp.lpSum(premios[i] * y[i] for i in R) >= PRIZE

    # (4) Cobertura de W
    for w in W:
        prob += pulp.lpSum(y[i] for i in R_w[w]) >= 1

    # (5) Grau em T
    for i in T:
        prob += pulp.lpSum(x[e] for e in delta[i]) == 2

    # (6) Grau em R
    for i in R:
        prob += pulp.lpSum(x[e] for e in delta[i]) == 2 * y[i]

    # (10) Acoplamento x_e <= y_v
    R_set = set(R)
    for i, j in E:
        if i in R_set:
            prob += x[(i, j)] <= y[i]
        if j in R_set:
            prob += x[(i, j)] <= y[j]

    # Cada modelo intermediário é uma relaxação do PRRCP, pois contém só
    # parte das restrições de conectividade. A melhor cota dessas rodadas
    # continua válida após adicionar novos cortes.
    T_set = set(T)
    while True:
        executou, log = _resolver_rodada(
            prob, prazo, msg_solver, capturar=retornar_info or prazo is not None,
        )
        if not executou:
            return encerrar("limite_tempo")
        rodadas += 1

        # O PuLP pode marcar um incumbente do CBC como LpStatusOptimal
        # ao parar no tempo. sol_status diferencia isso de um ótimo provado.
        parou_no_tempo = (
            "stopped on time limit" in log.lower()
            or "exiting on maximum time" in log.lower()
        )
        provou_otimo = (
            prob.status == pulp.LpStatusOptimal
            and prob.sol_status == pulp.LpSolutionOptimal
            and not parou_no_tempo
        )
        if not parou_no_tempo and prob.status == pulp.LpStatusInfeasible:
            return encerrar("inviavel")

        if provou_otimo:
            # O objetivo inteiro pode ser zero na relaxação (por exemplo,
            # se o objetivo do PuLP for uma expressão constante).
            objetivo = pulp.value(prob.objective)
            if objetivo is not None:
                cota = objetivo if cota is None else max(cota, objetivo)
        else:
            for valor in _COTA_CBC.findall(log):
                limite = float(valor)
                if isfinite(limite):
                    cota = limite if cota is None else max(cota, limite)

        pode_ler_incumbente = provou_otimo or (
            (parou_no_tempo or prazo is not None)
            and prob.sol_status in (pulp.LpSolutionIntegerFeasible, pulp.LpSolutionOptimal)
        )
        if not pode_ler_incumbente:
            return encerrar("limite_tempo" if parou_no_tempo or prazo is not None else "inviavel")

        arestas_ativas = _selecionar_binarias(x)
        R_visitados = _selecionar_binarias(y)
        if arestas_ativas is None or R_visitados is None:
            if provou_otimo:
                raise RuntimeError("O CBC declarou ótimo sem fornecer valores binários.")
            return encerrar("limite_tempo")

        visitados = T + R_visitados
        premio = sum(premios[i] for i in R_visitados)
        if not _checar_incumbente(visitados, arestas_ativas, premio, PRIZE, R_visitados, R_w):
            if provou_otimo:
                raise RuntimeError("O CBC declarou ótimo com um incumbente inválido.")
            return encerrar("limite_tempo")

        comps = componentes_conexos(visitados, arestas_ativas)
        if len(comps) == 1:
            melhor = {
                "custo": float(sum(custo[e] for e in arestas_ativas)),
                "premio": premio,
                "R_visitados": sorted(R_visitados),
                "rota": ordenar_ciclo(u, arestas_ativas),
            }
            if provou_otimo:
                cota = melhor["custo"]
                return encerrar("otimo")
            return encerrar("limite_tempo")

        # Um incumbente com subciclos jamais serve como solução final.
        if not provou_otimo or (prazo is not None and perf_counter() >= prazo):
            return encerrar("limite_tempo")

        for S in comps:
            if u in S:
                continue
            if prazo is not None and perf_counter() >= prazo:
                return encerrar("limite_tempo")
            delta_S = [
                e for e in E if (e[0] in S) != (e[1] in S)
            ]
            corte = pulp.lpSum(x[e] for e in delta_S)
            if S & T_set:
                # (7) O componente contém ao menos um vértice obrigatório.
                prob += corte >= 2
            elif any(cobridores <= S for cobridores in R_w.values()):
                # (8) A cobertura exige ao menos uma visita no componente.
                prob += corte >= 2
            else:
                # (9) O corte é obrigatório se algum vértice de S for visitado.
                for v in S:
                    prob += corte >= 2 * y[v]


def solver(instancia: str | Path) -> Solucao | None:
    """Lê uma instância e resolve pelo modelo inteiro."""
    return resolver_prrcp(carregar_instancia(instancia))


if __name__ == "__main__":
    res = solver("instancia_teste.json")
    if res is None:
        print("Nenhuma solução viável foi encontrada.")
    else:
        print("Custo:", res["custo"])
        print("Prêmio:", res["premio"])
        print("R visitados:", res["R_visitados"])
        print("Rota:", " -> ".join(map(str, res["rota"])))
