"""Modelo inteiro do PRRCP com eliminação de subciclos via lazy constraints no MIP."""

import json
from collections import deque
from math import isfinite
from pathlib import Path
from time import perf_counter
from typing import Literal, TypedDict, TypeVar, overload

import mip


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


def _selecionar_binarias(variaveis: dict[_Chave, mip.Var]) -> list[_Chave] | None:
    """Extrai as chaves selecionadas somente se todos os valores forem binários."""
    selecionadas = []
    for chave, variavel in variaveis.items():
        valor = variavel.x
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


class _GeradorSubciclos(mip.ConstrsGenerator):
    """Adiciona lazy constraints (7), (8) e (9) quando surgem subciclos."""

    def __init__(
        self,
        u: int,
        T: list[int],
        R: list[int],
        W: list[int],
        R_w: dict[int, set[int]],
        E: list[Aresta],
        x: dict[Aresta, mip.Var],
        y: dict[int, mip.Var],
    ) -> None:
        super().__init__()
        self.u = u
        self.T = T
        self.R = R
        self.W = W
        self.R_w = R_w
        self.E = E
        self.x = x
        self.y = y
        self.T_set = set(T)
        self.R_set = set(R)
        self.cortes_adicionados = 0

    def generate_constrs(self, model: mip.Model, depth: int = 0, npass: int = 0) -> None:
        # O callback recebe o modelo da solução candidata. As variáveis
        # originais precisam ser traduzidas para ler os valores desse modelo.
        x = {e: model.var_by_name(var.name) for e, var in self.x.items()}
        y = {v: model.var_by_name(var.name) for v, var in self.y.items()}
        if any(var is None for var in x.values()) or any(var is None for var in y.values()):
            return
        arestas_ativas = _selecionar_binarias(x)
        R_visitados = _selecionar_binarias(y)
        if arestas_ativas is None or R_visitados is None:
            return

        visitados = self.T + R_visitados
        comps = componentes_conexos(visitados, arestas_ativas)
        if len(comps) <= 1:
            return

        for S in comps:
            if self.u in S:
                continue

            delta_S = [e for e in self.E if (e[0] in S) != (e[1] in S)]
            corte = mip.xsum(x[e] for e in delta_S)

            if S & self.T_set:
                # (7) O componente contém ao menos um vértice obrigatório.
                model.add_lazy_constr(corte >= 2)
                self.cortes_adicionados += 1
            elif any(cobridores <= S for cobridores in self.R_w.values()):
                # (8) A cobertura exige ao menos uma visita no componente.
                model.add_lazy_constr(corte >= 2)
                self.cortes_adicionados += 1
            else:
                # (9) O corte é obrigatório se algum vértice de S for visitado.
                for v in S:
                    model.add_lazy_constr(corte >= 2 * y[v])
                    self.cortes_adicionados += 1


def carregar_instancia(caminho_arquivo: str | Path) -> dict:
    """Carrega um arquivo JSON no formato do PRRCP."""
    with open(caminho_arquivo, "r", encoding="utf-8") as f:
        return json.load(f)


def componentes_conexos(vertices: list[int], arestas_ativas: list[Aresta]) -> list[set[int]]:
    """Encontra os componentes conexos usando BFS."""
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
    """Resolve o PRRCP via Branch-and-Cut com lazy constraints no MIP."""
    inicio = perf_counter()
    if tempo_limite is not None and (not isfinite(tempo_limite) or tempo_limite < 0):
        raise ValueError("tempo_limite deve ser finito e não negativo.")

    cota: float | None = None
    melhor: Solucao | None = None
    gerador: _GeradorSubciclos | None = None

    def encerrar(status: Status) -> Solucao | None | tuple[Solucao | None, Informacoes]:
        """Calcula os indicadores da resolução e preserva o retorno antigo."""
        if not retornar_info:
            return melhor
        gap = None
        if melhor is not None and cota is not None and melhor["custo"] > 0:
            gap = 100 * max(0.0, melhor["custo"] - cota) / melhor["custo"]
        info: Informacoes = {
            "status": status,
            "tempo": perf_counter() - inicio,
            "iteracoes_subciclo": 0 if gerador is None else gerador.cortes_adicionados,
            "gap_pct": gap,
            "cota_inferior": cota,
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
    E: list[Aresta] = []
    custo: dict[Aresta, float | int] = {}
    for idx_i in range(len(V)):
        for idx_j in range(idx_i + 1, len(V)):
            i, j = V[idx_i], V[idx_j]
            if G[i][j] > 0:
                aresta = (i, j)
                E.append(aresta)
                custo[aresta] = G[i][j]

    delta = {v: [] for v in V}
    for e in E:
        delta[e[0]].append(e)
        delta[e[1]].append(e)

    model = mip.Model(name="PRRCP", sense=mip.MINIMIZE, solver_name=mip.CBC)
    model.verbose = 1 if msg_solver else 0

    x = {e: model.add_var(name=f"x_{e[0]}_{e[1]}", var_type=mip.BINARY) for e in E}
    y = {i: model.add_var(name=f"y_{i}", var_type=mip.BINARY) for i in R}

    # (1) Objetivo
    model.objective = mip.minimize(mip.xsum(custo[e] * x[e] for e in E))

    # (2) Total de arestas = |T| + sum y_i
    model += mip.xsum(x[e] for e in E) == len(T) + mip.xsum(y[i] for i in R)

    # (3) Prêmio mínimo
    model += mip.xsum(premios[i] * y[i] for i in R) >= PRIZE

    # (4) Cobertura de W
    for w in W:
        model += mip.xsum(y[i] for i in R_w[w]) >= 1

    # (5) Grau em T
    for i in T:
        model += mip.xsum(x[e] for e in delta[i]) == 2

    # (6) Grau em R
    for i in R:
        model += mip.xsum(x[e] for e in delta[i]) == 2 * y[i]

    # (10) Acoplamento x_e <= y_v
    R_set = set(R)
    for i, j in E:
        if i in R_set:
            model += x[(i, j)] <= y[i]
        if j in R_set:
            model += x[(i, j)] <= y[j]

    gerador = _GeradorSubciclos(u, T, R, W, R_w, E, x, y)
    model.lazy_constrs_generator = gerador

    if tempo_limite is None:
        status_cbc = model.optimize()
    else:
        status_cbc = model.optimize(max_seconds=tempo_limite)

    provou_otimo = status_cbc == mip.OptimizationStatus.OPTIMAL
    inviavel = status_cbc == mip.OptimizationStatus.INFEASIBLE

    if inviavel:
        return encerrar("inviavel")

    if provou_otimo and model.objective_value is not None and isfinite(model.objective_value):
        cota = model.objective_value
    elif model.objective_bound is not None and isfinite(model.objective_bound):
        cota = model.objective_bound

    tem_solucao = status_cbc in (
        mip.OptimizationStatus.OPTIMAL,
        mip.OptimizationStatus.FEASIBLE,
    )
    if not tem_solucao:
        return encerrar("limite_tempo" if tempo_limite is not None else "inviavel")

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

    return encerrar("limite_tempo")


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