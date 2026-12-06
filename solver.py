"""Modelo inteiro do PRRCP com eliminação de subciclos por cortes adicionados em laço.

A estratégia padrão resolve o modelo com o CBC, procura subciclos na solução inteira,
adiciona os cortes violados como restrições comuns e resolve de novo, até a solução ser
um único ciclo. A estratégia "callback" (lazy constraints via ConstrsGenerator) fica
disponível para comparação, mas deu "ótimos" inválidos nos experimentos.
"""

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
Estrategia = Literal["iterativo", "callback"]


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


def _adicionar_cortes_subciclo(
    model: mip.Model, comps: list[set[int]], u: int, T_set: set[int],
    R_w: dict[int, set[int]], E: list[Aresta], x: dict[Aresta, mip.Var],
    y: dict[int, mip.Var],
) -> int:
    """Adiciona como restrições comuns os cortes (7), (8) e (9) violados pelos componentes."""
    adicionados = 0
    for S in comps:
        if u in S:
            continue
        corte = mip.xsum(x[e] for e in E if (e[0] in S) != (e[1] in S))
        if S & T_set or any(cobridores <= S for cobridores in R_w.values()):
            # (7) e (8): o ciclo precisa entrar e sair de S.
            model += corte >= 2
            adicionados += 1
        else:
            # (9): o corte vale se algum vértice de S for visitado.
            for v in S:
                model += corte >= 2 * y[v]
                adicionados += 1
    return adicionados


@overload
def resolver_prrcp(
    dados: dict, msg_solver: bool = False, tempo_limite: float | None = None,
    retornar_info: Literal[False] = False, *, estrategia: Estrategia = "iterativo",
) -> Solucao | None: ...


@overload
def resolver_prrcp(
    dados: dict, msg_solver: bool, tempo_limite: float | None, retornar_info: bool,
    *, estrategia: Estrategia = "iterativo",
) -> Solucao | None | tuple[Solucao | None, Informacoes]: ...


@overload
def resolver_prrcp(
    dados: dict, msg_solver: bool = False, tempo_limite: float | None = None,
    *, retornar_info: Literal[True], estrategia: Estrategia = "iterativo",
) -> tuple[Solucao | None, Informacoes]: ...


def resolver_prrcp(
    dados: dict, msg_solver: bool = False, tempo_limite: float | None = None,
    retornar_info: bool = False, *, estrategia: Estrategia = "iterativo",
) -> Solucao | None | tuple[Solucao | None, Informacoes]:
    """Resolve o PRRCP com o CBC e eliminação de subciclos por cortes.

    Com estrategia="iterativo", cada rodada resolve o modelo atual até o fim, procura
    subciclos na solução inteira e adiciona os cortes violados. Os cortes são válidos
    para o PRRCP, então o valor ótimo de cada rodada é uma cota inferior do problema.
    O ótimo só é declarado quando a solução de uma rodada é um único ciclo.
    """
    inicio = perf_counter()
    if tempo_limite is not None and (not isfinite(tempo_limite) or tempo_limite < 0):
        raise ValueError("tempo_limite deve ser finito e não negativo.")
    if estrategia not in ("iterativo", "callback"):
        raise ValueError("estrategia deve ser 'iterativo' ou 'callback'.")

    cota: float | None = None
    melhor: Solucao | None = None
    gerador: _GeradorSubciclos | None = None
    cortes = 0

    def encerrar(status: Status) -> Solucao | None | tuple[Solucao | None, Informacoes]:
        """Calcula os indicadores da resolução e preserva o retorno antigo."""
        if not retornar_info:
            return melhor
        gap = None
        if melhor is not None and cota is not None and melhor["custo"] > 0:
            gap = 100 * max(0.0, melhor["custo"] - cota) / melhor["custo"]
        total = cortes + (0 if gerador is None else gerador.cortes_adicionados)
        info: Informacoes = {
            "status": status,
            "tempo": perf_counter() - inicio,
            "iteracoes_subciclo": total,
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
    T_set = set(T)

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

    if estrategia == "callback":
        gerador = _GeradorSubciclos(u, T, R, W, R_w, E, x, y)
        model.lazy_constrs_generator = gerador

    def resolver_modelo() -> mip.OptimizationStatus:
        """Chama o CBC com o tempo que resta do orçamento."""
        if tempo_limite is None:
            return model.optimize()
        restante = tempo_limite - (perf_counter() - inicio)
        return model.optimize(max_seconds=max(restante, 1e-3))

    def atualizar_cota(status_cbc: mip.OptimizationStatus) -> None:
        """Guarda a melhor cota inferior válida. Cada rodada relaxa o PRRCP."""
        nonlocal cota
        if status_cbc == mip.OptimizationStatus.OPTIMAL:
            valor = model.objective_value
        else:
            valor = model.objective_bound
        if valor is not None and isfinite(valor):
            cota = valor if cota is None else max(cota, valor)

    while True:
        if tempo_limite is not None and perf_counter() - inicio >= tempo_limite:
            return encerrar("limite_tempo")
        status_cbc = resolver_modelo()
        if status_cbc == mip.OptimizationStatus.INFEASIBLE:
            return encerrar("inviavel")
        provou_otimo = status_cbc == mip.OptimizationStatus.OPTIMAL
        atualizar_cota(status_cbc)

        if status_cbc == mip.OptimizationStatus.NO_SOLUTION_FOUND:
            return encerrar("limite_tempo")
        if status_cbc not in (mip.OptimizationStatus.OPTIMAL, mip.OptimizationStatus.FEASIBLE):
            raise RuntimeError(f"Status inesperado do CBC: {status_cbc}.")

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

        # A solução tem subciclos. Com o callback, o CBC já recebeu os cortes.
        if estrategia == "callback" or not provou_otimo:
            return encerrar("limite_tempo")
        novos = _adicionar_cortes_subciclo(model, comps, u, T_set, R_w, E, x, y)
        if novos == 0:
            raise RuntimeError("Subciclo detectado, mas nenhum corte foi gerado.")
        cortes += novos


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