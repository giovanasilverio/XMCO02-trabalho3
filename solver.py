from collections import deque
import json
import pulp


def carregar_instancia(caminho_arquivo: str) -> dict:
    with open(caminho_arquivo, "r", encoding="utf-8") as f:
        return json.load(f)


def componentes_conexos(vertices: list, arestas_ativas: list) -> list:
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


def ordenar_ciclo(raiz: int, arestas_ativas: list) -> list:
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


def resolver_prrcp(dados: dict, msg_solver: bool = False):
    T = dados["T"]
    R = dados["R"]
    W = dados["W"]
    V = T + R
    G = dados["G"]
    premios = dados["premios"]
    PRIZE = dados["PRIZE"]
    R_w = {int(w): cob for w, cob in dados["R_w"].items()}

    u = T[0]  # raiz em T[cite: 6]

    # Arestas apenas entre vértices de V com custo > 0[cite: 6, 8]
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

    # (1) Objetivo[cite: 7]
    prob += pulp.lpSum(custo[e] * x[e] for e in E)

    # (2) Total de arestas = |T| + sum y_i[cite: 7]
    prob += pulp.lpSum(x[e] for e in E) == len(T) + pulp.lpSum(y[i] for i in R)

    # (3) Prêmio mínimo[cite: 7]
    prob += pulp.lpSum(premios[i] * y[i] for i in R) >= PRIZE

    # (4) Cobertura de W[cite: 7]
    for w in W:
        prob += pulp.lpSum(y[i] for i in R_w[w]) >= 1

    # (5) Grau em T[cite: 7]
    for i in T:
        prob += pulp.lpSum(x[e] for e in delta[i]) == 2

    # (6) Grau em R[cite: 7]
    for i in R:
        prob += pulp.lpSum(x[e] for e in delta[i]) == 2 * y[i]

    # (10) Acoplamento x_e <= y_v[cite: 7]
    R_set = set(R)
    for i, j in E:
        if i in R_set:
            prob += x[(i, j)] <= y[i]
        if j in R_set:
            prob += x[(i, j)] <= y[j]

    # Loop para eliminar subciclos (7), (8) e (9)[cite: 7]
    solver = pulp.PULP_CBC_CMD(msg=msg_solver)
    T_set = set(T)

    while True:
        prob.solve(solver)
        if pulp.LpStatus[prob.status] != "Optimal":
            return None

        arestas_ativas = [e for e in E if pulp.value(x[e]) > 0.5]
        R_visitados = [i for i in R if pulp.value(y[i]) > 0.5]
        visitados = T + R_visitados

        comps = componentes_conexos(visitados, arestas_ativas)
        if len(comps) == 1:
            break

        for S in comps:
            if u in S:
                continue

            delta_S = [
                e for e in E if (e[0] in S) != (e[1] in S)
            ]

            if S & T_set:
                # (7)[cite: 7]
                prob += pulp.lpSum(x[e] for e in delta_S) >= 2
            elif S <= R_set:
                # (8) se S contém algum R_w completo[cite: 7]
                if any(set(R_w[w]) <= S for w in W):
                    prob += pulp.lpSum(x[e] for e in delta_S) >= 2
                else:
                    # (9)[cite: 7]
                    for t in S:
                        prob += pulp.lpSum(x[e] for e in delta_S) >= 2 * y[t]

    return {
        "custo": pulp.value(prob.objective),
        "premio": sum(premios[i] for i in R_visitados),
        "R_visitados": sorted(R_visitados),
        "rota": ordenar_ciclo(u, arestas_ativas),
    }


def solver(instancia):
    dados = carregar_instancia(instancia)
    return resolver_prrcp(dados)


if __name__ == "__main__":
    res = solver("instancia_teste.json")
    print("Custo:", res["custo"])
    print("Prêmio:", res["premio"])
    print("R visitados:", res["R_visitados"])
    print("Rota:", " -> ".join(map(str, res["rota"])))