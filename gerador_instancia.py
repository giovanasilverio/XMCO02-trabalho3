import random
import json
import math
import os


# ============================================================
# 1. CONFIGURAÇÕES GLOBAIS DA INSTÂNCIA
# ============================================================

# Tamanho total
N = 30

# Proporção dos tipos de vértices
PROP_T = 0.20
PROP_R = 0.50
PROP_W = 0.30

# Esparsidade do grafo:
ESPARSIDADE = 0.70

# Custos das arestas
CUSTO_MIN = 1
CUSTO_MAX = 30

# Prêmios dos vértices opcionais
PREMIO_MIN = 10
PREMIO_MAX = 100

# Fração do prêmio total que precisa ser coletada
# PRIZE = ceil(ALPHA * soma dos prêmios de R)
ALPHA = 0.40

# Quantidade mínima de vértices opcionais que devem conseguir cobrir cada vértice de W
# Calcula D para garantir pelo menos K_COBERTURA possíveis cobridores para cada W.
K_COBERTURA = 2

# Semente aleatória
SEED = 1

# Arquivo de saída
ARQUIVO_SAIDA = "instancia_teste.json"


# ============================================================
# 2. GERAÇÃO DOS CONJUNTOS T, R E W
# ============================================================

def gerar_conjuntos():
    if abs(PROP_T + PROP_R + PROP_W - 1.0) > 1e-9:
        raise ValueError("As proporções de T, R e W devem somar 1.")

    n_t = round(N * PROP_T)
    n_r = round(N * PROP_R)

    if n_t < 3:
        raise ValueError("Utilize pelo menos 3 vértices obrigatórios.")

    if n_r < K_COBERTURA:
        raise ValueError("R precisa ter pelo menos K_COBERTURA vértices.")

    T = list(range(0, n_t))
    R = list(range(n_t, n_t + n_r))
    W = list(range(n_t + n_r, N))

    return T, R, W


# ============================================================
# 3. GERAÇÃO DOS PRÊMIOS E DO PRIZE
# ============================================================

def gerar_premios(R):
    premios = [0] * N

    for i in R:
        premios[i] = random.randint(PREMIO_MIN, PREMIO_MAX)

    soma_premios = sum(premios[i] for i in R)

    PRIZE = math.ceil(ALPHA * soma_premios)

    if not 0 < PRIZE <= soma_premios:
        raise ValueError("PRIZE precisa ser positivo e não superar a soma dos prêmios.")

    return premios, PRIZE


# ============================================================
# 4. FUNÇÕES AUXILIARES PARA O GRAFO
# ============================================================

def adicionar_aresta(G, i, j, custo=None):
    if i == j or G[i][j] != 0:
        return

    if custo is None:
        custo = random.randint(CUSTO_MIN, CUSTO_MAX)

    G[i][j] = custo
    G[j][i] = custo


def gerar_ciclo_viavel(G, T, R, premios, PRIZE):
    """
    Cria um ciclo que passa por todos os vértices de T
    e por vértices suficientes de R para alcançar PRIZE.

    Isso garante uma solução viável inicial, desde que
    a regra de cobertura também seja satisfeita.
    """

    opcionais = sorted(
        R,
        key=lambda i: premios[i],
        reverse=True
    )

    escolhidos = []
    premio_acumulado = 0

    for i in opcionais:
        if premio_acumulado >= PRIZE:
            break

        escolhidos.append(i)
        premio_acumulado += premios[i]

    if premio_acumulado < PRIZE:
        raise ValueError("Não foi possível atingir PRIZE.")

    ciclo = T + escolhidos
    random.shuffle(ciclo)

    for i in range(len(ciclo)):
        u = ciclo[i]
        v = ciclo[(i + 1) % len(ciclo)]
        adicionar_aresta(G, u, v)

    return escolhidos


# ============================================================
# 5. CONECTIVIDADE DO GRAFO
# ============================================================

def garantir_conectividade(G):
    """
    Cria uma cadeia passando por todos os vértices.
    Isso garante que o grafo completo seja conectado.
    """

    vertices = list(range(N))
    random.shuffle(vertices)

    for i in range(len(vertices) - 1):
        u = vertices[i]
        v = vertices[i + 1]
        adicionar_aresta(G, u, v)


# ============================================================
# 6. ADICIONAR ARESTAS ALEATÓRIAS
# ============================================================

def adicionar_arestas_aleatorias(G):
    """
    ESPARSIDADE controla a probabilidade de adicionar
    cada aresta possível.

    As arestas já existentes não são modificadas.
    """

    probabilidade = 1.0 - ESPARSIDADE

    for i in range(N):
        for j in range(i + 1, N):
            if G[i][j] == 0:
                if random.random() < probabilidade:
                    adicionar_aresta(G, i, j)


# ============================================================
# 7. GERAR D E R_w
# ============================================================

def gerar_D_e_Rw(G, R, W):
    """
    Calcula D e R_w considerando somente arestas diretas
    entre vértices de R e vértices de W.

    R_w[w] = {i em R: 0 < G[i][w] <= D}
    """

    # Garante que cada W tenha pelo menos K arestas diretas com vértices opcionais.
    for w in W:
        vizinhos = [
            i for i in R
            if G[i][w] > 0
        ]

        while len(vizinhos) < K_COBERTURA:

            candidatos = [
                i for i in R
                if G[i][w] == 0
            ]

            if not candidatos:
                raise ValueError(
                    f"Não foi possível garantir cobertura para W={w}"
                )

            i = random.choice(candidatos)

            adicionar_aresta(G, i, w)

            vizinhos.append(i)

    distancias_k = []

    for w in W:

        custos = sorted(
            G[i][w]
            for i in R
            if G[i][w] > 0
        )

        distancias_k.append(
            custos[K_COBERTURA - 1]
        )

    D = math.ceil(max(distancias_k))

    # Monta R_w usando somente arestas diretas
    R_w = {}

    for w in W:

        cobridores = [
            i for i in R
            if 0 < G[i][w] <= D
        ]

        R_w[str(w)] = cobridores

        if len(cobridores) < K_COBERTURA:
            raise ValueError(
                f"W={w} possui apenas {len(cobridores)} "
                f"cobridores para D={D}. "
                "Aumente D ou altere os parâmetros."
            )

    return D, R_w


# ============================================================
# 8. GERAR E SALVAR
# ============================================================

def salvar_json(instancia, arquivo_saida):
    linhas = []

    linhas.append("{")

    chaves = list(instancia.keys())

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
            texto = json.dumps(valor, ensure_ascii=False, indent=4)
            partes = texto.splitlines()

            linhas.append(prefixo + partes[0])

            for parte in partes[1:]:
                linhas.append("    " + parte)

        if indice < len(chaves) - 1:
            linhas[-1] += ","

    linhas.append("}")

    # Cria a pasta somente se houver uma no caminho
    pasta = os.path.dirname(arquivo_saida)

    if pasta:
        os.makedirs(pasta, exist_ok=True)

    # Cria o arquivo caso não exista
    with open(arquivo_saida, "w", encoding="utf-8") as arquivo:
        arquivo.write("\n".join(linhas))


def gerar_instancia():
    random.seed(SEED)

    # Conjuntos
    T, R, W = gerar_conjuntos()

    # Prêmios
    premios, PRIZE = gerar_premios(R)

    # Matriz de adjacência
    G = [[0 for _ in range(N)] for _ in range(N)]

    # Cria um ciclo viável para a rota
    escolhidos = gerar_ciclo_viavel(
        G, T, R, premios, PRIZE
    )

    # Garante conectividade do grafo completo
    garantir_conectividade(G)

    # Adiciona arestas conforme a esparsidade
    adicionar_arestas_aleatorias(G)

    D, R_w = gerar_D_e_Rw(G, R, W)

    # Verifica cobertura
    sem_cobertura = [
        w for w in W
        if len(R_w[str(w)]) < K_COBERTURA
    ]

    # Monta o JSON
    instancia = {
        "N": N,
        "T": T,
        "R": R,
        "W": W,
        "G": G,
        "D": D,
        "premios": premios,
        "PRIZE": PRIZE,
        "R_w": R_w,
        "config": {
            "N": N,
            "PROP_T": PROP_T,
            "PROP_R": PROP_R,
            "PROP_W": PROP_W,
            "ESPARSIDADE": ESPARSIDADE,
            "CUSTO_MIN": CUSTO_MIN,
            "CUSTO_MAX": CUSTO_MAX,
            "PREMIO_MIN": PREMIO_MIN,
            "PREMIO_MAX": PREMIO_MAX,
            "ALPHA": ALPHA,
            "K_COBERTURA": K_COBERTURA,
            "SEED": SEED
        }
    }

    # Salva arquivo
    salvar_json(instancia, ARQUIVO_SAIDA)

    # Informações da instância
    quantidade_arestas = sum(
        1 for i in range(N)
        for j in range(i + 1, N)
        if G[i][j] > 0
    )

    quantidade_maxima = N * (N - 1) // 2
    densidade_real = quantidade_arestas / quantidade_maxima

    print("\n===== INSTÂNCIA GERADA =====")
    print(f"Arquivo: {ARQUIVO_SAIDA}")
    print(f"N: {N}")
    print(f"|T|: {len(T)}")
    print(f"|R|: {len(R)}")
    print(f"|W|: {len(W)}")
    print(f"Arestas: {quantidade_arestas}")
    print(f"Densidade real: {densidade_real:.2%}")
    print(f"Esparsidade real: {1 - densidade_real:.2%}")
    print(f"D: {D}")
    print(f"PRIZE: {PRIZE}")
    print(f"Prêmio total de R: {sum(premios[i] for i in R)}")
    print(f"Vértices opcionais usados no ciclo viável: {escolhidos}")

    print("\nCobertura:")
    for w in W:
        print(f"R_{w}: {R_w[str(w)]}")

    if sem_cobertura:
        print("\nATENÇÃO: alguns W não possuem K cobridores:")
        print(sem_cobertura)
    else:
        print("\nTodos os vértices W possuem pelo menos K cobridores.")

    print("\nInstância salva com sucesso!")


# ============================================================
# 10. EXECUÇÃO
# ============================================================

if __name__ == "__main__":
    gerar_instancia()

    N = 200
    PROP_T = 0.20
    PROP_R = 0.50
    PROP_W = 0.30
    ESPARSIDADE = 0.70
    CUSTO_MIN = 1
    CUSTO_MAX = 30
    PREMIO_MIN = 10
    PREMIO_MAX = 100
    ALPHA = 0.40
    K_COBERTURA = 2
    SEED = 1

    #Experimento1
    cont = 1
    for n in [50, 100, 150, 200, 250, 300, 350, 400, 450, 500]:
        N = n
        ARQUIVO_SAIDA = f"instancias/Experimento1/instancia{cont}.json"
        cont += 1
        gerar_instancia()
    N = 200

    #Experimento2
    cont = 1
    for e in [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        ESPARSIDADE = e
        ARQUIVO_SAIDA = f"instancias/Experimento2/instancia{cont}.json"
        cont += 1
        gerar_instancia()
    ESPARSIDADE = 0.70

    #Experimento3
    cont = 1
    for a in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]:
        ALPHA = a
        ARQUIVO_SAIDA = f"instancias/Experimento3/instancia{cont}.json"
        cont += 1
        gerar_instancia()
    ALPHA = 0.40

    #Experimento4
    cont = 1
    for t in [0.20, 0.30, 0.50]:
        for r in [0.20, 0.30, 0.50]:
            for w in [0.20, 0.30, 0.50]:
                if t == r or t == w or r == w:
                    continue
                PROP_T = t
                PROP_R = r
                PROP_W = w
                ARQUIVO_SAIDA = f"instancias/Experimento4/instancia{cont}.json"
                cont += 1
                gerar_instancia()