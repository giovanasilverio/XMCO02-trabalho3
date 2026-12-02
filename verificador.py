"""Valida instâncias JSON e soluções do PRRCP em grafos esparsos."""

import argparse
import json
import math
from pathlib import Path
from typing import TypedDict


class Relatorio(TypedDict):
    """Resultado da verificação com os valores calculados a partir da rota."""

    viavel: bool
    erros: list[str]
    custo_recalculado: float
    premio_recalculado: int


def _lista_de_inteiros(valor: object) -> bool:
    """Reconhece listas JSON de inteiros, excluindo valores booleanos."""
    return isinstance(valor, list) and all(type(item) is int for item in valor)


def verificar_instancia(dados: dict) -> list[str]:
    """Retorna problemas de formato e de consistência da instância."""
    if not isinstance(dados, dict):
        return ["A instância deve ser um objeto JSON."]
    n = dados.get("N")
    if type(n) is not int or n <= 0:
        return ["N deve ser um inteiro positivo."]

    erros: list[str] = []
    vertices = set(range(n))
    grupos: dict[str, set[int]] = {}

    # Cada vértice pertence a exatamente um grupo e T fornece a raiz da rota.
    for nome in ("T", "R", "W"):
        lista = dados.get(nome)
        if not _lista_de_inteiros(lista):
            erros.append(f"{nome} deve ser uma lista de vértices inteiros.")
            continue
        grupo = set(lista)
        grupos[nome] = grupo & vertices
        if len(grupo) != len(lista):
            erros.append(f"{nome} contém vértices repetidos.")
        if grupo - vertices:
            erros.append(f"{nome} contém vértices fora de 0..{n - 1}.")
        if nome == "T" and not lista:
            erros.append("T deve conter ao menos o vértice raiz.")

    if len(grupos) == 3:
        t, r, w = (grupos[nome] for nome in ("T", "R", "W"))
        if (t & r) or (t & w) or (r & w):
            erros.append("T, R e W devem ser disjuntos.")
        if (t | r | w) != vertices:
            erros.append("T, R e W devem cobrir todos os vértices de 0 a N-1.")

    # Zero representa ausência de aresta. Custos válidos são inteiros positivos.
    g = dados.get("G")
    matriz_valida = (
        isinstance(g, list)
        and len(g) == n
        and all(_lista_de_inteiros(linha) and len(linha) == n for linha in g)
    )
    if not matriz_valida:
        erros.append("G deve ser uma matriz N × N de inteiros.")
    else:
        if any(custo < 0 for linha in g for custo in linha):
            erros.append("G contém custos negativos.")
        if any(g[i][i] != 0 for i in range(n)):
            erros.append("A diagonal de G deve ser zero.")
        if any(g[i][j] != g[j][i] for i in range(n) for j in range(i)):
            erros.append("G deve ser simétrica.")

    premios = dados.get("premios")
    if not _lista_de_inteiros(premios) or len(premios) != n:
        erros.append("premios deve ser uma lista de N inteiros.")
    elif "R" in grupos and any(premios[i] != 0 for i in vertices - grupos["R"]):
        erros.append("Os prêmios devem ser zero fora de R.")

    d = dados.get("D")
    distancia_valida = type(d) is int and d >= 0
    if not distancia_valida:
        erros.append("D deve ser um inteiro não negativo.")
    if type(dados.get("PRIZE")) is not int:
        erros.append("PRIZE deve ser um inteiro.")

    # As chaves do JSON precisam representar exatamente os vértices de W.
    # A comparação dos conjuntos detecta cobridores faltantes e indevidos.
    r_w = dados.get("R_w")
    if not isinstance(r_w, dict):
        erros.append("R_w deve ser um objeto JSON.")
    elif "W" in grupos:
        chaves_esperadas = {str(w) for w in grupos["W"]}
        for chave in r_w.keys() - chaves_esperadas:
            erros.append(f"Chave inválida em R_w: {chave!r}.")
        for w in sorted(grupos["W"]):
            chave = str(w)
            if chave not in r_w:
                erros.append(f"R_w não tem a chave {chave!r} para w={w}.")
                continue
            cobridores = r_w[chave]
            if not _lista_de_inteiros(cobridores):
                erros.append(f"R_w[{chave!r}] deve ser uma lista de inteiros.")
                continue
            conjunto = set(cobridores)
            if len(conjunto) != len(cobridores):
                erros.append(f"R_w[{chave!r}] contém cobridores repetidos.")
            if "R" in grupos:
                r = grupos["R"]
                if conjunto - r:
                    erros.append(f"R_w[{chave!r}] contém cobridores fora de R.")
                if matriz_valida and distancia_valida:
                    esperados = {i for i in r if 0 < g[i][w] <= d}
                    if conjunto != esperados:
                        erros.append(
                            f"R_w[{chave!r}] é inconsistente com G e D. "
                            f"Faltam {sorted(esperados - conjunto)}; "
                            f"sobram {sorted(conjunto - esperados)}."
                        )
    return erros


def verificar_solucao(
    dados: dict,
    sol: dict | None,
    tol: float = 1e-6,
    cobertura_geometrica: bool = False,
) -> Relatorio:
    """Confere a rota e os campos informados, acumulando erros independentes."""
    relatorio: Relatorio = {
        "viavel": False,
        "erros": [],
        "custo_recalculado": 0.0,
        "premio_recalculado": 0,
    }
    erros = relatorio["erros"]
    if sol is None:
        erros.append("solução ausente")
        return relatorio
    if not math.isfinite(tol) or tol < 0:
        erros.append("A tolerância de custo deve ser finita e não negativa.")
    erros.extend(verificar_instancia(dados))
    if erros:
        return relatorio
    if not isinstance(sol, dict):
        erros.append("A solução deve ser um objeto JSON.")
        return relatorio

    rota = sol.get("rota")
    if not _lista_de_inteiros(rota):
        erros.append("A rota deve ser uma lista de vértices inteiros.")
        return relatorio

    # Removemos a última posição apenas quando ela fecha o ciclo.
    fechada = bool(rota) and rota[0] == rota[-1]
    if len(rota) < 4:
        erros.append("A rota deve ter ao menos quatro posições, incluindo o retorno.")
    if not fechada:
        erros.append("A rota deve ser um ciclo fechado.")
    if not rota or rota[0] != dados["T"][0]:
        erros.append(f"A rota deve começar na raiz T[0]={dados['T'][0]}.")
    corpo = rota[:-1] if fechada else rota
    visitados = set(corpo)
    if len(visitados) != len(corpo):
        erros.append("O ciclo contém vértice repetido antes do retorno à raiz.")

    t, r = set(dados["T"]), set(dados["R"])
    if t - visitados:
        erros.append(f"Vértices obrigatórios ausentes da rota: {sorted(t - visitados)}.")
    if visitados - (t | r):
        erros.append(f"Vértices fora de T ∪ R na rota: {sorted(visitados - (t | r))}.")

    # Cada opcional contribui com seu prêmio uma única vez.
    opcionais = sorted(r & visitados)
    informados = sol.get("R_visitados")
    if not _lista_de_inteiros(informados):
        erros.append("R_visitados deve ser uma lista de inteiros.")
    elif informados != opcionais:
        erros.append(f"R_visitados deve coincidir com a lista ordenada {opcionais}.")
    premio = sum(dados["premios"][i] for i in opcionais)
    relatorio["premio_recalculado"] = premio
    if premio < dados["PRIZE"]:
        erros.append(f"Prêmio insuficiente: {premio}, mínimo {dados['PRIZE']}.")
    if type(sol.get("premio")) is not int or sol["premio"] != premio:
        erros.append(f"O campo premio deve ser o inteiro {premio}.")

    # A checagem geométrica é adicional à cobertura exigida pelo modelo.
    g, d, n = dados["G"], dados["D"], dados["N"]
    cobridores_por_w = {int(chave): lista for chave, lista in dados["R_w"].items()}
    visitados_validos = visitados & (t | r)
    for w in dados["W"]:
        if visitados.isdisjoint(cobridores_por_w[w]):
            erros.append(f"Vértice w={w} descoberto segundo R_w.")
        if cobertura_geometrica and not any(0 < g[i][w] <= d for i in visitados_validos):
            erros.append(f"Vértice w={w} descoberto pela regra geométrica.")

    # Somamos as entradas da matriz da rota informada, inclusive o retorno.
    # Se houver índice inválido, o custo não pode ser calculado e fica em 0.0.
    custo = 0
    indices_validos = all(0 <= i < n for i in rota)
    for a, b in zip(rota, rota[1:]):
        if not (0 <= a < n and 0 <= b < n):
            erros.append(f"A aresta ({a}, {b}) tem extremidade fora de 0..{n - 1}.")
            continue
        if g[a][b] <= 0:
            erros.append(f"Aresta inexistente na rota: ({a}, {b}).")
        custo += g[a][b]

    if indices_validos:
        relatorio["custo_recalculado"] = float(custo)
    informado = sol.get("custo")
    if type(informado) not in (int, float) or (
        isinstance(informado, float) and not math.isfinite(informado)
    ):
        erros.append("O campo custo deve ser um número finito.")
    elif indices_validos and abs(informado - custo) > tol:
        erros.append(f"Custo informado ({informado}) difere do recalculado ({custo}).")

    relatorio["viavel"] = not erros
    return relatorio


def _autoteste() -> None:
    """Exercita uma rota válida e falhas de viabilidade em seis vértices."""
    g = [[0] * 6 for _ in range(6)]
    for a, b, custo in (
        (0, 1, 4), (1, 2, 3), (2, 3, 2), (3, 0, 5),
        (0, 2, 4), (1, 4, 3), (2, 4, 3), (0, 4, 3),
        (0, 5, 2), (2, 5, 2),
    ):
        g[a][b] = g[b][a] = custo
    dados = {
        "N": 6, "T": [0, 1], "R": [2, 3, 4], "W": [5],
        "G": g, "D": 2, "premios": [0, 0, 3, 1, 4, 0],
        "PRIZE": 4, "R_w": {"5": [2]},
    }
    valida = {"rota": [0, 1, 2, 3, 0], "R_visitados": [2, 3], "premio": 4, "custo": 14}

    relatorio = verificar_solucao(dados, valida, cobertura_geometrica=True)
    if relatorio != {
        "viavel": True, "erros": [], "custo_recalculado": 14.0, "premio_recalculado": 4
    }:
        raise AssertionError(f"A solução válida foi rejeitada: {relatorio}")

    # Cada caso altera a rota e os campos derivados necessários para testar a falha.
    casos = (
        ({"rota": [0, 1, 2, 1, 2, 3, 0], "custo": 20}, "vértice repetido"),
        ({"rota": [0, 1, 3, 2, 0], "custo": 10}, "Aresta inexistente"),
        ({"rota": [0, 1, 2, 0], "R_visitados": [2], "premio": 3, "custo": 11},
         "Prêmio insuficiente"),
        ({"rota": [0, 1, 4, 0], "R_visitados": [4], "premio": 4, "custo": 10},
         "descoberto segundo R_w"),
        ({"rota": [0, 2, 3, 0], "custo": 11}, "Vértices obrigatórios ausentes"),
    )
    for alteracoes, mensagem in casos:
        resultado = verificar_solucao(dados, valida | alteracoes, cobertura_geometrica=True)
        if resultado["viavel"] or not any(mensagem in erro for erro in resultado["erros"]):
            raise AssertionError(f"Falha esperada: {mensagem}. Resultado: {resultado}.")

    # A raiz cobre w geometricamente, mas não é um cobridor admitido pelo modelo.
    sem_opcional_cobridor = verificar_solucao(
        dados, valida | casos[3][0], cobertura_geometrica=True
    )
    if sem_opcional_cobridor["erros"] != ["Vértice w=5 descoberto segundo R_w."]:
        raise AssertionError(f"Coberturas confundidas: {sem_opcional_cobridor}.")


def _main() -> int:
    """Lê os dois arquivos JSON, imprime o relatório e devolve o código de saída."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instancia", type=Path, help="Arquivo JSON da instância.")
    parser.add_argument("--solucao", type=Path, help="Arquivo JSON da solução.")
    parser.add_argument("--cobertura-geometrica", action="store_true",
                        help="Também verifica a cobertura por vértices de T ou R.")
    parser.add_argument("--autoteste", action="store_true", help="Executa os testes embutidos.")
    args = parser.parse_args()
    if args.autoteste:
        _autoteste()
        print("Autotestes concluídos com sucesso.")
        return 0
    if args.instancia is None or args.solucao is None:
        parser.error("informe --instancia e --solucao ou use --autoteste.")

    entradas = []
    for caminho in (args.instancia, args.solucao):
        try:
            with caminho.open(encoding="utf-8") as arquivo:
                entradas.append(json.load(arquivo))
        except (OSError, ValueError) as erro:
            print(f"Erro ao ler {caminho}: {erro}")
            return 1

    relatorio = verificar_solucao(*entradas, cobertura_geometrica=args.cobertura_geometrica)
    print("Solução viável." if relatorio["viavel"] else "Solução inviável.")
    print(f"Custo recalculado: {relatorio['custo_recalculado']}")
    print(f"Prêmio recalculado: {relatorio['premio_recalculado']}")
    for erro in relatorio["erros"]:
        print(f"- {erro}")
    return 0 if relatorio["viavel"] else 1


if __name__ == "__main__":
    raise SystemExit(_main())
