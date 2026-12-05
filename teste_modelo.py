"""Valida o modelo Python-MIP em duas instâncias com resposta conhecida."""

import unittest

from solver import resolver_prrcp
from verificador import verificar_solucao


def instancia(pontes: bool) -> dict:
    """Cria dois triângulos obrigatórios, com ou sem arestas entre eles."""
    g = [[0] * 6 for _ in range(6)]
    arestas = [(0, 1, 1), (1, 2, 1), (2, 0, 1), (3, 4, 1), (4, 5, 1), (5, 3, 1)]
    if pontes:
        arestas.extend([(0, 3, 8), (1, 4, 8)])
    for a, b, custo in arestas:
        g[a][b] = g[b][a] = custo
    return dict(N=6, T=list(range(6)), R=[], W=[], G=g, D=0,
                premios=[0] * 6, PRIZE=0, R_w={})


def montar(N: int, T: list[int], R: list[int], W: list[int], arestas: list[tuple[int, int, int]],
           premios: dict[int, int], prize: int, D: int) -> dict:
    """Monta uma instância pequena e deriva R_w de G e D, como o gerador faz."""
    g = [[0] * N for _ in range(N)]
    for a, b, custo in arestas:
        g[a][b] = g[b][a] = custo
    p = [0] * N
    for i, valor in premios.items():
        p[i] = valor
    r_w = {str(w): [i for i in R if 0 < g[i][w] <= D] for w in W}
    return dict(N=N, T=T, R=R, W=W, G=g, D=D, premios=p, PRIZE=prize, R_w=r_w)


def instancia_premio() -> dict:
    """Caso A: o prêmio mínimo obriga a visitar o opcional 2.

    Ciclos viáveis a partir da raiz 0, com custo e prêmio:
      0-1-3-0      custo 3, prêmio 3 (inviável: 3 < PRIZE = 4)
      0-1-2-0      custo 5, prêmio 5 (ótimo)
      0-2-1-3-0    custo 6, prêmio 8
      0-1-2-3-0    custo 9, prêmio 8
    Sem a restrição de prêmio, o ótimo seria 3.
    """
    return montar(4, [0, 1], [2, 3], [],
                  [(0, 1, 1), (1, 2, 2), (2, 0, 2), (1, 3, 1), (3, 0, 1), (2, 3, 5)],
                  {2: 5, 3: 3}, prize=4, D=0)


def instancia_cobertura() -> dict:
    """Caso B: o vértice 5 de W só é coberto pelos opcionais 3 e 4 (D = 2).

    O triângulo 0-1-2 custa 3, mas não cobre 5 (a aresta 2-5 custa 5 > D).
      0-1-4-0      custo 6 (ótimo, cobre 5 por 4)
      0-1-3-0      custo 9
      0-1-3-4-0    custo 9
    Sem a restrição de cobertura, o ótimo seria 3.
    """
    return montar(6, [0, 1], [2, 3, 4], [5],
                  [(0, 1, 1), (1, 2, 1), (2, 0, 1), (1, 3, 4), (3, 0, 4), (1, 4, 2),
                   (4, 0, 3), (3, 4, 1), (3, 5, 2), (4, 5, 2), (2, 5, 5)],
                  {2: 1, 3: 1, 4: 1}, prize=0, D=2)


def instancia_subciclo_opcional() -> dict:
    """Caso C: um triângulo de opcionais barato e desconexo da raiz.

    T = {0, 1, 2} forma um triângulo de custo 6. R = {3, 4, 5} forma outro de
    custo 3, com prêmio 10 cada, PRIZE = 20, e só o opcional 5 cobre o vértice 6.
    Sem eliminação de subciclos, o modelo escolheria os dois triângulos
    separados, com custo 9. O único ciclo viável passa pelos seis vértices:
      0-1-2-4-5-3-0   custo 2 + 2 + 5 + 1 + 1 + 5 = 16 (ótimo)
    Os ciclos que omitem o opcional 5 deixam o vértice 6 descoberto.
    """
    return montar(7, [0, 1, 2], [3, 4, 5], [6],
                  [(0, 1, 2), (1, 2, 2), (2, 0, 2), (3, 4, 1), (4, 5, 1), (5, 3, 1),
                   (0, 3, 5), (2, 4, 5), (5, 6, 1)],
                  {3: 10, 4: 10, 5: 10}, prize=20, D=1)


class TesteModelo(unittest.TestCase):
    """Confere custo ótimo, conectividade e tratamento da inviabilidade."""

    def test_corta_subciclos(self) -> None:
        dados = instancia(pontes=True)
        solucao, info = resolver_prrcp(dados, retornar_info=True)
        veredito = verificar_solucao(dados, solucao)
        self.assertTrue(veredito["viavel"], veredito["erros"])
        self.assertEqual(info["status"], "otimo")
        # As duas pontes são indispensáveis. Com elas entram quatro arestas unitárias.
        self.assertEqual(veredito["custo_recalculado"], 20)
        self.assertGreater(info["iteracoes_subciclo"], 0)

    def test_instancia_inviavel(self) -> None:
        solucao, info = resolver_prrcp(instancia(pontes=False), retornar_info=True)
        self.assertIsNone(solucao)
        self.assertEqual(info["status"], "inviavel")


    def _conferir_otimo(self, dados: dict, custo: int, visitados: list[int]) -> None:
        """Resolve a instância e compara custo e opcionais com o ótimo manual."""
        solucao, info = resolver_prrcp(dados, retornar_info=True)
        self.assertEqual(info["status"], "otimo")
        veredito = verificar_solucao(dados, solucao)
        self.assertTrue(veredito["viavel"], veredito["erros"])
        self.assertEqual(veredito["custo_recalculado"], custo)
        self.assertEqual(solucao["R_visitados"], visitados)

    def test_premio_minimo_forca_opcional(self) -> None:
        self._conferir_otimo(instancia_premio(), custo=5, visitados=[2])

    def test_cobertura_forca_opcional(self) -> None:
        self._conferir_otimo(instancia_cobertura(), custo=6, visitados=[4])

    def test_subciclo_formado_so_por_opcionais(self) -> None:
        self._conferir_otimo(instancia_subciclo_opcional(), custo=16, visitados=[3, 4, 5])


if __name__ == "__main__":
    unittest.main()