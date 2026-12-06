"""Confere o solver em instâncias em que o CBC antigo (com callback) errou.

Os custos esperados foram obtidos com outro solver (HiGHS) e a rota de cada um
foi aceita pelo verificador. Rode: python conferir_solver.py
"""

from gerador_instancia import gerar_instancia
from solver import resolver_prrcp
from verificador import verificar_solucao

# (N, prop_t, prop_r, prop_w, seed, custo ótimo esperado)
CASOS = [
    (100, 0.2, 0.5, 0.3, 1, 126),
    (100, 0.2, 0.5, 0.3, 5, 120),
    (200, 0.2, 0.3, 0.5, 1, 124),   # o CBC antigo não achou rota
    (200, 0.2, 0.3, 0.5, 3, 154),
    (200, 0.2, 0.5, 0.3, 5, 149),   # o CBC antigo não achou rota
    (200, 0.3, 0.5, 0.2, 2, 150),   # o CBC antigo não achou rota
    (200, 0.5, 0.3, 0.2, 1, 211),
]

falhas = 0
for n, t, r, w, seed, esperado in CASOS:
    dados = gerar_instancia(n, t, r, w, 0.7, alpha=0.4, k_cobertura=2, seed=seed)
    solucao, info = resolver_prrcp(dados, tempo_limite=300, retornar_info=True)
    veredito = verificar_solucao(dados, solucao)
    custo = veredito["custo_recalculado"] if veredito["viavel"] else None
    ok = info["status"] == "otimo" and custo == esperado
    falhas += not ok
    print(f"N={n} seed={seed}: custo={custo} esperado={esperado} "
          f"status={info['status']} cortes={info['iteracoes_subciclo']} "
          f"{'OK' if ok else '<<< FALHOU'}")
raise SystemExit(1 if falhas else 0)