"""Executa e resume a comparação entre o modelo inteiro e as heurísticas."""

import argparse
import csv
import json
from dataclasses import dataclass
from itertools import permutations
from math import isfinite
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, TypedDict

from gerador_instancia import gerar_instancia
from heuristica import grasp
from solver import resolver_prrcp
from verificador import verificar_instancia, verificar_solucao


class Familia(TypedDict):
    """Parâmetros do gerador associados a um nome de família."""

    nome: str
    N: int
    PROP_T: float
    PROP_R: float
    PROP_W: float
    ESPARSIDADE: float
    ALPHA: float
    K_COBERTURA: int


CONFIG = {
    "SEEDS": tuple(range(1, 6)),
    "TEMPO_LIMITE_EXATO": 600.0,
    "TEMPO_LIMITE_HEURISTICA": 60.0,
    "ITERACOES_GRASP": 50,
    "ALPHA_RCL": 0.3,
    "PASTA_INSTANCIAS": Path("instancias"),
    "PASTA_RESULTADOS": Path("resultados_mip_grasp"),
}

FAMILIAS: list[Familia] = [
    {
        "nome": str(n) if n != 200 else f"200_{t:.0%}_{r:.0%}_{w:.0%}".replace("%", ""),
        "N": n, "PROP_T": t, "PROP_R": r, "PROP_W": w,
        "ESPARSIDADE": 0.70, "ALPHA": 0.40, "K_COBERTURA": 2,
    }
    for n in (20, 30, 50, 100, 200)
    for t, r, w in (permutations((0.2, 0.3, 0.5)) if n == 200 else ((0.2, 0.5, 0.3),))
]

# A cota e a mensagem de erro também precisam sobreviver à retomada do CSV.
COLUNAS = (
    "familia", "N", "T", "R", "W", "esparsidade", "seed", "metodo", "status",
    "custo", "premio", "tempo_s", "gap_vs_exato_pct", "gap_solver_pct",
    "viavel", "n_arestas", "densidade", "ref", "cota_inferior", "cortes_subciclo", "erro",
)
PARAMETROS = {
    "N": "N", "PROP_T": "prop_t", "PROP_R": "prop_r", "PROP_W": "prop_w",
    "ESPARSIDADE": "esparsidade", "ALPHA": "alpha", "K_COBERTURA": "k_cobertura",
}

Linha = dict[str, Any]
Chave = tuple[str, int, str]
Rotina = Callable[[], tuple[dict | None, dict]]


@dataclass(frozen=True)
class Opcoes:
    """Orçamentos, métodos e diretórios de uma bateria."""

    pasta_instancias: Path = CONFIG["PASTA_INSTANCIAS"]
    pasta_resultados: Path = CONFIG["PASTA_RESULTADOS"]
    tempo_exato: float = CONFIG["TEMPO_LIMITE_EXATO"]
    tempo_heuristica: float = CONFIG["TEMPO_LIMITE_HEURISTICA"]
    iteracoes_grasp: int = CONFIG["ITERACOES_GRASP"]
    alpha_rcl: float = CONFIG["ALPHA_RCL"]


def _carregar_ou_gerar(familia: Familia, seed: int, pasta: Path) -> dict:
    """Reutiliza um JSON existente ou gera e publica um novo arquivo."""
    nome = familia["nome"]
    if not nome or nome in {".", ".."} or "/" in nome or "\\" in nome:
        raise ValueError(f"Nome de família inválido: {nome!r}.")
    caminho = pasta / nome / f"seed_{seed}.json"
    if caminho.exists():
        dados = json.loads(caminho.read_text(encoding="utf-8"))
    else:
        parametros = {parametro: familia[campo] for campo, parametro in PARAMETROS.items()}
        caminho.parent.mkdir(parents=True, exist_ok=True)
        temporario = caminho.with_suffix(".tmp")
        dados = gerar_instancia(**parametros, seed=seed, arquivo_saida=temporario)
        temporario.replace(caminho)

    erros = verificar_instancia(dados)
    if erros:
        raise ValueError("Instância inválida. " + " ".join(erros))
    if dados["N"] != familia["N"]:
        raise ValueError(f"O N em {caminho} difere do N da família.")
    return dados


def _base(familia: Familia, seed: int, dados: dict | None) -> Linha:
    """Reúne os metadados reais da instância para todas as linhas do caso."""
    linha = {
        "familia": familia["nome"], "N": familia["N"], "seed": seed,
        "esparsidade": familia["ESPARSIDADE"],
    }
    if dados is not None:
        n, g = dados["N"], dados["G"]
        arestas = sum(g[i][j] > 0 for i in range(n) for j in range(i + 1, n))
        linha.update(
            T=len(dados["T"]), R=len(dados["R"]), W=len(dados["W"]),
            n_arestas=arestas, densidade=arestas / (n * (n - 1) // 2),
            esparsidade=dados.get("config", {}).get("ESPARSIDADE", familia["ESPARSIDADE"]),
        )
    return linha


def _adaptar_heuristica(solucao: dict | None) -> tuple[dict | None, dict]:
    """Padroniza os estados da heurística antes da verificação."""
    return solucao, {"status": "sem_solucao" if solucao is None else "viavel"}


def _rodinas(dados: dict, seed: int, opcoes: Opcoes) -> dict[str, Rotina]:
    """Cria chamadas que serão cronometradas individualmente."""
    return {
        "exato": lambda: resolver_prrcp(
            dados, tempo_limite=opcoes.tempo_exato, retornar_info=True,
        ),
        "grasp": lambda: _adaptar_heuristica(grasp(
            dados, iteracoes=opcoes.iteracoes_grasp, alpha_rcl=opcoes.alpha_rcl,
            seed=seed, tempo_limite=opcoes.tempo_heuristica,
        )),
    }


def _executar(dados: dict, metodo: str, rotina: Rotina) -> Linha:
    """Cronometra a chamada e valida a solução antes de registrar seu custo."""
    inicio = perf_counter()
    tempo = None
    try:
        solucao, info = rotina()
        tempo = perf_counter() - inicio
        veredito = verificar_solucao(dados, solucao)
        linha: Linha = {"tempo_s": tempo, "status": info["status"], "viavel": veredito["viavel"]}
        if metodo == "exato":
            linha["cota_inferior"] = info["cota_inferior"]
            # No solver Python-MIP, o campo conta cortes adicionados pelo callback.
            linha["cortes_subciclo"] = info["iteracoes_subciclo"]
        if veredito["viavel"]:
            linha.update(custo=veredito["custo_recalculado"], premio=veredito["premio_recalculado"])
            if metodo == "exato":
                linha["gap_solver_pct"] = info["gap_pct"]
        elif solucao is not None or info["status"] == "otimo":
            linha["erro"] = " ".join(veredito["erros"])
            if metodo != "exato":
                linha["status"] = "solucao_invalida"
        return linha
    except Exception as erro:
        # Uma falha de um método não impede medir os outros na mesma instância.
        if tempo is None:
            tempo = perf_counter() - inicio
        return {"status": "erro", "viavel": False, "tempo_s": tempo,
                "erro": f"{type(erro).__name__}: {erro}"}


def _marcar_gap(heuristica: Linha, exato: Linha) -> None:
    """Calcula a diferença relativa apenas entre soluções verificadas."""
    if not heuristica["viavel"]:
        return
    if str(exato.get("viavel")).lower() != "true":
        heuristica["ref"] = "exato sem solução"
        return
    custo_exato = float(exato["custo"])
    heuristica["ref"] = "otimo" if exato["status"] == "otimo" else "melhor_conhecida"
    heuristica["gap_solver_pct"] = exato.get("gap_solver_pct")
    if custo_exato != 0:
        heuristica["gap_vs_exato_pct"] = 100 * (heuristica["custo"] - custo_exato) / custo_exato
    # Uma rota viável não pode custar menos que o ótimo comprovado.
    if heuristica["ref"] == "otimo" and heuristica["custo"] < custo_exato - 1e-6:
        heuristica["erro"] = (
            f"Inconsistência: custo {heuristica['custo']} abaixo do ótimo comprovado "
            f"{custo_exato}."
        )
        print(f"AVISO: {heuristica['erro']}", flush=True)


def _ler_historico(caminho: Path) -> dict[Chave, Linha]:
    """Indexa o CSV por família, semente e método para retomar a execução."""
    if not caminho.exists() or caminho.stat().st_size == 0:
        return {}
    with caminho.open(encoding="utf-8", newline="") as arquivo:
        leitor = csv.DictReader(arquivo)
        if tuple(leitor.fieldnames or ()) != COLUNAS:
            raise ValueError(f"Cabeçalho incompatível em {caminho}. Use outra pasta de resultados.")
        return {
            (linha["familia"], int(linha["seed"]), linha["metodo"]): linha
            for linha in leitor
        }


def rodar_experimentos(
    familias: list[Familia], seeds: tuple[int, ...], opcoes: Opcoes = Opcoes(),
) -> Path:
    """Executa os métodos pendentes e grava cada resultado assim que fica pronto."""
    nomes = [familia["nome"] for familia in familias]
    if len(set(nomes)) != len(nomes):
        raise ValueError("Cada família precisa ter um nome único.")
    metodos = ("exato", "grasp")
    if any(not isfinite(t) or t < 0 for t in (opcoes.tempo_exato, opcoes.tempo_heuristica)):
        raise ValueError("Os limites de tempo devem ser finitos e não negativos.")
    if opcoes.iteracoes_grasp < 0 or not 0 <= opcoes.alpha_rcl <= 1:
        raise ValueError("Use iterações não negativas e alpha_rcl entre 0 e 1.")

    opcoes.pasta_resultados.mkdir(parents=True, exist_ok=True)
    caminho = opcoes.pasta_resultados / "resultados.csv"
    historico = _ler_historico(caminho)
    with caminho.open("a", encoding="utf-8", newline="") as arquivo:
        escritor = csv.DictWriter(arquivo, fieldnames=COLUNAS)
        if arquivo.tell() == 0:
            escritor.writeheader()
            arquivo.flush()

        for familia in familias:
            nome = familia["nome"]
            for seed in seeds:
                pendentes = [m for m in metodos if (nome, seed, m) not in historico]
                if not pendentes:
                    continue
                falha = ""
                dados = None
                try:
                    dados = _carregar_ou_gerar(familia, seed, opcoes.pasta_instancias)
                    base = _base(familia, seed, dados)
                    rotinas = _rodinas(dados, seed, opcoes)
                except Exception as erro:
                    falha = f"{type(erro).__name__}: {erro}"
                    base = _base(familia, seed, None)
                for metodo in pendentes:
                    if falha:
                        resultado = {"status": "erro", "viavel": False, "erro": falha}
                    else:
                        resultado = _executar(dados, metodo, rotinas[metodo])
                    chave = (nome, seed, metodo)
                    if metodo != "exato":
                        _marcar_gap(resultado, historico[nome, seed, "exato"])
                    linha = {**base, "metodo": metodo, **resultado}
                    escritor.writerow(linha)
                    arquivo.flush()
                    historico[chave] = linha
                    print(f"{nome} | seed {seed} | {metodo} | {linha['status']}", flush=True)
    return caminho


def _formatar_media(media: float, desvio: float, casas: int = 2) -> str:
    """Formata uma média e seu desvio amostral para a tabela LaTeX."""
    if not isfinite(media):
        return "--"
    if not isfinite(desvio):
        return f"{media:.{casas}f}"
    return f"{media:.{casas}f} $\\pm$ {desvio:.{casas}f}"


def _salvar_latex(resumo: Any, caminho: Path) -> None:
    """Gera uma tabela booktabs de largura dupla, pronta para inclusão no artigo."""
    escape = {
        "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
        "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}", "\\": r"\textbackslash{}",
    }
    linhas = [
        r"% Requer \usepackage{booktabs}.",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Desempenho por família e método. Média e desvio padrão amostral.}",
        r"\label{tab:prrcp-resultados}",
        r"\small",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Família & Método & Tempo (s) & Custo & Gap (\%) & Ótimos \\",
        r"\midrule",
    ]
    for linha in resumo.itertuples(index=False):
        familia = "".join(escape.get(c, c) for c in linha.familia)
        metodo = {"exato": "Exato", "gulosa_local": "Gulosa local", "grasp": "GRASP"}[linha.metodo]
        colunas = [
            familia, metodo,
            _formatar_media(linha.tempo_media, linha.tempo_dp, casas=4),
            _formatar_media(linha.custo_media, linha.custo_dp),
            _formatar_media(linha.gap_media, linha.gap_dp),
            str(linha.n_otimos),
        ]
        linhas.append(" & ".join(colunas) + r" \\")
    linhas.extend((r"\bottomrule", r"\end{tabular}", r"\end{table*}"))
    caminho.write_text("\n".join(linhas) + "\n", encoding="utf-8")


def _gerar_figuras(dados: Any, pasta: Path) -> None:
    """Gera três PNGs a partir de tempos válidos e gaps com referência."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pasta.mkdir(parents=True, exist_ok=True)
    rotulos = {"exato": "Exato", "gulosa_local": "Gulosa local", "grasp": "GRASP"}
    cores = {"exato": "#334155", "gulosa_local": "#2563eb", "grasp": "#0f766e"}

    def salvar(figura: Any, eixo: Any, nome: str, vazio: bool) -> None:
        """Salva a figura e sinaliza quando a amostra está vazia."""
        if vazio:
            eixo.text(0.5, 0.5, "Sem observações disponíveis", ha="center",
                      va="center", transform=eixo.transAxes)
        else:
            eixo.grid(axis="y", alpha=0.22)
        figura.tight_layout()
        figura.savefig(pasta / nome, dpi=300)
        plt.close(figura)

    tempos = dados.loc[dados["status"].ne("erro") & dados["tempo_s"].gt(0)]
    figura, eixo = plt.subplots(figsize=(6.5, 3.8))
    familias = tempos["familia"].astype(str)
    if not tempos.empty and familias.str.startswith("esparsidade_").all():
        eixo_x = tempos.groupby(["esparsidade", "metodo"], sort=True)["tempo_s"].mean().unstack()
        xlabel, titulo = "Esparsidade", "Tempo por esparsidade"
        eixo_x.plot(ax=eixo, marker="o", color=[cores[m] for m in eixo_x.columns])
        handles, _ = eixo.get_legend_handles_labels()
        eixo.legend(handles, [rotulos[m] for m in eixo_x.columns])
        eixo.set_xticks(sorted(tempos["esparsidade"].unique()))
    elif not tempos.empty and familias.str.startswith("alpha_").all():
        tempos = tempos.assign(alpha=familias.str.removeprefix("alpha_").astype(float))
        eixo_x = tempos.groupby(["alpha", "metodo"], sort=True)["tempo_s"].mean().unstack()
        xlabel, titulo = "Alpha", "Tempo por alpha"
        eixo_x.plot(ax=eixo, marker="o", color=[cores[m] for m in eixo_x.columns])
        handles, _ = eixo.get_legend_handles_labels()
        eixo.legend(handles, [rotulos[m] for m in eixo_x.columns])
        eixo.set_xticks(sorted(tempos["alpha"].unique()))
    elif not tempos.empty and tempos["N"].nunique() > 1:
        eixo_x = tempos.groupby(["N", "metodo"], sort=True)["tempo_s"].mean().unstack()
        xlabel, titulo = "N", "Tempo por tamanho da instancia"
        eixo_x.plot(ax=eixo, marker="o", color=[cores[m] for m in eixo_x.columns])
        eixo.set_xticks(sorted(tempos["N"].unique()))
    elif not tempos.empty:
        eixo_x = tempos.groupby(["familia", "metodo"], sort=False)["tempo_s"].mean().unstack()
        xlabel, titulo = "Familia", "Tempo por familia"
        eixo_x.plot(ax=eixo, marker="o", color=[cores[m] for m in eixo_x.columns])
        handles, _ = eixo.get_legend_handles_labels()
        eixo.legend(handles, [rotulos[m] for m in eixo_x.columns])
        eixo.tick_params(axis="x", rotation=30)
    else:
        xlabel, titulo = "N", "Tempo por tamanho da instancia"
    eixo.set(xlabel=xlabel, ylabel="Tempo medio (s)", title=titulo, yscale="log")
    if not tempos.empty:
        eixo.legend()
    salvar(figura, eixo, "tempo_vs_n.png", tempos.empty)

    gaps = dados.loc[dados["metodo"].ne("exato") & dados["gap_otimo_pct"].notna()]
    figura, eixo = plt.subplots(figsize=(8, 4.3))
    if not gaps.empty:
        ordem = gaps.sort_values(["N", "familia"])["familia"].unique()
        tabela = gaps.groupby(["familia", "metodo"])["gap_otimo_pct"].mean().unstack()
        tabela = tabela.reindex(ordem)
        tabela.rename(columns=rotulos).plot.bar(
            ax=eixo, color=[cores[m] for m in tabela.columns], rot=30,
        )
        eixo.legend(title="Método")
        eixo.axhline(0, color="#334155", linewidth=0.8)
    eixo.set(xlabel="Família", ylabel="Gap médio para o ótimo (%)",
             title="Gap das heurísticas por família")
    salvar(figura, eixo, "gap_medio_familia.png", gaps.empty)

    figura, eixo = plt.subplots(figsize=(6.5, 3.8))
    grupos = list(gaps.groupby("metodo", sort=False))
    if grupos:
        eixo.boxplot([grupo["gap_otimo_pct"].tolist() for _, grupo in grupos])
        eixo.set_xticks(range(1, len(grupos) + 1), [rotulos[m] for m, _ in grupos])
        eixo.axhline(0, color="#334155", linewidth=0.8)
    eixo.set(xlabel="Método", ylabel="Gap para o ótimo (%)",
             title="Distribuição dos gaps das heurísticas")
    salvar(figura, eixo, "boxplot_gaps.png", not grupos)


def _gerar_analise(dados: Any) -> str:
    """Descreve resultados observados, usando ótimo comprovado para falar de otimalidade."""
    exatos = dados[dados["metodo"].eq("exato")]
    otimos = exatos[exatos["otimo_confirmado"]]
    frases = []
    if not exatos.empty:
        menor_n, maior_n = int(exatos["N"].min()), int(exatos["N"].max())
        faixa = f"N={menor_n}" if menor_n == maior_n else f"N de {menor_n} a {maior_n}"
        frases.append(
            f"O exato comprovou o ótimo em {len(otimos)} de {len(exatos)} instâncias "
            f"com execução registrada ({faixa})."
        )
        if not otimos.empty:
            frases.append(f"O maior tamanho com ótimo comprovado foi N={int(otimos['N'].max())}.")
        limites = exatos["status"].eq("limite_tempo").sum()
        execucoes = "execução" if limites == 1 else "execuções"
        frases.append(f"O limite de tempo foi atingido em {limites} {execucoes} do exato.")
    rotulos = {"gulosa_local": "A gulosa local", "grasp": "O GRASP"}
    for metodo, amostra in dados[dados["metodo"].ne("exato")].groupby("metodo", sort=False):
        viaveis = int(amostra["viavel_bool"].sum())
        frases.append(f"{rotulos[metodo]} obteve {viaveis} soluções viáveis em {len(amostra)} execuções.")
        validos = amostra["gap_vs_exato_pct"].notna()
        com_otimo = amostra.loc[validos & amostra["ref"].eq("otimo"), "gap_vs_exato_pct"]
        melhor_conhecida = amostra.loc[
            validos & amostra["ref"].eq("melhor_conhecida"), "gap_vs_exato_pct",
        ]
        if not com_otimo.empty:
            media = f"{com_otimo.mean():.2f}".replace(".", ",")
            frases.append(f"O gap médio frente ao ótimo nesse método foi de {media}% (n={len(com_otimo)}).")
        if not melhor_conhecida.empty:
            media = f"{melhor_conhecida.mean():.2f}".replace(".", ",")
            frases.append(
                f"Frente ao incumbente do exato, a diferença média foi de "
                f"{media}% (n={len(melhor_conhecida)})."
            )
        sem_exato = int(amostra["ref"].eq("exato sem solução").sum())
        if sem_exato:
            casos = "caso" if sem_exato == 1 else "casos"
            frases.append(f"Em {sem_exato} {casos}, o método encontrou rota viável sem uma rota do exato.")
    abaixo_otimo = int((dados["gap_otimo_pct"] < -1e-6).sum())
    if abaixo_otimo:
        casos = "caso" if abaixo_otimo == 1 else "casos"
        frases.append(
            f"ATENÇÃO: {abaixo_otimo} {casos} com custo abaixo do ótimo comprovado. "
            "Revise o modelo, o verificador ou a heurística."
        )
    erros = int(dados["status"].eq("erro").sum())
    if erros:
        tipo_erro = "erro" if erros == 1 else "erros"
        frases.append(f"A bateria registrou {erros} {tipo_erro} de execução.")
    return " ".join(frases) or "Sem resultados registrados."


def gerar_relatorio(pasta_resultados: str | Path = CONFIG["PASTA_RESULTADOS"]) -> Path:
    """Gera resumo CSV, tabela LaTeX, figuras e análise a partir da bateria salva."""
    import pandas as pd

    pasta = Path(pasta_resultados)
    dados = pd.read_csv(pasta / "resultados.csv", dtype={"familia": str})
    if dados.empty:
        raise ValueError("resultados.csv ainda não contém execuções.")

    dados["viavel_bool"] = dados["viavel"].astype(str).str.lower().eq("true")
    dados["otimo_confirmado"] = (
        dados["metodo"].eq("exato") & dados["status"].eq("otimo") & dados["viavel_bool"]
    )
    dados.loc[~dados["viavel_bool"], ["custo", "gap_vs_exato_pct"]] = float("nan")
    dados.loc[dados["status"].eq("erro"), "tempo_s"] = float("nan")

    # Separa gaps de otimalidade de comparações contra incumbentes.
    dados["gap_otimo_pct"] = dados["gap_vs_exato_pct"].where(dados["ref"].eq("otimo"))
    dados["dif_incumbente_pct"] = dados["gap_vs_exato_pct"].where(
        dados["ref"].eq("melhor_conhecida")
    )
    resumo = (
        dados.groupby(["familia", "metodo"], sort=False)
        .agg(
            N=("N", "first"),
            tempo_media=("tempo_s", "mean"), tempo_dp=("tempo_s", "std"),
            custo_media=("custo", "mean"), custo_dp=("custo", "std"),
            gap_media=("gap_otimo_pct", "mean"), gap_dp=("gap_otimo_pct", "std"),
            dif_incumbente_media=("dif_incumbente_pct", "mean"),
            n_otimos=("otimo_confirmado", "sum"),
            n_viaveis=("viavel_bool", "sum"), n_execucoes=("metodo", "size"),
            n_gaps=("gap_otimo_pct", "count"),
            n_comparacoes_incumbente=("dif_incumbente_pct", "count"),
        )
        .reset_index()
    )
    resumo.to_csv(pasta / "resumo.csv", index=False, encoding="utf-8")
    _salvar_latex(resumo, pasta / "resumo.tex")
    _gerar_figuras(dados, pasta / "figuras")
    analise = _gerar_analise(dados)
    (pasta / "analise.txt").write_text(analise + "\n", encoding="utf-8")
    print(analise)
    return pasta


def _main() -> int:
    """Interpreta as opções de execução e pós-processamento."""
    parser = argparse.ArgumentParser(description=__doc__)
    comandos = parser.add_subparsers(dest="comando", required=True)
    rodar = comandos.add_parser("rodar", help="Executa ou retoma a bateria.")
    relatorio = comandos.add_parser("relatorio", help="Gera o relatório do CSV existente.")
    for comando in (rodar, relatorio):
        comando.add_argument("--pasta-resultados", type=Path, default=CONFIG["PASTA_RESULTADOS"])
    rodar.add_argument("--pasta-instancias", type=Path, default=CONFIG["PASTA_INSTANCIAS"])
    rodar.add_argument("--familias", nargs="+", help="Nomes das famílias que serão executadas.")
    rodar.add_argument("--config-familias", type=Path, help="JSON com uma lista de famílias.")
    rodar.add_argument("--seeds", nargs="+", type=int, default=CONFIG["SEEDS"])
    rodar.add_argument("--tempo-limite-exato", type=float, default=CONFIG["TEMPO_LIMITE_EXATO"])
    rodar.add_argument("--tempo-limite-heuristica", type=float, default=CONFIG["TEMPO_LIMITE_HEURISTICA"])
    rodar.add_argument("--iteracoes-grasp", type=int, default=CONFIG["ITERACOES_GRASP"])
    rodar.add_argument("--alpha-rcl", type=float, default=CONFIG["ALPHA_RCL"])
    args = parser.parse_args()

    try:
        if args.comando == "relatorio":
            gerar_relatorio(args.pasta_resultados)
            return 0

        familias = FAMILIAS
        if args.config_familias is not None:
            familias = json.loads(args.config_familias.read_text(encoding="utf-8"))
            if not isinstance(familias, list):
                raise ValueError("A configuração de famílias deve ser uma lista JSON.")
        if args.familias:
            solicitadas = set(args.familias)
            disponiveis = {f["nome"] for f in familias}
            faltam = solicitadas - disponiveis
            if faltam:
                raise ValueError(f"Famílias desconhecidas: {sorted(faltam)}.")
            familias = [f for f in familias if f["nome"] in solicitadas]
        opcoes = Opcoes(
            pasta_instancias=args.pasta_instancias, pasta_resultados=args.pasta_resultados,
            tempo_exato=args.tempo_limite_exato, tempo_heuristica=args.tempo_limite_heuristica,
            iteracoes_grasp=args.iteracoes_grasp, alpha_rcl=args.alpha_rcl,
        )
        caminho = rodar_experimentos(familias, tuple(args.seeds), opcoes)
        print(f"Resultados em {caminho}")
    except (OSError, ValueError, KeyError, TypeError) as erro:
        parser.exit(1, f"Erro: {erro}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())