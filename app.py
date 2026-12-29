"""Ícaro — curvas de resposta de mídia: até onde vale a pena investir."""
import importlib
import re
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# No Streamlit Cloud, uma atualização pode trazer o app.py novo e manter na memória os módulos antigos.
# Aqui eles são relidos sempre que o arquivo mudou.
for _nome in ("icaro.i18n", "icaro.modelo", "icaro.plano"):
    _novo = _nome not in sys.modules
    _mod = importlib.import_module(_nome)
    _data = Path(_mod.__file__).stat().st_mtime_ns
    if not _novo and getattr(_mod, "_lido_em", None) != _data:
        importlib.reload(_mod)
    _mod._lido_em = _data

from icaro import modelo as M
from icaro import plano as P
from icaro import i18n
from icaro.i18n import L

RAIZ = Path(__file__).parent
st.set_page_config(page_title="Ícaro · curvas de resposta · response curves",
                   page_icon=str(RAIZ / "assets/icaro.svg"), layout="wide")
i18n.iniciar()
EN = i18n.en()

# ------------------------------------------------------------------ paleta
AZUL = "#2a78d6"        # treino / curva
AZUL_ESC = "#0e3f7a"    # curva ajustada
LARANJA = "#eb6834"     # teste
CINZA = "#b9b8b3"       # fora da janela
CINZA_ESC = "#6b6a66"   # curva verdadeira
STATUS = {  # reservado para status, sempre com ícone + texto
    "espaço": ("#1baf7a", "▲", L("Tem espaço para crescer", "Room to grow")),
    "perto": ("#eda100", "●", L("Perto do limite", "Near the limit")),
    "passou": ("#e34948", "▼", L("Passou do ponto", "Past the point")),
}

st.markdown("""
<style>
h1, h2, h3 { letter-spacing: -0.01em; }
.selo {display:inline-block; padding:2px 10px; border-radius:999px; font-size:0.78rem; font-weight:600;
       background:rgba(42,120,214,.14); border:1px solid #6ea6e3; margin-left:6px; vertical-align:middle;}
.nota {font-size:0.9rem; opacity:.75;}
.caixa {background:rgba(42,120,214,.10); border-left:4px solid #2a78d6; padding:12px 16px; border-radius:6px; margin:6px 0 14px;}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ língua
MIL = L(" mil", "K")                         # R$ 12 mil · R$ 12K
DFMT = L("%d/%m/%Y", "%b %d, %Y")            # datas no Python
DFMT_PLOTLY = L("%d/%m/%Y", "%b %d, %Y")     # datas no hover do Plotly
DFMT_WIDGET = L("DD/MM/YYYY", "MMM DD, YYYY")
CSV = dict(sep=";", decimal=",") if not EN else dict(sep=",", decimal=".")

# Os dados ficam em português; só a tela troca de língua.
VALORES_EN = {"Cartão": "Card", "Conta Digital": "Digital Account", "Empréstimo": "Loan",
              "Investimentos": "Investments", "Conta PJ": "Business Account"}


def V(v):
    """Valor de dimensão na língua da tela."""
    return VALORES_EN.get(v, v) if EN else v


def nome(c):
    """Nome da campanha (mídia | tipo | subtipo) na língua da tela."""
    return " | ".join(V(p) for p in c.split(" | ")) if EN else c


COLUNAS_EN = {
    "Campanha": "Campaign", "Semanas": "Weeks", "Investimento (R$ mil)": "Spend (R$ K)",
    "Gasto médio/sem. (R$ mil)": "Avg spend/wk (R$ K)", "Menor gasto/sem.": "Lowest spend/wk",
    "Maior gasto/sem.": "Highest spend/wk", "Contas abertas": "Accounts opened", "Contas/sem.": "Accounts/wk",
    "CAC médio (R$)": "Avg CAC (R$)", "Maior ÷ menor gasto": "Highest ÷ lowest spend",
    "Semana": "Week", "Mídia": "Channel", "Tipo": "Product", "Subtipo": "Format", "Gasto (R$ mil)": "Spend (R$ K)",
    "Situação": "Status", "β teto (contas/sem.)": "β ceiling (accounts/wk)",
    "γ meia-carga (R$ mil)": "γ half-saturation (R$ K)", "α formato": "α shape", "Formato": "Shape",
    "Janela (semanas)": "Window (weeks)", "MAPE treino (%)": "Train MAPE (%)", "MAPE teste (%)": "Test MAPE (%)",
    "MAPE curva final (%)": "Final curve MAPE (%)",
    "Gasto hoje (R$ mil/sem.)": "Spend today (R$ K/wk)", "Gasto de saturação (R$ mil/sem.)": "Saturation spend (R$ K/wk)",
    "CAC médio hoje (R$)": "Avg CAC today (R$)", "CAC marginal hoje (R$)": "Marginal CAC today (R$)",
    "O que fazer": "What to do", "Hoje (R$ mil/mês)": "Today (R$ K/month)", "Plano (R$ mil/mês)": "Plan (R$ K/month)",
    "Variação (%)": "Change (%)", "Contas no mês": "Accounts in the month", "CAC (R$)": "CAC (R$)",
    "CAC da próxima conta (R$)": "Next account's CAC (R$)", "ROAS 12 meses": "12-month ROAS",
    "ROAS marginal": "Marginal ROAS", "Volta do próximo R$ 1 (LTV)": "Return on next R$ 1 (LTV)",
    "Previsto (contas)": "Forecast (accounts)", "Realizado (contas)": "Actual (accounts)", "Desvio (%)": "Gap (%)",
    "CAC previsto (R$)": "Forecast CAC (R$)", "CAC realizado (R$)": "Actual CAC (R$)",
    "Hipótese": "Hypothesis", "CAC da mudança (R$)": "CAC of the change (R$)", "Risco": "Risk",
    "Penalização": "Penalty", "Erro da curva vs. curva verdadeira (%)": "Curve error vs. true curve (%)",
    "MAPE teste médio (%)": "Avg test MAPE (%)",
    "Menor erro (semanas)": "Lowest error (weeks)", "MAPE do menor erro (%)": "Lowest-error MAPE (%)",
    "Janela escolhida (semanas)": "Chosen window (weeks)", "MAPE da escolhida (%)": "Chosen window MAPE (%)",
    "Histórico máximo (semanas)": "Max history (weeks)", "Janela mediana escolhida": "Median chosen window",
    "Erro da curva vs. verdadeira (%)": "Curve error vs. true (%)",
}


def T(col):
    """Nome de coluna na língua da tela."""
    return COLUNAS_EN.get(col, col) if EN else col


def br(v, casas=0):
    """Número no formato da língua (1.234,5 · 1,234.5)."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    return i18n.num(v, casas)


def brl(v_mil, casas=0):
    """Recebe R$ mil. A partir de um milhão, escreve em milhões: 1798 vira R$ 1,80 milhão, não R$ 1.798 mil."""
    if abs(v_mil) >= 999.5:
        m = v_mil / 1000
        return f"R$ {br(m, 2)}" + L(" milhões" if abs(round(m, 2)) >= 2 else " milhão", "M")
    return f"R$ {br(v_mil, casas)}{MIL}"


# ------------------------------------------------------------------ dados
@st.cache_data
def carregar():
    df = pd.read_csv(RAIZ / "dados/base_semanal.csv", parse_dates=["semana"])
    verdade = pd.read_csv(RAIZ / "dados/parametros_verdadeiros.csv").set_index("campanha")
    return df, verdade


@st.cache_data
def ajustar(campanhas: tuple, lam: float, jan_max: int):
    df, _ = carregar()
    return M.ajustar_todas(df, campanhas, lam, jan_max)


df, verdade = carregar()
TODAS = sorted(df.campanha.unique())

# ------------------------------------------------------------------ barra lateral
with st.sidebar:
    i18n.seletor()
    st.image(str(RAIZ / "assets/icaro_capa.png"), width="stretch")
    st.markdown("### Ícaro")
    st.caption(L("Até onde vale a pena investir em cada campanha antes de o retorno derreter.",
                 "How far it pays to invest in each campaign before the return melts away."))
    st.divider()
    st.markdown(L("**Campanhas para modelar**", "**Campaigns to model**"))
    midias = st.multiselect(L("Mídia", "Channel"), sorted(df.midia.unique()), default=sorted(df.midia.unique()))
    opcoes = [c for c in TODAS if c.split(" | ")[0] in midias]
    escolhidas = st.multiselect(L("Campanha (mídia | tipo | subtipo)", "Campaign (channel | product | format)"),
                                opcoes, default=opcoes, format_func=nome)
    st.divider()
    cac_lim = st.slider(L("CAC marginal máximo aceito (R$)", "Maximum accepted marginal CAC (R$)"), 100, 1500, 600, 50,
                        help=L("Quanto você topa pagar pela PRÓXIMA conta aberta. Acima disso, a campanha é considerada saturada.",
                               "How much you're willing to pay for the NEXT account opened. Above that, the campaign "
                               "counts as saturated."))
    mostrar_verdade = st.toggle(L("Mostrar a curva verdadeira", "Show the true curve"), value=False,
                                help=L("A base é sintética: cada campanha nasceu de uma curva conhecida. "
                                       "Ligando isso dá pra ver se o modelo acertou.",
                                       "The data is synthetic: each campaign was born from a known curve. "
                                       "Turn this on to see whether the model got it right."))
    jan_max = st.select_slider(L("Histórico máximo por curva (semanas)", "Maximum history per curve (weeks)"),
                               options=list(range(8, M.JANELA_MAX + 1)),
                               value=M.JANELA_MAX_PADRAO,
                               help=L("Maior janela de histórico que o modelo pode usar para montar cada curva. "
                                      "O modelo testa, semana a semana, janelas de 6 semanas até esse limite (no máximo 26) "
                                      "e escolhe uma por campanha.",
                                      "Longest history window the model may use to build each curve. The model tests, "
                                      "week by week, windows from 6 weeks up to this limit (at most 26) and picks one per "
                                      "campaign."))
    with st.expander(L("Ajuste fino do modelo", "Model fine-tuning")):
        lam = st.select_slider(L("Força da penalização (λ)", "Penalty strength (λ)"),
                               options=[0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2],
                               value=M.LAMBDA_PADRAO,
                               help=L("0 = sem penalização. Quanto maior, mais o modelo desconfia de curvas extremas.",
                                      "0 = no penalty. The higher it is, the more the model distrusts extreme curves."))
    st.divider()
    st.caption(L("Base sintética · inspirado num projeto real que fiz no varejo. Por Gabriela Gatti Rodrigues.",
                 "Synthetic data · inspired by a real project I did in retail. By Gabriela Gatti Rodrigues."))

if not escolhidas:
    st.info(L("Escolha pelo menos uma campanha na barra lateral.", "Pick at least one campaign in the sidebar."))
    st.stop()

ajustes = ajustar(tuple(escolhidas), lam, jan_max)
ULT = df.semana.max()


def atual(c, semanas=4):
    d = df[(df.campanha == c)].sort_values("semana").tail(semanas)
    return d.gasto_mil.mean(), d.contas_abertas.mean()


def campo_reais(onde, rotulo, padrao, minimo, maximo, chave, ajuda=""):
    """Campo de verba em reais, com pontos (1.798.000). Também entende "1,8 milhão" e "900 mil". Devolve em R$ mil."""
    k_ = f"{chave}_{padrao}_{i18n.idioma()}"
    escrever = lambda mil: f"{int(round(mil * 1000)):,}" if EN else f"{int(round(mil * 1000)):,}".replace(",", ".")

    def ler(texto):
        t = texto.lower().replace("r$", "").strip()
        n = re.search(r"\d[\d.,]*", t)
        if not n:
            return None
        n = n.group().rstrip(".,")
        fator = 1000 if re.search(r"mi(?!l\b)|m\b", t) else 1 if re.search(r"mil\b|k\b", t) else None
        if fator is None:                                    # valor inteiro: pontos e vírgulas só separam
            n = re.sub(r"[.,]\d{1,2}$", "", n)               # tira os centavos, se houver
            return float(re.sub(r"[.,]", "", n)) / 1000
        n = n.replace(",", "") if EN else n.replace(".", "").replace(",", ".") if "," in n else n
        return float(n) * fator

    def arrumar():
        v = ler(st.session_state[k_])
        aviso = ""
        if v is None:
            v, aviso = padrao, L("Não entendi o valor e voltei para o inicial.", "I couldn't read that value, so I went back to the initial one.")
        elif not minimo <= v <= maximo:
            v = min(max(v, minimo), maximo)
            aviso = L(f"Ajustei para {brl(v)}: aqui dá para usar de {brl(minimo)} a {brl(maximo)}.", f"Adjusted to {brl(v)}: this accepts from {brl(minimo)} to {brl(maximo)}.")
        st.session_state[k_], st.session_state[k_ + "_v"], st.session_state[k_ + "_a"] = escrever(v), v, aviso

    if k_ not in st.session_state:
        st.session_state[k_] = escrever(st.session_state.get(k_ + "_v", padrao))
    onde.text_input(rotulo, key=k_, on_change=arrumar,
                    help=(ajuda + " " + L(f"De {brl(minimo)} a {brl(maximo)}.", f"From {brl(minimo)} to {brl(maximo)}.")).strip().replace("$", "\\$"))
    if st.session_state.get(k_ + "_a"):
        onde.caption("⚠️ " + st.session_state[k_ + "_a"].replace("$", "\\$"))
    return float(st.session_state.get(k_ + "_v", padrao))


def x_max_campanha(c):
    return df[df.campanha == c].gasto_mil.max()


# ------------------------------------------------------------------ gráficos
LAYOUT = dict(
    margin=dict(l=10, r=10, t=84, b=10), height=360, hovermode="closest",
    plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
    legend=dict(orientation="h", yanchor="top", y=-0.24, x=0, font=dict(size=11), entrywidth=0),
    font=dict(size=12), separators=".," if EN else ",.",
)
def lay(fig, **kw):
    fig.update_layout(**{**LAYOUT, **kw})


EIXO = dict(showgrid=True, gridcolor="rgba(128,128,128,0.15)", zeroline=False, linecolor="rgba(128,128,128,0.4)")
X_GASTO = L("Gasto semanal (R$ mil)", "Weekly spend (R$ K)")


def grafico_curva(c, aj: M.Ajuste, extra=None, altura=450):
    d = df[df.campanha == c]
    tr = d[d.semana.isin(aj.semanas_treino)]
    te = d[d.semana.isin(aj.semanas_teste)]
    fora = d[~d.semana.isin(aj.semanas_treino + aj.semanas_teste)]
    xmax_obs = d.gasto_mil.max()
    xs_dentro = np.linspace(0, xmax_obs, 200)
    xs_fora = np.linspace(xmax_obs, xmax_obs * 1.4, 60)
    fig = go.Figure()
    hov = (L("Semana de %{customdata}<br>Gasto: R$ %{x:.1f} mil<br>Contas abertas: %{y}",
             "Week of %{customdata}<br>Spend: R$ %{x:.1f}K<br>Accounts opened: %{y}")
           + "<extra>%{fullData.name}</extra>")
    g_hov = L("Gasto: R$ %{x:.1f} mil", "Spend: R$ %{x:.1f}K")
    fig.add_scatter(x=fora.gasto_mil, y=fora.contas_abertas, mode="markers", name=L("Fora da janela", "Outside the window"),
                    marker=dict(size=8, color=CINZA, line=dict(width=1, color="white")),
                    customdata=fora.semana.dt.strftime(DFMT), hovertemplate=hov)
    fig.add_scatter(x=tr.gasto_mil, y=tr.contas_abertas, mode="markers", name=L("Treino", "Train"),
                    marker=dict(size=9, color=AZUL, line=dict(width=1.5, color="white")),
                    customdata=tr.semana.dt.strftime(DFMT), hovertemplate=hov)
    fig.add_scatter(x=te.gasto_mil, y=te.contas_abertas, mode="markers", name=L("Teste", "Test"),
                    marker=dict(size=9, color=LARANJA, symbol="diamond", line=dict(width=1.5, color="white")),
                    customdata=te.semana.dt.strftime(DFMT), hovertemplate=hov)
    n_aval = L("Avaliação (só treino)", "Evaluation (train only)")
    n_final = L("Curva final", "Final curve")
    fig.add_scatter(x=xs_dentro, y=aj.prever_aval(xs_dentro), mode="lines", name=n_aval,
                    line=dict(color="#9cc2ee", width=1.5),
                    hovertemplate=f"{g_hov}<br>{L('Previsto', 'Predicted')}: %{{y:.0f}}<extra>{n_aval}</extra>")
    fig.add_scatter(x=xs_dentro, y=aj.prever(xs_dentro), mode="lines", name=n_final,
                    line=dict(color=AZUL_ESC, width=2.5),
                    hovertemplate=f"{g_hov}<br>{L('Previsto', 'Predicted')}: %{{y:.0f}}<extra>{n_final}</extra>")
    fig.add_scatter(x=xs_fora, y=aj.prever(xs_fora), mode="lines", name=L("Extrapolação", "Extrapolation"),
                    line=dict(color=AZUL_ESC, width=2, dash="dot"),
                    hovertemplate=f"{g_hov}<br>{L('Previsto', 'Predicted')}: %{{y:.0f}}<br>"
                                  f"{L('(fora do que já foi testado)', '(beyond what has been tested)')}"
                                  f"<extra>{n_final}</extra>")
    if mostrar_verdade and c in verdade.index:
        v = verdade.loc[c]
        xs = np.concatenate([xs_dentro, xs_fora])
        n_verd = L("Curva verdadeira", "True curve")
        fig.add_scatter(x=xs, y=M.hill(xs, v.beta, v.gamma, v.alpha), mode="lines", name=n_verd,
                        line=dict(color=CINZA_ESC, width=2, dash="dash"),
                        hovertemplate=f"{g_hov}<br>{L('Verdadeiro', 'True')}: %{{y:.0f}}<extra>{n_verd}</extra>")
    if extra:
        extra(fig)
    subt = L(f"MAPE treino {br(aj.mape_treino, 1)}% · teste {br(aj.mape_teste, 1)}% · janela de {aj.janela} semanas",
             f"Train MAPE {br(aj.mape_treino, 1)}% · test {br(aj.mape_teste, 1)}% · {aj.janela}-week window")
    lay(fig, height=altura,
                      title=dict(text=f"<b>{nome(c)}</b><br><span style='font-size:12px'>{subt}</span><br>"
                                      f"<span style='font-size:13px'>{aviso(c)}</span>",
                                 font=dict(size=14), x=0, xanchor="left"))
    fig.update_xaxes(title=X_GASTO, rangemode="tozero", **EIXO)
    fig.update_yaxes(title=L("Contas abertas na semana", "Accounts opened in the week"), rangemode="tozero", **EIXO)
    return fig


# ------------------------------------------------------------------ situação de cada campanha
linhas = []
for c, a in ajustes.items():
    g_hoje, _ = atual(c)
    x_sat = M.gasto_saturacao(a, cac_lim, x_max_campanha(c) * 5)
    prev_hoje = float(a.prever(g_hoje))
    marg_hoje = float(a.marginal(g_hoje))
    cac_marg = 1000 / marg_hoje if marg_hoje > 0 else np.inf
    if x_sat is None:
        razao, st_ = np.nan, "espaço"
    elif x_sat == 0:
        razao, st_ = np.inf, "passou"
    else:
        razao = g_hoje / x_sat
        st_ = "espaço" if razao < 0.85 else ("perto" if razao <= 1.0 else "passou")
    linhas.append(dict(campanha=c, gasto_hoje=g_hoje, gasto_sat=x_sat, razao=razao, status=st_,
                       cac_medio=g_hoje * 1000 / max(prev_hoje, 1e-9), cac_marg=cac_marg))
sat = pd.DataFrame(linhas).sort_values("razao", ascending=True)
SAT = sat.set_index("campanha")


def marcas_saturacao(c, a):
    """Estrela no gasto de hoje + linha e faixa a partir do gasto de saturação."""
    g_hoje = SAT.loc[c, "gasto_hoje"]
    x_sat = SAT.loc[c, "gasto_sat"]
    cor = STATUS[SAT.loc[c, "status"]][0]

    def _f(fig):
        if x_sat is not None and not np.isnan(x_sat) and x_sat > 0:
            fig.add_vrect(x0=x_sat, x1=max(x_max_campanha(c) * 1.4, x_sat * 1.05), fillcolor=STATUS["passou"][0],
                          opacity=0.07, line_width=0)
            fig.add_vline(x=x_sat, line=dict(color=STATUS["passou"][0], width=1.5, dash="dash"),
                          annotation_text=f"{L('saturação', 'saturation')}: {brl(x_sat, 1)}",
                          annotation_position="top left", annotation_font_size=11)
        fig.add_scatter(x=[g_hoje], y=[float(a.prever(g_hoje))], mode="markers+text", name=L("Hoje", "Today"),
                        marker=dict(size=15, color="#f2b233", symbol="star", line=dict(width=1.5, color="#333")),
                        text=[L("hoje", "today")], textposition="bottom right",
                        hovertemplate=L("Hoje: R$ %{x:.1f} mil/sem.", "Today: R$ %{x:.1f}K/wk") + "<extra></extra>")
    return _f


def aviso(c):
    cor, icone, rotulo = STATUS[SAT.loc[c, "status"]]
    return f"<span style='color:{cor}'><b>{icone} {rotulo}</b></span>"


# ------------------------------------------------------------------ cabeçalho
st.markdown("# Ícaro")
st.markdown(L("Curvas de resposta de mídia: quantas **contas abertas** cada campanha traz por real investido, "
              "e **a partir de onde o investimento começa a saturar**.",
              "Media response curves: how many **accounts opened** each campaign brings per real invested, "
              "and **from where the investment starts to saturate**."))
st.caption(L("Como o Ícaro do mito, que subiu perto demais do sol: a partir de certo ponto, mais verba só derrete o retorno.",
             "Like Icarus in the myth, who flew too close to the sun: past a certain point, more budget only melts "
             "the return."))

_t = st.tabs([L("Curvas", "Curves"), L("Saturação", "Saturation"), L("Performance de mídia", "Media performance"), L("Calculadora de verba", "Budget calculator"),
              L("Plano do ano e testes", "Annual plan & tests"), L("Dados", "Data"), L("Como o modelo funciona", "How the model works"), L("Glossário", "Glossary")])
abas = [_t[5], _t[0], _t[1], _t[3], _t[6], _t[7], _t[4], _t[2]]   # abas[0] = Dados, abas[1] = Curvas, ... (ordem do código)

# ================================================================== DADOS (exploratória)
MIDIA_COR = {"Google": "#2a78d6", "Meta": "#eb6834", "TikTok": "#1baf7a", "YouTube": "#8a5cd6", "LinkedIn": "#d6a21e"}   # categórico fixo, por entidade

with abas[0]:
    base = df[df.campanha.isin(escolhidas)].copy()
    dmin, dmax = base.semana.min().date(), base.semana.max().date()
    per = st.slider(L("Período", "Period"), min_value=dmin, max_value=dmax, value=(dmin, dmax),
                    format=DFMT_WIDGET, key="per_eda")
    base = base[(base.semana.dt.date >= per[0]) & (base.semana.dt.date <= per[1])]
    if base.empty:
        st.info(L("Sem semanas no período escolhido.", "No weeks in the chosen period."))
    else:
        # ---------------- KPIs: últimas 4 semanas vs 4 anteriores
        semanas_ord = sorted(base.semana.unique())
        ult4, ant4 = semanas_ord[-4:], semanas_ord[-8:-4]
        def soma(sem, col):
            return base[base.semana.isin(sem)][col].sum()
        g_tot, c_tot = base.gasto_mil.sum(), base.contas_abertas.sum()
        vs4 = L("vs. 4 anteriores", "vs. previous 4")
        k = st.columns(5)
        k[0].metric(L("Investimento no período", "Spend in the period"),
                    f"R$ {br(g_tot / 1000, 1)}{L(' mi', 'M')}" if g_tot >= 1000 else brl(g_tot))
        k[1].metric(L("Contas abertas", "Accounts opened"), br(c_tot))
        k[2].metric(L("CAC médio", "Average CAC"), f"R$ {br(g_tot * 1000 / max(c_tot, 1))}")
        if len(ant4) == 4:
            g_u, g_a = soma(ult4, "gasto_mil"), soma(ant4, "gasto_mil")
            c_u, c_a = soma(ult4, "contas_abertas"), soma(ant4, "contas_abertas")
            cac_u, cac_a = g_u * 1000 / max(c_u, 1), g_a * 1000 / max(c_a, 1)
            k[3].metric(L("Contas · últimas 4 sem.", "Accounts · last 4 wks"), br(c_u),
                        f"{br((c_u / c_a - 1) * 100, 1)}% {vs4}")
            k[4].metric(L("CAC · últimas 4 sem.", "CAC · last 4 wks"), f"R$ {br(cac_u)}",
                        f"{br((cac_u / cac_a - 1) * 100, 1)}% {vs4}", delta_color="inverse")
        st.caption(L(f"{base.campanha.nunique()} campanhas · {len(semanas_ord)} semanas · "
                     f"{per[0].strftime(DFMT)} a {per[1].strftime(DFMT)}. Filtros de mídia e campanha na barra lateral.",
                     f"{base.campanha.nunique()} campaigns · {len(semanas_ord)} weeks · "
                     f"{per[0].strftime(DFMT)} to {per[1].strftime(DFMT)}. Channel and campaign filters in the sidebar."))

        # ---------------- evolução semanal por mídia (dois gráficos, um eixo cada)
        sem_m = base.groupby(["semana", "midia"], as_index=False)[["gasto_mil", "contas_abertas"]].sum()
        g1, g2 = st.columns(2)
        for col, medida, titulo, fmt in [
                (g1, "gasto_mil", L("Investimento semanal por mídia (R$ mil)", "Weekly spend by channel (R$ K)"),
                 L("R$ %{y:.1f} mil", "R$ %{y:.1f}K")),
                (g2, "contas_abertas", L("Contas abertas por semana, por mídia", "Accounts opened per week, by channel"),
                 L("%{y:.0f} contas", "%{y:.0f} accounts"))]:
            f = go.Figure()
            for m in [m for m in MIDIA_COR if m in sem_m.midia.unique()]:
                d = sem_m[sem_m.midia == m]
                f.add_scatter(x=d.semana, y=d[medida], mode="lines", name=m, stackgroup="um",
                              line=dict(width=1.5, color=MIDIA_COR[m]),
                              hovertemplate=f"%{{x|{DFMT_PLOTLY}}}<br>{m}: {fmt}<extra></extra>")
            lay(f, height=330, hovermode="x unified", title=dict(text=f"<b>{titulo}</b>", x=0, font=dict(size=14)),
                margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-0.12, x=0, yanchor="top", traceorder="normal"))
            f.update_xaxes(**EIXO); f.update_yaxes(rangemode="tozero", **EIXO)
            col.plotly_chart(f, width="stretch")

        # ---------------- CAC semanal
        sem_t = base.groupby("semana", as_index=False)[["gasto_mil", "contas_abertas"]].sum()
        sem_t["cac"] = sem_t.gasto_mil * 1000 / sem_t.contas_abertas.clip(lower=1)
        sem_t["mm4"] = sem_t.cac.rolling(4, min_periods=1).mean()
        f = go.Figure()
        f.add_scatter(x=sem_t.semana, y=sem_t.cac, mode="lines", name=L("CAC semanal", "Weekly CAC"),
                      line=dict(color="#9cc2ee", width=1.5),
                      hovertemplate=f"%{{x|{DFMT_PLOTLY}}}<br>CAC: R$ %{{y:.0f}}<extra></extra>")
        f.add_scatter(x=sem_t.semana, y=sem_t.mm4, mode="lines", name=L("Média móvel 4 semanas", "4-week moving average"),
                      line=dict(color=AZUL_ESC, width=2.5),
                      hovertemplate=f"%{{x|{DFMT_PLOTLY}}}<br>{L('MM4', 'MA4')}: R$ %{{y:.0f}}<extra></extra>")
        lay(f, height=300, hovermode="x unified",
            title=dict(text=L("<b>CAC médio semanal (R$)</b>", "<b>Average weekly CAC (R$)</b>"), x=0, font=dict(size=14)),
            margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-0.12, x=0, yanchor="top", traceorder="normal"))
        f.update_xaxes(**EIXO); f.update_yaxes(rangemode="tozero", **EIXO)
        st.plotly_chart(f, width="stretch")

        # ---------------- participação por mídia e por tipo + heatmap de CAC
        h1, h2 = st.columns(2)
        with h1:
            por_tipo = base.groupby("tipo", as_index=False)[["gasto_mil", "contas_abertas"]].sum()
            por_tipo["cac"] = por_tipo.gasto_mil * 1000 / por_tipo.contas_abertas.clip(lower=1)
            por_tipo = por_tipo.sort_values("gasto_mil")
            f = go.Figure()
            f.add_bar(y=[V(t) for t in por_tipo.tipo], x=por_tipo.gasto_mil, orientation="h", marker_color=AZUL,
                      marker_line_width=0,
                      text=[f"{brl(v)} · CAC R$ {br(c)}" for v, c in zip(por_tipo.gasto_mil, por_tipo.cac)],
                      textposition="outside", cliponaxis=False,
                      hovertemplate="%{y}<br>" + L("Investimento: R$ %{x:.0f} mil", "Spend: R$ %{x:.0f}K")
                                    + "<extra></extra>")
            lay(f, height=320, showlegend=False, margin=dict(l=10, r=120, t=50, b=10),
                title=dict(text=L("<b>Investimento por tipo de produto</b>", "<b>Spend by product type</b>"),
                           x=0, font=dict(size=14)))
            f.update_xaxes(title=L("R$ mil no período", "R$ K in the period"), **EIXO)
            f.update_yaxes(**{**EIXO, "showgrid": False})
            st.plotly_chart(f, width="stretch")
        with h2:
            mt = base.groupby(["midia", "tipo"], as_index=False)[["gasto_mil", "contas_abertas"]].sum()
            mt["cac"] = mt.gasto_mil * 1000 / mt.contas_abertas.clip(lower=1)
            piv = mt.pivot(index="tipo", columns="midia", values="cac")
            f = go.Figure(go.Heatmap(
                z=piv.values, x=list(piv.columns), y=[V(t) for t in piv.index],
                colorscale=[[0, "#e8f1fc"], [1, "#0e3f7a"]],
                text=[[("–" if np.isnan(v) else f"R$ {br(v)}") for v in row] for row in piv.values],
                texttemplate="%{text}", xgap=2, ygap=2, colorbar=dict(title="CAC (R$)", thickness=10),
                hovertemplate="%{x} · %{y}<br>" + L("CAC médio", "Average CAC") + ": %{text}<extra></extra>"))
            lay(f, height=320, showlegend=False, margin=dict(l=10, r=10, t=50, b=10),
                title=dict(text=L("<b>CAC médio por mídia × tipo</b><br><span style='font-size:12px'>"
                                  "mais escuro = mais caro; “–” = combinação sem campanha</span>",
                                  "<b>Average CAC by channel × product</b><br><span style='font-size:12px'>"
                                  "darker = more expensive; “–” = combination with no campaign</span>"),
                           x=0, font=dict(size=14)))
            f.update_xaxes(showgrid=False); f.update_yaxes(showgrid=False)
            st.plotly_chart(f, width="stretch")

        # ---------------- gasto × contas (todas as semanas)
        f = go.Figure()
        for m in [m for m in MIDIA_COR if m in base.midia.unique()]:
            d = base[base.midia == m]
            f.add_scatter(x=d.gasto_mil, y=d.contas_abertas, mode="markers", name=m,
                          marker=dict(size=8, color=MIDIA_COR[m], opacity=0.75, line=dict(width=1, color="white")),
                          customdata=np.stack([[nome(c) for c in d.campanha], d.semana.dt.strftime(DFMT)], axis=-1),
                          hovertemplate=L("%{customdata[0]}<br>Semana de %{customdata[1]}<br>"
                                          "Gasto R$ %{x:.1f} mil · %{y} contas",
                                          "%{customdata[0]}<br>Week of %{customdata[1]}<br>"
                                          "Spend R$ %{x:.1f}K · %{y} accounts") + "<extra></extra>")
        lay(f, height=380, title=dict(text=L("<b>Gasto × contas abertas — cada ponto é uma campanha numa semana</b><br>"
                                             "<span style='font-size:12px'>a nuvem já mostra o retorno decrescente que as "
                                             "curvas vão modelar</span>",
                                             "<b>Spend × accounts opened — each dot is one campaign in one week</b><br>"
                                             "<span style='font-size:12px'>the cloud already shows the diminishing return "
                                             "the curves will model</span>"), x=0, font=dict(size=14)),
            margin=dict(l=10, r=10, t=64, b=10), legend=dict(orientation="h", y=-0.2, x=0))
        f.update_xaxes(title=X_GASTO, **EIXO)
        f.update_yaxes(title=L("Contas abertas", "Accounts opened"), **EIXO)
        st.plotly_chart(f, width="stretch")

        # ---------------- leitura rápida (gerada a partir dos dados filtrados)
        mt_ok = mt.dropna(subset=["cac"])
        barato, caro = mt_ok.loc[mt_ok.cac.idxmin()], mt_ok.loc[mt_ok.cac.idxmax()]
        tipo_top = por_tipo.sort_values("gasto_mil").iloc[-1]
        share_top = tipo_top.gasto_mil / por_tipo.gasto_mil.sum() * 100
        n_sem = len(sem_t)
        metade = max(n_sem // 2, 1)
        cac_ini, cac_fim = sem_t.cac.iloc[:metade].mean(), sem_t.cac.iloc[metade:].mean()
        amp = (base.groupby("campanha").gasto_mil.max() / base.groupby("campanha").gasto_mil.min())
        dif_cac = br(abs(cac_fim / cac_ini - 1) * 100, 1)
        if not EN:
            leitura = [
                f"**{tipo_top.tipo}** concentra **{br(share_top)}%** do investimento no período.",
                f"A combinação mais barata é **{barato.midia} · {barato.tipo}** (CAC R\\$ {br(barato.cac)}); a mais cara, "
                f"**{caro.midia} · {caro.tipo}** (CAC R\\$ {br(caro.cac)}) — {br(caro.cac / barato.cac, 1)}× mais.",
                f"O CAC médio da segunda metade do período ficou **{dif_cac}% "
                f"{'acima' if cac_fim > cac_ini else 'abaixo'}** da primeira metade.",
                f"A campanha com menos variação de verba é **{amp.idxmin()}** (maior gasto só {br(amp.min(), 1)}× o menor): "
                "é onde a curva tem menos informação para se apoiar.",
                "No gráfico de dispersão, a nuvem de cada mídia sobe e vai deitando — o retorno decrescente que as curvas "
                "da aba Curvas modelam, campanha a campanha.",
            ]
        else:
            leitura = [
                f"**{V(tipo_top.tipo)}** accounts for **{br(share_top)}%** of the spend in the period.",
                f"The cheapest combination is **{barato.midia} · {V(barato.tipo)}** (CAC R\\$ {br(barato.cac)}); the most "
                f"expensive, **{caro.midia} · {V(caro.tipo)}** (CAC R\\$ {br(caro.cac)}) — {br(caro.cac / barato.cac, 1)}× more.",
                f"Average CAC in the second half of the period came in **{dif_cac}% "
                f"{'above' if cac_fim > cac_ini else 'below'}** the first half.",
                f"The campaign with the least budget variation is **{nome(amp.idxmin())}** (highest spend only "
                f"{br(amp.min(), 1)}× the lowest): that's where the curve has the least information to lean on.",
                "In the scatter plot, each channel's cloud rises and then flattens — the diminishing return the curves "
                "in the Curves tab model, campaign by campaign.",
            ]
        st.markdown(L("### O que os dados mostram", "### What the data shows"))
        st.markdown("\n".join(f"- {t}" for t in leitura))

        # ---------------- resumo por campanha + base
        st.markdown(L("### Resumo por campanha", "### Summary by campaign"))
        res = base.groupby("campanha").agg(
            semanas=("semana", "nunique"), gasto_total=("gasto_mil", "sum"), gasto_medio=("gasto_mil", "mean"),
            gasto_min=("gasto_mil", "min"), gasto_max=("gasto_mil", "max"), contas=("contas_abertas", "sum"),
            contas_media=("contas_abertas", "mean")).reset_index()
        res["cac"] = res.gasto_total * 1000 / res.contas.clip(lower=1)
        res["amplitude"] = res.gasto_max / res.gasto_min
        res = res.sort_values("gasto_total", ascending=False)
        res["campanha"] = res.campanha.map(nome)
        st.dataframe(res.rename(columns={
            "campanha": "Campanha", "semanas": "Semanas", "gasto_total": "Investimento (R$ mil)",
            "gasto_medio": "Gasto médio/sem. (R$ mil)", "gasto_min": "Menor gasto/sem.", "gasto_max": "Maior gasto/sem.",
            "contas": "Contas abertas", "contas_media": "Contas/sem.", "cac": "CAC médio (R$)",
            "amplitude": "Maior ÷ menor gasto"}).rename(columns=T),
            hide_index=True, width="stretch",
            column_config={T(c): st.column_config.NumberColumn(format="%.1f") for c in
                           ["Investimento (R$ mil)", "Gasto médio/sem. (R$ mil)", "Menor gasto/sem.", "Maior gasto/sem.",
                            "Contas/sem.", "Maior ÷ menor gasto"]} |
                          {T("CAC médio (R$)"): st.column_config.NumberColumn(format="%.0f"),
                           T("Contas abertas"): st.column_config.NumberColumn(format="%d")})
        st.caption(L("“Maior ÷ menor gasto” mostra quanta variação de verba cada campanha teve. Pouca variação = pontos "
                     "concentrados numa faixa estreita = curva mais difícil de estimar (um dos motivos da penalização).",
                     "“Highest ÷ lowest spend” shows how much budget variation each campaign had. Little variation = "
                     "points bunched in a narrow range = a curve that's harder to estimate (one of the reasons for the "
                     "penalty)."))

        with st.expander(L("Ver a base semanal", "See the weekly data")):
            vista = base.sort_values(["semana", "campanha"], ascending=[False, True]).copy()
            vista["campanha"] = vista.campanha.map(nome)
            vista["tipo"] = vista.tipo.map(V)
            st.dataframe(vista.rename(columns={
                "semana": "Semana", "campanha": "Campanha", "midia": "Mídia", "tipo": "Tipo", "subtipo": "Subtipo",
                "gasto_mil": "Gasto (R$ mil)", "contas_abertas": "Contas abertas"}).rename(columns=T),
                hide_index=True, width="stretch",
                column_config={T("Semana"): st.column_config.DateColumn(format=DFMT_WIDGET)})
            st.download_button(L("Baixar base filtrada (CSV)", "Download filtered data (CSV)"),
                               base.to_csv(index=False, **CSV).encode("utf-8-sig"),
                               "icaro_base_semanal.csv", "text/csv")

# ================================================================== CURVAS
with abas[1]:
    tab = pd.DataFrame([{
        "Campanha": nome(c), "Mídia": c.split(" | ")[0], "Tipo": c.split(" | ")[1], "Subtipo": c.split(" | ")[2],
        "Situação": f"{STATUS[SAT.loc[c, 'status']][1]} {STATUS[SAT.loc[c, 'status']][2]}",
        "β teto (contas/sem.)": a.beta, "γ meia-carga (R$ mil)": a.gamma, "α formato": a.alpha,
        "Formato": (L("C (já nasce deitando)", "C (flattens from the start)") if a.alpha <= 1.05
                    else L("S (demora a engrenar)", "S (slow to take off)")),
        "Janela (semanas)": a.janela, "MAPE treino (%)": a.mape_treino, "MAPE teste (%)": a.mape_teste,
        "MAPE curva final (%)": a.mape_final,
    } for c, a in ajustes.items()])

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(L("Campanhas modeladas", "Campaigns modeled"), len(ajustes))
    k2.metric(L("MAPE médio no treino", "Average train MAPE"), f"{br(tab['MAPE treino (%)'].mean(), 1)}%")
    k3.metric(L("MAPE médio no teste", "Average test MAPE"), f"{br(tab['MAPE teste (%)'].mean(), 1)}%",
              help=L("Teste = últimas 8 semanas, que o modelo nunca viu.",
                     "Test = the last 8 weeks, which the model never saw."))
    k4.metric(L("Janela mais comum", "Most common window"),
              f"{int(tab['Janela (semanas)'].mode().iloc[0])} {L('semanas', 'weeks')}")

    passou = [c for c in ajustes if SAT.loc[c, "status"] == "passou"]
    perto = [c for c in ajustes if SAT.loc[c, "status"] == "perto"]
    if passou:
        st.error(L(f"**{len(passou)} de {len(ajustes)} campanhas passaram do ponto de saturação** "
                   f"(a próxima conta aberta custa mais de R\\$ {br(cac_lim)}): ",
                   f"**{len(passou)} of {len(ajustes)} campaigns are past the saturation point** "
                   f"(the next account opened costs more than R\\$ {br(cac_lim)}): ")
                 + "; ".join(nome(c) for c in passou) + ".", icon="🔻")
    if perto:
        st.warning(L(f"**{len(perto)} perto do limite:** ", f"**{len(perto)} near the limit:** ")
                   + "; ".join(nome(c) for c in perto) + ".", icon="⚠️")
    if not passou and not perto:
        st.success(L(f"Nenhuma campanha saturada com CAC marginal máximo de R\\$ {br(cac_lim)}.",
                     f"No campaign saturated at a maximum marginal CAC of R\\$ {br(cac_lim)}."), icon="✅")

    st.markdown('<div class="nota">' + L(
        'Cada ponto é uma semana. Azul = semanas usadas para treinar, laranja = últimas 8 semanas '
        '(teste), cinza = semanas fora da janela escolhida. A <b>linha azul-clara</b> é a curva de avaliação, '
        'treinada sem o teste — é dela que saem os MAPEs. A <b>linha escura</b> é a curva final, reajustada com '
        'a mesma janela até a semana mais recente (incluindo o teste): é ela que decide se a campanha está '
        'saturada e alimenta a calculadora de verba. A linha pontilhada é a curva além do maior gasto já '
        'testado — ali é chute do modelo. A ⭐ é o gasto de hoje (média das últimas 4 semanas) e a faixa vermelha começa '
        'no gasto de saturação.',
        'Each dot is a week. Blue = weeks used for training, orange = the last 8 weeks (test), grey = weeks '
        'outside the chosen window. The <b>light-blue line</b> is the evaluation curve, trained without the '
        'test — the MAPEs come from it. The <b>dark line</b> is the final curve, refitted with the same window '
        'up to the most recent week (including the test): it decides whether the campaign is saturated and feeds '
        'the budget calculator. The dotted line is the curve beyond the highest spend ever tested — there it\'s the '
        'model guessing. The ⭐ is today\'s spend (average of the last 4 weeks) and the red band starts at the '
        'saturation spend.') + '</div>', unsafe_allow_html=True)

    cols = st.columns(2)
    for i, (c, a) in enumerate(ajustes.items()):
        with cols[i % 2]:
            st.plotly_chart(grafico_curva(c, a, extra=marcas_saturacao(c, a)), width="stretch", key=f"curva_{c}")

    st.markdown(L("### Coeficientes", "### Coefficients"))
    st.dataframe(
        tab.drop(columns=["Mídia", "Tipo", "Subtipo"]).rename(columns=T), hide_index=True, width="stretch",
        column_config={
            T("β teto (contas/sem.)"): st.column_config.NumberColumn(format="%.0f"),
            T("γ meia-carga (R$ mil)"): st.column_config.NumberColumn(format="%.1f"),
            T("α formato"): st.column_config.NumberColumn(format="%.2f"),
            T("MAPE treino (%)"): st.column_config.NumberColumn(format="%.1f"),
            T("MAPE teste (%)"): st.column_config.NumberColumn(format="%.1f"),
            T("MAPE curva final (%)"): st.column_config.NumberColumn(format="%.1f"),
        })
    st.caption(L("β, γ e α são da curva final (a que vale para as recomendações). MAPE de treino e de teste vêm da "
                 "curva de avaliação; o MAPE da curva final é medido nas próprias semanas que ela usou.",
                 "β, γ and α come from the final curve (the one the recommendations use). Train and test MAPE come "
                 "from the evaluation curve; the final curve's MAPE is measured on the very weeks it used."))
    st.download_button(L("Baixar coeficientes (CSV)", "Download coefficients (CSV)"),
                       tab.rename(columns=T).to_csv(index=False, **CSV).encode("utf-8-sig"),
                       "icaro_coeficientes.csv", "text/csv")

# ================================================================== SATURAÇÃO
with abas[2]:
    st.markdown('<div class="caixa">' + L(
        f"""Uma campanha <b>satura</b> quando a <b>próxima</b> conta aberta fica cara demais.
    Aqui o limite é um CAC marginal de <b>R$ {br(cac_lim)}</b> (ajuste na barra lateral). O <b>gasto de saturação</b>
    é o gasto semanal em que a curva cruza esse limite. <b>Gasto de hoje</b> = média das últimas 4 semanas.""",
        f"""A campaign <b>saturates</b> when the <b>next</b> account opened gets too expensive.
    Here the limit is a marginal CAC of <b>R$ {br(cac_lim)}</b> (adjust it in the sidebar). The <b>saturation
    spend</b> is the weekly spend at which the curve crosses that limit. <b>Today's spend</b> = average of the last
    4 weeks.""") + "</div>", unsafe_allow_html=True)

    n_status = sat.status.value_counts()
    s1, s2, s3 = st.columns(3)
    for col, chave in zip((s1, s2, s3), ("espaço", "perto", "passou")):
        cor, icone, rotulo = STATUS[chave]
        col.markdown(f"<div style='font-size:0.9rem'><span style='color:{cor}'>{icone}</span> {rotulo}</div>"
                     f"<div style='font-size:2rem; font-weight:700'>{n_status.get(chave, 0)}</div>",
                     unsafe_allow_html=True)

    # gráfico: onde cada campanha está em relação ao ponto de saturação
    fig = go.Figure()
    s_plot = sat.copy()
    s_plot["pct"] = (s_plot.razao.replace(np.inf, 3.0).clip(upper=3.0) * 100)
    for chave, (cor, icone, rotulo) in STATUS.items():
        d = s_plot[s_plot.status == chave]
        fig.add_bar(y=[nome(c) for c in d.campanha], x=d.pct, orientation="h", name=f"{icone} {rotulo}", marker_color=cor,
                    marker_line=dict(width=0), width=0.55,
                    customdata=np.stack([d.gasto_hoje, d.gasto_sat.fillna(np.nan), d.cac_marg], axis=-1),
                    text=[f"{icone} {'>' if v >= 300 else ''}{br(v)}%" for v in d.pct], textposition="outside",
                    hovertemplate=L("<b>%{y}</b><br>Gasto hoje: R$ %{customdata[0]:.1f} mil<br>"
                                    "Gasto de saturação: R$ %{customdata[1]:.1f} mil<br>"
                                    "CAC marginal hoje: R$ %{customdata[2]:.0f}",
                                    "<b>%{y}</b><br>Spend today: R$ %{customdata[0]:.1f}K<br>"
                                    "Saturation spend: R$ %{customdata[1]:.1f}K<br>"
                                    "Marginal CAC today: R$ %{customdata[2]:.0f}") + "<extra></extra>")
    fig.add_vline(x=100, line=dict(color=CINZA_ESC, width=1.5, dash="dash"),
                  annotation_text=L("ponto de saturação", "saturation point"), annotation_position="top")
    fig.update_layout(**{**LAYOUT, "height": 80 + 38 * len(sat), "margin": dict(l=10, r=60, t=30, b=10)},
                      barmode="overlay", showlegend=False)
    fig.update_xaxes(title=L("Gasto de hoje como % do gasto de saturação", "Today's spend as % of saturation spend"),
                     ticksuffix="%", range=[0, max(s_plot.pct.max(), 100) * 1.15], **EIXO)
    fig.update_yaxes(categoryorder="array", categoryarray=[nome(c) for c in sat.campanha],
                     **{**EIXO, "showgrid": False})
    st.plotly_chart(fig, width="stretch")

    tabela_sat = pd.DataFrame({
        "Campanha": [nome(c) for c in sat.campanha],
        "Situação": [f"{STATUS[s][1]} {STATUS[s][2]}" for s in sat.status],
        "Gasto hoje (R$ mil/sem.)": sat.gasto_hoje.round(1),
        "Gasto de saturação (R$ mil/sem.)": sat.gasto_sat.round(1),
        "CAC médio hoje (R$)": sat.cac_medio.round(0),
        "CAC marginal hoje (R$)": sat.cac_marg.round(0),
    })
    st.dataframe(tabela_sat.rename(columns=T), hide_index=True, width="stretch")

    st.markdown(L("### Olhando uma campanha de perto", "### A closer look at one campaign"))
    c_sel = st.selectbox(L("Campanha", "Campaign"), list(ajustes.keys()), key="sat_sel", format_func=nome)
    a = ajustes[c_sel]
    g_hoje, _ = atual(c_sel)
    x_sat = M.gasto_saturacao(a, cac_lim, x_max_campanha(c_sel) * 5)

    cc1, cc2 = st.columns(2)
    with cc1:
        st.plotly_chart(grafico_curva(c_sel, a, extra=marcas_saturacao(c_sel, a), altura=470), width="stretch")
    with cc2:
        xs = np.linspace(max(x_max_campanha(c_sel) * 0.02, 0.5), x_max_campanha(c_sel) * 1.4, 300)
        cac_m = 1000 / np.maximum(a.marginal(xs), 1e-9)
        f2 = go.Figure()
        f2.add_scatter(x=xs, y=cac_m, mode="lines", name=L("CAC marginal", "Marginal CAC"),
                       line=dict(color=AZUL_ESC, width=2.5),
                       hovertemplate=L("Gasto: R$ %{x:.1f} mil<br>Próxima conta custa R$ %{y:.0f}",
                                       "Spend: R$ %{x:.1f}K<br>Next account costs R$ %{y:.0f}") + "<extra></extra>")
        f2.add_hline(y=cac_lim, line=dict(color=STATUS["passou"][0], width=1.5, dash="dash"),
                     annotation_text=f"{L('limite', 'limit')} R$ {br(cac_lim)}", annotation_position="top left")
        f2.add_scatter(x=[g_hoje], y=[1000 / float(a.marginal(g_hoje))], mode="markers", name=L("Hoje", "Today"),
                       marker=dict(size=14, color="#f2b233", symbol="star", line=dict(width=1.5, color="#333")),
                       hovertemplate=L("Hoje: próxima conta custa R$ %{y:.0f}",
                                       "Today: next account costs R$ %{y:.0f}") + "<extra></extra>")
        lay(f2, height=450, showlegend=False,
                         title=dict(text=L("<b>Quanto custa a próxima conta aberta</b><br><span style='font-size:12px'>"
                                           "CAC marginal conforme o gasto semanal sobe</span>",
                                           "<b>What the next account opened costs</b><br><span style='font-size:12px'>"
                                           "marginal CAC as weekly spend rises</span>"), x=0, font=dict(size=14)))
        f2.update_xaxes(title=X_GASTO, **EIXO)
        f2.update_yaxes(title=L("CAC marginal (R$)", "Marginal CAC (R$)"), range=[0, cac_lim * 3], **EIXO)
        st.plotly_chart(f2, width="stretch")

# ================================================================== CALCULADORA DE VERBA
def md(t):
    """Escapa o cifrão, que no markdown do Streamlit viraria fórmula."""
    return t.replace("$", "\\$")


def reais(v, casas=0):
    return f"R$ {br(v, casas)}"


def vezes(v, casas=2):
    return f"{br(v, casas)}×"


camps = list(ajustes.keys())
lista_aj = [ajustes[c] for c in camps]
hoje = np.array([atual(c)[0] for c in camps])
teto = np.array([x_max_campanha(c) * 1.3 for c in camps])
total_hoje = float(hoje.sum())
mes_plano = (ULT + pd.Timedelta(days=7)).to_period("M")
SEM_MES = mes_plano.days_in_month / 7
MESES = i18n.MESES_EN if EN else i18n.MESES_PT


@st.cache_data
def fronteira(campanhas: tuple, lam: float, jan_max: int, pesos: tuple, piso: tuple, ltv: tuple, rec: tuple, marg: tuple,
              fator: tuple):
    ajs = ajustar(campanhas, lam, jan_max)
    return P.fronteira([replace(ajs[c], beta=ajs[c].beta * f) for c, f in zip(campanhas, fator)], np.array(pesos), teto, np.array(piso), np.array(ltv),
                       np.array(rec), np.array(marg))


with abas[3]:
    st.markdown(L("### Calculadora de verba do mês", "### Monthly budget calculator"))
    st.markdown('<div class="caixa">' + L(
        "Você diz <b>quanto a área tem para investir no mês</b> e ela responde quanto pôr em cada campanha, quantas "
        "contas isso traz e se a conta fecha (CAC, ROAS, LTV:CAC). No projeto original isso era uma planilha ligada "
        "às curvas; aqui ela roda direto no app.",
        "You enter <b>how much the team has to spend this month</b> and it answers how much to put in each campaign, "
        "how many accounts that brings and whether it pays off (CAC, ROAS, LTV:CAC). In the original project this was "
        "a spreadsheet fed by the curves; here it runs right in the app.") + '</div>', unsafe_allow_html=True)

    e1, e2 = st.columns([1, 1])
    with e2:
        objetivo = st.radio(L("O que buscar com a verba", "What to aim for with the budget"), ["valor", "contas"],
                            format_func=lambda k: {"valor": L("Mais valor (LTV)", "Most value (LTV)"),
                                                   "contas": L("Mais contas", "Most accounts")}[k],
                            horizontal=True,
                            help=L("Mais valor: prefere contas que rendem mais ao longo da vida, mesmo que venham menos. "
                                   "Mais contas: conta é conta, não importa o produto.",
                                   "Most value: prefers accounts that earn more over their lifetime, even if fewer. "
                                   "Most accounts: every account counts the same, whatever the product."))
        manter_min = st.checkbox(L("Manter no mínimo 30% do gasto de hoje",
                                   "Keep at least 30% of today's spend"), value=True)
    piso = hoje * 0.3 if manter_min else np.zeros(len(camps))
    v_min = int(np.ceil(max(piso.sum(), teto.sum() * 0.05) * SEM_MES))
    v_max = int(np.floor(teto.sum() * SEM_MES))
    with e1:
        orc_mes = campo_reais(
            st, L(f"Verba total de {MESES[mes_plano.month - 1]}/{mes_plano.year} (R$)",
                  f"Total budget for {MESES[mes_plano.month - 1]} {mes_plano.year} (R$)"),
            int(np.clip(round(total_hoje * SEM_MES), v_min, v_max)), v_min, v_max, "verba_mes",
            ajuda=L(f"Começa no ritmo das últimas 4 semanas ({brl(total_hoje)} por semana).",
                   f"Starts at the pace of the last 4 weeks ({brl(total_hoje)} per week)."))
        meta = st.number_input(L("Meta de contas no mês (opcional)", "Target accounts for the month (optional)"),
                               min_value=0, value=0, step=500)

    with st.expander(L("Quanto vale uma conta (premissas de LTV, dá para editar)",
                       "What an account is worth (LTV assumptions, editable)")):
        C_REC, C_MAR, C_VID = (L("Receita por mês (R$)", "Revenue per month (R$)"), L("Margem (%)", "Margin (%)"),
                               L("Tempo de vida (meses)", "Lifetime (months)"))
        tipos = sorted({c.split(" | ")[1] for c in camps})
        prem0 = pd.DataFrame([P.PREMISSAS[t] for t in tipos], columns=[C_REC, C_MAR, C_VID],
                             index=pd.Index([V(t) for t in tipos], name=L("Produto", "Product")))
        prem = st.data_editor(prem0, width="stretch", key=f"premissas_{i18n.idioma()}", column_config={
            C_REC: st.column_config.NumberColumn(min_value=1.0, max_value=5000.0, format="%.0f", required=True),
            C_MAR: st.column_config.NumberColumn(min_value=1.0, max_value=100.0, format="%.0f", required=True),
            C_VID: st.column_config.NumberColumn(min_value=1, max_value=240, format="%d", required=True)})
        st.caption(L("LTV = receita por mês × margem × tempo de vida. São valores inventados para o exemplo, sem desconto "
                     "de dinheiro no tempo. Com dado real, o LTV viria de um modelo, como o da Cassandra.",
                     "LTV = revenue per month × margin × lifetime. These are made-up example values, with no discounting. "
                     "With real data, LTV would come from a model, like the one in Cassandra."))
    with st.expander(L("Ajuste com MMM ou GeoLift (opcional)", "MMM or GeoLift adjustment (optional)")):
        st.markdown(L("A curva conta toda conta que chegou pela campanha, mas parte dessas pessoas abriria a conta de qualquer jeito. "
                      "Um MMM (como o Prisma) ou um GeoLift (como o Multiverso) estima **quanto é incremental**. Informe aqui e a "
                      "verba se redistribui.",
                      "The curve counts every account that came through the campaign, but some of those people would have opened one "
                      "anyway. An MMM (like Prisma) or a GeoLift (like Multiverso) estimates **how much is incremental**. Enter it "
                      "here and the budget is redistributed."))
        midias_c = sorted({c.split(" | ")[0] for c in camps})
        inc = st.data_editor(pd.DataFrame([[100] * len(midias_c)], columns=midias_c,
                                          index=[L("Contas incrementais (%)", "Incremental accounts (%)")]),
                             width="stretch", key=f"incremental_{i18n.idioma()}", column_config={
                                 m: st.column_config.NumberColumn(min_value=1, max_value=100, format="%d", required=True)
                                 for m in midias_c})
        st.caption(L("100% = sem ajuste.", "100% = no adjustment."))
    fator = np.array([float(inc.iloc[0][c.split(" | ")[0]]) / 100 for c in camps])
    # menos contas incrementais = curva mais baixa; CAC, ROAS e a divisão da verba acompanham
    lista_aj = [replace(ajustes[c], beta=ajustes[c].beta * f) for c, f in zip(camps, fator)]
    if (fator < 1).any():
        st.info(L("Ajuste ligado: contas, CAC, ROAS e LTV desta aba e do plano do ano consideram só o que é **incremental**.",
                  "Adjustment on: accounts, CAC, ROAS and LTV in this tab and in the annual plan count only what is "
                  "**incremental**."), icon="🔗")
    valor = {t: P.valor_por_conta(*prem.loc[V(t)]) for t in tipos}
    ltv, rec12, marg_mes = (np.array([valor[c.split(" | ")[1]][k] for c in camps])
                            for k in ("ltv", "receita_12m", "margem_mes"))
    pesos = ltv if objetivo == "valor" else np.ones(len(camps))

    orc = orc_mes / SEM_MES
    x_opt = M.alocar_verba(lista_aj, orc, teto, piso, pesos=pesos)
    x_prop = hoje * orc / total_hoje
    prever = lambda x: np.array([float(a.prever(v)) for a, v in zip(lista_aj, x)])
    n_opt, n_prop = prever(x_opt), prever(x_prop)
    r_opt = P.resumo(x_opt, n_opt, ltv, rec12, marg_mes)
    r_prop = P.resumo(x_prop, n_prop, ltv, rec12, marg_mes)
    FR = fronteira(tuple(camps), lam, jan_max, tuple(pesos), tuple(piso), tuple(ltv), tuple(rec12), tuple(marg_mes),
                   tuple(fator))

    def dif(k, casas=1):
        d = (r_opt[k] / r_prop[k] - 1) * 100
        return f"{br(d, casas)}%" if round(d, casas) != 0 else None

    st.markdown(L("#### O que essa verba traz", "#### What this budget brings"))
    vs = L("A variação compara com gastar a mesma verba na divisão de hoje.",
           "The change compares with spending the same budget on today's split.")
    k = st.columns(4)
    k[0].metric(L("Contas no mês", "Accounts in the month"), br(r_opt["contas"] * SEM_MES), dif("contas"), help=vs)
    k[1].metric(L("CAC", "CAC"), reais(r_opt["cac"]), dif("cac"), delta_color="inverse",
                help=L("Verba ÷ contas novas. ", "Budget ÷ new accounts. ") + vs)
    k[2].metric(L("ROAS ponderado (12 meses)", "Blended ROAS (12 months)"), vezes(r_opt["roas"]), dif("roas"),
                help=L("Receita de 12 meses de todas as contas ÷ verba total. Campanha grande pesa mais. ",
                       "12-month revenue from all accounts ÷ total budget. Bigger campaigns weigh more. ") + vs)
    k[3].metric("LTV:CAC", vezes(r_opt["ltv_cac"]), dif("ltv_cac"),
                help=L("Quantas vezes o valor da conta paga o custo dela. No mercado, 3 é uma referência comum. ",
                       "How many times an account's value covers its cost. 3 is a common market rule of thumb. ") + vs)
    k = st.columns(4)
    k[0].metric(L("LTV médio por conta", "Average LTV per account"), reais(r_opt["ltv_medio"]), dif("ltv_medio"), help=vs)
    k[1].metric(L("Tempo para se pagar", "Payback"), f"{br(r_opt['payback'], 1)} {L('meses', 'months')}", dif("payback"),
                delta_color="inverse", help=L("Meses de margem até cobrir o CAC. ", "Months of margin to cover CAC. ") + vs)
    k[2].metric(L("LTV menos verba", "LTV minus budget"), brl(r_opt["resultado_mil"] * SEM_MES), dif("resultado_mil"),
                help=L("O que sobra do valor das contas depois de pagar a mídia. ",
                       "What's left of the accounts' value after paying for media. ") + vs)
    k[3].metric(L("ROAS médio simples", "Simple average ROAS"), vezes(r_opt["roas_simples"]),
                help=L("Média do ROAS das campanhas, todas com o mesmo peso. Fica ao lado do ponderado para comparar: "
                       "campanha pequena com ROAS alto infla a média simples.",
                       "Average of the campaigns' ROAS, all with equal weight. It sits next to the blended one for "
                       "comparison: a small campaign with high ROAS inflates the simple average."))

    lim = P.limite_que_se_paga(FR)
    if lim is not None and orc > lim * 1.02:
        st.warning(md(L(f"**Nem toda essa verba se paga.** Acima de cerca de {brl(lim * SEM_MES)} no mês, cada real a mais "
                        f"volta como menos de R$ 1 de LTV. São uns {brl((orc - lim) * SEM_MES)} que valem mais guardados "
                        "ou num canal novo em teste.",
                        f"**Not all of this budget pays off.** Above roughly {brl(lim * SEM_MES)} in the month, each extra "
                        f"real returns less than R$ 1 of LTV. That's about {brl((orc - lim) * SEM_MES)} better saved or "
                        "put into testing a new channel.")), icon="⚠️")
    else:
        ate = md(L(f" Dá para ir até cerca de {brl(lim * SEM_MES)} no mês antes de o próximo real parar de se pagar.",
                   f" You can go up to roughly {brl(lim * SEM_MES)} in the month before the next real stops paying off."
                   )) if lim else ""
        st.success(L("**A verba inteira se paga** pelo LTV.", "**The whole budget pays off** on LTV.") + ate, icon="✅")
    if meta:
        nec = P.gasto_para_meta(FR, meta / SEM_MES)
        if nec is None:
            st.error(L(f"**A meta de {br(meta)} contas não cabe nessas campanhas**, nem com todas no limite de gasto. "
                       "Precisa de canal novo ou de meta menor.",
                       f"**The {br(meta)}-account target doesn't fit these campaigns**, even with all of them at the "
                       "spending cap. It takes a new channel or a lower target."), icon="🎯")
        else:
            d = nec - orc
            txt = (L(f"faltam {brl(d * SEM_MES)}", f"{brl(d * SEM_MES)} short") if d > 0 else
                   L(f"sobram {brl(-d * SEM_MES)}", f"{brl(-d * SEM_MES)} to spare"))
            st.info(md(L(f"**Para {br(meta)} contas** a verba precisa ser de cerca de {brl(nec * SEM_MES)}: {txt}.",
                         f"**For {br(meta)} accounts** the budget needs to be about {brl(nec * SEM_MES)}: {txt}.")),
                    icon="🎯")

    # ---------------- quanto pôr em cada campanha
    st.markdown(L("#### Quanto pôr em cada campanha", "#### How much to put in each campaign"))
    maior = np.array([x_max_campanha(c) for c in camps])
    var = x_opt / hoje - 1
    marg_opt = np.array([float(a.marginal(v)) for a, v in zip(lista_aj, x_opt)])
    ret_marg = marg_opt * ltv / 1000
    acao = [L("▲ Aumentar", "▲ Increase") if v > 0.1 else (L("▼ Reduzir", "▼ Reduce") if v < -0.1 else
            L("● Manter", "● Keep")) for v in var]
    fora = x_opt > maior * 1.001
    tab_plano = pd.DataFrame({
        "Campanha": [nome(c) for c in camps], "O que fazer": acao,
        "Hoje (R$ mil/mês)": hoje * SEM_MES, "Plano (R$ mil/mês)": x_opt * SEM_MES, "Variação (%)": var * 100,
        "Contas no mês": n_opt * SEM_MES, "CAC (R$)": x_opt * 1000 / np.maximum(n_opt, 1e-9),
        "CAC da próxima conta (R$)": 1000 / np.maximum(marg_opt, 1e-9), "LTV (R$)": ltv,
        "LTV:CAC": n_opt * ltv / np.maximum(x_opt * 1000, 1e-9),
        "ROAS 12 meses": n_opt * rec12 / np.maximum(x_opt * 1000, 1e-9),
        "ROAS marginal": marg_opt * rec12 / 1000, "Volta do próximo R$ 1 (LTV)": ret_marg,
    })
    # sem gasto não existe CAC nem ROAS: fica vazio
    tab_plano.loc[x_opt < 0.05, ["CAC (R$)", "CAC da próxima conta (R$)", "LTV:CAC", "ROAS 12 meses", "ROAS marginal",
                                 "Volta do próximo R$ 1 (LTV)"]] = np.nan
    ordem = np.argsort(-(x_opt - hoje))
    casas = {"Variação (%)": "%+.0f", "LTV:CAC": "%.2f", "ROAS 12 meses": "%.2f", "ROAS marginal": "%.2f",
             "Volta do próximo R$ 1 (LTV)": "%.2f"}
    fig = go.Figure()
    camps_o = [nome(camps[i]) for i in ordem]
    fig.add_bar(y=camps_o, x=(hoje * SEM_MES)[ordem], orientation="h", name=L("Hoje", "Today"), marker_color=CINZA,
                hovertemplate="%{y}<br>" + L("Hoje: R$ %{x:.0f} mil", "Today: R$ %{x:.0f}K") + "<extra></extra>")
    fig.add_bar(y=camps_o, x=(x_opt * SEM_MES)[ordem], orientation="h", name=L("Plano", "Plan"), marker_color=AZUL,
                hovertemplate="%{y}<br>" + L("Plano: R$ %{x:.0f} mil", "Plan: R$ %{x:.0f}K") + "<extra></extra>")
    lay(fig, height=130 + 42 * len(camps), margin=dict(l=10, r=10, t=40, b=10), barmode="group", bargap=0.3,
        bargroupgap=0.08, legend=dict(orientation="h", y=1.01, yanchor="bottom", x=0))
    fig.update_xaxes(title=L("R$ mil no mês", "R$ K in the month"), **EIXO)
    fig.update_yaxes(autorange="reversed", **{**EIXO, "showgrid": False})
    st.plotly_chart(fig, width="stretch")
    vista_plano = tab_plano.iloc[ordem].rename(columns=T)
    st.dataframe(vista_plano, hide_index=True, width="stretch", column_config={
        T(c): st.column_config.NumberColumn(format=casas.get(c, "%.0f")) for c in tab_plano.columns[2:]})
    st.caption(md(L("“Volta do próximo R$ 1” abaixo de 1: o próximo real nessa campanha não se paga. Se ela segue no plano, é "
                    "pelo mínimo de 30% ou porque a verba informada passa do que as campanhas aguentam. Cada campanha vai no "
                    "máximo até 30% acima do maior gasto que já teve.",
                    "“Return on the next R$ 1” below 1: the next real in that campaign doesn't pay off. If it's still in the "
                    "plan, it's because of the 30% minimum or because the budget exceeds what the campaigns can take. Each "
                    "campaign goes at most 30% above the highest spend it has had.")))
    st.download_button(L("Baixar o plano do mês (CSV)", "Download the monthly plan (CSV)"),
                       vista_plano.round(2).to_csv(index=False, **CSV).encode("utf-8-sig"), "icaro_plano_mes.csv", "text/csv")

    # ---------------- até onde vale subir a verba
    st.markdown(L("#### Até onde vale subir a verba", "#### How far it pays to raise the budget"))
    fv = go.Figure()
    fv.add_scatter(x=FR.gasto_mil * SEM_MES / 1000, y=FR.retorno_marginal, mode="lines",
                   line=dict(color=AZUL_ESC, width=2.5),
                   hovertemplate=L("Verba: R$ %{x:,.2f} milhões<br>Próximo R$ 1 volta como R$ %{y:.2f}",
                                   "Budget: R$ %{x:,.2f}M<br>Next R$ 1 returns R$ %{y:.2f}") + "<extra></extra>")
    fv.add_hline(y=1, line=dict(color=STATUS["passou"][0], width=1.5, dash="dash"),
                 annotation_text=L("abaixo daqui não se paga", "below this it doesn't pay off"),
                 annotation_position="bottom left")
    fv.add_vline(x=orc_mes / 1000, line=dict(color="#f2b233", width=2),
                 annotation_text=L("sua verba", "your budget"), annotation_position="top right")
    lay(fv, height=330, showlegend=False, margin=dict(l=10, r=10, t=40, b=10))
    fv.update_xaxes(title=L("Verba do mês (R$ milhões)", "Monthly budget (R$ M)"), tickformat=",.1f", **EIXO)
    fv.update_yaxes(title=L("LTV por R$ 1 a mais", "LTV per extra R$ 1"), rangemode="tozero", **EIXO)
    st.plotly_chart(fv, width="stretch")

    # ---------------- com quem o Ícaro conversa
    st.markdown(L("#### Como este projeto conversa com os outros", "#### How this project connects to the others"))
    st.markdown(L("""
Cada projeto responde uma parte da mesma pergunta: **onde pôr a verba de mídia?**

1. [**Dashboard Inteligente**](https://dashboardinteligente.streamlit.app/) mostra o que mudou e em qual campanha.
2. **Ícaro** (você está aqui) divide a verba do mês entre as campanhas.
3. [**Multiverso**](https://multiverso-geolift.streamlit.app/) testa numa região e mede quanto a mídia trouxe de verdade.
4. [**Prisma**](https://prisma-mmm.streamlit.app/), o MMM, junta todas as mídias, o efeito que fica para as semanas
   seguintes e os fatores de fora. O resultado do Multiverso ajuda a calibrar o Prisma.

O que sai do Prisma ou do Multiverso volta para cá no **ajuste com MMM ou GeoLift**, no começo desta aba. Os projetos usam
bases sintéticas diferentes, então a ligação é de método: os números de um não entram sozinhos no outro.
""", """
Each project answers part of the same question: **where should the media budget go?**

1. [**Smart Dashboard**](https://dashboardinteligente.streamlit.app/?lang=en) shows what changed and in which campaign.
2. **Ícaro** (you are here) splits the monthly budget across campaigns.
3. [**Multiverso**](https://multiverso-geolift.streamlit.app/) tests in a region and measures what the media really brought.
4. [**Prisma**](https://prisma-mmm.streamlit.app/?lang=en), the MMM, brings together all channels, the effect that carries over
   into the following weeks and outside factors. The Multiverso result helps calibrate Prisma.

What comes out of Prisma or Multiverso feeds back here through the **MMM or GeoLift adjustment** at the top of this tab. The
projects use different synthetic datasets, so the link is in the method: one's numbers don't flow into the other on their own.
"""))

# ================================================================== PERFORMANCE DE MÍDIA
def funil(d):
    """Métricas de mídia de um recorte já somado (gasto em R$ mil)."""
    g = d.gasto_mil * 1000
    return dict(cpm=g / d.impressoes * 1000, ctr=d.cliques / d.impressoes * 100, cpc=g / d.cliques,
                conv=d.contas_abertas / d.cliques * 100, cac=g / d.contas_abertas)


SOMAR = ["gasto_mil", "impressoes", "cliques", "contas_abertas"]
with abas[7]:
    st.markdown(L("### Performance de mídia", "### Media performance"))
    st.markdown(L("O caminho do real investido até a conta aberta: **impressão → clique → conta**.",
                  "The path from the real invested to the account opened: **impression → click → account**."))
    f1, f2 = st.columns([1, 2])
    with f1:
        n_sem = st.selectbox(L("Período", "Period"), [4, 8, 13, 26],
                             format_func=lambda n: L(f"Últimas {n} semanas", f"Last {n} weeks"),
                             help=L("Sempre comparado com o mesmo número de semanas logo antes.",
                                    "Always compared with the same number of weeks right before."))
    with f2:
        foco = st.selectbox(L("Campanha", "Campaign"), [""] + list(ajustes), key="perf_camp",
                            format_func=lambda c: nome(c) if c else L("Todas as escolhidas", "All selected"))
    sel = df[df.campanha.isin([foco] if foco else list(ajustes))]
    sems = np.sort(df.semana.unique())
    agora, antes = sel[sel.semana.isin(sems[-n_sem:])], sel[sel.semana.isin(sems[-2 * n_sem:-n_sem])]
    sa, sb = agora[SOMAR].sum(), antes[SOMAR].sum()
    fa_, fb_ = funil(sa), funil(sb)
    pct = lambda a, b: f"{br((a / b - 1) * 100, 1)}%"
    k = st.columns(4)
    k[0].metric(L("Investimento", "Spend"), brl(sa.gasto_mil), pct(sa.gasto_mil, sb.gasto_mil), delta_color="off")
    k[1].metric(L("Impressões", "Impressions"), f"{br(sa.impressoes / 1e6, 1)} {L('mi', 'M')}", pct(sa.impressoes, sb.impressoes))
    k[2].metric(L("Cliques", "Clicks"), f"{br(sa.cliques / 1e3, 1)}{MIL}", pct(sa.cliques, sb.cliques))
    k[3].metric(L("Contas abertas", "Accounts opened"), br(sa.contas_abertas), pct(sa.contas_abertas, sb.contas_abertas))
    k = st.columns(5)
    for col, (ch, rotulo, txt, inv, aj_) in zip(k, [
        ("cpm", "CPM", reais(fa_["cpm"], 2), True, L("Custo de mil impressões.", "Cost per thousand impressions.")),
        ("ctr", "CTR", f"{br(fa_['ctr'], 2)}%", False, L("De cada 100 impressões, quantas viram clique.",
                                                       "Out of 100 impressions, how many become a click.")),
        ("cpc", "CPC", reais(fa_["cpc"], 2), True, L("Custo de cada clique.", "Cost per click.")),
        ("conv", L("Conversão", "Conversion"), f"{br(fa_['conv'], 2)}%", False,
         L("De cada 100 cliques, quantos viram conta aberta.", "Out of 100 clicks, how many become an account.")),
        ("cac", "CAC", reais(fa_["cac"]), True, L("Custo de cada conta aberta.", "Cost per account opened."))]):
        col.metric(rotulo, txt, pct(fa_[ch], fb_[ch]), delta_color="inverse" if inv else "normal", help=aj_)

    # ---------------- por que o CAC mudou
    st.markdown(L("#### Por que o CAC mudou", "#### Why CAC changed"))
    # CAC = CPM ÷ (1000 × CTR × conversão). Com média logarítmica, as três partes somam exatamente a variação.
    dc = fa_["cac"] - fb_["cac"]
    ml = fa_["cac"] if abs(dc) < 1e-9 else dc / np.log(fa_["cac"] / fb_["cac"])
    partes = {"cpm": ml * np.log(fa_["cpm"] / fb_["cpm"]), "ctr": -ml * np.log(fa_["ctr"] / fb_["ctr"]),
              "conv": -ml * np.log(fa_["conv"] / fb_["conv"])}
    rotp = {"cpm": L("Preço da mídia (CPM)", "Media price (CPM)"), "ctr": L("Anúncio (CTR)", "Ad (CTR)"),
            "conv": L("Depois do clique (conversão)", "After the click (conversion)")}
    fw = go.Figure(go.Waterfall(
        x=[L("CAC antes", "CAC before"), *[rotp[p] for p in partes], L("CAC agora", "CAC now")],
        y=[fb_["cac"], *partes.values(), 0], measure=["absolute", "relative", "relative", "relative", "total"],
        text=[reais(fb_["cac"]), *[("+" if v >= 0 else "−") + reais(abs(v), 1) for v in partes.values()], reais(fa_["cac"])],
        textposition="outside", increasing_marker_color=STATUS["passou"][0], decreasing_marker_color=STATUS["espaço"][0],
        totals_marker_color=AZUL, connector_line_color="rgba(128,128,128,0.4)", hoverinfo="skip"))
    pts = np.cumsum([fb_["cac"], *partes.values()])
    folga = max(np.ptp(pts), fa_["cac"] * 0.02)
    lay(fw, height=340, showlegend=False, margin=dict(l=10, r=10, t=20, b=10))
    fw.update_yaxes(title="R$", range=[max(pts.min() - folga * 1.2, 0), pts.max() + folga * 0.6], **EIXO)
    st.plotly_chart(fw, width="stretch")
    dica = {
        ("cpm", 1): L("O leilão ficou mais caro. Vale olhar público, horário e concorrência.",
                      "The auction got pricier. Worth checking audience, scheduling and competition."),
        ("ctr", 1): L("Menos gente clica no anúncio. Costuma ser criativo cansado ou público repetido.",
                      "Fewer people click the ad. Usually tired creative or an overexposed audience."),
        ("conv", 1): L("O clique vem, mas não vira conta. Vale olhar página, oferta e cadastro.",
                       "Clicks come in but don't become accounts. Worth checking landing page, offer and sign-up."),
        ("cpm", -1): L("O leilão ficou mais barato.", "The auction got cheaper."),
        ("ctr", -1): L("O anúncio está chamando mais clique.", "The ad is drawing more clicks."),
        ("conv", -1): L("O clique está virando conta com mais frequência.", "Clicks are turning into accounts more often."),
    }
    if abs(fa_["cac"] / fb_["cac"] - 1) < 0.02:
        st.info(L("**O CAC praticamente não mudou** entre os dois períodos.", "**CAC barely changed** between the two periods."))
    else:
        sinal = 1 if dc > 0 else -1
        vilao = max(partes, key=lambda p: partes[p] * sinal)
        frase = L(f"**O CAC {'subiu' if sinal > 0 else 'caiu'} {reais(abs(dc))}** e o que mais pesou foi "
                  f"**{rotp[vilao]}**. ",
                  f"**CAC went {'up' if sinal > 0 else 'down'} {reais(abs(dc))}** and the biggest driver was "
                  f"**{rotp[vilao]}**. ")
        (st.warning if sinal > 0 else st.success)(md(frase + dica[(vilao, sinal)]))
    st.caption(L("O eixo não começa no zero, para dar para ver as partes. Vermelho encarece, verde barateia.",
                 "The axis doesn't start at zero, so the parts are visible. Red adds cost, green reduces it."))

    # ---------------- comparar mídias e campanhas
    st.markdown(L("#### Mídias e campanhas lado a lado", "#### Channels and campaigns side by side"))
    por = st.radio(L("Ver por", "View by"), ["midia", "campanha"], horizontal=True, key="perf_por",
                   format_func=lambda v: {"midia": L("Mídia", "Channel"), "campanha": L("Campanha", "Campaign")}[v])
    tb = df[df.campanha.isin(list(ajustes)) & df.semana.isin(sems[-n_sem:])].groupby(por)[SOMAR].sum()
    tb = tb.sort_values("gasto_mil", ascending=False)
    ft = funil(tb)
    st.dataframe(pd.DataFrame({
        T("Mídia") if por == "midia" else T("Campanha"): [nome(i) for i in tb.index],
        T("Investimento (R$ mil)"): tb.gasto_mil.values, L("Impressões (mil)", "Impressions (K)"): tb.impressoes.values / 1000,
        "CPM (R$)": ft["cpm"].values, "CTR (%)": ft["ctr"].values, "CPC (R$)": ft["cpc"].values,
        L("Conversão (%)", "Conversion (%)"): ft["conv"].values, T("Contas abertas"): tb.contas_abertas.values,
        "CAC (R$)": ft["cac"].values}), hide_index=True, width="stretch", column_config={
            **{c: st.column_config.NumberColumn(format="%.2f") for c in
               ["CPM (R$)", "CTR (%)", "CPC (R$)", L("Conversão (%)", "Conversion (%)")]},
            **{c: st.column_config.NumberColumn(format="%.0f") for c in
               [T("Investimento (R$ mil)"), L("Impressões (mil)", "Impressions (K)"), "CAC (R$)"]}})
    st.caption(L("CPM e CTR não se comparam direto entre mídias: busca tem CPM alto porque a pessoa já está procurando. "
                 "Para comparar mídia com mídia, use CAC e LTV:CAC.",
                 "CPM and CTR don't compare directly across channels: search has a high CPM because people are already "
                 "looking. To compare channels, use CAC and LTV:CAC."))

# ================================================================== PLANO DO ANO E ACOMPANHAMENTO
with abas[6]:
    st.markdown(L("### Plano do ano", "### Annual plan"))
    st.markdown(L("A verba do ano dividida pelos meses. Em cada mês a divisão entre campanhas é a melhor para aquele valor, "
                  "com as mesmas regras da calculadora.",
                  "The year's budget split across the months. In each month the split across campaigns is the best one for "
                  "that amount, under the same rules as the calculator."))
    meses = pd.period_range(mes_plano, periods=12, freq="M")
    rot = [f"{MESES[m.month - 1]}/{str(m.year)[2:]}" for m in meses]
    a1, a2 = st.columns([1, 2])
    with a1:
        orc_ano = campo_reais(st, L("Verba do ano (R$)", "Annual budget (R$)"), int(orc_mes * 12), v_min * 12, v_max * 12, "verba_ano")
    PESO = L("Peso do mês", "Month weight")
    with a2:
        pes = st.data_editor(pd.DataFrame([[130 if m.month == 11 else 100 for m in meses]], columns=rot, index=[PESO]),
                             width="stretch", key=f"pesos_{i18n.idioma()}")
    st.caption(L("100 = mês normal. Novembro começa em 130 por causa da Black Friday; mude como quiser.",
                 "100 = a normal month. November starts at 130 because of Black Friday; change it as you like."))
    w = np.maximum(pes.iloc[0].fillna(0).to_numpy(float), 0)
    if w.sum() == 0:
        w = np.ones(12)
    sem = np.array([m.days_in_month / 7 for m in meses])
    w = w * sem    # mês mais curto recebe menos, no mesmo ritmo semanal
    pedido = orc_ano * w / w.sum()
    semanal = np.clip(pedido / sem, FR.gasto_mil.min(), FR.gasto_mil.max())
    pega = lambda col: np.interp(semanal, FR.gasto_mil, FR[col]) * sem
    ano = pd.DataFrame({"mes": rot, "verba": semanal * sem, "contas": pega("contas"), "receita": pega("receita"),
                        "valor": pega("valor"), "retorno": np.interp(semanal, FR.gasto_mil, FR.retorno_marginal)})
    tot = ano[["verba", "contas", "receita", "valor"]].sum()
    k = st.columns(4)
    k[0].metric(L("Contas no ano", "Accounts in the year"), br(tot.contas))
    k[1].metric("CAC", reais(tot.verba * 1000 / tot.contas))
    k[2].metric(L("ROAS ponderado (12 meses)", "Blended ROAS (12 months)"), vezes(tot.receita / (tot.verba * 1000)))
    k[3].metric("LTV:CAC", vezes(tot.valor / (tot.verba * 1000)))
    if abs(tot.verba - orc_ano) > 1:
        st.warning(md(L(f"Algum mês bateu no mínimo ou no máximo que as campanhas aceitam. O plano usa {brl(tot.verba)} dos "
                        f"{brl(orc_ano)} informados.",
                        f"Some month hit the minimum or maximum the campaigns accept. The plan uses {brl(tot.verba)} of the "
                        f"{brl(orc_ano)} entered.")), icon="⚠️")
    fa = go.Figure(go.Bar(x=ano.mes, y=ano.verba / 1000, marker_color=[AZUL if r >= 1 else LARANJA for r in ano.retorno],
                          customdata=np.stack([ano.contas, ano.verba * 1000 / ano.contas, ano.retorno], axis=-1),
                          hovertemplate=L("%{x}<br>Verba: R$ %{y:,.2f} milhões<br>Contas: %{customdata[0]:,.0f}<br>"
                                          "CAC: R$ %{customdata[1]:.0f}<br>Próximo R$ 1 volta como R$ %{customdata[2]:.2f}",
                                          "%{x}<br>Budget: R$ %{y:,.2f}M<br>Accounts: %{customdata[0]:,.0f}<br>"
                                          "CAC: R$ %{customdata[1]:.0f}<br>Next R$ 1 returns R$ %{customdata[2]:.2f}")
                                        + "<extra></extra>"))
    lay(fa, height=300, showlegend=False, margin=dict(l=10, r=10, t=20, b=10))
    fa.update_yaxes(title=L("Verba (R$ milhões)", "Budget (R$ M)"), tickformat=",.1f", **EIXO)
    fa.update_xaxes(type="category", **{**EIXO, "showgrid": False})
    st.plotly_chart(fa, width="stretch")
    st.caption(L("Laranja: mês em que a última fatia da verba não se paga pelo LTV. O plano supõe que as curvas de hoje valem "
                 "o ano todo e não modela sazonalidade, então serve para dimensionar; o ajuste fino é mês a mês.",
                 "Orange: a month whose last slice of budget doesn't pay off on LTV. The plan assumes today's curves hold all "
                 "year and doesn't model seasonality, so use it for sizing; fine-tuning happens month by month."))

    # ---------------- previsto × realizado
    st.markdown(L("### Previsto × realizado", "### Forecast vs. actual"))
    st.markdown(L(f"As últimas {M.SEMANAS_TESTE} semanas, previstas por uma curva que **não viu** essas semanas. A verba é a que "
                  "foi gasta de fato; o que se compara é o número de contas.",
                  f"The last {M.SEMANAS_TESTE} weeks, predicted by a curve that **never saw** them. The spend is what was "
                  "actually spent; what's being compared is the number of accounts."))
    pr = pd.concat([df[(df.campanha == c) & df.semana.isin(a.semanas_teste)].assign(
        previsto=lambda d, a=a: a.prever_aval(d.gasto_mil)) for c, a in ajustes.items()])
    ps = pr.groupby("semana")[["gasto_mil", "contas_abertas", "previsto"]].sum().reset_index()
    t_real, t_prev, t_g = ps.contas_abertas.sum(), ps.previsto.sum(), ps.gasto_mil.sum()
    k = st.columns(3)
    k[0].metric(L("Contas previstas", "Forecast accounts"), br(t_prev))
    k[1].metric(L("Contas realizadas", "Actual accounts"), br(t_real), f"{br((t_real / t_prev - 1) * 100, 1)}%")
    k[2].metric(L("CAC realizado", "Actual CAC"), reais(t_g * 1000 / t_real),
                f"{br((t_prev / t_real - 1) * 100, 1)}%", delta_color="inverse",
                help=L(f"Previsto: {reais(t_g * 1000 / t_prev)}.", f"Forecast: {reais(t_g * 1000 / t_prev)}."))
    fp = go.Figure()
    fp.add_scatter(x=ps.semana, y=ps.previsto, mode="lines+markers", name=L("Previsto", "Forecast"),
                   line=dict(color=CINZA_ESC, width=2, dash="dash"),
                   hovertemplate=f"%{{x|{DFMT_PLOTLY}}}<br>%{{y:,.0f}}<extra>{L('Previsto', 'Forecast')}</extra>")
    fp.add_scatter(x=ps.semana, y=ps.contas_abertas, mode="lines+markers", name=L("Realizado", "Actual"),
                   line=dict(color=AZUL, width=2.5),
                   hovertemplate=f"%{{x|{DFMT_PLOTLY}}}<br>%{{y:,.0f}}<extra>{L('Realizado', 'Actual')}</extra>")
    lay(fp, height=320, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0))
    fp.update_xaxes(tickformat=L("%d/%m", "%b %d"), **{**EIXO, "showgrid": False})
    fp.update_yaxes(title=L("Contas por semana", "Accounts per week"), rangemode="tozero", **EIXO)
    st.plotly_chart(fp, width="stretch")
    pc = pr.groupby("campanha")[["gasto_mil", "contas_abertas", "previsto"]].sum()
    pc["desvio"] = (pc.contas_abertas / pc.previsto - 1) * 100
    pc = pc.sort_values("desvio")
    st.dataframe(pd.DataFrame({
        "Campanha": [nome(c) for c in pc.index], "Previsto (contas)": pc.previsto.values,
        "Realizado (contas)": pc.contas_abertas.values, "Desvio (%)": pc.desvio.values,
        "CAC previsto (R$)": (pc.gasto_mil * 1000 / pc.previsto).values,
        "CAC realizado (R$)": (pc.gasto_mil * 1000 / pc.contas_abertas).values}).rename(columns=T),
        hide_index=True, width="stretch", column_config={
            T(c): st.column_config.NumberColumn(format="%+.1f" if c == "Desvio (%)" else "%.0f")
            for c in ["Previsto (contas)", "Realizado (contas)", "Desvio (%)", "CAC previsto (R$)", "CAC realizado (R$)"]})

    # ---------------- fila de testes
    st.markdown(L("### O que testar antes de mudar", "### What to test before changing"))
    st.markdown(L("As maiores mudanças do plano do mês viram hipótese. A curva é estimativa; quem confirma é o teste.",
                  "The biggest changes in the monthly plan become hypotheses. The curve is an estimate; the test confirms it."))
    fila = [i for i in np.argsort(-np.abs(x_opt - hoje)) if abs(var[i]) > 0.1][:5]
    if fila:
        n_hoje = prever(hoje)
        st.dataframe(pd.DataFrame([{
            "Campanha": nome(camps[i]),
            "Hipótese": L(f"{'Subir' if var[i] > 0 else 'Baixar'} a verba de R$ {br(hoje[i], 1)} para R$ {br(x_opt[i], 1)} mil por semana "
                          f"{'traz' if var[i] > 0 else 'tira'} {br(abs(n_opt[i] - n_hoje[i]))} contas",
                          f"{'Raising' if var[i] > 0 else 'Cutting'} spend from R$ {br(hoje[i], 1)}K to R$ {br(x_opt[i], 1)}K/wk "
                          f"{'adds' if var[i] > 0 else 'removes'} {br(abs(n_opt[i] - n_hoje[i]))} accounts/wk"),
            "CAC da mudança (R$)": abs((x_opt[i] - hoje[i]) * 1000 / (n_opt[i] - n_hoje[i])),
            "LTV (R$)": ltv[i],
            "Risco": (L("Gasto nunca testado", "Spend never tested") if fora[i] else
                      L("Dentro do que já foi gasto", "Within past spend")),
        } for i in fila]).rename(columns=T), hide_index=True, width="stretch", column_config={
            T(c): st.column_config.NumberColumn(format="%.0f") for c in ["CAC da mudança (R$)", "LTV (R$)"]})
        st.caption(L("Ao subir, vale se o CAC da mudança ficar abaixo do LTV. Ao baixar, vale se ele ficar acima do LTV: "
                     "a verba cortada não estava se pagando.",
                     "When raising, it's worth it if the cost per added account stays below LTV. When cutting, it's worth it if "
                     "it's above LTV: the money cut wasn't paying off."))
    else:
        st.info(L("O plano do mês quase não muda as campanhas de hoje.", "The monthly plan barely changes today's campaigns."))
    st.markdown(L("Para fazer o teste: [DaVinci](https://testeabdesenho.streamlit.app/) calcula amostra e duração, e "
                  "[Michelangelo](https://testeabmensuracao.streamlit.app/) lê o resultado.",
                  "To run the test: [DaVinci](https://testeabdesenho.streamlit.app/) sizes the sample and duration, and "
                  "[Michelangelo](https://testeabmensuracao.streamlit.app/) reads the result."))

# ================================================================== METODOLOGIA
with abas[4]:
    st.markdown(L("### De onde veio", "### Where it came from"))
    st.markdown(L("""
Reconstrução pública, em outro cenário, de um projeto real que fiz no varejo: curvas de resposta do investimento em
mídia contra a quantidade de **clientes novos**, para saber se o investimento em cada campanha já estava saturando.
Lá, o ajuste rodava num Shiny em Python ao vivo por trás do painel: eu escolhia as campanhas, e saíam as curvas,
os pontos de treino e teste, o MAPE de cada um e a tabela de coeficientes. Esta versão reproduz isso.

Os dados aqui são **sintéticos** — os reais são confidenciais. Cada campanha foi gerada a partir de uma curva
conhecida, com ruído, sazonalidade leve e, em algumas, uma piora no meio do caminho (criativo cansado,
concorrente entrando). Por isso dá para ligar **"Mostrar a curva verdadeira"** e ver se o modelo acertou.
""", """
A public rebuild, in a different setting, of a real project I did in retail: response curves of media spend
against the number of **new customers**, to find out whether the investment in each campaign was already
saturating. There, the fit ran live in a Python Shiny app behind the dashboard: I picked the campaigns, and out
came the curves, the train and test points, the MAPE for each and the coefficients table. This version
reproduces that.

The data here is **synthetic** — the real data is confidential. Each campaign was generated from a known curve,
with noise, mild seasonality and, in some of them, a drop partway through (tired creative, a competitor coming
in). That's why you can turn on **"Show the true curve"** and see whether the model got it right.
"""))
    st.markdown('<div class="caixa">' + L(
        '<b>O que é igual ao original:</b> campanha = mídia × tipo × subtipo; pontos semanais; '
        'curva de Hill; penalização; teste de várias janelas de histórico por campanha; MAPE de treino e teste '
        'no gráfico; tabela de coeficientes; calculadora que dividia a verba do mês seguinte entre as campanhas (era uma planilha).<br><b>O que é acréscimo desta versão:</b> a aba de saturação '
        '(CAC marginal e gasto de saturação), o plano do ano, o previsto × realizado, a fila de testes, a curva verdadeira e a separação '
        'explícita entre validação e teste descrita abaixo.',
        '<b>What matches the original:</b> campaign = channel × product × format; weekly points; Hill curve; '
        'penalty; testing several history windows per campaign; train and test MAPE on the chart; coefficients '
        'table; a calculator that split the next month\'s budget across campaigns (it was a spreadsheet).<br><b>What this version adds:</b> the saturation tab (marginal CAC and saturation spend), the '
        'annual plan, forecast vs. actual, the test queue, the true curve and the explicit split between validation and test described below.')
        + '</div>', unsafe_allow_html=True)

    st.markdown(L("### 1. O que é uma curva de resposta", "### 1. What a response curve is"))
    st.markdown(L("""
Os primeiros reais de uma campanha acham as pessoas mais fáceis de converter. Conforme a verba cresce, a
campanha precisa ir atrás de gente cada vez menos interessada, e cada conta nova sai mais cara. A curva
mostra exatamente isso: sobe rápido no começo e vai **deitando**. O ponto em que ela deita demais é a saturação.
""", """
A campaign's first reais find the people who are easiest to convert. As the budget grows, the campaign has to
go after people who are less and less interested, and each new account costs more. The curve shows exactly
that: it rises fast at first and then **flattens**. The point where it flattens too much is saturation.
"""))
    st.markdown(L("### 2. A fórmula (curva de Hill)", "### 2. The formula (Hill curve)"))
    if EN:
        st.latex(r"\text{accounts} = \beta \cdot \frac{\text{spend}^{\alpha}}{\text{spend}^{\alpha} + \gamma^{\alpha}}")
    else:
        st.latex(r"\text{contas} = \beta \cdot \frac{\text{gasto}^{\alpha}}{\text{gasto}^{\alpha} + \gamma^{\alpha}}")
    st.markdown(L("""
- **β (teto):** o máximo de contas abertas por semana que a campanha entregaria com verba infinita.
- **γ (meia-carga):** o gasto semanal em que a campanha entrega metade do teto. γ pequeno = satura cedo.
- **α (formato):** até 1, a curva já nasce deitando (formato de **C**). Acima de 1, ela demora a engrenar e depois
  deita (formato de **S**) — comum em mídia de alcance, que precisa de volume mínimo antes de funcionar.
""", """
- **β (ceiling):** the maximum number of accounts opened per week the campaign would deliver with infinite budget.
- **γ (half-saturation):** the weekly spend at which the campaign delivers half of the ceiling. Small γ = saturates early.
- **α (shape):** up to 1, the curve flattens from the start (a **C** shape). Above 1, it's slow to take off and
  then flattens (an **S** shape) — common in reach media, which needs a minimum volume before it works.
"""))
    xs = np.linspace(0, 150, 200)
    fx = go.Figure()
    for a_, cor, rot in [(0.7, AZUL, f"α = {br(0.7, 1)} (C)"), (1.0, AZUL_ESC, f"α = {br(1.0, 1)} (C)"),
                         (2.0, LARANJA, f"α = {br(2.0, 1)} (S)")]:
        fx.add_scatter(x=xs, y=M.hill(xs, 400, 50, a_), mode="lines", name=rot, line=dict(color=cor, width=2.5),
                       hovertemplate=L("Gasto R$ %{x:.0f} mil", "Spend R$ %{x:.0f}K") + " → %{y:.0f}<extra>"
                                     + rot + "</extra>")
    fx.add_hline(y=400, line=dict(color=CINZA_ESC, dash="dot", width=1),
                 annotation_text=L("β = teto (400)", "β = ceiling (400)"))
    fx.add_vline(x=50, line=dict(color=CINZA_ESC, dash="dot", width=1),
                 annotation_text=L("γ = 50: metade do teto", "γ = 50: half the ceiling"))
    fx.update_layout(**{**LAYOUT, "height": 320, "legend": dict(orientation="h", y=1.02, yanchor="bottom", x=0)},
                     title=None)
    fx.update_xaxes(title=X_GASTO, **EIXO)
    fx.update_yaxes(title=L("Contas abertas", "Accounts opened"), **EIXO)
    st.plotly_chart(fx, width="stretch")

    st.markdown(L("### 3. Por que penalizar", "### 3. Why penalize"))
    st.markdown(L("""
Cada campanha é uma combinação bem específica (ex.: *TikTok | Cartão | In-Feed*), então **tem poucos pontos**:
uma observação por semana. E a verba de uma campanha costuma variar pouco de uma semana para outra. Com poucos
pontos concentrados numa faixa estreita de gasto, várias curvas bem diferentes passam igualmente perto dos pontos
— uma com teto de 200, outra com teto de 2.000. Sem nenhum freio, o otimizador escolhe qualquer uma delas, e a
curva que sai pode prometer um crescimento que não existe.

A **penalização** (do tipo *ridge*) cobra um preço por parâmetros que se afastam de um ponto de partida razoável
(teto um pouco acima do que a campanha já entregou, meia-carga perto do gasto típico, formato próximo de C).
Com muitos pontos bem espalhados, os dados vencem a penalização; com poucos, ela segura a curva no chão.
O erro é somado ponto a ponto, então **quanto menos semanas na janela, mais a penalização pesa** — que é
justamente quando ela é necessária.
""", """
Each campaign is a very specific combination (e.g. *TikTok | Card | In-Feed*), so it **has few points**: one
observation per week. And a campaign's budget usually varies little from one week to the next. With few points
bunched in a narrow spend range, many very different curves pass equally close to the points — one with a
ceiling of 200, another with a ceiling of 2,000. With no brake at all, the optimizer picks any of them, and the
resulting curve can promise growth that doesn't exist.

The **penalty** (*ridge*-type) charges a price for parameters that drift away from a reasonable starting point
(ceiling a bit above what the campaign has already delivered, half-saturation near the typical spend, shape close
to C). With many well-spread points, the data beats the penalty; with few, it keeps the curve grounded. The
error is summed point by point, so **the fewer weeks in the window, the more the penalty weighs** — which is
exactly when it's needed.
"""))
    st.latex(r"\text{" + L("perda", "loss") + r"} = \frac{1}{26}\sum_{t}\left(\frac{y_t - \hat y_t}{\bar y}\right)^2 "
             r"+ \lambda \sum_{p\,\in\,\{\beta,\gamma,\alpha\}} \left(\log p - \log p_0\right)^2")

    @st.cache_data
    def efeito_penalizacao(campanhas: tuple, idioma: str):
        linhas = []
        for lam_ in [0.0, M.LAMBDA_PADRAO]:
            ajs = M.ajustar_todas(df, campanhas, lam_)
            erros = []
            for c, a in ajs.items():
                v = verdade.loc[c]
                d = df[df.campanha == c].gasto_mil
                xs_ = np.linspace(d.quantile(0.05), d.quantile(0.95), 60)
                erros.append(np.mean(np.abs(a.prever(xs_) / M.hill(xs_, v.beta, v.gamma, v.alpha) - 1)) * 100)
            if idioma == "en":
                rot = "none (λ = 0)" if lam_ == 0 else f"with (λ = {lam_:.2f})"
            else:
                rot = "sem (λ = 0)" if lam_ == 0 else f"com (λ = {br(lam_, 2)})"
            linhas.append({"Penalização": rot,
                           "Erro da curva vs. curva verdadeira (%)": round(np.mean(erros), 1),
                           "MAPE teste médio (%)": round(np.mean([a.mape_teste for a in ajs.values()]), 1)})
        return pd.DataFrame(linhas)

    st.markdown(L("**Na prática, nesta base:**", "**In practice, on this data:**"))
    st.dataframe(efeito_penalizacao(tuple(TODAS), i18n.idioma()).rename(columns=T), hide_index=True)
    st.caption(L("O MAPE de teste mede o quanto o modelo acerta as semanas recentes. O erro contra a curva verdadeira "
                 "mede se o **formato** da curva está certo, que é o que importa para decidir verba. A penalização "
                 "troca um pouco de acerto nas semanas recentes por um desenho de curva bem mais fiel — ela evita "
                 "curvas que passam perto dos pontos mas erram onde a campanha satura.",
                 "Test MAPE measures how well the model gets the recent weeks right. The error against the true curve "
                 "measures whether the curve's **shape** is right, which is what matters for budget decisions. The "
                 "penalty trades a little accuracy on recent weeks for a much more faithful curve shape — it prevents "
                 "curves that pass close to the points but miss where the campaign saturates."))

    st.markdown(L("### 4. Quanto histórico usar", "### 4. How much history to use"))
    st.markdown(L(f"""
Histórico longo dá mais pontos, mas pode misturar uma campanha que mudou (criativo novo, leilão mais caro).
Histórico curto reflete o momento, mas tem pouco ponto. Em vez de escolher um número para todas, o Ícaro
**testa, semana a semana, todas as janelas de {M.JANELA_MIN} até {jan_max} semanas** para cada campanha (o teto é o
"histórico máximo por curva" da barra lateral; nunca passa de {M.JANELA_MAX} semanas, ~6 meses) e mede qual prevê melhor
as semanas seguintes. Como diferença pequena de MAPE numa validação de 8 semanas pode ser só ruído, entra uma
**regra de parcimônia**: fica com a janela **mais longa** cujo erro está até {int(M.TOLERANCIA_JANELA * 100)}% acima
do melhor. Janela curta só ganha quando é claramente melhor — tipicamente quando a campanha mudou de patamar.

Para o MAPE de teste não sair otimista, as semanas são separadas em três pedaços:
1. **Treino:** as N semanas da janela que está sendo testada.
2. **Validação:** as {M.SEMANAS_VALIDACAO} semanas seguintes, usadas **só para escolher a janela**.
3. **Teste:** as últimas {M.SEMANAS_TESTE} semanas, que não participam de nenhuma escolha.

Escolhida a janela, a curva é reajustada com as N semanas que terminam logo antes do teste, e o MAPE de teste é
medido nas {M.SEMANAS_TESTE} semanas finais. Essa é a **curva de avaliação**: serve para dizer o quanto confiar no modelo.

Depois vem a **curva final**: a mesma janela de N semanas, agora terminando na semana mais recente — ou seja, usando
também as semanas de teste. Separar treino e teste é para **medir** o erro; na hora de **recomendar**, não faz sentido
jogar fora justamente as semanas mais recentes, que são as que melhor refletem o momento da campanha. Por isso
saturação, CAC marginal e calculadora de verba usam sempre a curva final.
""", f"""
A long history gives more points, but it can mix in a campaign that has changed (new creative, pricier auction).
A short history reflects the moment, but has few points. Instead of picking one number for all of them, Ícaro
**tests, week by week, every window from {M.JANELA_MIN} to {jan_max} weeks** for each campaign (the cap is the
sidebar's "maximum history per curve"; it never goes beyond {M.JANELA_MAX} weeks, ~6 months) and measures which one
best predicts the following weeks. Since a small MAPE difference on an 8-week validation can be just noise, a
**parsimony rule** comes in: it keeps the **longest** window whose error is up to {int(M.TOLERANCIA_JANELA * 100)}%
above the best. A short window only wins when it's clearly better — typically when the campaign has shifted level.

So the test MAPE doesn't come out optimistic, the weeks are split into three pieces:
1. **Train:** the N weeks of the window being tested.
2. **Validation:** the next {M.SEMANAS_VALIDACAO} weeks, used **only to choose the window**.
3. **Test:** the last {M.SEMANAS_TESTE} weeks, which take part in no choice at all.

Once the window is chosen, the curve is refitted with the N weeks ending right before the test, and the test MAPE
is measured on the final {M.SEMANAS_TESTE} weeks. That's the **evaluation curve**: it tells you how much to trust
the model.

Then comes the **final curve**: the same N-week window, now ending at the most recent week — that is, also using
the test weeks. Splitting train and test is for **measuring** the error; when it's time to **recommend**, it makes
no sense to throw away precisely the most recent weeks, which best reflect the campaign's current moment. That's
why saturation, marginal CAC and the budget calculator always use the final curve.
"""))
    c_jan = st.selectbox(L("Ver a escolha da janela para", "See the window choice for"), list(ajustes.keys()),
                         key="jan_sel", format_func=nome)
    aj = ajustes[c_jan]
    mv = aj.mape_validacao_por_janela
    fj = go.Figure()
    fj.add_bar(x=[str(j) for j in mv], y=list(mv.values()),
               marker_color=[AZUL_ESC if j == aj.janela else "#9cc2ee" for j in mv],
               marker_line=dict(width=0),
               text=[f"{br(v, 1)}%" if (j == aj.janela or v == min(mv.values())) else "" for j, v in mv.items()],
               textposition="outside",
               hovertemplate=L("Janela de %{x} semanas<br>MAPE na validação: %{y:.1f}%",
                               "%{x}-week window<br>Validation MAPE: %{y:.1f}%") + "<extra></extra>")
    lim_parc = min(mv.values()) * (1 + M.TOLERANCIA_JANELA)
    fj.add_hline(y=lim_parc, line=dict(color=CINZA_ESC, width=1.5, dash="dash"),
                 annotation_text=f"{L('melhor', 'best')} + {int(M.TOLERANCIA_JANELA * 100)}%",
                 annotation_position="top left")
    fj.update_layout(**{**LAYOUT, "height": 320}, showlegend=False,
                     title=dict(text=L(f"<b>MAPE na validação por janela</b><br><span style='font-size:12px'>"
                                       f"menor erro: {min(mv, key=mv.get)} semanas · escolhida: {aj.janela} semanas "
                                       f"(a mais longa abaixo da linha tracejada)</span>",
                                       f"<b>Validation MAPE by window</b><br><span style='font-size:12px'>"
                                       f"lowest error: {min(mv, key=mv.get)} weeks · chosen: {aj.janela} weeks "
                                       f"(the longest below the dashed line)</span>"), x=0, font=dict(size=14)))
    fj.update_xaxes(title=L("Janela de histórico (semanas)", "History window (weeks)"), type="category",
                    **{**EIXO, "showgrid": False})
    fj.update_yaxes(title="MAPE (%)", **EIXO)
    st.plotly_chart(fj, width="stretch")
    if c_jan in verdade.index and isinstance(verdade.loc[c_jan, "semana_quebra"], str):
        quebra = pd.to_datetime(verdade.loc[c_jan, 'semana_quebra']).strftime(DFMT)
        st.caption(L(f"Esta campanha piorou a partir de {quebra} "
                     "na base sintética — por isso janelas longas, que misturam o antes e o depois, tendem a errar mais.",
                     f"This campaign got worse from {quebra} on in the synthetic data — that's why long windows, "
                     "which mix the before and the after, tend to miss more."))

    # ---------------- todas as campanhas × todas as janelas
    st.markdown(L("**Todas as campanhas, semana a semana**", "**Every campaign, week by week**"))
    camp_ord = list(ajustes.keys())
    jans = sorted({j for a_ in ajustes.values() for j in a_.mape_validacao_por_janela})
    Z = np.array([[ajustes[c].mape_validacao_por_janela.get(j, np.nan) for j in jans] for c in camp_ord])
    # erro relativo ao melhor da própria campanha: 0% = a melhor janela dela
    Zrel = (Z / np.nanmin(Z, axis=1, keepdims=True) - 1) * 100
    txt = [["●" if j == ajustes[c].janela else ("★" if Z[i, k] == np.nanmin(Z[i]) else "")
            for k, j in enumerate(jans)] for i, c in enumerate(camp_ord)]
    fh = go.Figure(go.Heatmap(
        z=np.minimum(Zrel, 60), x=[str(j) for j in jans], y=[nome(c) for c in camp_ord], customdata=Z,
        colorscale=[[0, "#0e3f7a"], [0.33, "#2a78d6"], [1, "#eef4fb"]], zmin=0, zmax=60, xgap=1, ygap=1,
        text=txt, texttemplate="%{text}", textfont=dict(color="white", size=12),
        colorbar=dict(title=L("% acima<br>do melhor", "% above<br>the best"), thickness=10, ticksuffix="%"),
        hovertemplate=L("%{y}<br>Janela de %{x} semanas<br>MAPE validação: %{customdata:.1f}%<br>"
                        "%{z:.0f}% acima do melhor da campanha",
                        "%{y}<br>%{x}-week window<br>Validation MAPE: %{customdata:.1f}%<br>"
                        "%{z:.0f}% above the campaign's best") + "<extra></extra>"))
    lay(fh, height=120 + 28 * len(camp_ord), showlegend=False, margin=dict(l=10, r=10, t=70, b=10),
        title=dict(text=L("<b>MAPE na validação: cada campanha × cada janela</b><br><span style='font-size:12px'>"
                          "mais escuro = mais perto do melhor da campanha · ★ = menor erro · ● = janela escolhida "
                          "(parcimônia)</span>",
                          "<b>Validation MAPE: every campaign × every window</b><br><span style='font-size:12px'>"
                          "darker = closer to the campaign's best · ★ = lowest error · ● = chosen window "
                          "(parsimony)</span>"), x=0, font=dict(size=14)))
    fh.update_xaxes(title=L("Janela de histórico (semanas)", "History window (weeks)"), type="category", showgrid=False)
    fh.update_yaxes(showgrid=False, autorange="reversed")
    st.plotly_chart(fh, width="stretch")
    resumo_j = pd.DataFrame([{
        "Campanha": nome(c), "Menor erro (semanas)": min(a_.mape_validacao_por_janela, key=a_.mape_validacao_por_janela.get),
        "MAPE do menor erro (%)": round(min(a_.mape_validacao_por_janela.values()), 1),
        "Janela escolhida (semanas)": a_.janela,
        "MAPE da escolhida (%)": round(a_.mape_validacao_por_janela[a_.janela], 1)} for c, a_ in ajustes.items()])
    st.dataframe(resumo_j.rename(columns=T), hide_index=True, width="stretch")
    st.caption(L("Quando a janela escolhida é mais longa que a de menor erro, é a regra de parcimônia agindo: a diferença "
                 "de MAPE era pequena demais para confiar que a janela curta é melhor de verdade.",
                 "When the chosen window is longer than the lowest-error one, that's the parsimony rule at work: the "
                 "MAPE difference was too small to trust that the short window is really better."))

    @st.cache_data
    def efeito_historico(campanhas: tuple, lam_: float):
        linhas = []
        for jm in [8, 12, 16, 20, 26]:
            ajs = M.ajustar_todas(df, campanhas, lam_, jm)
            erros = []
            for c, a in ajs.items():
                v = verdade.loc[c]
                d = df[df.campanha == c].gasto_mil
                xs_ = np.linspace(d.quantile(0.05), d.quantile(0.95), 60)
                erros.append(np.mean(np.abs(a.prever(xs_) / M.hill(xs_, v.beta, v.gamma, v.alpha) - 1)) * 100)
            linhas.append({"Histórico máximo (semanas)": jm,
                           "Janela mediana escolhida": int(np.median([a.janela for a in ajs.values()])),
                           "MAPE teste médio (%)": round(np.mean([a.mape_teste for a in ajs.values()]), 1),
                           "Erro da curva vs. verdadeira (%)": round(np.mean(erros), 1)})
        return pd.DataFrame(linhas)

    st.markdown(L("**Quanto o teto de histórico pesa, nesta base:**", "**How much the history cap weighs, on this data:**"))
    st.dataframe(efeito_historico(tuple(TODAS), lam).rename(columns=T), hide_index=True)
    st.caption(L("Com menos semanas a curva reage mais rápido a mudanças da campanha, mas cada curva se apoia em menos "
                 "pontos — o erro sobe um pouco. É uma troca: agilidade × estabilidade.",
                 "With fewer weeks the curve reacts faster to changes in the campaign, but each curve leans on fewer "
                 "points — the error goes up a little. It's a trade-off: agility × stability."))

    st.markdown(L("### 5. Do ajuste à decisão", "### 5. From fit to decision"))
    st.markdown(L("""
- **CAC médio** = gasto ÷ contas abertas. Diz quanto custou, em média, cada conta.
- **CAC marginal** = quanto custa a **próxima** conta se eu colocar mais um pouco de verba. Vem da inclinação
  da curva no ponto de gasto atual. É ele que diz se vale a pena aumentar a verba.
- **Gasto de saturação** = gasto em que o CAC marginal bate o limite que o negócio aceita pagar.
- **Calculadora de verba:** vai entregando a verba em fatias pequenas, cada fatia para a campanha que devolve mais contas
  por ela, e depois refina com um otimizador. Cada campanha fica limitada a 30% acima do maior gasto que já teve,
  porque além disso a curva é extrapolação.
""", """
- **Average CAC** = spend ÷ accounts opened. It says how much each account cost, on average.
- **Marginal CAC** = how much the **next** account costs if I put in a bit more budget. It comes from the
  curve's slope at the current spend. It's what tells you whether raising the budget pays off.
- **Saturation spend** = the spend at which marginal CAC hits the limit the business is willing to pay.
- **Budget calculator:** hands out the budget in small slices, each slice to the campaign that returns the most accounts
  for it, and then refines with an optimizer. Each campaign is capped at 30% above the highest spend it has ever
  had, because beyond that the curve is extrapolation.
"""))
    st.markdown(L("### 6. Limitações", "### 6. Limitations"))
    st.markdown(L("""
- A curva olha cada campanha isolada: não considera que uma mídia ajuda a outra nem o efeito que fica para as
  semanas seguintes (*adstock*). Para isso existe o MMM, que é um passo além.
- Gasto não é aleatório: a verba sobe quando a campanha já está indo bem, o que pode deixar a curva otimista.
  O jeito de separar isso de verdade é teste de verba (geo-teste ou teste de holdout).
- Quando a campanha muda de patamar (quebra), sobra pouco histórico do "novo normal": a janela curta acerta o
  momento, mas a curva fica mais incerta. Dá pra ver isso em *Google | Empréstimo | PMax* com a curva verdadeira ligada.
- Fora da faixa de gasto já testada, a curva é chute — por isso a linha pontilhada e o teto na calculadora.
""", """
- The curve looks at each campaign in isolation: it doesn't account for one channel helping another, nor for the
  effect that carries over into the following weeks (*adstock*). That's what MMM is for, one step further.
- Spend isn't random: the budget goes up when the campaign is already doing well, which can make the curve
  optimistic. The way to really separate that is a budget test (geo test or holdout test).
- When the campaign shifts level (a break), little history of the "new normal" is left: the short window gets
  the moment right, but the curve becomes more uncertain. You can see it in *Google | Loan | PMax* with the true
  curve turned on.
- Outside the spend range already tested, the curve is a guess — hence the dotted line and the cap in the
  budget calculator.
"""))

# ================================================================== GLOSSÁRIO
with abas[5]:
    termos_pt = [
        ("Curva de resposta", "Gráfico de quanto resultado (aqui, contas abertas) cada nível de investimento traz."),
        ("Saturação", "Quando colocar mais verba traz cada vez menos resultado — a curva deitou."),
        ("Retorno marginal decrescente", "Cada real a mais rende menos que o real anterior."),
        ("Campanha", "Aqui, a combinação mídia × tipo × subtipo. Ex.: Google | Cartão | Search."),
        ("Curva de Hill", "Fórmula que desenha uma curva que sobe e depois deita, com três parâmetros: teto, meia-carga e formato."),
        ("β (beta) — teto", "Máximo de contas abertas por semana que a campanha entregaria com verba infinita."),
        ("γ (gama) — meia-carga", "Gasto semanal em que a campanha chega à metade do teto."),
        ("α (alfa) — formato", "Até 1: curva em C (deita desde o começo). Acima de 1: curva em S (demora a engrenar)."),
        ("CAC", "Custo de aquisição de cliente: gasto ÷ novas contas abertas."),
        ("CPM", "Custo de mil impressões: gasto ÷ impressões × 1.000."),
        ("CTR", "Taxa de clique: cliques ÷ impressões."),
        ("CPC", "Custo por clique: gasto ÷ cliques."),
        ("Conversão", "Dos cliques, quantos viraram conta aberta."),
        ("CAC marginal", "Quanto custa a PRÓXIMA conta se a verba subir um pouco. Sobe conforme a campanha satura."),
        ("LTV", "Quanto uma conta deixa de margem durante o tempo em que fica ativa: receita por mês × margem × meses."),
        ("LTV:CAC", "Quantas vezes o valor da conta paga o custo de trazê-la. Abaixo de 1, a conta dá prejuízo."),
        ("ROAS", "Receita ÷ verba. Aqui, a receita dos primeiros 12 meses das contas trazidas."),
        ("ROAS ponderado (blended)", "Receita total ÷ verba total. Equivale à média do ROAS das campanhas pesada pela verba de cada uma."),
        ("ROAS marginal", "Quanto o PRÓXIMO real traz de receita. O ROAS médio pode estar ótimo e o marginal já ruim."),
        ("Tempo para se pagar (payback)", "Meses de margem até cobrir o CAC."),
        ("MAPE", "Erro percentual absoluto médio. MAPE de 8% = o modelo erra, em média, 8% para cima ou para baixo."),
        ("Treino, validação e teste", "Treino ensina a curva; validação escolhe a janela; teste mede o erro em semanas que o modelo nunca viu."),
        ("Janela de histórico", "Quantas semanas passadas entram no ajuste da curva."),
        ("Penalização (ridge)", "Custo extra na conta do ajuste que puxa os parâmetros para valores razoáveis quando há poucos dados."),
        ("λ (lambda)", "O tamanho desse custo extra. 0 = sem penalização."),
        ("Extrapolação", "Usar a curva num gasto maior do que qualquer um já observado. Pouco confiável."),
        ("Base sintética", "Dados gerados por simulação, com as curvas verdadeiras conhecidas, para poder conferir o modelo."),
        ("MMM (Marketing Mix Modeling)", "Modelo que junta todas as mídias, o efeito que fica para as semanas seguintes e fatores externos. Um passo além das curvas por campanha."),
    ]
    termos_en = [
        ("Response curve", "A chart of how much result (here, accounts opened) each level of investment brings."),
        ("Saturation", "When putting in more budget brings less and less result — the curve has flattened."),
        ("Diminishing marginal return", "Each extra real yields less than the one before it."),
        ("Campaign", "Here, the combination channel × product × format. E.g.: Google | Card | Search."),
        ("Hill curve", "A formula that draws a curve that rises and then flattens, with three parameters: ceiling, half-saturation and shape."),
        ("β (beta) — ceiling", "The maximum accounts opened per week the campaign would deliver with infinite budget."),
        ("γ (gamma) — half-saturation", "The weekly spend at which the campaign reaches half of the ceiling."),
        ("α (alpha) — shape", "Up to 1: C-shaped curve (flattens from the start). Above 1: S-shaped curve (slow to take off)."),
        ("CAC", "Customer acquisition cost: spend ÷ new accounts opened."),
        ("CPM", "Cost per thousand impressions: spend ÷ impressions × 1,000."),
        ("CTR", "Click-through rate: clicks ÷ impressions."),
        ("CPC", "Cost per click: spend ÷ clicks."),
        ("Conversion", "Out of the clicks, how many became an account."),
        ("Marginal CAC", "How much the NEXT account costs if the budget goes up a bit. It rises as the campaign saturates."),
        ("LTV", "The margin an account leaves while it's active: revenue per month × margin × months."),
        ("LTV:CAC", "How many times an account's value covers the cost of acquiring it. Below 1, the account loses money."),
        ("ROAS", "Revenue ÷ budget. Here, the first 12 months of revenue from the accounts acquired."),
        ("Blended ROAS", "Total revenue ÷ total budget. The same as the average of the campaigns' ROAS weighted by each one's budget."),
        ("Marginal ROAS", "How much revenue the NEXT real brings. Average ROAS can look great while the marginal is already poor."),
        ("Payback", "Months of margin needed to cover CAC."),
        ("MAPE", "Mean absolute percentage error. An 8% MAPE = the model misses, on average, by 8% up or down."),
        ("Train, validation and test", "Train teaches the curve; validation picks the window; test measures the error on weeks the model never saw."),
        ("History window", "How many past weeks go into fitting the curve."),
        ("Penalty (ridge)", "An extra cost in the fit that pulls the parameters toward reasonable values when there's little data."),
        ("λ (lambda)", "The size of that extra cost. 0 = no penalty."),
        ("Extrapolation", "Using the curve at a spend higher than any ever observed. Not very reliable."),
        ("Synthetic data", "Data generated by simulation, with known true curves, so the model can be checked."),
        ("MMM (Marketing Mix Modeling)", "A model that brings together all channels, the effect that carries over into the following weeks and external factors. One step beyond per-campaign curves."),
    ]
    # exemplo com número pequeno para os termos mais técnicos (chave = termo em português)
    exemplos = {
        "Saturação": ("de R$ 90 mil para R$ 120 mil vieram só 50 contas a mais: R$ 600 cada uma.",
                      "going from R$ 90K to R$ 120K brought only 50 more accounts: R$ 600 each."),
        "Retorno marginal decrescente": ("os primeiros R$ 30 mil trazem 500 contas; os R$ 30 mil seguintes, 167; os outros, 83.",
                                         "the first R$ 30K bring 500 accounts; the next R$ 30K, 167; the next, 83."),
        "Curva de Hill": ("teto 1.000, meia-carga R$ 30 mil, formato 1. Com R$ 60 mil: 1.000 × 60 ÷ (60 + 30) = 667 contas.",
                          "ceiling 1,000, half-saturation R$ 30K, shape 1. At R$ 60K: 1,000 × 60 ÷ (60 + 30) = 667 accounts."),
        "γ (gama) — meia-carga": ("teto de 1.000 e γ de R$ 30 mil: com R$ 30 mil por semana vêm 500 contas.",
                                  "a ceiling of 1,000 and γ of R$ 30K: R$ 30K a week bring 500 accounts."),
        "α (alfa) — formato": ("nessa mesma campanha, com R$ 15 mil: formato 1 traz 333 contas; formato 2,5 traz só 150.",
                               "in that same campaign, at R$ 15K: shape 1 brings 333 accounts; shape 2.5 brings only 150."),
        "CAC": ("R$ 10 mil ÷ 50 contas = R$ 200.", "R$ 10K ÷ 50 accounts = R$ 200."),
        "CPM": ("R$ 10 mil ÷ 500 mil impressões × 1.000 = R$ 20.", "R$ 10K ÷ 500K impressions × 1,000 = R$ 20."),
        "CTR": ("5 mil cliques ÷ 500 mil impressões = 1%.", "5K clicks ÷ 500K impressions = 1%."),
        "CPC": ("R$ 10 mil ÷ 5 mil cliques = R$ 2.", "R$ 10K ÷ 5K clicks = R$ 2."),
        "Conversão": ("50 contas ÷ 5 mil cliques = 1%.", "50 accounts ÷ 5K clicks = 1%."),
        "CAC marginal": ("gastei R$ 50 mil e vieram 200 contas (CAC de R$ 250). Pus mais R$ 1 mil e veio 1 conta: CAC marginal de R$ 1.000.",
                         "I spent R$ 50K and got 200 accounts (CAC of R$ 250). I added R$ 1K and got 1 account: marginal CAC of R$ 1,000."),
        "LTV": ("R$ 45 por mês × 50% de margem × 30 meses = R$ 675.", "R$ 45 a month × 50% margin × 30 months = R$ 675."),
        "LTV:CAC": ("R$ 675 ÷ R$ 250 = 2,7.", "R$ 675 ÷ R$ 250 = 2.7."),
        "ROAS ponderado (blended)": ("R$ 10 mil com ROAS 5 e R$ 90 mil com ROAS 1 dão 1,4, não a média 3.",
                                     "R$ 10K at ROAS 5 and R$ 90K at ROAS 1 give 1.4, not the average of 3."),
        "Tempo para se pagar (payback)": ("CAC de R$ 250 e margem de R$ 22,50 por mês: 11 meses.", "CAC of R$ 250 and a margin of R$ 22.50 a month: 11 months."),
        "MAPE": ("vieram 200 contas e a curva dizia 180: errou 10%.", "200 accounts came in and the curve said 180: it missed by 10%."),
        "Treino, validação e teste": ("é como estudar com exercícios (treino), fazer simulado (validação) e só depois a prova (teste).",
                                      "like studying with exercises (train), taking a mock exam (validation) and only then the real one (test)."),
        "Penalização (ridge)": ("com 4 semanas de gasto quase igual, a conta poderia inventar um teto enorme. A penalização é uma mola que segura.",
                                "with 4 weeks of nearly equal spend, the fit could make up a huge ceiling. The penalty is a spring that holds it back."),
        "Extrapolação": ("a campanha nunca passou de R$ 100 mil. Dizer o que acontece com R$ 300 mil é chute.",
                         "the campaign never went above R$ 100K. Saying what happens at R$ 300K is a guess."),
    }
    assert set(exemplos) <= {t for t, _ in termos_pt} and len(termos_pt) == len(termos_en)
    for (chave, _), (t, d) in zip(termos_pt, termos_en if EN else termos_pt):
        ex = exemplos.get(chave)
        st.markdown(md(f"**{t}** — {d}" + (f"  \n🧪 *{L('Exemplo', 'Example')}:* {L(*ex)}" if ex else "")))
