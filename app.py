"""Ícaro — curvas de resposta de mídia: até onde vale a pena investir."""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from icaro import modelo as M

RAIZ = Path(__file__).parent
st.set_page_config(page_title="Ícaro · curvas de resposta", page_icon=str(RAIZ / "assets/icaro.svg"), layout="wide")

# ------------------------------------------------------------------ paleta
AZUL = "#2a78d6"        # treino / curva
AZUL_ESC = "#0e3f7a"    # curva ajustada
LARANJA = "#eb6834"     # teste
CINZA = "#b9b8b3"       # fora da janela
CINZA_ESC = "#6b6a66"   # curva verdadeira
STATUS = {  # reservado para status, sempre com ícone + texto
    "espaço": ("#1baf7a", "▲", "Tem espaço para crescer"),
    "perto": ("#eda100", "●", "Perto do limite"),
    "passou": ("#e34948", "▼", "Passou do ponto"),
}

st.markdown("""
<style>
h1, h2, h3 { letter-spacing: -0.01em; }
.selo {display:inline-block; padding:2px 10px; border-radius:999px; font-size:0.78rem; font-weight:600;
       background:#e8f1fc; color:#0e3f7a; border:1px solid #9cc2ee; margin-left:6px; vertical-align:middle;}
.nota {font-size:0.9rem; color:#52514e;}
.caixa {background:#f3f7fc; border-left:4px solid #2a78d6; padding:12px 16px; border-radius:6px; margin:6px 0 14px;}
@media (prefers-color-scheme: dark) {
  .selo {background:#16304f; color:#cfe2f8; border-color:#3987e5;}
  .caixa, .caixa * {color:#ffffff !important;}
  .caixa {background:#15212f;}
  .nota {color:#c3c2b7;}
}
</style>
""", unsafe_allow_html=True)


def br(v, casas=0):
    """Número no formato brasileiro."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    s = f"{v:,.{casas}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def brl(v_mil, casas=0):
    return f"R$ {br(v_mil, casas)} mil"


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
    st.image(str(RAIZ / "assets/icaro_capa.png"), width="stretch")
    st.markdown("### Ícaro")
    st.caption("Até onde vale a pena investir em cada campanha antes de o retorno derreter.")
    st.divider()
    st.markdown("**Campanhas para modelar**")
    midias = st.multiselect("Mídia", sorted(df.midia.unique()), default=sorted(df.midia.unique()))
    opcoes = [c for c in TODAS if c.split(" | ")[0] in midias]
    escolhidas = st.multiselect("Campanha (mídia | tipo | subtipo)", opcoes, default=opcoes)
    st.divider()
    cac_lim = st.slider("CAC marginal máximo aceito (R$)", 100, 1500, 600, 50,
                        help="Quanto você topa pagar pela PRÓXIMA conta aberta. Acima disso, a campanha é considerada saturada.")
    mostrar_verdade = st.toggle("Mostrar a curva verdadeira", value=False,
                                help="A base é sintética: cada campanha nasceu de uma curva conhecida. "
                                     "Ligando isso dá pra ver se o modelo acertou.")
    jan_max = st.select_slider("Histórico máximo por curva (semanas)", options=list(range(8, M.JANELA_MAX + 1)),
                               value=M.JANELA_MAX_PADRAO,
                               help="Maior janela de histórico que o modelo pode usar para montar cada curva. "
                                    "O modelo testa, semana a semana, janelas de 6 semanas até esse limite (no máximo 26) e escolhe uma por campanha.")
    with st.expander("Ajuste fino do modelo"):
        lam = st.select_slider("Força da penalização (λ)", options=[0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2],
                               value=M.LAMBDA_PADRAO,
                               help="0 = sem penalização. Quanto maior, mais o modelo desconfia de curvas extremas.")
    st.divider()
    st.caption("Base sintética · inspirado num projeto real que fiz no varejo. "
               "Por Gabriela Gatti Rodrigues.")

if not escolhidas:
    st.info("Escolha pelo menos uma campanha na barra lateral.")
    st.stop()

ajustes = ajustar(tuple(escolhidas), lam, jan_max)
ULT = df.semana.max()


def atual(c, semanas=4):
    d = df[(df.campanha == c)].sort_values("semana").tail(semanas)
    return d.gasto_mil.mean(), d.contas_abertas.mean()


def x_max_campanha(c):
    return df[df.campanha == c].gasto_mil.max()


# ------------------------------------------------------------------ gráficos
LAYOUT = dict(
    margin=dict(l=10, r=10, t=84, b=10), height=360, hovermode="closest",
    plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
    legend=dict(orientation="h", yanchor="top", y=-0.24, x=0, font=dict(size=11), entrywidth=0),
    font=dict(size=12), separators=",.",
)
def lay(fig, **kw):
    fig.update_layout(**{**LAYOUT, **kw})


EIXO = dict(showgrid=True, gridcolor="rgba(128,128,128,0.15)", zeroline=False, linecolor="rgba(128,128,128,0.4)")


def grafico_curva(c, aj: M.Ajuste, extra=None, altura=450):
    d = df[df.campanha == c]
    tr = d[d.semana.isin(aj.semanas_treino)]
    te = d[d.semana.isin(aj.semanas_teste)]
    fora = d[~d.semana.isin(aj.semanas_treino + aj.semanas_teste)]
    xmax_obs = d.gasto_mil.max()
    xs_dentro = np.linspace(0, xmax_obs, 200)
    xs_fora = np.linspace(xmax_obs, xmax_obs * 1.4, 60)
    fig = go.Figure()
    hov = "Semana de %{customdata}<br>Gasto: R$ %{x:.1f} mil<br>Contas abertas: %{y}<extra>%{fullData.name}</extra>"
    fig.add_scatter(x=fora.gasto_mil, y=fora.contas_abertas, mode="markers", name="Fora da janela",
                    marker=dict(size=8, color=CINZA, line=dict(width=1, color="white")),
                    customdata=fora.semana.dt.strftime("%d/%m/%Y"), hovertemplate=hov)
    fig.add_scatter(x=tr.gasto_mil, y=tr.contas_abertas, mode="markers", name="Treino",
                    marker=dict(size=9, color=AZUL, line=dict(width=1.5, color="white")),
                    customdata=tr.semana.dt.strftime("%d/%m/%Y"), hovertemplate=hov)
    fig.add_scatter(x=te.gasto_mil, y=te.contas_abertas, mode="markers", name="Teste",
                    marker=dict(size=9, color=LARANJA, symbol="diamond", line=dict(width=1.5, color="white")),
                    customdata=te.semana.dt.strftime("%d/%m/%Y"), hovertemplate=hov)
    fig.add_scatter(x=xs_dentro, y=aj.prever_aval(xs_dentro), mode="lines", name="Avaliação (só treino)",
                    line=dict(color="#9cc2ee", width=1.5),
                    hovertemplate="Gasto: R$ %{x:.1f} mil<br>Previsto: %{y:.0f}<extra>Avaliação (só treino)</extra>")
    fig.add_scatter(x=xs_dentro, y=aj.prever(xs_dentro), mode="lines", name="Curva final",
                    line=dict(color=AZUL_ESC, width=2.5),
                    hovertemplate="Gasto: R$ %{x:.1f} mil<br>Previsto: %{y:.0f}<extra>Curva final</extra>")
    fig.add_scatter(x=xs_fora, y=aj.prever(xs_fora), mode="lines", name="Extrapolação",
                    line=dict(color=AZUL_ESC, width=2, dash="dot"),
                    hovertemplate="Gasto: R$ %{x:.1f} mil<br>Previsto: %{y:.0f}<br>(fora do que já foi testado)<extra>Curva final</extra>")
    if mostrar_verdade and c in verdade.index:
        v = verdade.loc[c]
        xs = np.concatenate([xs_dentro, xs_fora])
        fig.add_scatter(x=xs, y=M.hill(xs, v.beta, v.gamma, v.alpha), mode="lines", name="Curva verdadeira",
                        line=dict(color=CINZA_ESC, width=2, dash="dash"),
                        hovertemplate="Gasto: R$ %{x:.1f} mil<br>Verdadeiro: %{y:.0f}<extra>Curva verdadeira</extra>")
    if extra:
        extra(fig)
    lay(fig, height=altura,
                      title=dict(text=f"<b>{c}</b><br><span style='font-size:12px'>MAPE treino {br(aj.mape_treino, 1)}% · "
                                      f"teste {br(aj.mape_teste, 1)}% · janela de {aj.janela} semanas</span><br>"
                                      f"<span style='font-size:13px'>{aviso(c)}</span>",
                                 font=dict(size=14), x=0, xanchor="left"))
    fig.update_xaxes(title="Gasto semanal (R$ mil)", rangemode="tozero", **EIXO)
    fig.update_yaxes(title="Contas abertas na semana", rangemode="tozero", **EIXO)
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
                          annotation_text=f"saturação: {brl(x_sat, 1)}", annotation_position="top left",
                          annotation_font_size=11)
        fig.add_scatter(x=[g_hoje], y=[float(a.prever(g_hoje))], mode="markers+text", name="Hoje",
                        marker=dict(size=15, color="#f2b233", symbol="star", line=dict(width=1.5, color="#333")),
                        text=["hoje"], textposition="bottom right",
                        hovertemplate="Hoje: R$ %{x:.1f} mil/sem.<extra></extra>")
    return _f


def aviso(c):
    cor, icone, rotulo = STATUS[SAT.loc[c, "status"]]
    return f"<span style='color:{cor}'><b>{icone} {rotulo}</b></span>"


# ------------------------------------------------------------------ cabeçalho
st.markdown("# Ícaro")
st.markdown("Curvas de resposta de mídia: quantas **contas abertas** cada campanha traz por real investido, "
            "e **a partir de onde o investimento começa a saturar**.")
st.caption("Como o Ícaro do mito, que subiu perto demais do sol: a partir de certo ponto, mais verba só derrete o retorno.")

_t = st.tabs(["Curvas", "Saturação", "Simulador de verba", "Dados", "Como o modelo funciona", "Glossário"])
abas = [_t[3], _t[0], _t[1], _t[2], _t[4], _t[5]]   # abas[0] = Dados, abas[1] = Curvas, ... (ordem do código)

# ================================================================== DADOS (exploratória)
MIDIA_COR = {"Google": "#2a78d6", "Meta": "#eb6834", "TikTok": "#1baf7a"}   # categórico fixo, por entidade

with abas[0]:
    base = df[df.campanha.isin(escolhidas)].copy()
    dmin, dmax = base.semana.min().date(), base.semana.max().date()
    per = st.slider("Período", min_value=dmin, max_value=dmax, value=(dmin, dmax), format="DD/MM/YYYY", key="per_eda")
    base = base[(base.semana.dt.date >= per[0]) & (base.semana.dt.date <= per[1])]
    if base.empty:
        st.info("Sem semanas no período escolhido.")
    else:
        # ---------------- KPIs: últimas 4 semanas vs 4 anteriores
        semanas_ord = sorted(base.semana.unique())
        ult4, ant4 = semanas_ord[-4:], semanas_ord[-8:-4]
        def soma(sem, col):
            return base[base.semana.isin(sem)][col].sum()
        g_tot, c_tot = base.gasto_mil.sum(), base.contas_abertas.sum()
        k = st.columns(5)
        k[0].metric("Investimento no período", f"R$ {br(g_tot / 1000, 1)} mi" if g_tot >= 1000 else brl(g_tot))
        k[1].metric("Contas abertas", br(c_tot))
        k[2].metric("CAC médio", f"R$ {br(g_tot * 1000 / max(c_tot, 1))}")
        if len(ant4) == 4:
            g_u, g_a = soma(ult4, "gasto_mil"), soma(ant4, "gasto_mil")
            c_u, c_a = soma(ult4, "contas_abertas"), soma(ant4, "contas_abertas")
            cac_u, cac_a = g_u * 1000 / max(c_u, 1), g_a * 1000 / max(c_a, 1)
            k[3].metric("Contas · últimas 4 sem.", br(c_u), f"{br((c_u / c_a - 1) * 100, 1)}% vs. 4 anteriores")
            k[4].metric("CAC · últimas 4 sem.", f"R$ {br(cac_u)}", f"{br((cac_u / cac_a - 1) * 100, 1)}% vs. 4 anteriores",
                        delta_color="inverse")
        st.caption(f"{base.campanha.nunique()} campanhas · {len(semanas_ord)} semanas · "
                   f"{per[0].strftime('%d/%m/%Y')} a {per[1].strftime('%d/%m/%Y')}. Filtros de mídia e campanha na barra lateral.")

        # ---------------- evolução semanal por mídia (dois gráficos, um eixo cada)
        sem_m = base.groupby(["semana", "midia"], as_index=False)[["gasto_mil", "contas_abertas"]].sum()
        g1, g2 = st.columns(2)
        for col, medida, titulo, fmt in [(g1, "gasto_mil", "Investimento semanal por mídia (R$ mil)", "R$ %{y:.1f} mil"),
                                         (g2, "contas_abertas", "Contas abertas por semana, por mídia", "%{y:.0f} contas")]:
            f = go.Figure()
            for m in [m for m in MIDIA_COR if m in sem_m.midia.unique()]:
                d = sem_m[sem_m.midia == m]
                f.add_scatter(x=d.semana, y=d[medida], mode="lines", name=m, stackgroup="um",
                              line=dict(width=1.5, color=MIDIA_COR[m]),
                              hovertemplate=f"%{{x|%d/%m/%Y}}<br>{m}: {fmt}<extra></extra>")
            lay(f, height=330, hovermode="x unified", title=dict(text=f"<b>{titulo}</b>", x=0, font=dict(size=14)),
                margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-0.12, x=0, yanchor="top", traceorder="normal"))
            f.update_xaxes(**EIXO); f.update_yaxes(rangemode="tozero", **EIXO)
            col.plotly_chart(f, width="stretch")

        # ---------------- CAC semanal
        sem_t = base.groupby("semana", as_index=False)[["gasto_mil", "contas_abertas"]].sum()
        sem_t["cac"] = sem_t.gasto_mil * 1000 / sem_t.contas_abertas.clip(lower=1)
        sem_t["mm4"] = sem_t.cac.rolling(4, min_periods=1).mean()
        f = go.Figure()
        f.add_scatter(x=sem_t.semana, y=sem_t.cac, mode="lines", name="CAC semanal", line=dict(color="#9cc2ee", width=1.5),
                      hovertemplate="%{x|%d/%m/%Y}<br>CAC: R$ %{y:.0f}<extra></extra>")
        f.add_scatter(x=sem_t.semana, y=sem_t.mm4, mode="lines", name="Média móvel 4 semanas",
                      line=dict(color=AZUL_ESC, width=2.5), hovertemplate="%{x|%d/%m/%Y}<br>MM4: R$ %{y:.0f}<extra></extra>")
        lay(f, height=300, hovermode="x unified", title=dict(text="<b>CAC médio semanal (R$)</b>", x=0, font=dict(size=14)),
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
            f.add_bar(y=por_tipo.tipo, x=por_tipo.gasto_mil, orientation="h", marker_color=AZUL, marker_line_width=0,
                      text=[f"{brl(v)} · CAC R$ {br(c)}" for v, c in zip(por_tipo.gasto_mil, por_tipo.cac)],
                      textposition="outside", cliponaxis=False,
                      hovertemplate="%{y}<br>Investimento: R$ %{x:.0f} mil<extra></extra>")
            lay(f, height=320, showlegend=False, margin=dict(l=10, r=120, t=50, b=10),
                title=dict(text="<b>Investimento por tipo de produto</b>", x=0, font=dict(size=14)))
            f.update_xaxes(title="R$ mil no período", **EIXO); f.update_yaxes(**{**EIXO, "showgrid": False})
            st.plotly_chart(f, width="stretch")
        with h2:
            mt = base.groupby(["midia", "tipo"], as_index=False)[["gasto_mil", "contas_abertas"]].sum()
            mt["cac"] = mt.gasto_mil * 1000 / mt.contas_abertas.clip(lower=1)
            piv = mt.pivot(index="tipo", columns="midia", values="cac")
            f = go.Figure(go.Heatmap(
                z=piv.values, x=list(piv.columns), y=list(piv.index), colorscale=[[0, "#e8f1fc"], [1, "#0e3f7a"]],
                text=[[("–" if np.isnan(v) else f"R$ {br(v)}") for v in row] for row in piv.values],
                texttemplate="%{text}", xgap=2, ygap=2, colorbar=dict(title="CAC (R$)", thickness=10),
                hovertemplate="%{x} · %{y}<br>CAC médio: %{text}<extra></extra>"))
            lay(f, height=320, showlegend=False, margin=dict(l=10, r=10, t=50, b=10),
                title=dict(text="<b>CAC médio por mídia × tipo</b><br><span style='font-size:12px'>"
                                "mais escuro = mais caro; “–” = combinação sem campanha</span>", x=0, font=dict(size=14)))
            f.update_xaxes(showgrid=False); f.update_yaxes(showgrid=False)
            st.plotly_chart(f, width="stretch")

        # ---------------- gasto × contas (todas as semanas)
        f = go.Figure()
        for m in [m for m in MIDIA_COR if m in base.midia.unique()]:
            d = base[base.midia == m]
            f.add_scatter(x=d.gasto_mil, y=d.contas_abertas, mode="markers", name=m,
                          marker=dict(size=8, color=MIDIA_COR[m], opacity=0.75, line=dict(width=1, color="white")),
                          customdata=np.stack([d.campanha, d.semana.dt.strftime("%d/%m/%Y")], axis=-1),
                          hovertemplate="%{customdata[0]}<br>Semana de %{customdata[1]}<br>"
                                        "Gasto R$ %{x:.1f} mil · %{y} contas<extra></extra>")
        lay(f, height=380, title=dict(text="<b>Gasto × contas abertas — cada ponto é uma campanha numa semana</b><br>"
                                           "<span style='font-size:12px'>a nuvem já mostra o retorno decrescente que as "
                                           "curvas vão modelar</span>", x=0, font=dict(size=14)),
            margin=dict(l=10, r=10, t=64, b=10), legend=dict(orientation="h", y=-0.2, x=0))
        f.update_xaxes(title="Gasto semanal (R$ mil)", **EIXO); f.update_yaxes(title="Contas abertas", **EIXO)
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
        leitura = [
            f"**{tipo_top.tipo}** concentra **{br(share_top)}%** do investimento no período.",
            f"A combinação mais barata é **{barato.midia} · {barato.tipo}** (CAC R\\$ {br(barato.cac)}); a mais cara, "
            f"**{caro.midia} · {caro.tipo}** (CAC R\\$ {br(caro.cac)}) — {br(caro.cac / barato.cac, 1)}× mais.",
            f"O CAC médio da segunda metade do período ficou **{br(abs(cac_fim / cac_ini - 1) * 100, 1)}% "
            f"{'acima' if cac_fim > cac_ini else 'abaixo'}** da primeira metade.",
            f"A campanha com menos variação de verba é **{amp.idxmin()}** (maior gasto só {br(amp.min(), 1)}× o menor): "
            "é onde a curva tem menos informação para se apoiar.",
            "No gráfico de dispersão, a nuvem de cada mídia sobe e vai deitando — o retorno decrescente que as curvas "
            "da aba Curvas modelam, campanha a campanha.",
        ]
        st.markdown("### O que os dados mostram")
        st.markdown("\n".join(f"- {t}" for t in leitura))

        # ---------------- resumo por campanha + base
        st.markdown("### Resumo por campanha")
        res = base.groupby("campanha").agg(
            semanas=("semana", "nunique"), gasto_total=("gasto_mil", "sum"), gasto_medio=("gasto_mil", "mean"),
            gasto_min=("gasto_mil", "min"), gasto_max=("gasto_mil", "max"), contas=("contas_abertas", "sum"),
            contas_media=("contas_abertas", "mean")).reset_index()
        res["cac"] = res.gasto_total * 1000 / res.contas.clip(lower=1)
        res["amplitude"] = res.gasto_max / res.gasto_min
        res = res.sort_values("gasto_total", ascending=False)
        st.dataframe(res.rename(columns={
            "campanha": "Campanha", "semanas": "Semanas", "gasto_total": "Investimento (R$ mil)",
            "gasto_medio": "Gasto médio/sem. (R$ mil)", "gasto_min": "Menor gasto/sem.", "gasto_max": "Maior gasto/sem.",
            "contas": "Contas abertas", "contas_media": "Contas/sem.", "cac": "CAC médio (R$)",
            "amplitude": "Maior ÷ menor gasto"}),
            hide_index=True, width="stretch",
            column_config={c: st.column_config.NumberColumn(format="%.1f") for c in
                           ["Investimento (R$ mil)", "Gasto médio/sem. (R$ mil)", "Menor gasto/sem.", "Maior gasto/sem.",
                            "Contas/sem.", "Maior ÷ menor gasto"]} |
                          {"CAC médio (R$)": st.column_config.NumberColumn(format="%.0f"),
                           "Contas abertas": st.column_config.NumberColumn(format="%d")})
        st.caption("“Maior ÷ menor gasto” mostra quanta variação de verba cada campanha teve. Pouca variação = pontos "
                   "concentrados numa faixa estreita = curva mais difícil de estimar (um dos motivos da penalização).")

        with st.expander("Ver a base semanal"):
            st.dataframe(base.sort_values(["semana", "campanha"], ascending=[False, True]).rename(columns={
                "semana": "Semana", "campanha": "Campanha", "midia": "Mídia", "tipo": "Tipo", "subtipo": "Subtipo",
                "gasto_mil": "Gasto (R$ mil)", "contas_abertas": "Contas abertas"}),
                hide_index=True, width="stretch",
                column_config={"Semana": st.column_config.DateColumn(format="DD/MM/YYYY")})
            st.download_button("Baixar base filtrada (CSV)",
                               base.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
                               "icaro_base_semanal.csv", "text/csv")

# ================================================================== CURVAS
with abas[1]:
    tab = pd.DataFrame([{
        "Campanha": c, "Mídia": c.split(" | ")[0], "Tipo": c.split(" | ")[1], "Subtipo": c.split(" | ")[2],
        "Situação": f"{STATUS[SAT.loc[c, 'status']][1]} {STATUS[SAT.loc[c, 'status']][2]}",
        "β teto (contas/sem.)": a.beta, "γ meia-carga (R$ mil)": a.gamma, "α formato": a.alpha,
        "Formato": "C (já nasce deitando)" if a.alpha <= 1.05 else "S (demora a engrenar)",
        "Janela (semanas)": a.janela, "MAPE treino (%)": a.mape_treino, "MAPE teste (%)": a.mape_teste,
        "MAPE curva final (%)": a.mape_final,
    } for c, a in ajustes.items()])

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Campanhas modeladas", len(ajustes))
    k2.metric("MAPE médio no treino", f"{br(tab['MAPE treino (%)'].mean(), 1)}%")
    k3.metric("MAPE médio no teste", f"{br(tab['MAPE teste (%)'].mean(), 1)}%",
              help="Teste = últimas 8 semanas, que o modelo nunca viu.")
    k4.metric("Janela mais comum", f"{int(tab['Janela (semanas)'].mode().iloc[0])} semanas")

    passou = [c for c in ajustes if SAT.loc[c, "status"] == "passou"]
    perto = [c for c in ajustes if SAT.loc[c, "status"] == "perto"]
    if passou:
        st.error(f"**{len(passou)} de {len(ajustes)} campanhas passaram do ponto de saturação** "
                 f"(a próxima conta aberta custa mais de R\\$ {br(cac_lim)}): " + "; ".join(passou) + ".", icon="🔻")
    if perto:
        st.warning(f"**{len(perto)} perto do limite:** " + "; ".join(perto) + ".", icon="⚠️")
    if not passou and not perto:
        st.success(f"Nenhuma campanha saturada com CAC marginal máximo de R\\$ {br(cac_lim)}.", icon="✅")

    st.markdown('<div class="nota">Cada ponto é uma semana. Azul = semanas usadas para treinar, laranja = últimas 8 semanas '
                '(teste), cinza = semanas fora da janela escolhida. A <b>linha azul-clara</b> é a curva de avaliação, '
                'treinada sem o teste — é dela que saem os MAPEs. A <b>linha escura</b> é a curva final, reajustada com '
                'a mesma janela até a semana mais recente (incluindo o teste): é ela que decide se a campanha está '
                'saturada e alimenta o simulador. A linha pontilhada é a curva além do maior gasto já '
                'testado — ali é chute do modelo. A ⭐ é o gasto de hoje (média das últimas 4 semanas) e a faixa vermelha começa '
                'no gasto de saturação.</div>', unsafe_allow_html=True)

    cols = st.columns(2)
    for i, (c, a) in enumerate(ajustes.items()):
        with cols[i % 2]:
            st.plotly_chart(grafico_curva(c, a, extra=marcas_saturacao(c, a)), width="stretch", key=f"curva_{c}")

    st.markdown("### Coeficientes")
    st.dataframe(
        tab.drop(columns=["Mídia", "Tipo", "Subtipo"]), hide_index=True, width="stretch",
        column_config={
            "β teto (contas/sem.)": st.column_config.NumberColumn(format="%.0f"),
            "γ meia-carga (R$ mil)": st.column_config.NumberColumn(format="%.1f"),
            "α formato": st.column_config.NumberColumn(format="%.2f"),
            "MAPE treino (%)": st.column_config.NumberColumn(format="%.1f"),
            "MAPE teste (%)": st.column_config.NumberColumn(format="%.1f"),
            "MAPE curva final (%)": st.column_config.NumberColumn(format="%.1f"),
        })
    st.caption("β, γ e α são da curva final (a que vale para as recomendações). MAPE de treino e de teste vêm da "
               "curva de avaliação; o MAPE da curva final é medido nas próprias semanas que ela usou.")
    st.download_button("Baixar coeficientes (CSV)", tab.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
                       "icaro_coeficientes.csv", "text/csv")

# ================================================================== SATURAÇÃO
with abas[2]:
    st.markdown(f"""<div class="caixa">Uma campanha <b>satura</b> quando a <b>próxima</b> conta aberta fica cara demais.
    Aqui o limite é um CAC marginal de <b>R$ {br(cac_lim)}</b> (ajuste na barra lateral). O <b>gasto de saturação</b>
    é o gasto semanal em que a curva cruza esse limite. <b>Gasto de hoje</b> = média das últimas 4 semanas.</div>""",
                unsafe_allow_html=True)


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
        fig.add_bar(y=d.campanha, x=d.pct, orientation="h", name=f"{icone} {rotulo}", marker_color=cor,
                    marker_line=dict(width=0), width=0.55,
                    customdata=np.stack([d.gasto_hoje, d.gasto_sat.fillna(np.nan), d.cac_marg], axis=-1),
                    text=[f"{icone} {'>' if v >= 300 else ''}{br(v)}%" for v in d.pct], textposition="outside",
                    hovertemplate="<b>%{y}</b><br>Gasto hoje: R$ %{customdata[0]:.1f} mil<br>"
                                  "Gasto de saturação: R$ %{customdata[1]:.1f} mil<br>"
                                  "CAC marginal hoje: R$ %{customdata[2]:.0f}<extra></extra>")
    fig.add_vline(x=100, line=dict(color=CINZA_ESC, width=1.5, dash="dash"),
                  annotation_text="ponto de saturação", annotation_position="top")
    fig.update_layout(**{**LAYOUT, "height": 80 + 38 * len(sat), "margin": dict(l=10, r=60, t=30, b=10)},
                      barmode="overlay", showlegend=False)
    fig.update_xaxes(title="Gasto de hoje como % do gasto de saturação", ticksuffix="%",
                     range=[0, max(s_plot.pct.max(), 100) * 1.15], **EIXO)
    fig.update_yaxes(categoryorder="array", categoryarray=list(sat.campanha), **{**EIXO, "showgrid": False})
    st.plotly_chart(fig, width="stretch")

    tabela_sat = pd.DataFrame({
        "Campanha": sat.campanha,
        "Situação": [f"{STATUS[s][1]} {STATUS[s][2]}" for s in sat.status],
        "Gasto hoje (R$ mil/sem.)": sat.gasto_hoje.round(1),
        "Gasto de saturação (R$ mil/sem.)": sat.gasto_sat.round(1),
        "CAC médio hoje (R$)": sat.cac_medio.round(0),
        "CAC marginal hoje (R$)": sat.cac_marg.round(0),
    })
    st.dataframe(tabela_sat, hide_index=True, width="stretch")

    st.markdown("### Olhando uma campanha de perto")
    c_sel = st.selectbox("Campanha", list(ajustes.keys()), key="sat_sel")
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
        f2.add_scatter(x=xs, y=cac_m, mode="lines", name="CAC marginal", line=dict(color=AZUL_ESC, width=2.5),
                       hovertemplate="Gasto: R$ %{x:.1f} mil<br>Próxima conta custa R$ %{y:.0f}<extra></extra>")
        f2.add_hline(y=cac_lim, line=dict(color=STATUS["passou"][0], width=1.5, dash="dash"),
                     annotation_text=f"limite R$ {br(cac_lim)}", annotation_position="top left")
        f2.add_scatter(x=[g_hoje], y=[1000 / float(a.marginal(g_hoje))], mode="markers", name="Hoje",
                       marker=dict(size=14, color="#f2b233", symbol="star", line=dict(width=1.5, color="#333")),
                       hovertemplate="Hoje: próxima conta custa R$ %{y:.0f}<extra></extra>")
        lay(f2, height=450, showlegend=False,
                         title=dict(text="<b>Quanto custa a próxima conta aberta</b><br><span style='font-size:12px'>"
                                         "CAC marginal conforme o gasto semanal sobe</span>", x=0, font=dict(size=14)))
        f2.update_xaxes(title="Gasto semanal (R$ mil)", **EIXO)
        f2.update_yaxes(title="CAC marginal (R$)", range=[0, cac_lim * 3], **EIXO)
        st.plotly_chart(f2, width="stretch")

# ================================================================== SIMULADOR
with abas[3]:
    st.markdown('### Simulador de verba <span class="selo">acréscimo desta versão</span>', unsafe_allow_html=True)
    st.markdown('<div class="caixa">Não existia no projeto original. Dado um orçamento semanal, '
                'distribui a verba entre as campanhas selecionadas para trazer o máximo de contas abertas, '
                'usando as curvas ajustadas. Cada campanha pode ir no máximo até <b>30% acima do maior gasto que '
                'ela já teve</b> — além disso a curva é extrapolação e o modelo não merece tanta confiança.</div>',
                unsafe_allow_html=True)
    camps = list(ajustes.keys())
    hoje = np.array([atual(c)[0] for c in camps])
    teto = np.array([x_max_campanha(c) * 1.3 for c in camps])
    total_hoje = float(hoje.sum())
    orc = st.slider("Orçamento semanal total (R$ mil)", int(total_hoje * 0.5), int(min(total_hoje * 1.6, teto.sum())),
                    int(round(total_hoje)), 5,
                    help=f"Hoje (média das últimas 4 semanas) o gasto somado é de {brl(total_hoje)} por semana.")
    manter_min = st.checkbox("Não zerar nenhuma campanha (mínimo de 30% do gasto de hoje)", value=True)
    piso = hoje * 0.3 if manter_min else None

    x_opt = M.alocar_verba([ajustes[c] for c in camps], orc, teto, piso)
    ass_hoje = sum(float(ajustes[c].prever(g)) for c, g in zip(camps, hoje))
    ass_mesma_prop = sum(float(ajustes[c].prever(g * orc / total_hoje)) for c, g in zip(camps, hoje))
    ass_opt = sum(float(ajustes[c].prever(g)) for c, g in zip(camps, x_opt))

    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric("Hoje · contas abertas/semana", br(ass_hoje), help="Gasto médio das últimas 4 semanas, pela curva.")
        st.caption(f"Gasto {brl(total_hoje)} · CAC médio R$ {br(total_hoje * 1000 / ass_hoje)}".replace("$", "\\$"))
    with m2:
        st.metric("Orçamento escolhido, divisão de hoje", br(ass_mesma_prop),
                  help="Orçamento do slider distribuído na mesma proporção de hoje.")
        st.caption(f"Gasto {brl(orc)} · CAC médio R$ {br(orc * 1000 / ass_mesma_prop)}".replace("$", "\\$"))
    with m3:
        st.metric("Orçamento escolhido, divisão sugerida", br(ass_opt),
                  f"{'+' if ass_opt >= ass_mesma_prop else ''}{br((ass_opt / ass_mesma_prop - 1) * 100, 1)}% vs. divisão de hoje")
        st.caption(f"Gasto {brl(orc)} · CAC médio R$ {br(orc * 1000 / ass_opt)}".replace("$", "\\$"))

    ordem = np.argsort(-(x_opt - hoje * orc / total_hoje))
    camps_o = [camps[i] for i in ordem]
    fig = go.Figure()
    fig.add_bar(y=camps_o, x=(hoje * orc / total_hoje)[ordem], orientation="h", name="Divisão de hoje (escalada)",
                marker_color=CINZA, hovertemplate="%{y}<br>Divisão de hoje: R$ %{x:.1f} mil<extra></extra>")
    fig.add_bar(y=camps_o, x=x_opt[ordem], orientation="h", name="Divisão sugerida", marker_color=AZUL,
                hovertemplate="%{y}<br>Sugerido: R$ %{x:.1f} mil<extra></extra>")
    fig.update_layout(**{**LAYOUT, "height": 120 + 46 * len(camps), "legend": dict(orientation="h", y=1.02, yanchor="bottom", x=0)},
                      barmode="group", bargap=0.3, bargroupgap=0.08)
    fig.update_xaxes(title="Gasto semanal (R$ mil)", **EIXO)
    fig.update_yaxes(autorange="reversed", **{**EIXO, "showgrid": False})
    st.plotly_chart(fig, width="stretch")

    sim = pd.DataFrame({
        "Campanha": camps,
        "Gasto hoje (R$ mil)": hoje.round(1),
        "Sugerido (R$ mil)": x_opt.round(1),
        "Variação (%)": ((x_opt / hoje - 1) * 100).round(0),
        "Contas hoje": [round(float(ajustes[c].prever(g))) for c, g in zip(camps, hoje)],
        "Contas no sugerido": [round(float(ajustes[c].prever(g))) for c, g in zip(camps, x_opt)],
        "CAC marginal no sugerido (R$)": [round(1000 / float(ajustes[c].marginal(g))) for c, g in zip(camps, x_opt)],
    })
    st.dataframe(sim, hide_index=True, width="stretch")
    st.caption("Na divisão ótima, o CAC marginal tende a ficar parecido entre as campanhas que não bateram no teto "
               "nem no piso: se uma estivesse trazendo a próxima conta mais barata, valeria mover verba para ela. "
               "Isso é estimativa do modelo — mudança grande de verba pede teste antes.")

# ================================================================== METODOLOGIA
with abas[4]:
    st.markdown("### De onde veio")
    st.markdown("""
Reconstrução pública, em outro cenário, de um projeto real que fiz no varejo: curvas de resposta do investimento em
mídia contra a quantidade de **clientes novos**, para saber se o investimento em cada campanha já estava saturando.
Lá, o ajuste rodava num Shiny em Python ao vivo por trás do painel: eu escolhia as campanhas, e saíam as curvas,
os pontos de treino e teste, o MAPE de cada um e a tabela de coeficientes. Esta versão reproduz isso.

Os dados aqui são **sintéticos** — os reais são confidenciais. Cada campanha foi gerada a partir de uma curva
conhecida, com ruído, sazonalidade leve e, em algumas, uma piora no meio do caminho (criativo cansado,
concorrente entrando). Por isso dá para ligar **"Mostrar a curva verdadeira"** e ver se o modelo acertou.
""")
    st.markdown('<div class="caixa"><b>O que é igual ao original:</b> campanha = mídia × tipo × subtipo; pontos semanais; '
                'curva de Hill; penalização; teste de várias janelas de histórico por campanha; MAPE de treino e teste '
                'no gráfico; tabela de coeficientes.<br><b>O que é acréscimo desta versão:</b> a aba de saturação '
                '(CAC marginal e gasto de saturação), o simulador de verba, a curva verdadeira e a separação '
                'explícita entre validação e teste descrita abaixo.</div>', unsafe_allow_html=True)

    st.markdown("### 1. O que é uma curva de resposta")
    st.markdown("""
Os primeiros reais de uma campanha acham as pessoas mais fáceis de converter. Conforme a verba cresce, a
campanha precisa ir atrás de gente cada vez menos interessada, e cada conta nova sai mais cara. A curva
mostra exatamente isso: sobe rápido no começo e vai **deitando**. O ponto em que ela deita demais é a saturação.
""")
    st.markdown("### 2. A fórmula (curva de Hill)")
    st.latex(r"\text{contas} = \beta \cdot \frac{\text{gasto}^{\alpha}}{\text{gasto}^{\alpha} + \gamma^{\alpha}}")
    st.markdown("""
- **β (teto):** o máximo de contas abertas por semana que a campanha entregaria com verba infinita.
- **γ (meia-carga):** o gasto semanal em que a campanha entrega metade do teto. γ pequeno = satura cedo.
- **α (formato):** até 1, a curva já nasce deitando (formato de **C**). Acima de 1, ela demora a engrenar e depois
  deita (formato de **S**) — comum em mídia de alcance, que precisa de volume mínimo antes de funcionar.
""")
    xs = np.linspace(0, 150, 200)
    fx = go.Figure()
    for a_, cor, nome in [(0.7, AZUL, "α = 0,7 (C)"), (1.0, AZUL_ESC, "α = 1,0 (C)"), (2.0, LARANJA, "α = 2,0 (S)")]:
        fx.add_scatter(x=xs, y=M.hill(xs, 400, 50, a_), mode="lines", name=nome, line=dict(color=cor, width=2.5),
                       hovertemplate="Gasto R$ %{x:.0f} mil → %{y:.0f}<extra>" + nome + "</extra>")
    fx.add_hline(y=400, line=dict(color=CINZA_ESC, dash="dot", width=1), annotation_text="β = teto (400)")
    fx.add_vline(x=50, line=dict(color=CINZA_ESC, dash="dot", width=1), annotation_text="γ = 50: metade do teto")
    fx.update_layout(**{**LAYOUT, "height": 320, "legend": dict(orientation="h", y=1.02, yanchor="bottom", x=0)},
                     title=None)
    fx.update_xaxes(title="Gasto semanal (R$ mil)", **EIXO)
    fx.update_yaxes(title="Contas abertas", **EIXO)
    st.plotly_chart(fx, width="stretch")

    st.markdown("### 3. Por que penalizar")
    st.markdown("""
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
""")
    st.latex(r"\text{perda} = \frac{1}{26}\sum_{t}\left(\frac{y_t - \hat y_t}{\bar y}\right)^2 "
             r"+ \lambda \sum_{p\,\in\,\{\beta,\gamma,\alpha\}} \left(\log p - \log p_0\right)^2")

    @st.cache_data
    def efeito_penalizacao(campanhas: tuple):
        linhas = []
        for lam_ in [0.0, M.LAMBDA_PADRAO]:
            ajs = M.ajustar_todas(df, campanhas, lam_)
            erros = []
            for c, a in ajs.items():
                v = verdade.loc[c]
                d = df[df.campanha == c].gasto_mil
                xs_ = np.linspace(d.quantile(0.05), d.quantile(0.95), 60)
                erros.append(np.mean(np.abs(a.prever(xs_) / M.hill(xs_, v.beta, v.gamma, v.alpha) - 1)) * 100)
            linhas.append({"Penalização": "sem (λ = 0)" if lam_ == 0 else f"com (λ = {br(lam_, 2)})",
                           "Erro da curva vs. curva verdadeira (%)": round(np.mean(erros), 1),
                           "MAPE teste médio (%)": round(np.mean([a.mape_teste for a in ajs.values()]), 1)})
        return pd.DataFrame(linhas)

    st.markdown("**Na prática, nesta base:**")
    st.dataframe(efeito_penalizacao(tuple(TODAS)), hide_index=True)
    st.caption("O MAPE de teste mede o quanto o modelo acerta as semanas recentes. O erro contra a curva verdadeira "
               "mede se o **formato** da curva está certo, que é o que importa para decidir verba. A penalização "
               "troca um pouco de acerto nas semanas recentes por um desenho de curva bem mais fiel — ela evita "
               "curvas que passam perto dos pontos mas erram onde a campanha satura.")

    st.markdown("### 4. Quanto histórico usar")
    st.markdown(f"""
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
saturação, CAC marginal e simulador usam sempre a curva final.
""")
    c_jan = st.selectbox("Ver a escolha da janela para", list(ajustes.keys()), key="jan_sel")
    aj = ajustes[c_jan]
    mv = aj.mape_validacao_por_janela
    fj = go.Figure()
    fj.add_bar(x=[str(j) for j in mv], y=list(mv.values()),
               marker_color=[AZUL_ESC if j == aj.janela else "#9cc2ee" for j in mv],
               marker_line=dict(width=0),
               text=[f"{br(v, 1)}%" if (j == aj.janela or v == min(mv.values())) else "" for j, v in mv.items()],
               textposition="outside",
               hovertemplate="Janela de %{x} semanas<br>MAPE na validação: %{y:.1f}%<extra></extra>")
    lim_parc = min(mv.values()) * (1 + M.TOLERANCIA_JANELA)
    fj.add_hline(y=lim_parc, line=dict(color=CINZA_ESC, width=1.5, dash="dash"),
                 annotation_text=f"melhor + {int(M.TOLERANCIA_JANELA * 100)}%", annotation_position="top left")
    fj.update_layout(**{**LAYOUT, "height": 320}, showlegend=False,
                     title=dict(text=f"<b>MAPE na validação por janela</b><br><span style='font-size:12px'>"
                                     f"menor erro: {min(mv, key=mv.get)} semanas · escolhida: {aj.janela} semanas "
                                     f"(a mais longa abaixo da linha tracejada)</span>", x=0, font=dict(size=14)))
    fj.update_xaxes(title="Janela de histórico (semanas)", type="category", **{**EIXO, "showgrid": False})
    fj.update_yaxes(title="MAPE (%)", **EIXO)
    st.plotly_chart(fj, width="stretch")
    if c_jan in verdade.index and isinstance(verdade.loc[c_jan, "semana_quebra"], str):
        st.caption(f"Esta campanha piorou a partir de {pd.to_datetime(verdade.loc[c_jan, 'semana_quebra']).strftime('%d/%m/%Y')} "
                   "na base sintética — por isso janelas longas, que misturam o antes e o depois, tendem a errar mais.")

    # ---------------- todas as campanhas × todas as janelas
    st.markdown("**Todas as campanhas, semana a semana**")
    camp_ord = list(ajustes.keys())
    jans = sorted({j for a_ in ajustes.values() for j in a_.mape_validacao_por_janela})
    Z = np.array([[ajustes[c].mape_validacao_por_janela.get(j, np.nan) for j in jans] for c in camp_ord])
    # erro relativo ao melhor da própria campanha: 0% = a melhor janela dela
    Zrel = (Z / np.nanmin(Z, axis=1, keepdims=True) - 1) * 100
    txt = [["●" if j == ajustes[c].janela else ("★" if Z[i, k] == np.nanmin(Z[i]) else "")
            for k, j in enumerate(jans)] for i, c in enumerate(camp_ord)]
    fh = go.Figure(go.Heatmap(
        z=np.minimum(Zrel, 60), x=[str(j) for j in jans], y=camp_ord, customdata=Z,
        colorscale=[[0, "#0e3f7a"], [0.33, "#2a78d6"], [1, "#eef4fb"]], zmin=0, zmax=60, xgap=1, ygap=1,
        text=txt, texttemplate="%{text}", textfont=dict(color="white", size=12),
        colorbar=dict(title="% acima<br>do melhor", thickness=10, ticksuffix="%"),
        hovertemplate="%{y}<br>Janela de %{x} semanas<br>MAPE validação: %{customdata:.1f}%<br>"
                      "%{z:.0f}% acima do melhor da campanha<extra></extra>"))
    lay(fh, height=120 + 28 * len(camp_ord), showlegend=False, margin=dict(l=10, r=10, t=70, b=10),
        title=dict(text="<b>MAPE na validação: cada campanha × cada janela</b><br><span style='font-size:12px'>"
                        "mais escuro = mais perto do melhor da campanha · ★ = menor erro · ● = janela escolhida "
                        "(parcimônia)</span>", x=0, font=dict(size=14)))
    fh.update_xaxes(title="Janela de histórico (semanas)", type="category", showgrid=False)
    fh.update_yaxes(showgrid=False, autorange="reversed")
    st.plotly_chart(fh, width="stretch")
    resumo_j = pd.DataFrame([{
        "Campanha": c, "Menor erro (semanas)": min(a_.mape_validacao_por_janela, key=a_.mape_validacao_por_janela.get),
        "MAPE do menor erro (%)": round(min(a_.mape_validacao_por_janela.values()), 1),
        "Janela escolhida (semanas)": a_.janela,
        "MAPE da escolhida (%)": round(a_.mape_validacao_por_janela[a_.janela], 1)} for c, a_ in ajustes.items()])
    st.dataframe(resumo_j, hide_index=True, width="stretch")
    st.caption("Quando a janela escolhida é mais longa que a de menor erro, é a regra de parcimônia agindo: a diferença "
               "de MAPE era pequena demais para confiar que a janela curta é melhor de verdade.")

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

    st.markdown("**Quanto o teto de histórico pesa, nesta base:**")
    st.dataframe(efeito_historico(tuple(TODAS), lam), hide_index=True)
    st.caption("Com menos semanas a curva reage mais rápido a mudanças da campanha, mas cada curva se apoia em menos "
               "pontos — o erro sobe um pouco. É uma troca: agilidade × estabilidade.")

    st.markdown("### 5. Do ajuste à decisão")
    st.markdown("""
- **CAC médio** = gasto ÷ contas abertas. Diz quanto custou, em média, cada conta.
- **CAC marginal** = quanto custa a **próxima** conta se eu colocar mais um pouco de verba. Vem da inclinação
  da curva no ponto de gasto atual. É ele que diz se vale a pena aumentar a verba.
- **Gasto de saturação** = gasto em que o CAC marginal bate o limite que o negócio aceita pagar.
- **Simulador:** vai entregando a verba em fatias pequenas, cada fatia para a campanha que devolve mais contas
  por ela, e depois refina com um otimizador. Cada campanha fica limitada a 30% acima do maior gasto que já teve,
  porque além disso a curva é extrapolação.
""")
    st.markdown("### 6. Limitações")
    st.markdown("""
- A curva olha cada campanha isolada: não considera que uma mídia ajuda a outra nem o efeito que fica para as
  semanas seguintes (*adstock*). Para isso existe o MMM, que é um passo além.
- Gasto não é aleatório: a verba sobe quando a campanha já está indo bem, o que pode deixar a curva otimista.
  O jeito de separar isso de verdade é teste de verba (geo-teste ou teste de holdout).
- Quando a campanha muda de patamar (quebra), sobra pouco histórico do "novo normal": a janela curta acerta o
  momento, mas a curva fica mais incerta. Dá pra ver isso em *Google | Empréstimo | PMax* com a curva verdadeira ligada.
- Fora da faixa de gasto já testada, a curva é chute — por isso a linha pontilhada e o teto no simulador.
""")

# ================================================================== GLOSSÁRIO
with abas[5]:
    termos = [
        ("Curva de resposta", "Gráfico de quanto resultado (aqui, contas abertas) cada nível de investimento traz."),
        ("Saturação", "Quando colocar mais verba traz cada vez menos resultado — a curva deitou."),
        ("Retorno marginal decrescente", "Cada real a mais rende menos que o real anterior."),
        ("Campanha", "Aqui, a combinação mídia × tipo × subtipo. Ex.: Google | Cartão | Search."),
        ("Curva de Hill", "Fórmula que desenha uma curva que sobe e depois deita, com três parâmetros: teto, meia-carga e formato."),
        ("β (beta) — teto", "Máximo de contas abertas por semana que a campanha entregaria com verba infinita."),
        ("γ (gama) — meia-carga", "Gasto semanal em que a campanha chega à metade do teto."),
        ("α (alfa) — formato", "Até 1: curva em C (deita desde o começo). Acima de 1: curva em S (demora a engrenar)."),
        ("CAC", "Custo de aquisição de cliente: gasto ÷ novas contas abertas."),
        ("CAC marginal", "Quanto custa a PRÓXIMA conta se a verba subir um pouco. Sobe conforme a campanha satura."),
        ("MAPE", "Erro percentual absoluto médio. MAPE de 8% = o modelo erra, em média, 8% para cima ou para baixo."),
        ("Treino, validação e teste", "Treino ensina a curva; validação escolhe a janela; teste mede o erro em semanas que o modelo nunca viu."),
        ("Janela de histórico", "Quantas semanas passadas entram no ajuste da curva."),
        ("Penalização (ridge)", "Custo extra na conta do ajuste que puxa os parâmetros para valores razoáveis quando há poucos dados."),
        ("λ (lambda)", "O tamanho desse custo extra. 0 = sem penalização."),
        ("Extrapolação", "Usar a curva num gasto maior do que qualquer um já observado. Pouco confiável."),
        ("Base sintética", "Dados gerados por simulação, com as curvas verdadeiras conhecidas, para poder conferir o modelo."),
        ("MMM (Marketing Mix Modeling)", "Modelo que junta todas as mídias, o efeito que fica para as semanas seguintes e fatores externos. Um passo além das curvas por campanha."),
    ]
    for t, d in termos:
        st.markdown(f"**{t}** — {d}")
