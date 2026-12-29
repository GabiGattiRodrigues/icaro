"""Gera a base sintética do Ícaro.

Cada campanha (mídia × tipo × subtipo) tem uma curva de Hill "verdadeira" escondida:
    contas_abertas = beta * gasto^alpha / (gasto^alpha + gamma^alpha)
com gasto semanal em R$ mil. Por cima entra ruído multiplicativo e, em algumas
campanhas, uma mudança de regime (a curva piora a partir de uma semana) — é isso
que faz a escolha da janela de histórico importar.
"""
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42
N_SEMANAS = 104
INICIO = "2024-05-06"

# nome, beta (teto semanal), gamma (gasto em R$ mil onde chega a 50% do teto),
# alpha (formato: <=1 é "C", >1 é "S"), gasto médio (R$ mil), semana da quebra, fator da quebra
CAMPANHAS = [
    ("Google | Cartão | Display",        620, 70, 1.0,  55, None, 1.00),
    ("Google | Cartão | Search",         480, 45, 0.9,  60, None, 1.00),
    ("Google | Conta Digital | Search",  350, 30, 1.1,  28, None, 1.00),
    ("Google | Empréstimo | PMax",       300, 55, 1.3,  35, 70,   0.75),
    ("Google | Investimentos | Discovery", 220, 40, 1.0,  22, None, 1.00),
    ("Meta | Cartão | Feed",             520, 60, 0.8,  75, 64,   0.80),
    ("Meta | Conta Digital | Reels",     400, 50, 1.2,  38, None, 1.00),
    ("Meta | Conta PJ | Stories",        180, 35, 1.0,  30, None, 1.00),
    ("TikTok | Conta Digital | Spark Ads", 380, 65, 1.6,  40, None, 1.00),
    ("TikTok | Cartão | In-Feed",        260, 45, 1.4,  45, 78,   0.70),
    ("Google | Conta PJ | Display",      200, 30, 1.0,  18, None, 1.00),
    ("Google | Conta Digital | PMax",    280, 45, 1.2,  30, None, 1.00),
    ("Meta | Empréstimo | Feed",         160, 30, 0.9,  22, None, 1.00),
    ("Meta | Investimentos | Reels",     210, 40, 1.3,  30, 72,   0.80),
    ("Meta | Conta Digital | Feed",      330, 55, 1.0,  50, None, 1.00),
    ("TikTok | Conta PJ | In-Feed",      150, 35, 1.5,  20, None, 1.00),
    ("TikTok | Investimentos | Spark Ads", 170, 40, 1.2,  38, None, 1.00),
    ("YouTube | Cartão | In-Stream",     300, 70, 1.5,  50, None, 1.00),
    ("YouTube | Conta Digital | Shorts", 260, 55, 1.2,  32, None, 1.00),
    ("LinkedIn | Conta PJ | Sponsored Content", 140, 50, 1.2, 35, None, 1.00),
    ("LinkedIn | Conta PJ | Lead Gen",   110, 40, 1.0,  24, None, 1.00),
]

# CPM (R$ por mil impressões) e CTR (%) de partida por mídia e formato (valores inventados, só para dar escala)
ENTREGA = {
    ("Google", "Search"): (280, 6.0), ("Google", "Display"): (9, 0.45), ("Google", "PMax"): (32, 1.3),
    ("Google", "Discovery"): (20, 0.9), ("Meta", "Feed"): (26, 1.1), ("Meta", "Reels"): (18, 0.8),
    ("Meta", "Stories"): (17, 0.7), ("TikTok", "Spark Ads"): (15, 0.8), ("TikTok", "In-Feed"): (13, 0.6),
    ("YouTube", "In-Stream"): (22, 0.55), ("YouTube", "Shorts"): (12, 0.40),
    ("LinkedIn", "Sponsored Content"): (120, 0.65), ("LinkedIn", "Lead Gen"): (140, 0.75),
}


def hill(x, beta, gamma, alpha):
    x = np.maximum(x, 0)
    return beta * x**alpha / (x**alpha + gamma**alpha)


def gerar():
    rng = np.random.default_rng(SEED)
    semanas = pd.date_range(INICIO, periods=N_SEMANAS, freq="W-MON")
    linhas, params = [], []
    for nome, beta, gamma, alpha, gasto_medio, quebra, fator in CAMPANHAS:
        midia, tipo, subtipo = [p.strip() for p in nome.split("|")]
        # gasto: AR(1) em log + testes de verba ocasionais (dão variação p/ identificar a curva)
        # AR(1) em log: a verba anda de semana a semana, mas volta para o patamar da campanha
        desvio = np.zeros(N_SEMANAS)
        choques = rng.normal(0, 0.10, N_SEMANAS)
        for t in range(1, N_SEMANAS):
            desvio[t] = 0.92 * desvio[t - 1] + choques[t]
        log_g = np.log(gasto_medio) + desvio
        testes = rng.random(N_SEMANAS) < 0.12
        log_g += testes * rng.normal(0, 0.45, N_SEMANAS)
        gasto = np.round(np.exp(log_g), 1)
        # sazonalidade leve (Black Friday / começo de ano) mexendo na eficiência
        doy = semanas.dayofyear.values
        saz = 1 + 0.06 * np.sin(2 * np.pi * (doy - 60) / 365)
        b = np.full(N_SEMANAS, float(beta))
        if quebra is not None:
            b[quebra:] *= fator
        esperado = hill(gasto, b, gamma, alpha) * saz
        ruido = rng.lognormal(0, 0.07, N_SEMANAS)
        contas = np.round(esperado * ruido).astype(int)
        for i in range(N_SEMANAS):
            linhas.append({
                "semana": semanas[i].date(), "campanha": nome, "midia": midia,
                "tipo": tipo, "subtipo": subtipo,
                "gasto_mil": gasto[i], "contas_abertas": int(contas[i]),
            })
        beta_atual = beta * (fator if quebra is not None else 1)
        params.append({
            "campanha": nome, "beta": beta_atual, "gamma": gamma, "alpha": alpha,
            "beta_antes_quebra": beta, "semana_quebra": None if quebra is None else str(semanas[quebra].date()),
        })
    return pd.DataFrame(linhas), pd.DataFrame(params)


def entrega(df):
    """Impressões e cliques coerentes com o gasto e as contas que já existem.

    O CPM varia um pouco e encarece no fim do ano (leilão). O CTR cai quando a verba sobe (o mesmo público
    vê mais vezes) e quando a campanha quebra (criativo cansado). A conversão é o que sobra: contas ÷ cliques.
    Usa um sorteio próprio para não mexer no gasto nem nas contas.
    """
    rng = np.random.default_rng(SEED + 1)
    quebras = {c[0]: (c[5], c[6]) for c in CAMPANHAS}
    partes = []
    for nome, d in df.groupby("campanha", sort=False):
        d = d.copy()
        cpm0, ctr0 = ENTREGA[(d.midia.iloc[0], d.subtipo.iloc[0])]
        n = len(d)
        mes = pd.to_datetime(d.semana).dt.month.to_numpy()
        cpm = cpm0 * np.where(mes == 11, 1.22, np.where(mes == 12, 1.10, 1.0)) * rng.lognormal(0, 0.05, n)
        ctr = ctr0 / 100 * (d.gasto_mil / d.gasto_mil.median()).to_numpy() ** -0.15 * rng.lognormal(0, 0.04, n)
        quebra, fator = quebras[nome]
        if quebra is not None:
            ctr[quebra:] *= fator
        d["impressoes"] = np.round(d.gasto_mil * 1000 / cpm * 1000).astype(int)
        d["cliques"] = np.round(d.impressoes * ctr).astype(int)
        partes.append(d)
    return pd.concat(partes, ignore_index=True)


if __name__ == "__main__":
    pasta = Path(__file__).parent
    df, par = gerar()
    df = entrega(df)
    df.to_csv(pasta / "base_semanal.csv", index=False)
    par.to_csv(pasta / "parametros_verdadeiros.csv", index=False)
    print(df.groupby("campanha")[["gasto_mil", "contas_abertas"]].mean().round(1))
