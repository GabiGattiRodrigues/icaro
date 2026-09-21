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
]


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


if __name__ == "__main__":
    pasta = Path(__file__).parent
    df, par = gerar()
    df.to_csv(pasta / "base_semanal.csv", index=False)
    par.to_csv(pasta / "parametros_verdadeiros.csv", index=False)
    print(df.groupby("campanha")[["gasto_mil", "contas_abertas"]].mean().round(1))
