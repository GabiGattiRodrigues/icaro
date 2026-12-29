"""Contas da calculadora de verba: LTV, ROAS, payback e a divisão do orçamento do mês.

Tudo aqui trabalha com gasto em R$ mil. As curvas são semanais; o mês entra só
como "quantas semanas cabem nele" (dias / 7).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from icaro import modelo as M

# Premissas por tipo de produto (sintéticas, editáveis na tela):
# receita por conta por mês (R$), margem (%) e quanto tempo a conta fica ativa (meses)
PREMISSAS = {
    "Cartão": (45.0, 50.0, 30),
    "Conta Digital": (22.0, 55.0, 36),
    "Conta PJ": (80.0, 50.0, 32),
    "Empréstimo": (95.0, 40.0, 18),
    "Investimentos": (60.0, 50.0, 40),
}
MESES_ROAS = 12


def valor_por_conta(receita_mes, margem_pct, meses):
    """Quanto uma conta vale: LTV (margem na vida toda), receita em 12 meses e margem por mês."""
    margem_mes = receita_mes * margem_pct / 100
    return dict(ltv=margem_mes * meses, receita_12m=receita_mes * min(MESES_ROAS, meses), margem_mes=margem_mes)


def razao(a, b):
    """a / b, devolvendo vazio quando não há gasto ou conta."""
    return float(a / b) if b and b > 1e-9 else np.nan


def resumo(gasto_mil, contas, ltv, receita_12m, margem_mes):
    """Métricas do conjunto. Cada entrada é um vetor com uma posição por campanha."""
    g, n = np.asarray(gasto_mil, float), np.asarray(contas, float)
    receita, valor, margem = (n * receita_12m).sum(), (n * ltv).sum(), (n * margem_mes).sum()
    gasto = g.sum() * 1000
    ok = g > 1e-9
    roas_camp = (n * receita_12m)[ok] / (g[ok] * 1000)
    return dict(
        gasto_mil=g.sum(), contas=n.sum(), cac=razao(gasto, n.sum()),
        roas=razao(receita, gasto),                    # total ÷ total = média ponderada pela verba
        roas_simples=float(roas_camp.mean()) if ok.any() else np.nan,
        ltv_medio=razao(valor, n.sum()), ltv_cac=razao(valor, gasto),
        payback=razao(gasto, margem), resultado_mil=(valor - gasto) / 1000,
        receita_mil=receita / 1000)


def fronteira(ajustes, pesos, teto, piso, ltv, receita_12m, margem_mes, pontos=24):
    """O melhor que dá para fazer com cada orçamento semanal, do piso ao teto."""
    linhas = []
    for orc in np.linspace(max(piso.sum(), teto.sum() * 0.05), teto.sum(), pontos):
        x = M.alocar_verba(ajustes, orc, teto, piso, pesos=pesos)
        n = np.array([float(a.prever(v)) for a, v in zip(ajustes, x)])
        linhas.append(dict(gasto_mil=x.sum(), contas=n.sum(), valor=(n * ltv).sum(),
                           receita=(n * receita_12m).sum(), margem=(n * margem_mes).sum()))
    f = pd.DataFrame(linhas)
    f["retorno_marginal"] = np.gradient(f.valor, f.gasto_mil) / 1000    # R$ de LTV por R$ 1 a mais
    return f


def limite_que_se_paga(f: pd.DataFrame):
    """Maior orçamento semanal em que o último real ainda volta como LTV. None = volta na faixa toda."""
    r, g = f.retorno_marginal.values, f.gasto_mil.values
    acima = np.where(r >= 1)[0]
    if len(acima) == 0:
        return float(g[0])
    k = acima[-1]
    if k == len(r) - 1:
        return None
    return float(g[k] + (r[k] - 1) / (r[k] - r[k + 1]) * (g[k + 1] - g[k]))


def gasto_para_meta(f: pd.DataFrame, contas_semana: float):
    """Menor orçamento semanal que chega na meta de contas. None = nem com todas no teto."""
    n = np.maximum.accumulate(f.contas.values)
    if contas_semana > n[-1]:
        return None
    return float(np.interp(contas_semana, n, f.gasto_mil.values))
