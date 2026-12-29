"""Modelo do Ícaro: curva de Hill por campanha, com penalização e escolha da janela de histórico.

Curva:  contas_abertas = beta * gasto^alpha / (gasto^alpha + gamma^alpha)
  beta  = teto de contas abertas por semana (onde a curva deita)
  gamma = gasto (R$ mil/semana) em que a campanha entrega metade do teto
  alpha = formato: <= 1 a curva já nasce deitando ("C"); > 1 ela demora a engrenar ("S")
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize

JANELA_MIN, JANELA_MAX = 6, 26
JANELAS = list(range(JANELA_MIN, JANELA_MAX + 1))   # testa semana a semana: 6, 7, 8, ..., 26
JANELA_MAX_PADRAO = JANELA_MAX                   # teto: no máximo 26 semanas (~6 meses) por curva
SEMANAS_TESTE = 8                        # holdout final, nunca usado para escolher nada
SEMANAS_VALIDACAO = 8                    # usado só para escolher a janela
ALPHA_MIN, ALPHA_MAX = 0.4, 3.0
TOLERANCIA_JANELA = 0.20                 # parcimônia: aceita até 20% acima do melhor MAPE p/ ficar c/ mais histórico


def hill(x, beta, gamma, alpha):
    x = np.maximum(np.asarray(x, dtype=float), 0.0)
    return beta * x**alpha / (x**alpha + gamma**alpha)


def hill_derivada(x, beta, gamma, alpha):
    """Contas adicionais por R$ mil a mais de gasto, no ponto x."""
    x = np.maximum(np.asarray(x, dtype=float), 1e-9)
    return beta * alpha * gamma**alpha * x ** (alpha - 1) / (x**alpha + gamma**alpha) ** 2


def mape(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    ok = y > 0
    return float(np.mean(np.abs((y[ok] - yhat[ok]) / y[ok])) * 100)


LAMBDA_PADRAO = 0.02
SEMANAS_REF = 26   # o erro é somado e dividido por 26: com menos semanas, a penalização pesa mais


def ajustar_hill(x, y, lam: float = LAMBDA_PADRAO):
    """Mínimos quadrados + penalização ridge nos parâmetros (em log).

    A penalização puxa os parâmetros para um ponto de partida razoável quando a campanha
    tem poucas semanas ou pouca variação de gasto — sem ela, com poucos pontos, o otimizador
    inventa tetos absurdos ou curvas que viram degrau.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    escala = max(y.mean(), 1.0)
    # ponto para onde a penalização puxa
    th0 = np.array([np.log(max(np.percentile(y, 90), 1) * 1.5), np.log(max(np.median(x), 1e-3)), 0.0])
    sd = np.array([1.0, 1.0, 1.0])

    def perda(th):
        b, g, a = np.exp(th)
        erro = np.sum(((y - hill(x, b, g, a)) / escala) ** 2) / SEMANAS_REF
        return erro + lam * np.sum(((th - th0) / sd) ** 2)

    limites = [(np.log(max(y.max(), 1) * 0.8), np.log(max(y.max(), 1) * 20)),
               (np.log(max(x.min(), 1e-3) * 0.1), np.log(x.max() * 20)),
               (np.log(ALPHA_MIN), np.log(ALPHA_MAX))]
    melhor = None
    for a0 in (0.8, 1.0, 1.5):
        chute = th0.copy()
        chute[2] = np.log(a0)
        chute = np.clip(chute, [l[0] for l in limites], [l[1] for l in limites])
        r = minimize(perda, chute, method="L-BFGS-B", bounds=limites)
        if melhor is None or r.fun < melhor.fun:
            melhor = r
    b, g, a = np.exp(melhor.x)
    return float(b), float(g), float(a)


@dataclass
class Ajuste:
    """Duas curvas por campanha.

    - Curva de AVALIAÇÃO (beta_aval, gamma_aval, alpha_aval): treinada sem as últimas semanas; serve só para
      medir o erro (MAPE de treino e de teste).
    - Curva FINAL (beta, gamma, alpha): mesma janela, mas terminando na semana mais recente, ou seja, usando
      também as semanas de teste. É ela que vale para saturação, CAC marginal e calculadora de verba.
    """
    campanha: str
    beta: float
    gamma: float
    alpha: float
    janela: int
    mape_treino: float
    mape_teste: float
    beta_aval: float = 0.0
    gamma_aval: float = 0.0
    alpha_aval: float = 0.0
    mape_final: float = 0.0
    mape_validacao_por_janela: dict = field(default_factory=dict)
    semanas_treino: list = field(default_factory=list)
    semanas_teste: list = field(default_factory=list)
    semanas_final: list = field(default_factory=list)

    def prever(self, x):
        """Curva final (usada nas recomendações)."""
        return hill(x, self.beta, self.gamma, self.alpha)

    def prever_aval(self, x):
        """Curva de avaliação (só treino)."""
        return hill(x, self.beta_aval, self.gamma_aval, self.alpha_aval)

    def marginal(self, x):
        return hill_derivada(x, self.beta, self.gamma, self.alpha)


def ajustar_campanha(df_c: pd.DataFrame, lam: float = LAMBDA_PADRAO, janela_fixa: int | None = None,
                     janela_max: int = JANELA_MAX_PADRAO) -> Ajuste:
    """Escolhe a janela de histórico pela validação e mede o erro num teste que ninguém viu."""
    df_c = df_c.sort_values("semana").reset_index(drop=True)
    n = len(df_c)
    teste = df_c.iloc[n - SEMANAS_TESTE:]
    antes_teste = df_c.iloc[: n - SEMANAS_TESTE]
    val = antes_teste.iloc[-SEMANAS_VALIDACAO:]
    antes_val = antes_teste.iloc[:-SEMANAS_VALIDACAO]

    mapes_val = {}
    janelas = [janela_fixa] if janela_fixa else [j for j in JANELAS if j <= min(len(antes_val), janela_max)]
    for j in janelas:
        tr = antes_val.iloc[-j:]
        b, g, a = ajustar_hill(tr.gasto_mil, tr.contas_abertas, lam)
        mapes_val[j] = mape(val.contas_abertas, hill(val.gasto_mil, b, g, a))
    # regra de parcimônia: a janela mais longa cujo MAPE de validação fica até 20% acima do melhor.
    # Janela curta só ganha quando é claramente melhor (ex.: a campanha mudou de patamar).
    melhor = min(mapes_val.values())
    janela = max(j for j, v in mapes_val.items() if v <= melhor * (1 + TOLERANCIA_JANELA))

    # curva de avaliação: janela escolhida terminando logo antes do teste (usa a validação também)
    treino = antes_teste.iloc[-janela:]
    b, g, a = ajustar_hill(treino.gasto_mil, treino.contas_abertas, lam)

    # curva final: mesma janela, agora terminando na semana mais recente (inclui o teste)
    final = df_c.iloc[-janela:]
    bf, gf, af = ajustar_hill(final.gasto_mil, final.contas_abertas, lam)
    return Ajuste(
        campanha=df_c.campanha.iloc[0], beta=bf, gamma=gf, alpha=af, janela=janela,
        mape_treino=mape(treino.contas_abertas, hill(treino.gasto_mil, b, g, a)),
        mape_teste=mape(teste.contas_abertas, hill(teste.gasto_mil, b, g, a)),
        beta_aval=b, gamma_aval=g, alpha_aval=a,
        mape_final=mape(final.contas_abertas, hill(final.gasto_mil, bf, gf, af)),
        mape_validacao_por_janela=mapes_val,
        semanas_treino=list(treino.semana), semanas_teste=list(teste.semana),
        semanas_final=list(final.semana),
    )


def ajustar_todas(df: pd.DataFrame, campanhas, lam: float = LAMBDA_PADRAO,
                  janela_max: int = JANELA_MAX_PADRAO) -> dict[str, Ajuste]:
    return {c: ajustar_campanha(df[df.campanha == c], lam, janela_max=janela_max) for c in campanhas}


# ---------------------------------------------------------------- saturação
def gasto_saturacao(aj: Ajuste, cac_marginal_limite: float, x_max: float) -> float | None:
    """Gasto semanal (R$ mil) a partir do qual a próxima conta aberta custa mais que o limite.

    CAC marginal = R$ 1.000 / (contas adicionais por R$ mil).
    Em curva "S" o CAC marginal cai antes de subir: procuramos o cruzamento depois do ponto
    de maior eficiência.
    """
    alvo = 1000.0 / cac_marginal_limite           # contas por R$ mil no limite
    grade = np.linspace(0.01, x_max, 4000)
    d = aj.marginal(grade)
    i_pico = int(np.argmax(d))
    if d[i_pico] < alvo:
        return 0.0                                 # nunca chega a valer a pena
    depois = grade[i_pico:], d[i_pico:]
    abaixo = np.where(depois[1] < alvo)[0]
    if len(abaixo) == 0:
        return None                                # não satura dentro da faixa olhada
    k = abaixo[0]
    lo, hi = depois[0][max(k - 1, 0)], depois[0][k]
    try:
        return float(brentq(lambda v: aj.marginal(v) - alvo, lo, hi))
    except ValueError:
        return float(hi)


# ---------------------------------------------------------------- alocação de verba
def alocar_verba(ajustes: list[Ajuste], orcamento: float, teto: np.ndarray, piso: np.ndarray | None = None,
                 passos: int = 800, pesos: np.ndarray | None = None):
    """Distribui o orçamento semanal para maximizar contas abertas (ou contas × peso, ex.: LTV).

    Greedy por passos pequenos: cada fatia vai para a campanha que mais devolve resultado
    por aquela fatia. Em curva "S" o retorno do primeiro pedaço é baixo, então a comparação
    é feita também para um bloco maior (evita deixar uma campanha boa zerada) e depois
    o resultado é refinado com um otimizador contínuo.
    """
    n = len(ajustes)
    piso = np.zeros(n) if piso is None else np.asarray(piso, float)
    teto = np.asarray(teto, float)
    pesos = np.ones(n) if pesos is None else np.asarray(pesos, float) / np.mean(pesos)
    beta, gamma, alpha = (np.array([getattr(a, k) for a in ajustes]) for k in ("beta", "gamma", "alpha"))
    f = lambda v: pesos * hill(v, beta, gamma, alpha)
    orcamento = float(np.clip(orcamento, piso.sum(), teto.sum()))
    x = piso.copy()
    passo = (orcamento - piso.sum()) / passos if passos else 0
    restante = orcamento - x.sum()
    while restante > 1e-9:
        p = min(passo, restante)
        cabe = x + p <= teto + 1e-9
        if not cabe.any():
            break
        base = f(x)
        ganho = f(x + p) - base
        # olhar um bloco maior para não travar em curva S
        bloco = np.maximum(np.minimum(teto - x, 20 * p), p)
        ganho = np.maximum(ganho, (f(x + bloco) - base) / bloco * p)
        i = int(np.argmax(np.where(cabe, ganho, -np.inf)))
        x[i] += p
        restante -= p

    # refino contínuo
    obj = lambda v: -f(v).sum()
    r = minimize(obj, x, jac=lambda v: -pesos * hill_derivada(v, beta, gamma, alpha), method="SLSQP",
                 bounds=list(zip(piso, teto)),
                 constraints=[{"type": "eq", "fun": lambda v: v.sum() - orcamento, "jac": lambda v: np.ones(n)}],
                 options={"maxiter": 300, "ftol": 1e-9})
    if r.success and -r.fun >= -obj(x) - 1e-6:
        x = np.clip(r.x, piso, teto)
    return x
