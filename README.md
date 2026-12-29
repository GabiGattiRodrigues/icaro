# Ícaro — curvas de resposta de mídia

Até onde vale a pena investir em cada campanha antes de o retorno derreter.

App: https://icarocurvahill.streamlit.app/

📓 **Código explicado passo a passo:** [abrir no Colab](https://colab.research.google.com/github/GabiGattiRodrigues/icaro/blob/main/icaro.ipynb) (com de-para em SQL).

🌐 Português e inglês: botão PT/EN no topo da barra lateral (ou `?lang=en` na URL).

Curvas de resposta (curva de Hill) do investimento semanal em mídia contra **contas abertas**, uma curva por
campanha (mídia × tipo × subtipo), para saber quais campanhas ainda têm espaço e quais já saturaram.
Inspirado num projeto real que fiz no varejo; esta versão pública usa uma **base sintética** num cenário de
fintech, com as curvas verdadeiras conhecidas — dá para conferir no app se o modelo acertou.

## O que tem
- **Curvas:** 21 campanhas (Google, Meta, TikTok, YouTube e LinkedIn); pontos semanais de treino e teste, curva de avaliação e curva final, MAPE de treino
  e teste, aviso de saturação em cada curva e tabela de coeficientes.
- **Saturação:** CAC marginal (quanto custa a próxima conta) e gasto de saturação por campanha.
- **Performance de mídia:** CPM, CTR, CPC, conversão e CAC por mídia e campanha, e o que fez o CAC mudar.
- **Calculadora de verba:** a partir da verba do mês, diz quanto pôr em cada campanha e mostra CAC, LTV:CAC, ROAS
  ponderado e marginal, payback, verba necessária para uma meta de contas e até onde o próximo real ainda se paga.
- **Plano do ano e testes:** verba anual por mês, previsto × realizado e fila de testes a partir das mudanças do plano.
- **Dados:** análise exploratória no estilo dashboard (KPIs, evolução por mídia, CAC, mapa de calor, dispersão).
- **Como o modelo funciona** e **Glossário**, escritos para quem não é da área.

## Conversa com os outros projetos
[Dashboard Inteligente](https://dashboardinteligente.streamlit.app/) mostra o que mudou → **Ícaro** divide a verba →
[Multiverso](https://multiverso-geolift.streamlit.app/) testa e mede o efeito real → [Prisma](https://prisma-mmm.streamlit.app/)
(MMM) junta todas as mídias. O resultado do MMM ou do GeoLift entra na calculadora como % de contas incrementais.

## Modelo
- Curva de Hill: `contas = β · gasto^α / (gasto^α + γ^α)`.
- Penalização ridge nos parâmetros (em log), mais forte quando a campanha tem poucas semanas.
- Janela de histórico escolhida por campanha, testando semana a semana de 6 a 26 semanas numa validação de
  8 semanas, com regra de parcimônia (a janela mais longa até 20% acima do melhor MAPE).
- Duas curvas: a de **avaliação** (sem as últimas 8 semanas) mede o erro; a **final** (mesma janela até a semana
  mais recente) alimenta saturação, CAC marginal e calculadora de verba.

## Rodar
Windows: dois cliques em `rodar_icaro.bat`.
Outros: `pip install -r requirements.txt` e `streamlit run app.py`.

Para regerar a base: `python dados/gerar_base.py`.

## Estrutura
```
app.py                 app Streamlit
icaro/modelo.py        ajuste, janela, saturação e alocação
icaro/plano.py         LTV, ROAS, payback e plano de verba
dados/gerar_base.py    gerador da base sintética
dados/*.csv            base semanal e parâmetros verdadeiros
assets/                imagens
```

## English

**Ícaro — media response curves.** How far it pays to invest in each campaign before the return melts away.
Hill response curves of weekly media spend against **accounts opened**, one per campaign (channel × product ×
format), on a **synthetic** fintech dataset whose true curves are known — so the app lets you check whether the
model got it right. Channels: Google, Meta, TikTok, YouTube and LinkedIn. Tabs: curves, media performance (CPM, CTR, CPC, conversion and what moved CAC), saturation (marginal CAC and saturation spend), budget calculator (CAC, LTV:CAC,
blended and marginal ROAS, payback), annual plan and tests, data, how the model works and glossary. The whole app switches to English with the PT/EN toggle in the sidebar (or `?lang=en`).

Gabriela Gatti Rodrigues · [LinkedIn](https://linkedin.com/in/gabriela-gatti-rodrigues)
