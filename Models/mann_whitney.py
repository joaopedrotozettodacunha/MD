import numpy as np
import pandas as pd

from scipy.stats import mannwhitneyu, ks_2samp
from sklearn.metrics import roc_auc_score

CAMINHO_RESULTADOS = "C:/Users/joaop/MD/resultados_teste_lof.csv"
COLUNA_SCORE = "anomalia_score"
COLUNA_GRUPO = "investigada"      
ALFA = 0.05
N_BOOTSTRAP = 10000
SEED = 42


dados = pd.read_csv(CAMINHO_RESULTADOS)

for coluna in [COLUNA_SCORE, COLUNA_GRUPO]:
    if coluna not in dados.columns:
        raise ValueError(f"Coluna '{coluna}' não encontrada no arquivo.")

dados = dados[[COLUNA_SCORE, COLUNA_GRUPO]].replace([np.inf, -np.inf], np.nan).dropna()

score = dados[COLUNA_SCORE].to_numpy(dtype=float)
grupo = dados[COLUNA_GRUPO].astype(int).to_numpy()

invest = score[grupo == 1]
nao_invest = score[grupo == 0]

n1, n0 = len(invest), len(nao_invest)

if n1 < 2 or n0 < 2:
    raise ValueError(
        f"Grupos pequenos demais para o teste (investigadas={n1}, não investigadas={n0})."
    )



print("\nEstatísticas:")

resumo = pd.DataFrame({
    "n": [n1, n0],
    "média": [invest.mean(), nao_invest.mean()],
    "mediana": [np.median(invest), np.median(nao_invest)],
    "desvio": [invest.std(ddof=1), nao_invest.std(ddof=1)],
    "mín": [invest.min(), nao_invest.min()],
    "máx": [invest.max(), nao_invest.max()],
}, index=["Investigadas", "Não investigadas"])

print(resumo.round(4).to_string())


u_stat, p_unilateral = mannwhitneyu(invest, nao_invest, alternative="greater")
_, p_bilateral = mannwhitneyu(invest, nao_invest, alternative="two-sided")

print("\nMann-Whitney U ")
print(f"U = {u_stat:.2f}")
print(f"p-valor (unilateral, investigadas > não investigadas): {p_unilateral:.6f}")
print(f"p-valor (bilateral): {p_bilateral:.6f}")


ks_stat, ks_p = ks_2samp(invest, nao_invest)

print("\n KOLMOGOROV-SMIRNOV")
print(f"D = {ks_stat:.4f} | p-valor = {ks_p:.6f}")



auc = roc_auc_score(grupo, score)
cliff = 2 * auc - 1

rng = np.random.default_rng(SEED)
aucs_boot = np.empty(N_BOOTSTRAP)

for i in range(N_BOOTSTRAP):
    b1 = rng.choice(invest, size=n1, replace=True)
    b0 = rng.choice(nao_invest, size=n0, replace=True)
    y = np.concatenate([np.ones(n1), np.zeros(n0)])
    aucs_boot[i] = roc_auc_score(y, np.concatenate([b1, b0]))

ic_inf, ic_sup = np.percentile(aucs_boot, [2.5, 97.5])

if abs(cliff) < 0.147:
    magnitude = "desprezível"
elif abs(cliff) < 0.33:
    magnitude = "pequeno"
elif abs(cliff) < 0.474:
    magnitude = "médio"
else:
    magnitude = "grande"

print("\nTamanho do Efeito:")
print(f"AUC = {auc:.4f}  (IC 95% bootstrap: [{ic_inf:.4f}, {ic_sup:.4f}])")
print(f"Cliff's delta = {cliff:.4f}  (efeito {magnitude})")


rng = np.random.default_rng(SEED)
aucs_perm = np.empty(N_BOOTSTRAP)

for i in range(N_BOOTSTRAP):
    aucs_perm[i] = roc_auc_score(rng.permutation(grupo), score)

p_perm = (np.sum(aucs_perm >= auc) + 1) / (N_BOOTSTRAP + 1)

print("\nPermutação:")
print(f"p-valor (unilateral) = {p_perm:.6f}")


ordem = np.argsort(-score)
grupo_ordenado = grupo[ordem]
taxa_base = grupo.mean()

print("\nPrecisão no Topo:")
print(f"Proporção de investigadas na base: {taxa_base:.2%}")

ks_topo = sorted(set([5, 10, 20, n1]))
ks_topo = [k for k in ks_topo if 0 < k <= len(score)]

tabela = []
for k in ks_topo:
    acertos = grupo_ordenado[:k].sum()
    precisao = acertos / k
    revocacao = acertos / n1
    tabela.append({
        "top-k": k,
        "investigadas no top-k": int(acertos),
        "precisão": precisao,
        "revocação": revocacao,
        "lift": precisao / taxa_base if taxa_base > 0 else np.nan,
    })

print(pd.DataFrame(tabela).round(3).to_string(index=False))


print("\nConclusão")

if p_unilateral < ALFA:
    print(
        f"Há diferença estatisticamente significativa (p = {p_unilateral:.4f} < {ALFA}): "
        "as partidas investigadas tendem a ter score de anomalia maior."
    )
else:
    print(
        f"Não há evidência de diferença significativa (p = {p_unilateral:.4f} >= {ALFA}): "
        "o score não separa estatisticamente os dois grupos."
    )

print(
    f"Magnitude: AUC = {auc:.3f} (0,5 = acaso, 1,0 = separação perfeita), "
    f"efeito {magnitude}."
)

if n1 < 20:
    print(
        f"Atenção: só {n1} partidas investigadas. Com poucas observações o teste tem "
        "baixo poder e o IC da AUC é largo; interprete com cautela."
    )
