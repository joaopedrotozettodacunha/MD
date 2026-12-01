import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import PowerTransformer
from sklearn.decomposition import PCA
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline


CAMINHO_TREINO = "C:/Users/joaop/MD/Dataset/dataset_md - treino.csv"
CAMINHO_TESTE = "C:/Users/joaop/MD/Dataset/dataset_md - teste.csv"

K_LISTA = [20, 35, 50, 80]   
CONTAMINACAO = 0.03          
VARIANCIA_PCA = 0.95         
CORR_MAX = 0.95              
MISSING_MAX = 0.50           
CASAS_DECIMAIS = 6           


dados = pd.read_csv(CAMINHO_TREINO, low_memory=False)
teste = pd.read_csv(CAMINHO_TESTE, low_memory=False)


features = [
    "FTHG", "FTAG", "HTHG", "HTAG",
    "HS", "AS", "HST", "AST",
    "HF", "AF", "HC", "AC", "HY", "AY",
    "HR", "AR",
    "odd_casa", "odd_empate", "odd_fora",
    "odd_max_casa", "odd_max_empate", "odd_max_fora",
    "odd_mais25", "odd_menos25",
    "prob_casa", "prob_empate", "prob_fora",
    "margem_1x2", "prob_mais25", "prob_menos25",
    "margem_gols",
    "prob_fech_casa", "prob_fech_empate", "prob_fech_fora",
    "margem_fech_1x2", "prob_fech_mais25",
    "prob_fech_menos25", "margem_fech_gols",
    "prob_resultado", "surpresa_resultado", "surpresa_gols",
    "forca_mercado", "gols_esperados", "desvio_gols",
    "dispersao_odds", "mov_casa", "mov_fora", "mov_mais25",
    "dif_finalizacoes", "dif_no_alvo", "dif_escanteios",
    "dominio_campo", "dominio_esperado", "desencontro_dominio",
    "vitoria_dominado", "conversao", "total_gols",
    "gols_2t", "prop_gols_2t", "vantagem_perdida",
    "virada", "perda_vantagem", "total_faltas",
    "total_cartoes", "total_vermelhos", "dif_cartoes",
    "indice_disciplina",
    "forma_casa", "ppj_casa", "saldo_casa",
    "forma_fora", "ppj_fora", "saldo_fora",
    "dif_forma", "posicao_casa", "posicao_rel_casa",
    "posicao_fora", "posicao_rel_fora", "dif_posicao",
    "progresso", "reta_final"
]

colunas_faltantes = [
    coluna for coluna in features
    if coluna not in dados.columns or coluna not in teste.columns
]

if colunas_faltantes:
    raise ValueError(
        f"Colunas ausentes nas bases: {colunas_faltantes}"
    )


print("\nValores Numéricos:")

for coluna in features:

    valores = pd.to_numeric(dados[coluna], errors="coerce")

    invalidos = dados.loc[
        dados[coluna].notna() & valores.isna(),
        coluna
    ].unique()

    if len(invalidos) > 0:
        print(f"\nColuna: {coluna}")
        print("Valores problemáticos:", invalidos[:20])


for coluna in features:
    dados[coluna] = pd.to_numeric(dados[coluna], errors="coerce")
    teste[coluna] = pd.to_numeric(teste[coluna], errors="coerce")

x_treino = dados[features].replace([np.inf, -np.inf], np.nan)
x_teste = teste[features].replace([np.inf, -np.inf], np.nan)

cols = x_treino.columns[x_treino.isna().mean() <= MISSING_MAX].tolist()
cols = [c for c in cols if x_treino[c].nunique(dropna=True) > 1]

corr = x_treino[cols].corr(method="spearman").abs()
triu = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
remover = [c for c in triu.columns if (triu[c] > CORR_MAX).any()]
cols = [c for c in cols if c not in remover]

print(f"\nFeatures originais: {len(features)} | mantidas: {len(cols)}")

preprocessamento = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("power", PowerTransformer(method="yeo-johnson", standardize=True)),
])

z_treino = np.clip(preprocessamento.fit_transform(x_treino[cols]), -10, 10)
z_teste = np.clip(preprocessamento.transform(x_teste[cols]), -10, 10)

pca = PCA(n_components=VARIANCIA_PCA, random_state=42)

p_treino = pca.fit_transform(z_treino)
p_teste = pca.transform(z_teste)

print(f"Componentes PCA: {p_treino.shape[1]} (variância {VARIANCIA_PCA:.0%})")

p_treino_r = np.round(p_treino, CASAS_DECIMAIS)

_, idx_unicos, inverso = np.unique(
    p_treino_r,
    axis=0,
    return_index=True,
    return_inverse=True
)

inverso = inverso.ravel()
p_unico = p_treino[idx_unicos]

print(
    f"Pontos do treino: {len(p_treino)} | únicos: {len(p_unico)} "
    f"| duplicados: {len(p_treino) - len(p_unico)}"
)

k_max_valido = len(p_unico) - 1
k_lista = [k for k in K_LISTA if k <= k_max_valido]

if not k_lista:
    raise ValueError("Poucos pontos únicos no treino para os valores de k.")


scores_treino = []
scores_teste = []

for k in k_lista:

    lof_treino = LocalOutlierFactor(
        n_neighbors=k,
        novelty=False,
        metric="minkowski",
        p=2,
        n_jobs=-1
    )
    lof_treino.fit(p_unico)
    score_unico = -lof_treino.negative_outlier_factor_
    scores_treino.append(score_unico[inverso])

    lof_teste = LocalOutlierFactor(
        n_neighbors=k,
        novelty=True,
        metric="minkowski",
        p=2,
        n_jobs=-1
    )
    lof_teste.fit(p_unico)
    scores_teste.append(-lof_teste.score_samples(p_teste))


dados["anomalia_score"] = np.mean(scores_treino, axis=0)
teste["anomalia_score"] = np.mean(scores_teste, axis=0)

print("\nScore no treino:")
print(dados["anomalia_score"].describe())

print("\nScore no teste:")
print(teste["anomalia_score"].describe())


limiar = np.quantile(dados["anomalia_score"], 1 - CONTAMINACAO)

dados["anomalia"] = np.where(dados["anomalia_score"] >= limiar, -1, 1)
teste["anomalia"] = np.where(teste["anomalia_score"] >= limiar, -1, 1)

dados = dados.sort_values(by="anomalia_score", ascending=False)
teste = teste.sort_values(by="anomalia_score", ascending=False)

dados.to_csv("resultados_treino_lof.csv", index=False)
teste.to_csv("resultados_teste_lof.csv", index=False)


print("\nResultados:")

print(f"\nLimiar do score (percentil {1 - CONTAMINACAO:.0%} do treino): {limiar:.4f}")

print("\nTREINO:")
print(dados["anomalia"].value_counts())

print("\nTESTE:")
print(teste["anomalia"].value_counts())

print(
    "\nQuantidade de anomalias no treino:",
    (dados["anomalia"] == -1).sum()
)

print(
    "Quantidade de anomalias no teste:",
    (teste["anomalia"] == -1).sum()
)

print("\nArquivos salvos com sucesso!")
