
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


dados = pd.read_csv(
    "C:/Users/joaop/MD/Dataset/dataset_md - treino.csv",
    low_memory=False
)

teste = pd.read_csv(
    "C:/Users/joaop/MD/Dataset/dataset_md - teste.csv",
    low_memory=False
)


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



print("\nValores Numéricos")

for coluna in features:

    for nome_base, base in [
        ("TREINO", dados),
        ("TESTE", teste)
    ]:

        valores = pd.to_numeric(
            base[coluna],
            errors="coerce"
        )

        invalidos = base.loc[
            base[coluna].notna() & valores.isna(),
            coluna
        ].unique()

        if len(invalidos) > 0:
            print(f"\nBase: {nome_base} | Coluna: {coluna}")
            print("Valores problemáticos:", invalidos[:20])


for coluna in features:

    dados[coluna] = pd.to_numeric(
        dados[coluna],
        errors="coerce"
    )

    teste[coluna] = pd.to_numeric(
        teste[coluna],
        errors="coerce"
    )

x_treino = dados[features].copy()
x_teste = teste[features].copy()

imputer = SimpleImputer(strategy="median")

x_treino = imputer.fit_transform(x_treino)
x_teste = imputer.transform(x_teste)

#normalizar

scaler = StandardScaler()

x_treino = scaler.fit_transform(x_treino)
x_teste = scaler.transform(x_teste)


modelo = IsolationForest(
    n_estimators=200,
    contamination="auto",
    random_state=42
)



modelo.fit(x_treino)

dados["anomalia_score"] = -modelo.score_samples(x_treino)

teste["anomalia_score"] = -modelo.score_samples(x_teste)

dados["anomalia"] = modelo.predict(x_treino)

teste["anomalia"] = modelo.predict(x_teste)

dados = dados.sort_values(
    by="anomalia_score",
    ascending=False
)

teste = teste.sort_values(
    by="anomalia_score",
    ascending=False
)


dados.to_csv(
    "resultados_treino_if_normalizado.csv",
    index=False
)

teste.to_csv(
    "resultados_teste_if_normalizado.csv",
    index=False
)


print("\nResultados:")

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
