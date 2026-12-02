
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Patch

# ============================================================
# 1. CARREGAR RESULTADOS
# ============================================================

dados = pd.read_csv(
    "C:/Users/joaop/MD/resultados_teste_lof.csv"
)

# ============================================================
# 2. NORMALIZAR SCORE ENTRE 0 E 1
# ============================================================

score_min = dados["anomalia_score"].min()
score_max = dados["anomalia_score"].max()

if score_max != score_min:
    dados["score_normalizado"] = (
        (dados["anomalia_score"] - score_min) /
        (score_max - score_min)
    )
else:
    dados["score_normalizado"] = 0.0

# ============================================================
# 3. ORDENAR PELO GRAU DE ANOMALIA
# ============================================================

dados = dados.sort_values(
    by="score_normalizado",
    ascending=False
).reset_index(drop=True)

# ============================================================
# 4. CONFIGURAÇÃO VISUAL
# ============================================================

fig, ax = plt.subplots(figsize=(14, 6))

fig.patch.set_facecolor("#F8FAFC")
ax.set_facecolor("#F8FAFC")

x = np.arange(len(dados))
valores = dados["score_normalizado"].values

# Cores das partidas
cores = dados["investigada"].map({
    1: "#E76F51",
    0: "#4C9F70"
}).fillna("#94A3B8")

# ============================================================
# 5. BARRAS ARREDONDADAS
# ============================================================

largura = 0.85

for i, (valor, cor) in enumerate(zip(valores, cores)):

    barra = FancyBboxPatch(
        (i - largura / 2, 0),
        largura,
        valor,
        boxstyle="round,pad=0,rounding_size=0.035",
        linewidth=0,
        facecolor=cor,
        alpha=0.90
    )

    ax.add_patch(barra)

# ============================================================
# 6. EIXOS E TÍTULO
# ============================================================

ax.set_xlim(-0.7, len(dados) - 0.3)
ax.set_ylim(0, 1.08)

ax.set_xlabel(
    "Partidas ordenadas pelo grau de anomalia",
    fontsize=12,
    labelpad=12,
    color="#334155"
)

ax.set_ylabel(
    "Score de anomalia",
    fontsize=12,
    labelpad=12,
    color="#334155"
)

ax.set_title(
    "Local Outlier Factor — LOF",
    fontsize=16,
    fontweight="bold",
    color="#1E293B",
    pad=20
)

# ============================================================
# 7. LEGENDA
# ============================================================

legenda = [
    Patch(facecolor="#E76F51", label="Partidas investigadas"),
    Patch(facecolor="#4C9F70", label="Partidas não investigadas"),
    
]

ax.legend(
    handles=legenda,
    loc="upper right",
    frameon=False,
    fontsize=10
)

# ============================================================
# 8. ESTÉTICA DOS EIXOS
# ============================================================

ax.set_yticks(np.arange(0, 1.1, 0.2))
ax.set_yticklabels(
    [f"{v:.1f}" for v in np.arange(0, 1.1, 0.2)],
    color="#475569"
)

ax.grid(
    axis="y",
    linestyle="--",
    linewidth=0.7,
    alpha=0.35,
    color="#94A3B8"
)

ax.set_axisbelow(True)

# Remover bordas desnecessárias
for lado in ["top", "right", "left"]:
    ax.spines[lado].set_visible(False)

ax.spines["bottom"].set_color("#CBD5E1")

ax.tick_params(axis="x", bottom=False, labelbottom=False)
ax.tick_params(axis="y", length=0, pad=8)

# ============================================================
# 9. FINALIZAÇÃO
# ============================================================

plt.tight_layout()

plt.savefig(
    "grafico_anomalias_lof_normalizado.png",
    dpi=300,
    bbox_inches="tight",
    facecolor=fig.get_facecolor()
)

plt.show()
