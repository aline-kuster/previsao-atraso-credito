"""Treina os modelos, escolhe o corte na validação e mede uma vez no teste."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

from dados import RAIZ, preparar

SEMENTE = 42
SAIDA = RAIZ / "results"


def ks(y, p):
    """KS: maior distância entre as curvas de bons e maus pagadores."""
    fpr, tpr, corte = roc_curve(y, p)
    i = np.argmax(tpr - fpr)
    return float(tpr[i] - fpr[i]), float(corte[i])


def main():
    SAIDA.mkdir(exist_ok=True)
    X, y = preparar()
    # 60% treino, 20% validação, 20% teste
    X_tr, X_resto, y_tr, y_resto = train_test_split(X, y, test_size=0.4, stratify=y, random_state=SEMENTE)
    X_val, X_te, y_val, y_te = train_test_split(X_resto, y_resto, test_size=0.5, stratify=y_resto, random_state=SEMENTE)

    cv = StratifiedKFold(5, shuffle=True, random_state=SEMENTE)
    buscas = {
        "Regressão logística": GridSearchCV(
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
            {"logisticregression__alpha": [0.1, 1, 10, 100]}, scoring="roc_auc", cv=cv),
        "Árvore de decisão": GridSearchCV(
            DecisionTreeClassifier(random_state=SEMENTE),
            {"max_depth": [3, 4, 5, 6, 8], "min_samples_leaf": [50, 100, 200]}, scoring="roc_auc", cv=cv),
    }
    # referência sem modelo: ordenar só pelo atraso do último mês
    prob_val = {"Regra simples": X_val["atraso_ultimo_mes"].to_numpy()}
    prob_te = {"Regra simples": X_te["atraso_ultimo_mes"].to_numpy()}
    params = {}
    for nome, b in buscas.items():
        b.fit(X_tr, y_tr)
        prob_val[nome] = b.predict_proba(X_val)[:, 1]
        prob_te[nome] = b.predict_proba(X_te)[:, 1]
        params[nome] = {"melhor": b.best_params_, "auc_cv": round(b.best_score_, 4),
                        "auc_treino": round(roc_auc_score(y_tr, b.predict_proba(X_tr)[:, 1]), 4)}

    linhas = []
    for nome in prob_te:
        _, corte = ks(y_val, prob_val[nome])  # corte escolhido na validação, nunca no teste
        pred = prob_te[nome] >= corte
        auc = roc_auc_score(y_te, prob_te[nome])
        linhas.append({"modelo": nome, "auc_validacao": roc_auc_score(y_val, prob_val[nome]), "auc": auc,
                       "gini": 2 * auc - 1, "ks": ks(y_te, prob_te[nome])[0], "corte": corte,
                       "precisao": precision_score(y_te, pred), "recall": recall_score(y_te, pred),
                       "marcados_como_risco": float(pred.mean())})
    tab = pd.DataFrame(linhas)

    # intervalo de 95% por reamostragem do teste
    rng = np.random.default_rng(SEMENTE)
    yt = y_te.to_numpy()
    amostras = {n: [] for n in prob_te}
    for _ in range(500):
        i = rng.integers(0, len(yt), len(yt))
        for n in prob_te:
            amostras[n].append(roc_auc_score(yt[i], prob_te[n][i]))
    ic = lambda v: [round(float(q), 4) for q in np.percentile(v, [2.5, 97.5])]
    A = {n: np.array(v) for n, v in amostras.items()}
    intervalos = {n: ic(v) for n, v in A.items()}
    intervalos["árvore menos logística"] = ic(A["Árvore de decisão"] - A["Regressão logística"])
    intervalos["árvore menos regra"] = ic(A["Árvore de decisão"] - A["Regra simples"])

    melhor = tab[tab.modelo != "Regra simples"].sort_values("auc_validacao").iloc[-1]["modelo"]
    faixas = pd.DataFrame({"p": prob_te[melhor], "y": yt})
    faixas["faixa"] = pd.qcut(faixas["p"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    faixas = faixas.groupby("faixa").agg(clientes=("y", "size"), taxa_de_atraso=("y", "mean"), previsto=("p", "mean"))
    faixas["parte_dos_atrasos"] = faixas.clientes * faixas.taxa_de_atraso / yt.sum()

    log = buscas["Regressão logística"].best_estimator_[-1]
    arv = buscas["Árvore de decisão"].best_estimator_
    pesos = pd.DataFrame({"variavel": X.columns, "peso_logistica": log.coef_[0],
                          "importancia_arvore": arv.feature_importances_}).sort_values("importancia_arvore", ascending=False)

    tab.round(4).to_csv(SAIDA / "metricas.csv", index=False)
    faixas.round(4).to_csv(SAIDA / "faixas_de_risco.csv")
    pesos.round(4).to_csv(SAIDA / "variaveis.csv", index=False)
    (SAIDA / "arvore.txt").write_text(export_text(arv, feature_names=list(X.columns), max_depth=3), encoding="utf8")
    resumo = {"clientes": len(X), "taxa_de_atraso": round(float(y.mean()), 4), "treino": len(X_tr), "validacao": len(X_val),
              "teste": len(X_te), "melhor_na_validacao": melhor, "parametros": params, "ic95_auc": intervalos}
    (SAIDA / "resumo.json").write_text(json.dumps(resumo, ensure_ascii=False, indent=2), encoding="utf8")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    for (n, p), cor in zip(prob_te.items(), ["#9aa0a6", "#2563a8", "#c2571a"]):
        f, t, _ = roc_curve(y_te, p)
        ax[0].plot(f, t, color=cor, lw=2, label=f"{n} (AUC {roc_auc_score(y_te, p):.3f})".replace("0.", "0,"))
    ax[0].plot([0, 1], [0, 1], "--", color="#d0d0d0", lw=1)
    ax[0].set(title="Curva ROC no teste", xlabel="Bons pagadores marcados por engano", ylabel="Atrasos encontrados")
    ax[0].legend(frameon=False, loc="lower right", fontsize=9)
    b = ax[1].bar(faixas.index, faixas.taxa_de_atraso * 100, color="#2563a8")
    ax[1].bar_label(b, fmt=lambda v: f"{v:.0f}%", padding=2)
    ax[1].set(title=f"Quem atrasou, por faixa de risco ({melhor.lower()})", xlabel="Faixa (1 = menor risco, 5 = maior)", ylabel="% que atrasou")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(SAIDA / "resultados.png", dpi=140)

    print(json.dumps(resumo, ensure_ascii=False, indent=1))
    print(tab.round(3).to_string(), faixas.round(3).to_string(), pesos.round(3).to_string(), sep="\n\n")


if __name__ == "__main__":
    main()
