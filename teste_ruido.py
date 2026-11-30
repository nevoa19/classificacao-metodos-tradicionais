import json
import time
import numpy as np
from sklearn.model_selection import train_test_split
from dados import SEMENTE, ler_cdc, ler_estudantes, subamostra
from modelos import MODELOS, NOMES, criar_pipeline
from metricas import calcular_metricas

PORC_TESTE = 0.20
NIVEIS = [0.05, 0.1, 0.2, 0.5]


def montar_modelo(m, parametros):
    modelo = criar_pipeline(m)
    for chave in parametros:
        setattr(modelo.named_steps["clf"], chave, parametros[chave])
    return modelo


def com_ruido(X, desvios, nivel, gerador):
    novo = X.copy()
    for c in X.columns:
        novo[c] = X[c] + gerador.normal(0, nivel * desvios[c], len(X))
    return novo


def testar_base(tag, X, y, sub_svm, original):
    print(f"\n=== {original[tag]['titulo']}")
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=PORC_TESTE, stratify=y, random_state=SEMENTE)
    desvios = Xtr.std()

    cabecalho = f"{'':16s} {'sem ruido':>9s}"
    for nivel in NIVEIS:
        cabecalho = cabecalho + f" {str(nivel) + ' dp':>9s}"
    print(cabecalho)

    for m in MODELOS:
        t0 = time.time()
        n_sub = None
        if m == "svm_linear" or m == "svm_rbf":
            n_sub = sub_svm
        Xs, ys = subamostra(Xtr, ytr, n_sub)
        modelo = montar_modelo(m, original[tag]["modelos"][m]["parametros"])
        modelo.fit(Xs, ys)

        linha = f"{NOMES[m]:16s} {calcular_metricas(yte, modelo.predict(Xte))['f1']:9.3f}"
        gerador = np.random.default_rng(SEMENTE)
        i = 0
        while i < len(NIVEIS):
            Xr = com_ruido(Xte, desvios, NIVEIS[i], gerador)
            linha = linha + f" {calcular_metricas(yte, modelo.predict(Xr))['f1']:9.3f}"
            i += 1
        print(linha + f" | {time.time() - t0:.0f}s")


if __name__ == "__main__":
    arq = open("resultados/resultados.json", encoding="utf-8")
    original = json.load(arq)
    arq.close()

    X, y = ler_estudantes()
    testar_base("estudantes", X, y, None, original)

    X, y = ler_cdc()
    testar_base("cdc", X, y, 10000, original)
