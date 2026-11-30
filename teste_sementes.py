import json
import time
from sklearn.model_selection import train_test_split
from dados import ler_cdc, ler_estudantes, subamostra
from modelos import MODELOS, NOMES, criar_pipeline
from metricas import calcular_metricas

SEMENTES = [1, 7, 13, 99, 2026]
PORC_TESTE = 0.20


def montar_modelo(m, parametros):
    modelo = criar_pipeline(m)
    for chave in parametros:
        setattr(modelo.named_steps["clf"], chave, parametros[chave])
    return modelo


def testar_base(tag, X, y, sub_svm, original):
    print(f"\n=== {original[tag]['titulo']}")
    for m in MODELOS:
        t0 = time.time()
        parametros = original[tag]["modelos"][m]["parametros"]
        f1s = []
        i = 0
        while i < len(SEMENTES):
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=PORC_TESTE, stratify=y, random_state=SEMENTES[i])
            n_sub = None
            if m == "svm_linear" or m == "svm_rbf":
                n_sub = sub_svm
            Xs, ys = subamostra(Xtr, ytr, n_sub)
            modelo = montar_modelo(m, parametros)
            modelo.fit(Xs, ys)
            f1s.append(calcular_metricas(yte, modelo.predict(Xte))["f1"])
            i += 1

        soma = 0
        menor = f1s[0]
        maior = f1s[0]
        for f in f1s:
            soma = soma + f
            if f < menor:
                menor = f
            if f > maior:
                maior = f

        f1_42 = original[tag]["modelos"][m]["teste"]["f1"]
        print(f"{NOMES[m]:16s} F1 semente 42: {f1_42:.3f} | outras sementes: media {soma / len(f1s):.3f}  min {menor:.3f}  max {maior:.3f} | {time.time() - t0:.0f}s")


if __name__ == "__main__":
    arq = open("resultados/resultados.json", encoding="utf-8")
    original = json.load(arq)
    arq.close()

    X, y = ler_estudantes()
    testar_base("estudantes", X, y, None, original)

    X, y = ler_cdc()
    testar_base("cdc", X, y, 10000, original)
