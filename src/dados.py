"""Lê a base da UCI, limpa e cria as variáveis do modelo."""
import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
ZIP = RAIZ / "data" / "raw" / "uci350.zip"
URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
ALVO = "atrasou"


def carregar():
    """Devolve a base original (baixa da UCI se ainda não existir)."""
    if not ZIP.exists():
        ZIP.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, ZIP)
    with zipfile.ZipFile(ZIP) as z:
        conteudo = z.read(z.namelist()[0])
    # a primeira linha do arquivo é um cabeçalho extra
    df = pd.read_excel(io.BytesIO(conteudo), header=1)
    df = df.rename(columns={"PAY_0": "PAY_1", "default payment next month": ALVO})
    return df


def criar_variaveis(df):
    """Transforma 6 meses de histórico em variáveis fáceis de explicar.

    PAY_n: -2 = sem uso, -1 = pagou tudo, 0 = pagou o mínimo, 1+ = meses de atraso.
    Sexo, estado civil, idade e escolaridade ficam de fora de propósito:
    o modelo olha só para o comportamento de pagamento.
    """
    atraso = df[[f"PAY_{i}" for i in range(1, 7)]].clip(lower=0)
    fatura = df[[f"BILL_AMT{i}" for i in range(1, 7)]]
    pago = df[[f"PAY_AMT{i}" for i in range(1, 7)]]
    limite = df["LIMIT_BAL"]
    X = pd.DataFrame(index=df.index)
    X["limite"] = limite
    X["atraso_ultimo_mes"] = atraso["PAY_1"]
    X["maior_atraso_6m"] = atraso.max(axis=1)
    X["meses_com_atraso"] = (atraso > 0).sum(axis=1)
    X["uso_do_limite"] = (fatura["BILL_AMT1"] / limite).clip(0, 2)
    X["uso_medio_do_limite"] = (fatura.mean(axis=1) / limite).clip(0, 2)
    X["pago_sobre_limite"] = (pago.mean(axis=1) / limite).clip(0, 2)
    X["meses_sem_pagar"] = (pago == 0).sum(axis=1)
    return X


def preparar():
    df = carregar()
    # mesmo cliente repetido com outro ID poderia cair no treino e no teste
    df = df.drop_duplicates(subset=[c for c in df.columns if c != "ID"])
    return criar_variaveis(df), df[ALVO].astype(int)
