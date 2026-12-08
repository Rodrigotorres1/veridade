"""Gera data/demo/capturas_demo.parquet a partir do arquivo completo de features.

Por que existe: o arquivo completo (data/processed/features_farl.parquet) depende do notebook 01,
que exige GPU e o download dos datasets. Para que qualquer pessoa rode a solução com um único
`docker compose up`, versionamos no GitHub apenas o que o totem precisa:

  - só as imagens que o modelo NUNCA viu no treino (split "test" do UTKFace e o FG-NET);
  - sem duplicatas (mesma limpeza do notebook 02);
  - só a idade, a origem e o embedding de 512 números. Nenhuma imagem, nome de arquivo,
    gênero ou grupo racial. Não é possível reconstruir o rosto a partir do embedding.

Uso (com o arquivo completo em data/processed/):
    docker compose run --rm totem python embedded/gerar_demo.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ORIGEM = Path("data/processed/features_farl.parquet")
DESTINO = Path("data/demo/capturas_demo.parquet")
EMB = [f"e{i}" for i in range(512)]


def main():
    df = pd.read_parquet(ORIGEM)
    df = df[df["split"].isin(["test", "test_externo"])]
    chave = pd.util.hash_pandas_object(df[EMB].round(4), index=False)
    df = df.loc[~chave.duplicated(keep="first").to_numpy()]
    demo = df[["split", "dataset", "idade"] + EMB].copy()
    demo[EMB] = demo[EMB].astype(np.float32)
    demo["idade"] = demo["idade"].astype(np.int16)
    DESTINO.parent.mkdir(parents=True, exist_ok=True)
    demo.reset_index(drop=True).to_parquet(DESTINO, index=False, compression="zstd")
    print(f"{len(demo)} capturas salvas em {DESTINO} "
          f"({DESTINO.stat().st_size / 1e6:.1f} MB) | {demo['split'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
