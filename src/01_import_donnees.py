"""
Import et concaténation des vagues 2015-2020 de l'Enquête Emploi en Continu.
Voir config.py pour l'emplacement des données (accès réglementé, non incluses).
"""

import pandas as pd
from config import DATA_DIR, MILLESIMES, VARIABLES_UTILES


def chemin_annee(annee: int) -> str:
    return f"{DATA_DIR}/{MILLESIMES[annee]}/csv/"


def fichiers_annee(annee: int) -> list:
    suffixe = str(annee)[-2:]
    return [f"INDIV{suffixe}{t}.csv" for t in range(1, 5)]


def charger_annee(annee: int) -> pd.DataFrame:
    chemin = chemin_annee(annee)
    df = pd.concat([
        pd.read_csv(chemin + f, sep=";", encoding="latin1",
                    usecols=lambda c: c in VARIABLES_UTILES)
        for f in fichiers_annee(annee)
    ])
    df["ANNEE"] = annee
    return df


if __name__ == "__main__":
    frames = [charger_annee(a) for a in MILLESIMES]
    df_all_light = pd.concat(frames, ignore_index=True)

    print("Base finale :", df_all_light.shape)
    print(df_all_light.columns)
    print(df_all_light.isna().mean() * 100)

    df_all_light.to_parquet("data/processed/eec_2015_2020_raw.parquet")
