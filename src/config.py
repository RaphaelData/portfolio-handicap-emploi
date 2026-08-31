"""
Configuration du projet.

Les données de l'Enquête Emploi en Continu (INSEE) ne sont pas incluses dans
ce repo : elles sont soumises à un accès réglementé via le Réseau Quetelet /
ADISP (https://www.reseau-quetelet.cnrs.fr/). Voir README.md, section "Données".

Pour reproduire l'analyse : demander l'accès, télécharger les millésimes
lil-1077b (2015) à lil-1457b (2020), puis renseigner le chemin ci-dessous.
"""

import os

# Dossier racine contenant un sous-dossier par millésime (lil-XXXXb/csv/)
DATA_DIR = os.environ.get("EEC_DATA_DIR", "./data")

MILLESIMES = {
    2015: "lil-1077b",
    2016: "lil-1172b",
    2017: "lil-1262b",
    2018: "lil-1350b",
    2019: "lil-1410b",
    2020: "lil-1457b",
}

VARIABLES_UTILES = [
    "ANNEE", "TRIM", "IDENT", "NOI",
    "DEP", "REG", "AGE", "NAT14", "SEXE",
    "ACTEU", "QPRC", "CONTRA", "STATUT", "HHC", "TPP",
    "SALRED", "DIP", "ADMHAND", "LIMACT",
    "extri", "RGI", "EXTRIDF",
]
