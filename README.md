# Handicap et trajectoires d'emploi : une analyse causale sur données INSEE

Est-ce que la reconnaissance d'un handicap ou d'une limitation d'activité modifie la trajectoire d'emploi et de salaire d'un individu, une fois isolés les autres facteurs (âge, diplôme, secteur, région) ? Ce projet répond à cette question par une approche causale (panel + event study) sur données administratives françaises.

## Question et méthode

- **Données** : Enquête Emploi en Continu (INSEE), panel individuel 2015-2020 (~2,4M observations)
- **Traitement** : deux définitions du handicap sont testées séparément — reconnaissance administrative (ADMHAND) et limitation d'activité déclarée (LIMACT) — pour vérifier que les résultats ne dépendent pas d'une seule définition
- **Méthode** : modèle à effets fixes individu × temps (TWFE / PanelOLS) avec erreurs clusterisées, complété par un **event study** pour vérifier l'absence de tendance pré-traitement (condition de validité du design causal) et un **wild cluster bootstrap** pour la robustesse des inférences
- **Contrôles** : sexe, âge et âge², diplôme, type de contrat, temps partiel, région, période

## Résultats principaux

- Les tests de pré-tendance ne rejettent pas l'hypothèse de parallélisme pour la définition stricte du handicap (ADMHAND), ce qui valide l'identification causale sur ce sous-échantillon
- L'effet dynamique post-traitement sur l'emploi est négatif et significatif, cohérent entre les deux définitions du handicap testées
- Les résultats résistent aux tests de robustesse (fenêtre d'événement réduite, exclusion des temps partiels)

*(Résultats détaillés et diagnostics complets dans les scripts `05_event_study.py` et `06_robustesse.py`.)*

## Structure du projet

```
src/
  config.py                       # chemins et constantes
  01_import_donnees.py            # import et concaténation des vagues 2015-2020
  02_statistiques_descriptives.py # profil de l'échantillon, premiers constats
  03_construction_variables.py    # nettoyage, construction des variables de traitement/contrôle
  04_estimation_did.py            # estimations transversales (LPM) et TWFE (emploi, salaire)
  05_event_study.py               # dynamique de l'effet, test de pré-tendance, wild bootstrap
  06_robustesse.py                # tests de robustesse (échantillon, fenêtre)
```

## Données

Les données de l'Enquête Emploi en Continu ne sont pas incluses dans ce repo : leur accès est réglementé via le [Réseau Quetelet / ADISP](https://www.reseau-quetelet.cnrs.fr/). Le code est structuré pour être reproductible une fois l'accès obtenu (voir `src/config.py`).

## Installation

```bash
pip install -r requirements.txt
```

## Limites

- Design en panel non expérimental : la causalité repose sur l'hypothèse de tendances parallèles, testée mais non garantie
- La définition du handicap dans les enquêtes déclaratives reste imparfaite (biais de déclaration possible)
- Résultats à vocation méthodologique ; toute utilisation pour la décision publique nécessiterait une actualisation sur des données plus récentes

---
Adapté d'un mémoire de recherche en économie de la santé (2025), restructuré pour la reproductibilité et la lisibilité du code.
