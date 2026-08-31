# Handicap et trajectoires d'emploi : une analyse causale sur données INSEE

Est-ce que le fait d'être en situation de handicap modifie, à caractéristiques comparables, les chances d'accès à l'emploi et la trajectoire de rémunération ? Ce projet compare une approche **descriptive ajustée** (naïve mais informative) à une approche **causale** (appariement + panel), pour montrer que les deux ne racontent pas la même histoire — et que c'est précisément l'écart entre les deux qui est intéressant.

## Données et définitions

- **Source** : Enquête Emploi en Continu (INSEE), panel individuel 2015-2020 (2020 exclu du cadrage principal pour éviter le choc COVID), ~2,4M observations
- **Deux définitions du handicap testées séparément**, pour ne pas dépendre d'une seule mesure :
  - `ADMHAND` — reconnaissance administrative (RQTH)
  - `LIMACT` — limitation fonctionnelle forte déclarée
- **Deux chemins méthodologiques complémentaires** :
  1. **Comparaison ajustée (transversale)** : régression pondérée à caractéristiques comparables, sans dimension causale
  2. **CEM + Différence-en-différences (TWFE)** : appariement exact grossier (sexe, âge, diplôme, nationalité, région) puis modèle à effets fixes individu × temps sur le panel dynamique (vagues 1 à 6)

## Résultats

**Chemin 1 — écart brut ajusté (non causal)**

| Variable | Effet | Signif. |
|---|---|---|
| Emploi — limitation forte | **-13,7 points** de probabilité d'emploi | p < 0,01 |
| Salaire — reconnaissance administrative | **-14,2 %** | p < 0,01 |

**Chemin 2 — effet causal (CEM + DID, panel 1→6)**

| Variable | Définition | Effet | Signif. |
|---|---|---|---|
| Emploi | LIMACT strict | **-2,9 points** | p < 0,001 |
| Emploi | ADMHAND strict | -0,75 point | non significatif (p = 0,30) |
| Salaire (log) | LIMACT strict | **-4,8 %** | p < 0,001 |
| Salaire (log) | ADMHAND strict | -2,7 % | non significatif (p = 0,16), mais confirmé par bootstrap (p = 0,002) |

**Lecture** : l'écart entre les deux chemins est le résultat central. La comparaison brute (-13,7 pts, -14,2 %) surestime largement l'effet propre du handicap — une bonne partie de l'écart observé vient de la composition des groupes (âge, diplôme...), pas du handicap en tant que tel. Une fois cette composition neutralisée par appariement et effets fixes, l'effet causal résiduel est plus modeste mais reste réel : environ -3 points d'emploi et -5% de salaire pour la limitation fonctionnelle forte.

**Second résultat clé** : les deux définitions du handicap ne racontent pas la même chose. La limitation fonctionnelle forte (LIMACT) produit un effet net et significatif sur l'emploi et le salaire. La reconnaissance administrative (ADMHAND) ne montre aucun effet moyen robuste en DID classique — probablement parce qu'elle agrège des situations hétérogènes (délais de traitement, ancienneté de la reconnaissance, non-recours). C'est la restriction fonctionnelle *effective*, pas l'étiquette administrative, qui porte l'essentiel du choc sur la trajectoire professionnelle.

**Validité de l'identification** : les tests de pré-tendance (event study, écart vagues 5→4) ne rejettent l'hypothèse de tendances parallèles ni pour LIMACT (p = 0,38) ni pour ADMHAND (p = 0,16) — l'identification causale tient sur les deux définitions.

## Structure du projet

```
src/
  config.py                       # chemins et constantes
  01_import_donnees.py            # import et concaténation des vagues 2015-2020
  02_statistiques_descriptives.py # profil de l'échantillon
  03_construction_variables.py    # nettoyage, construction des variables de traitement/contrôle
  04_estimation_did.py            # chemin 1 (LPM ajusté) et chemin 2 (CEM + TWFE)
  05_event_study.py               # dynamique de l'effet, test de pré-tendance
  06_robustesse.py                # wild cluster bootstrap, ANCOVA, robustesse fenêtre
```

## Données

Les données de l'Enquête Emploi en Continu ne sont pas incluses : accès réglementé via le [Réseau Quetelet / ADISP](https://www.reseau-quetelet.cnrs.fr/). Voir `src/config.py`.

## Installation

```bash
pip install -r requirements.txt
```

## Limites

- Le panel est borné à 6 vagues ; la base salaire n'est disponible qu'aux vagues 1 et 6, ce qui limite la fenêtre d'observation
- L'effet salarial est estimé sur les individus en emploi aux deux dates : ceux ayant quitté l'emploi à cause du handicap sont exclus, ce qui tend à **sous-estimer** l'effet négatif réel
- Biais de variables omises possible (qualité du management, aménagement de poste) non observables dans l'enquête
- La divergence LIMACT/ADMHAND soulève une question d'interprétation qui reste ouverte : une limitation fonctionnelle stricte équivaut-elle à un "handicap" au sens où l'entendent les politiques publiques ? Le mémoire ne tranche pas cette question, il documente l'écart

---
Adapté d'un mémoire de recherche en économie de la santé (M2, 2025) : *"L'effet du handicap sur l'accès à l'emploi et les salaires"*, restructuré pour la reproductibilité et la lisibilité du code.
