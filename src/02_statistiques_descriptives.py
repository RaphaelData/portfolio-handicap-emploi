#STAT DECRIPTIVES

# 1. Description générale

import matplotlib.pyplot as plt
import seaborn as sns

print("Nombre d'observations par année et trimestre :")
print(df_modele_emploi.groupby(["ANNEE", "TRIM"]).size())

print("\nRépartition par sexe :")
print(df_modele_emploi["SEXE"].value_counts(normalize=True) * 100)

print("\nÂge moyen (et écart-type) :", 
      df_modele_emploi["AGE"].mean(), 
      df_modele_emploi["AGE"].std())

# Histogramme âge
plt.figure(figsize=(8,4))
sns.histplot(df_modele_emploi["AGE"], bins=40, kde=True)
plt.title("Distribution de l'âge")
plt.xlabel("Âge")
plt.ylabel("Nombre d'individus")
plt.show()

# 2. Handicap
print("\nProportion handicap (ADMHAND) :")
print(df_modele_emploi["ADMHAND"].value_counts(normalize=True) * 100)

print("\nProportion limitation activité (LIMACT) :")
print(df_modele_emploi["LIMACT"].value_counts(normalize=True) * 100)

# Graphe
plt.figure(figsize=(6,4))
sns.barplot(x=df_modele_emploi["ANNEE"], y=df_modele_emploi["ADMHAND"])
plt.title("Évolution proportion handicap par année")
plt.ylabel("Proportion handicap")
plt.show()

# 3. Situation sur le marché du travail
print("\nRépartition par statut d'emploi :")
print(df_modele_emploi["STATUT"].value_counts(normalize=True) * 100)

# Bar chart
plt.figure(figsize=(8,4))
sns.countplot(x="STATUT", data=df_modele_emploi)
plt.title("Répartition des statuts d'emploi")
plt.ylabel("Nombre")
plt.show()

# 4. Salaires
print("\nSalaire moyen et médian :")
print(df_modele_salaire["SALRED"].mean(), df_modele_salaire["SALRED"].median())

# Boxplot salaires par sexe et handicap
plt.figure(figsize=(8,5))
sns.boxplot(x="SEXE", y="SALRED", hue="ADMHAND", data=df_modele_salaire)
plt.title("Distribution des salaires par sexe et handicap")
plt.ylabel("Salaire net")
plt.show()

# Histogramme salaires
plt.figure(figsize=(8,4))
sns.histplot(df_modele_salaire["SALRED"], bins=50, kde=True)
plt.title("Distribution des salaires")
plt.xlabel("Salaire net")
plt.show()

# 5. Taux d’emploi par année
taux_emploi = df_modele_emploi.groupby("ANNEE")["STATUT"].apply(lambda x: (x.notna().mean())*100)
plt.figure(figsize=(8,4))
sns.lineplot(x=taux_emploi.index, y=taux_emploi.values, marker="o")
plt.title("Taux d'emploi par année")
plt.ylabel("Taux (%)")
plt.show()

#DESCRIPTION AVEC CROISEMENT DE VARIABLES

# 1. Taux d'emploi selon handicap
table_emploi_handicap = pd.crosstab(df_modele_emploi['ADMHAND'], 
                                    df_modele_emploi['STATUT'], 
                                    normalize='index') * 100
print("\n📌 Taux d'emploi selon handicap :")
display(table_emploi_handicap.style.background_gradient(cmap="Blues").format("{:.1f}%"))

# 2. Salaire moyen et médian par handicap
salaire_handicap = df_modele_salaire.groupby('ADMHAND')['SALRED'].agg(['mean', 'median', 'count'])
print("\n📌 Salaire selon handicap :")
display(salaire_handicap.style.background_gradient(cmap="Greens").format("{:.0f}"))

# 3. Croisement Sexe × Statut × Handicap
table_sexe_statut = pd.crosstab([df_modele_emploi['SEXE'], df_modele_emploi['ADMHAND']], 
                                df_modele_emploi['STATUT'], 
                                normalize='index') * 100
print("\n📌 Sexe × Handicap × Statut :")
display(table_sexe_statut.style.background_gradient(cmap="Purples").format("{:.1f}%"))

# 4. Taux d'emploi par diplôme et handicap
emploi_diplome = pd.crosstab([df_modele_emploi['DIP'], df_modele_emploi['ADMHAND']], 
                             df_modele_emploi['STATUT'], 
                             normalize='index') * 100
print("\n📌 Taux d'emploi par diplôme et handicap :")
display(emploi_diplome.style.background_gradient(cmap="Oranges").format("{:.1f}%"))

# 5. Temps partiel selon handicap
partiel_handicap = pd.crosstab(df_modele_emploi['ADMHAND'], 
                               df_modele_emploi['TPP'], 
                               normalize='index') * 100
print("\n📌 Temps partiel selon handicap :")
display(partiel_handicap.style.background_gradient(cmap="Reds").format("{:.1f}%"))

# Proportion de personnes avec handicap reconnu ou demande en cours
prop_handicap_emploi = (df_modele_emploi['ADMHAND'].isin([1, 2]).mean()) * 100
prop_handicap_salaire = (df_modele_salaire['ADMHAND'].isin([1, 2]).mean()) * 100

print("📌 Biais de sélection (proportion réelle) :")
print(f"- Handicapés - Base emploi : {prop_handicap_emploi:.1f}%")
print(f"- Handicapés - Base salaire : {prop_handicap_salaire:.1f}%")

#DIPLOME × HANDICAP – Effet protecteur ?
emploi_diplome_handicap = pd.crosstab(df_modele_emploi['DIP'], 
                                      df_modele_emploi['ADMHAND'], 
                                      normalize='index') * 100
print("\n📌 Proportion handicapés par diplôme (%):")
display(emploi_diplome_handicap.style.background_gradient(cmap="Blues").format("{:.1f}%"))

# Salaire moyen par diplôme et handicap
salaire_diplome_handicap = df_modele_salaire.groupby(['DIP', 'ADMHAND'])['SALRED'].mean().unstack()
print("\n📌 Salaire moyen par diplôme et handicap :")
display(salaire_diplome_handicap.style.background_gradient(cmap="Greens").format("{:.0f}"))

#LIMACT vs ADMHAND – Différences ?
lim_vs_admin = pd.crosstab(df_modele_emploi['ADMHAND'], df_modele_emploi['LIMACT'], normalize='index') * 100
print("\n📌 Reconnaissance administrative vs limitation fonctionnelle (%):")
display(lim_vs_admin.style.background_gradient(cmap="Purples").format("{:.1f}%"))

# Heures travaillées (moyenne)
h_travail_handicap = df_modele_salaire.groupby('ADMHAND')['HHC'].mean()
print("\n📌 Heures hebdomadaires moyennes :")
print(h_travail_handicap)

# STRUCTURE DÉMOGRAPHIQUE – Âge et sexe
age_handicap = df_modele_emploi.groupby('ADMHAND')['AGE'].mean()
print("\n📌 Âge moyen selon handicap :")
print(age_handicap)

sexe_handicap = pd.crosstab(df_modele_emploi['SEXE'], df_modele_emploi['ADMHAND'], normalize='columns') * 100
print("\n📌 Répartition sexe selon handicap (%) :")
display(sexe_handicap.style.background_gradient(cmap="coolwarm").format("{:.1f}%"))
