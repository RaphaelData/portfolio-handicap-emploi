##################### METHODOLOGIE ET PRETRAITEMENT#############################

vars_a_verifier = [
    "ACTEU", "STATUT", "LIMACT", "ADMHAND",
    "SEXE", "TPP", "CONTRA", "DIP", "RGI"
]

df_all_light["DIP"] = pd.to_numeric(df_all_light["DIP"], errors="coerce")

for var in vars_a_verifier:
    if var in df_all_light.columns:
        print(f"\n--- {var} ---")
        print(df_all_light[var].value_counts(dropna=False).sort_index())

#1. Mise en place & nettoyage des codes « non renseigné »

# On nettoie les codes spéciaux 8 et 9 pour LIMACT et ADMHAND
df_all_light["LIMACT"] = df_all_light["LIMACT"].replace({8: np.nan, 9: np.nan})
df_all_light["ADMHAND"] = df_all_light["ADMHAND"].replace({8: np.nan, 9: np.nan})

# Pour les autres variables si nécessaire
df_all_light["TPP"] = df_all_light["TPP"].replace({8: np.nan, 9: np.nan})
df_all_light["CONTRA"] = df_all_light["CONTRA"].replace({8: np.nan, 9: np.nan})

# On convertit DIP en numérique pour éviter l’erreur
df_all_light["DIP"] = pd.to_numeric(df_all_light["DIP"], errors="coerce")

#On s’assure que les « non réponses » ne polluent pas les analyses.
#En numérique, on pourra facilement créer des regroupements de diplômes.

#Crée es VA BINAIRES

# ----- Binarisation claire des traitements -----
# LIMACT: 1 = forte, 2 = modérée, 3 = pas de limitation (après ton replace {8,9 -> NaN})
df_all_light["D_limact_large"] = np.where(df_all_light["LIMACT"].isin([1,2]), 1,
                                  np.where(df_all_light["LIMACT"]==3, 0, np.nan))

# ADMHAND: 1 = reconnu, 2 = en cours (selon tes textes), autres = non
df_all_light["ADMHAND_large"] = np.where(df_all_light["ADMHAND"].isin([1,2]), 1,
                                  np.where(df_all_light["ADMHAND"].notna(), 0, np.nan))

#2. Identifiant panel et variable temporelle

df_all_light['id']= df_all_light['IDENT'].astype(str)+"_"+df_all_light["NOI"].astype(str) 
#Ici on combine les 2 variables d'identification pour n'en n'avoir q'une et le "_" sert de séparateur
# Période = année × 10 + trimestre (permet un tri temporel facile)
df_all_light["period"] = df_all_light["ANNEE"] * 10 + df_all_light["TRIM"]
#Ici je multiplie la variable année par 10  et j'ajoute la valeur du trimester ( 1 2 3 ou 4)
#afin  d'avoir une variable period de la forme YYYYT donc annéeTrimestre.

#3 Recodage des variables dépendantes (Y)

df_all_light["y_emploi"] = (df_all_light["ACTEU"] == 1).astype(int)
df_all_light["y_salaire"] = pd.to_numeric(df_all_light["SALRED"], errors="coerce")
df_all_light["ln_salaire"] = np.log(df_all_light["y_salaire"]).replace([np.inf, -np.inf], np.nan)

#Donc on convertie ACTEU ayant 3 modalités de bases en une variable binaire et on utilise le log 
#du salaire pour éviter l'impact de valeurs abbérantes

#4. Variables de traitement (D)

# LIMACT et ADMHAND
df_all_light["D_limact_strict"] = (df_all_light["LIMACT"] == 1).astype(int)      # forte
df_all_light["D_limact_large"]  = df_all_light["LIMACT"].isin([1,2]).astype(int) # forte + modérée
df_all_light["D_admhand"] = df_all_light["ADMHAND"].isin([1,2]).astype(int)      # reconnu ou demande en cours
df_all_light["D_admhand_strict"]  = (df_all_light["ADMHAND"] == 1).astype(int)

# 5 Contrôles (X)

# Sexe : 1 = femme, 0 = homme
df_all_light["Femme"] = (df_all_light["SEXE"] == 2).astype(int)

# Age et Age²
df_all_light["AGE2"] = df_all_light["AGE"] ** 2

# Temps partiel
df_all_light["Partiel"] = (df_all_light["TPP"] == 1).astype(int)

# Diplômes regroupés (exemple à adapter à la nomenclature exacte DIP)

dip_eleve  = {10,12,21,22}                            # ≥ Bac+3
dip_moyen  = {30,31,32,33,41,42}                      # Bac et Bac+2
dip_faible = {43,44,50,60,70,71}                      # ≤ CAP/BEP, BEPC, primaire, aucun

def dip_to_3(x):
    if pd.isna(x): return np.nan
    x = int(x)
    if x in dip_eleve:  return "eleve"
    if x in dip_moyen:  return "moyen"
    if x in dip_faible: return "faible"
    return np.nan  # codes résiduels éventuels

df_all_light["DIP_3"] = df_all_light["DIP"].apply(dip_to_3)


# Contrat simplifié
def recode_contra(x):
    if pd.isna(x): return "NA"
    m = {0:"sans_contrat", 1:"CDI", 2:"CDD", 3:"CDD_saisonnier",
         4:"interim", 5:"apprentissage"}
    return m.get(int(x), "autre")

df_all_light["CONTRA_6"] = df_all_light["CONTRA"].apply(recode_contra)

# === Complément variables de contrôle ===

# --- 1. STATUT regroupé ---
# Selon la nomenclature EEC, on peut simplifier en :
# salarié (11, 12, 13, 21, 22, 33, 34, 35, 43, 44, 45)
# non salarié (0 et certains codes spécifiques si présents)
# inactif / autres (99 ou NaN)
def recode_statut(x):
    if pd.isna(x):
        return "NA"
    x = int(x)
    if x in {11, 12, 13, 21, 22, 33, 34, 35, 43, 44, 45}:
        return "salarié"
    elif x in {0}:  # adapter si codes non salariés précis
        return "non_salarié"
    else:
        return "autre"

df_all_light["STATUT_3"] = df_all_light["STATUT"].apply(recode_statut)

print(df_all_light["CONTRA_6"].value_counts(dropna=False))
print(df_all_light["DIP_3"].value_counts(dropna=False))
print(df_all_light["STATUT_3"].value_counts(dropna=False))

# --- Nationalité : Français / Etranger ---
fr_codes = {10}
etr_codes = {11,12,13,14,15,21,22,23,24,31,32,41,51,99}

def recode_nat14_two(x):
    if pd.isna(x):
        return np.nan
    xi = int(x)
    if xi in fr_codes:
        return "francais"
    if xi in etr_codes:
        return "etranger"
    return np.nan

df_all_light["Nat_2"] = df_all_light["NAT14"].apply(recode_nat14_two)

# --- Création de classes d'âge (utile pour CEM) ---
df_all_light["AGE_BIN_5"] = pd.cut(df_all_light["AGE"], bins=range(15, 76, 5), right=False)
df_all_light["AGE_BIN_10"] = pd.cut(df_all_light["AGE"], bins=range(15, 76, 10), right=False)

# --- Indicateurs "ever treated" (futurs traités) ---
df_all_light["ever_treated_limact"] = df_all_light.groupby("id")["D_limact_strict"].transform("max")
df_all_light["ever_treated_admhand"] = df_all_light.groupby("id")["D_admhand_strict"].transform("max")

#6 Creation des variables DID

#6A) Sans RGI (comparaisons transversales)
#Rien de plus à créer : On a déjà D_limact_strict, D_limact_large, D_admhand.

#6B) Avec RGI (DiD causal v1→v6, reco tuteur)

# NETOYAGE globale
df_all_light = df_all_light[(df_all_light["AGE"] >= 15) & (df_all_light["AGE"] <= 74)]
df_salaire = df_all_light[df_all_light["y_salaire"].notna()].copy()
q1, q99 = df_salaire["y_salaire"].quantile([0.01, 0.99])
df_salaire["y_salaire_w"]  = df_salaire["y_salaire"].clip(lower=q1, upper=q99)
df_salaire["ln_salaire_w"] = np.log(df_salaire["y_salaire_w"])

# Refléter la winsorisation dans df_all_light (NaN ailleurs)
# Winsorisation déjà faite dans df_salaire
df_salaire = df_salaire[["id", "y_salaire_w", "ln_salaire_w"]]

# Fusionner pour refléter dans df_all_light
df_all_light = df_all_light.merge(df_salaire, on="id", how="left")

print(df_all_light.columns)

# ===== EMPLOI : dynamique 1..6 (EXTRI) =====

# Pré-filtre minimal : RGI 1..6, EXTRI valide, y_emploi non-NaN
df_emp = df_all_light.loc[
    df_all_light["RGI"].between(1,6)
    & df_all_light["extri"].notna() & (df_all_light["extri"]>0)
    & df_all_light["y_emploi"].notna()
].copy().sort_values(["id","RGI"])

#Outil unique : build_dynamic_treatment
def build_dynamic_treatment(df, D_col, drop_first_wave=True):
    df["ever_treated"] = df.groupby("id")[D_col].transform("max").fillna(0).astype(int)
    first = (df[df[D_col] == 1].groupby("id")["RGI"].min().rename("first_t"))
    df = df.merge(first, on="id", how="left")
    if drop_first_wave:
        treated_v1 = df.loc[df["first_t"] == 1, "id"].unique()
        df = df[~df["id"].isin(treated_v1)].copy()
    df["post_it"] = ((df["ever_treated"]==1) & (df["RGI"] >= df["first_t"])).astype(int)
    df["did_it"] = df["post_it"]
    df["tau"] = df["RGI"] - df["first_t"]
    return df

#Emploi strict : LIMACT et ADMHAND

# LIMACT strict
emp_lim = df_emp[df_emp["D_limact_strict"].notna()].copy()
emp_lim = build_dynamic_treatment(emp_lim, "D_limact_strict", drop_first_wave=True)

# ADMHAND strict
emp_adm = df_emp[df_emp["D_admhand_strict"].notna()].copy()
emp_adm = build_dynamic_treatment(emp_adm, "D_admhand_strict", drop_first_wave=True)


# (Option) diagnostics rapides
def diag_dynamic(df, label):
    n = df["id"].nunique()
    treated = df.loc[df["ever_treated"]==1, "id"].nunique()
    print(f"[{label}] N_ind={n} ; traités={treated} ({treated/n*100:.1f}%)")
    print(df.loc[df["ever_treated"]==1, "first_t"].value_counts(dropna=False).sort_index())

diag_dynamic(emp_lim, "EMPLOI LIMACT")
diag_dynamic(emp_adm, "EMPLOI ADMHAND")

# ===== SALAIRE : Pré-traitement DiD 1&6 (EXTRIDF) =====

w_sal  = "EXTRIDF"
ln_var = "ln_salaire_w" if "ln_salaire_w" in df_all_light.columns else "ln_salaire"

# --- Pré-filtre : garder vagues 1 & 6, poids valides, salaire non-NaN
df_sal = df_all_light.loc[
    df_all_light["RGI"].isin([1,6])
    & df_all_light[w_sal].notna() & (df_all_light[w_sal] > 0)
    & df_all_light[["id", "RGI", ln_var]].notna().all(axis=1)
].copy().sort_values(["id","RGI"])

# --- Exclure les individus déjà traités à la vague 1 (version STRICT) ---
ids_v1_lim = df_sal.loc[
    (df_sal["RGI"] == 1) & (df_sal["D_limact_strict"] == 1), "id"
].unique()

ids_v1_adm = df_sal.loc[
    (df_sal["RGI"] == 1) & (df_sal["D_admhand_strict"] == 1), "id"
].unique()

df_sal = df_sal[~df_sal["id"].isin(np.union1d(ids_v1_lim, ids_v1_adm))].copy()

# --------------------------------------------------------------------
# LIMACT strict
dfl = df_sal[df_sal["D_limact_strict"].notna()].copy()
dfl["ever_treated_limact"] = dfl.groupby("id")["D_limact_strict"].transform("max").fillna(0).astype(int)
dfl["post"]    = (dfl["RGI"] == 6).astype(int)
dfl["did_lim"] = dfl["ever_treated_limact"] * dfl["post"]

ids2 = dfl.groupby("id")["RGI"].nunique()
dfl = dfl[dfl["id"].isin(ids2[ids2 == 2].index)].copy()

print(f"[SALAIRE LIMACT strict] {dfl['id'].nunique()} individus ; {dfl.shape[0]} observations")

# ADMHAND strict
dfa = df_sal[df_sal["D_admhand_strict"].notna()].copy()
dfa["ever_treated_B_A"] = dfa.groupby("id")["D_admhand_strict"].transform("max").fillna(0).astype(int)
dfa["post_B"]   = (dfa["RGI"] == 6).astype(int)
dfa["did_B_A"]  = dfa["ever_treated_B_A"] * dfa["post_B"]

ids2 = dfa.groupby("id")["RGI"].nunique()
dfa = dfa[dfa["id"].isin(ids2[ids2 == 2].index)].copy()


print(f"[SALAIRE ADMHAND] {dfa['id'].nunique()} individus ; {dfa.shape[0]} observations")

# --------------------------------------------------------------------
# A ce stade :
# - dfl contient l'échantillon LIMACT prêt (avec did_lim)
# - dfa contient l'échantillon ADMHAND prêt (avec did_B_A)
# --------------------------------------------------------------------

# ===== DIAGNOSTIC EMPLOI (1..6, EXTRI) =====

def diag_emp(df, D_col, label):
    # Sans exclusion des traités en vague 1
    emp_full = build_dynamic_treatment(df, D_col, drop_first_wave=False)
    n_ind_full = emp_full["id"].nunique()
    n_obs_full = emp_full.shape[0]
    treated_full = emp_full.loc[emp_full["ever_treated"]==1, "id"].nunique()

    # Avec exclusion des traités en vague 1
    emp_drop = build_dynamic_treatment(df, D_col, drop_first_wave=True)
    n_ind_drop = emp_drop["id"].nunique()
    n_obs_drop = emp_drop.shape[0]
    treated_drop = emp_drop.loc[emp_drop["ever_treated"]==1, "id"].nunique()

    print(f"\n[{label}]")
    print(f"  Sans exclusion : {n_ind_full} individus, {n_obs_full} obs, {treated_full} traités")
    print(f"  Avec exclusion : {n_ind_drop} individus, {n_obs_drop} obs, {treated_drop} traités")
    print(f"  => perte de {n_ind_full - n_ind_drop} individus (tous déjà traités en vague 1)")

# --- Application ---
emp_base = df_all_light.loc[
    df_all_light["RGI"].between(1,6)
    & df_all_light["extri"].notna() & (df_all_light["extri"]>0)
    & df_all_light["y_emploi"].notna()
].copy()

diag_emp(emp_base, "D_limact_strict", "EMPLOI LIMACT")
diag_emp(emp_base, "D_admhand_strict", "EMPLOI ADMHAND")

#METHODOLOGIE
