#4.3

#4.31lCHEMIN A  SANS RGI (COMPARAISONS TRANSVERSALES)

# Estimation transversale de l'emploi (LPM).
import statsmodels.formula.api as smf

def run_transversal_employment(df: pd.DataFrame):
    mask_w = df["extri"].notna() & (df["extri"] > 0)

    # créer la variable period
    df = df.copy()
    df["period"] = df["ANNEE"] * 10 + df["TRIM"]

    cols_emp = [
        "y_emploi", "D_limact_strict", "Femme", "AGE", "AGE2",
        "DIP_3", "Nat_2", "REG", "ANNEE", "TRIM", "extri", "period"
    ]

    sub = df.loc[mask_w, cols_emp].dropna()

    form_emp = (
        "y_emploi ~ D_limact_strict + Femme + AGE + AGE2 "
        "+ C(DIP_3) + C(Nat_2) + C(REG) + C(period)"
    )

    res_emp = smf.wls(form_emp, data=sub, weights=sub["extri"]).fit(cov_type="HC1")
    return res_emp

# 1. Appeler la fonction
res_emp = run_transversal_employment(df_all_light)

# 2. Imprimer le résumé de la régression
print(res_emp.summary().tables[1])

#SALAIRE

def run_transversal_salary(df: pd.DataFrame):
    ln_var = "ln_salaire_w" if "ln_salaire_w" in df.columns else "ln_salaire"
    weight_col = "EXTRIDF" if "EXTRIDF" in df.columns else "extri"
    mask_w = df[weight_col].notna() & (df[weight_col] > 0)
    cols_sal = [
        ln_var, "D_admhand", "Femme", "AGE", "AGE2", "DIP_3", "Nat_2",
        "CONTRA_6", "Partiel", "REG", "period", weight_col
    ]
    sub = df.loc[mask_w, cols_sal].dropna().copy()
    sub = sub.rename(columns={"D_admhand": "TREAT"})
    form_sal = (
        f"{ln_var} ~ TREAT + Femme + AGE + AGE2 "
        "+ C(DIP_3) + C(Nat_2) + C(CONTRA_6) + Partiel "
        "+ C(REG) + C(period)"
    )
    res_sal = smf.wls(formula=form_sal, data=sub, weights=sub[weight_col]).fit(cov_type="HC1")
    return res_sal

# 1. Appeler la fonction
res_sal = run_transversal_salary(df_all_light)

# 2. Imprimer le résumé de la régression
print(res_sal.summary().tables[1])

# Classes d'âge si absentes
if "AGE_BIN_5" not in df_all_light.columns:
    df_all_light["AGE_BIN_5"] = pd.cut(df_all_light["AGE"], bins=range(15, 76, 5), right=False)

# ever_treated si absents (on suppose D_*_strict déjà créés)
if "ever_treated_limact" not in df_all_light.columns:
    df_all_light["ever_treated_limact"] = df_all_light.groupby("id")["D_limact_strict"].transform("max")
if "ever_treated_admhand" not in df_all_light.columns:
    df_all_light["ever_treated_admhand"] = df_all_light.groupby("id")["D_admhand_strict"].transform("max")

##############################################################################

#####################################  4.3.3 AVEC RGI    #####################

##############################################################################

import statsmodels.api as sm
import statsmodels.formula.api as smf
from linearmodels.panel import PanelOLS

def cem_panel_dynamic(
    df,
    treat_strict_col,    # ex: "D_limact_strict" (indicateur par vague)
    ever_treated_col,    # ex: "ever_treated_limact" (par id)
    weight_col,          # ex: "extri" ou "EXTRIDF"
    covariates,          # liste de covariables à matcher (ex ["DIP_3","Femme","Nat_2","AGE_BIN_5"])
    time_col="RGI",
    exclude_t1=True,     # si True : on retire les individus traités en t=1 (cohérent DiD strict)
    require_pre_for_treated=True  # si True : on exclut les traités sans obs avant leur first_t
):
    """
    CEM appliqué directement sur le panel :
      - pour traités : dernière obs avant first_t
      - pour jamais traités : première obs valide
    Retourne (df_panel, w_cem_id, base_df)
    """
    # 1) first_t par individu
    first_t = df.loc[df[treat_strict_col]==1].groupby("id")[time_col].min()
    first_t = first_t.rename("first_t")

    # option : exclure traités en t=1
    if exclude_t1:
        ids_t1 = first_t[first_t == 1].index
    else:
        ids_t1 = []

    records = []
    ids_seen = []
    grouped = df.groupby("id", sort=False)

    for id_, g in grouped:
        if id_ in ids_t1:
            continue
        ft = first_t.get(id_, np.nan)

        if pd.isna(ft):
            # jamais traité → première obs valide
            if g[time_col].notna().any():
                row = g.loc[g[time_col].idxmin()]
            else:
                continue
        else:
            # traité → dernière obs avant ft
            pre = g[g[time_col] < ft]
            if pre[time_col].notna().any():
                row = pre.loc[pre[time_col].idxmax()]
            else:
                if require_pre_for_treated:
                    continue
                else:
                    if g[time_col].notna().any():
                        row = g.loc[g[time_col].idxmin()]
                    else:
                        continue

        records.append(row)
        ids_seen.append(id_)

    if len(records) == 0:
        raise ValueError("Aucun individu retenu pour le matching (base vide).")

    base = pd.DataFrame(records).reset_index(drop=True)

    # 3) garder les colonnes nécessaires
    needed = [ever_treated_col, weight_col] + covariates
    base = base.dropna(subset=needed).copy()
    base = base[base[weight_col].notna() & (base[weight_col] > 0)].copy()
    if base.shape[0] == 0:
        raise ValueError("Base CEM vide après dropna/poids.")

    # 4) strates
    base["strata"] = base[covariates].astype(str).agg("_".join, axis=1)

    # 5) strates valides
    strata_counts = base.groupby("strata")[ever_treated_col].nunique()
    valid_strata = strata_counts[strata_counts == 2].index
    base = base[base["strata"].isin(valid_strata)].copy()
    if base.shape[0] == 0:
        raise ValueError("Aucune strate valide.")

    # 6) poids CEM
    counts = base.groupby(["strata", ever_treated_col]).size().unstack(fill_value=0)
    minn = counts.min(axis=1)
    base["w_cem"] = base.apply(
        lambda r: minn[r["strata"]] / counts.loc[r["strata"], r[ever_treated_col]],
        axis=1
    )

    # 7) poids par id
    w_cem_id = base.set_index("id")["w_cem"]

    # 8) panel final
    df_panel = df[df["id"].isin(w_cem_id.index)].copy()
    df_panel["w_final"] = df_panel[weight_col] * df_panel["id"].map(w_cem_id)

    print(f"[CEM panel dynamique] total_ids={df['id'].nunique():,} ; "
          f"retenus={w_cem_id.shape[0]:,} ; traités_retenus={base[base[ever_treated_col]==1]['id'].nunique():,}")

    return df_panel, w_cem_id, base

# Classes d'âge si absentes
if "AGE_BIN_5" not in df_all_light.columns:
    df_all_light["AGE_BIN_5"] = pd.cut(df_all_light["AGE"], bins=range(15, 76, 5), right=False)

# ever_treated si absents (on suppose D_*_strict déjà créés)
if "ever_treated_limact" not in df_all_light.columns:
    df_all_light["ever_treated_limact"] = df_all_light.groupby("id")["D_limact_strict"].transform("max")
if "ever_treated_admhand" not in df_all_light.columns:
    df_all_light["ever_treated_admhand"] = df_all_light.groupby("id")["D_admhand_strict"].transform("max")

covars_emp = ["DIP_3", "Femme", "Nat_2", "AGE_BIN_5"]
df_panel_emp, w_cem_emp, base_emp = cem_panel_dynamic(
    df_all_light,
    treat_strict_col="D_limact_strict",
    ever_treated_col="ever_treated_limact",
    weight_col="extri",
    covariates=covars_emp,
    time_col="RGI",
    exclude_t1=True,
    require_pre_for_treated=True
)

covars_sal = ["DIP_3", "Femme", "Nat_2", "AGE_BIN_5"]
df_panel_sal, w_cem_sal, base_sal = cem_panel_dynamic(
    df_all_light,
    treat_strict_col="D_admhand_strict",
    ever_treated_col="ever_treated_admhand",
    weight_col="EXTRIDF",
    covariates=covars_sal,
    time_col="RGI",
    exclude_t1=True,
    require_pre_for_treated=True
)

##################################### EmploiTWFE  RGI avec LIMACT et ADMHAND ##################################################

#LIMACT stricte

from linearmodels.panel import PanelOLS
import statsmodels.api as sm

# APRÈS (correct)
# 1) construire did_it dans l'échantillon apparié
ft = df_panel_emp.loc[df_panel_emp["D_limact_strict"]==1].groupby("id")["RGI"].min()
df_panel_emp["first_t"] = df_panel_emp["id"].map(ft)
df_panel_emp["did_it"] = ((df_panel_emp["first_t"].notna()) &
                          (df_panel_emp["RGI"] >= df_panel_emp["first_t"])).astype(int)

# 2) TWFE sur le même échantillon apparié + poids finaux
df_emp = df_panel_emp[["id","RGI","y_emploi","did_it","w_final"]].dropna()
df_emp = df_emp[df_emp["w_final"]>0].set_index(["id","RGI"]).sort_index()
exog = sm.add_constant(df_emp[["did_it"]], has_constant="add")
mod  = PanelOLS(df_emp["y_emploi"], exog, entity_effects=True, time_effects=True, weights=df_emp["w_final"])
res  = mod.fit(cov_type="clustered", cluster_entity=True)
print(res.summary)

#ADMHAND stricte ( av 0.0266)

from linearmodels.panel import PanelOLS
import statsmodels.api as sm

# Construire did_it pour ADMHAND stricte
ft_adm = df_panel_emp.loc[df_panel_emp["D_admhand_strict"]==1].groupby("id")["RGI"].min()
df_panel_emp["first_t_adm"] = df_panel_emp["id"].map(ft_adm)
df_panel_emp["did_it_adm"] = (
    (df_panel_emp["first_t_adm"].notna()) &
    (df_panel_emp["RGI"] >= df_panel_emp["first_t_adm"])
).astype(int)

# Restreindre l'échantillon
df_emp_adm = df_panel_emp[["id","RGI","y_emploi","did_it_adm","w_final"]].dropna()
df_emp_adm = df_emp_adm[df_emp_adm["w_final"]>0].set_index(["id","RGI"]).sort_index()

# Modèle TWFE
exog_adm = sm.add_constant(df_emp_adm[["did_it_adm"]], has_constant="add")
mod_adm  = PanelOLS(
    df_emp_adm["y_emploi"],
    exog_adm,
    entity_effects=True,
    time_effects=True,
    weights=df_emp_adm["w_final"]
)
res_adm = mod_adm.fit(cov_type="clustered", cluster_entity=True)

print(res_adm.summary)

print(df_panel_emp["id"].nunique(), df_panel_emp.shape)
print(df_panel_sal["id"].nunique(), df_panel_sal.shape)

############################################## SALAIRE RGI LIMACT ####################################################

# ================== SALAIRE LIMACT ==================
ft_lim = (df_panel_sal.loc[df_panel_sal["D_limact_strict"]==1]
          .groupby("id")["RGI"].min())
df_panel_sal["first_t_lim"] = df_panel_sal["id"].map(ft_lim)
df_panel_sal["did_it_lim"] = ((df_panel_sal["first_t_lim"].notna()) &
                              (df_panel_sal["RGI"] >= df_panel_sal["first_t_lim"])).astype(int)

df_sal_L = df_panel_sal[["id","RGI","ln_salaire","did_it_lim","w_final"]].dropna()
df_sal_L = df_sal_L[df_sal_L["w_final"]>0].set_index(["id","RGI"]).sort_index()

exog_L = sm.add_constant(df_sal_L[["did_it_lim"]], has_constant="add")
mod_sal_L = PanelOLS(df_sal_L["ln_salaire"], exog_L,
                     entity_effects=True, time_effects=True,
                     weights=df_sal_L["w_final"])
res_sal_L = mod_sal_L.fit(cov_type="clustered", cluster_entity=True)

print("\n=== SALAIRE – LIMACT strict (DiD) ===")
print(res_sal_L.summary)
bL = res_sal_L.params["did_it_lim"]

print(f"Effet % exact LIMACT = {100*(np.exp(bL)-1):.2f}")

############################################## SALAIRE RGI  ADMHAND  ####################################################

# ================== SALAIRE ADMHAND ==================
ft_adm = (df_panel_sal.loc[df_panel_sal["D_admhand_strict"]==1]
          .groupby("id")["RGI"].min())
df_panel_sal["first_t_adm"] = df_panel_sal["id"].map(ft_adm)
df_panel_sal["did_it_adm"] = ((df_panel_sal["first_t_adm"].notna()) &
                              (df_panel_sal["RGI"] >= df_panel_sal["first_t_adm"])).astype(int)

df_sal_A = df_panel_sal[["id","RGI","ln_salaire","did_it_adm","w_final"]].dropna()
df_sal_A = df_sal_A[df_sal_A["w_final"]>0].set_index(["id","RGI"]).sort_index()

exog_A = sm.add_constant(df_sal_A[["did_it_adm"]], has_constant="add")
mod_sal_A = PanelOLS(df_sal_A["ln_salaire"], exog_A,
                     entity_effects=True, time_effects=True,
                     weights=df_sal_A["w_final"])
res_sal_A = mod_sal_A.fit(cov_type="clustered", cluster_entity=True)

print("\n=== SALAIRE – ADMHAND strict (DiD) ===")
print(res_sal_A.summary)
bA = res_sal_A.params["did_it_adm"]
print(f"Effet % exact ADMHAND = {100*(np.exp(bA)-1):.2f}")
