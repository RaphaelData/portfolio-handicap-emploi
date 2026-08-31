####################### 1 PREPA ROBUSTESSES ############################

############ 1.1 OUTIL EVENT STUDY EMPLOI ############

from linearmodels.panel import PanelOLS
import pandas as pd
import numpy as np
import statsmodels.api as sm

def build_event_study_weighted(df, treat_strict_col, weight_col=None, k_pre=3, k_post=3):
    """
    Event-study emploi (ref = tau_-1), sans CEM requis.
    - df : panel brut contenant au moins id, RGI, y_emploi, treat_strict_col, (weight_col optionnel)
    - treat_strict_col : ex. 'D_limact_strict'
    - weight_col : ex. 'extri' (si None -> poids = 1)
    """
    d = df.copy()

    # 1) première vague de traitement
    ft = (d.loc[d[treat_strict_col] == 1, ["id","RGI"]]
            .groupby("id")["RGI"].min())
    d["first_t"] = d["id"].map(ft)

    # 2) IDs à garder : jamais-traités OU traités avec ≥1 obs avant & ≥1 après
    def _eligible(g):
        fti = g["first_t"].iloc[0]
        if pd.isna(fti):
            return True
        return g["RGI"].lt(fti).any() and g["RGI"].ge(fti).any()

    keep_ids = d.groupby("id").apply(_eligible)
    keep_ids = keep_ids[keep_ids].index
    d = d[d["id"].isin(keep_ids)].copy()

    # 3) tau + dummies (ref = tau_-1)
    d["tau"] = d["RGI"] - d["first_t"]
    d["tau_capped"] = d["tau"].clip(-k_pre, k_post)
    wanted = list(range(-k_pre, 0)) + list(range(0, k_post+1))
    if -1 in wanted:
        wanted.remove(-1)
    for k in wanted:
        d[f"tau_{k}"] = (d["tau_capped"] == k).astype(int)

    # 4) tendance spécifique aux traités (optionnelle)
    t_center = d["RGI"] - d["RGI"].mean()
    d["treated_trend"] = np.where(d["first_t"].notna(), t_center, 0)

    # 5) poids
    if weight_col and (weight_col in d.columns):
        d["w_final"] = d[weight_col]
    else:
        d["w_final"] = 1.0

    # 6) purge + index panel
    cols = ["id","RGI","y_emploi","w_final","treated_trend"] + [f"tau_{k}" for k in wanted]
    d = d[cols].dropna()
    d = d[d["w_final"] > 0]
    d = d.set_index(["id","RGI"]).sort_index()

    X = d[[c for c in d.columns if c.startswith("tau_")] + ["treated_trend"]]
    leads = [c for c in X.columns if c.startswith("tau_-")]
    return d, X, leads

from linearmodels.panel import PanelOLS
import numpy as np

# 1) Fonction pour filtrer les colonnes tau_* vides
def prune_tau_columns(es, X):
    tau_cols = [c for c in X.columns if c.startswith("tau_")]
    keep = []
    for c in tau_cols:
        if es[c].sum() > 0:   # au moins une occurrence
            keep.append(c)
    # Garder treated_trend si présent
    others = [c for c in X.columns if not c.startswith("tau_")]
    X_pruned = X[keep + others]
    return X_pruned, [c for c in keep if c.startswith("tau_-")]  # leads pr le Wald

# 2) Exemple: resserrer la fenêtre pour coller à tes données
# (vu tes totaux, k_pre=3 ok, k_post=1 est plus sûr)
es_L, X_L, _ = build_event_study_weighted(
    emp_base, treat_strict_col="D_limact_strict", weight_col="extri",
    k_pre=3, k_post=1
)

# 3) Élague les colonnes τ_* vides
X_Lp, leads_L = prune_tau_columns(es_L, X_L)

print("Colonnes retenues:", X_Lp.columns.tolist())
print("Somme dummies conservées:\n", es_L[X_Lp.columns].filter(like="tau_").sum().astype(int))

# 4) Estimation (droits: FE individu + temps + poids)
try:
    mod_L = PanelOLS(
        dependent=es_L["y_emploi"],
        exog=X_Lp,
        entity_effects=True, time_effects=True,
        weights=es_L["w_final"],
        drop_absorbed=True
    )
    res_L = mod_L.fit(cov_type="clustered", cluster_entity=True)
except ValueError:
    # Dernier recours si colinéarités résiduelles
    mod_L = PanelOLS(
        dependent=es_L["y_emploi"],
        exog=X_Lp,
        entity_effects=True, time_effects=True,
        weights=es_L["w_final"],
        drop_absorbed=True,
        check_rank=False
    )
    res_L = mod_L.fit(cov_type="clustered", cluster_entity=True)

print(res_L.summary)

# Construire l'event-study sans estimer
es_L, X_L, leads_L = build_event_study_weighted(
    emp_base, treat_strict_col="D_limact_strict", weight_col="extri",
    k_pre=3, k_post=3
)

print("Taille es_L :", es_L.shape)
print("IDs uniques :", es_L.index.get_level_values(0).nunique())
print("Leads (pré) :", leads_L)
print("Somme dummies tau_* :\n", X_L.filter(like="tau_").sum())

# Répartition par tau et traité/témoin (optionnel)
tt = es_L.reset_index()
tau_cols = [c for c in X_L.columns if c.startswith("tau_")]
long = tt.melt(id_vars=["id","RGI"], value_vars=tau_cols, var_name="tau", value_name="one")
print(long[long["one"]==1].groupby("tau").size())

# Note méthodo : l'event study salaire est limité par la structure du panel
# (poids de salaire disponible seulement aux vagues 1 et 6 de RGI).

# ---------- 1.2 Fonctions utilitaires SALAIRES ----------

#Wild cluster bootstrap (Rademacher)
# ---------- Prépare le modèle Δ ln(salaire) ----------
def make_delta_data(df, did_col):
    # garder uniquement id observés aux 2 vagues
    g = df.groupby("id")["RGI"].nunique()
    keep = g[g==2].index
    d = df[df["id"].isin(keep)][["id","RGI","ln_salaire",did_col,"w_final"]].copy()

    # pivots 1 et 6
    w1 = d[d["RGI"]==1].set_index("id")
    w6 = d[d["RGI"]==6].set_index("id")

    out = pd.DataFrame(index=keep)
    out["dlnw"]  = w6["ln_salaire"] - w1["ln_salaire"]
    # did_it est 0 à t=1 et 1 à t=6 si traité → on prend la valeur à t=6
    out["did"]   = w6[did_col]
    out["w"]     = w6["w_final"]      # poids au temps 6 (possible: moyenne (w1+w6)/2)
    out = out.dropna()
    out = out[out["w"]>0]
    return out.reset_index()

def fit_delta(d):
    X = sm.add_constant(d[["did"]])
    mod = sm.WLS(d["dlnw"], X, weights=d["w"]).fit(cov_type="HC1")  # point estimé
    return mod

#PAS BESOIN de préfnction POUR test hétérogénéité

##############################################################################################################

############# lancement des codes de Vérification des hypothèses d’identification : dynamiques emploi et robustesses salaire #############

###############################################################################################################

#EMPLOI (event study)

# Event study emploi — version corrigée et robuste
from linearmodels.panel import PanelOLS
import numpy as np
from scipy.stats import chi2

# ---------- 1) Wald global sur les leads (pré-tendance = 0) ----------
def wald_pretendance(res, lead_names):
    beta, V = res.params, res.cov
    lead_names = [n for n in lead_names if n in beta.index]
    if not lead_names:
        return {"stat": np.nan, "df": 0, "pvalue": np.nan}
    A = np.zeros((len(lead_names), len(beta)))
    for r, n in enumerate(lead_names):
        A[r, beta.index.get_loc(n)] = 1.0
    s = A @ beta.values
    AVAT = A @ V.values @ A.T
    # protection numérique
    try:
        inv = np.linalg.inv(AVAT)
    except np.linalg.LinAlgError:
        return {"stat": np.nan, "df": len(lead_names), "pvalue": np.nan}
    stat = float(s.T @ inv @ s)
    df = len(lead_names)
    p = 1 - chi2.cdf(stat, df)
    return {"stat": stat, "df": df, "pvalue": p}

# ---------- Helper: estimation event-study pour un traitement donné ----------
def run_event_study(df_panel_emp, treat_col, k_pre=3, k_post=3, show_coefs=True):
    # build_event_study doit être défini (tu as déjà la fonction)
    es, X, leads = build_event_study(df_panel_emp, treat_strict_col=treat_col, k_pre=k_pre, k_post=k_post)

    # vérifications rapides
    if es.shape[0] == 0:
        raise ValueError("Aucune observation disponible dans es (après filtrage).")
    if not X.index.equals(es.index):
        raise ValueError("Index mismatch entre es et X : vérifie build_event_study.")
    if "y_emploi" not in es.columns:
        raise ValueError("y_emploi absent de es.")

    # PanelOLS exige des poids en 2D (DataFrame) pour lever l'ambiguïté
    if "w_final" not in es.columns:
        raise ValueError("La colonne 'w_final' est requise dans es pour pondérer.")
    weights_df = es[["w_final"]]

    # s'assurer que exog n'a pas de nom ambigü et est de type float
    exog = X.astype(float)

    # Estimation TWFE (FE individu + FE période)
    mod = PanelOLS(es["y_emploi"], exog,
                   entity_effects=True, time_effects=True,
                   weights=weights_df,
                   drop_absorbed=True)
    res = mod.fit(cov_type="clustered", cluster_entity=True)

    # Affichage résumé et test de pré-tendance
    print(f"\n=== EVENT STUDY EMPLOI — {treat_col} (k_pre={k_pre}, k_post={k_post}) ===")
    print(res.summary)

    wald = wald_pretendance(res, leads)
    print(f"Wald pré-tendance ({treat_col}): {wald}")

    if show_coefs:
        coef_df = res.params.filter(like="tau_").to_frame("beta")
        # std_errors may be in res.std_errors or res.std_errors (linearmodels)
        try:
            se = res.std_errors.filter(like="tau_")
        except Exception:
            se = res.std_errors.filter(like="tau_")
        coef_df = coef_df.join(se.to_frame("se"))
        coef_df["t"] = coef_df["beta"] / coef_df["se"]
        # p-values: res.pvalues exists
        try:
            pvals = res.pvalues.filter(like="tau_")
            coef_df["p"] = pvals
        except Exception:
            coef_df["p"] = np.nan
        print("\nCoefficients (fenêtres relatives):")
        print(coef_df)

    return res, es, X, leads

# ---------- Execution pour LIMACT strict et ADMHAND strict ----------
# LIMACT strict
res_L, es_L, X_L, leads_L = run_event_study(df_panel_emp, "D_limact_strict", k_pre=3, k_post=3)

# ADMHAND strict
res_A, es_A, X_A, leads_A = run_event_study(df_panel_emp, "D_admhand_strict", k_pre=3, k_post=3)

print(df_panel_emp["D_limact_strict"].value_counts(dropna=False))
print(df_panel_emp.groupby("id")["D_limact_strict"].sum().value_counts().head())

es_tmp, X_tmp, leads_tmp = build_event_study(df_panel_emp, "D_limact_strict", k_pre=3, k_post=3)
print(es_tmp.shape)
print(es_tmp.head())

check = df_panel_emp.groupby("id").apply(lambda g: (g["RGI"].lt(g["D_limact_strict"].idxmax())).any() and (g["RGI"].ge(g["D_limact_strict"].idxmax())).any())
print(check.value_counts())

#Salaire

# ---------- Wild cluster bootstrap (Rademacher) ----------
def wild_cluster_bootstrap_delta(d, B=999, random_state=42):
    rng = np.random.default_rng(random_state)
    base = fit_delta(d)
    X = sm.add_constant(d[["did"]]).values
    y_hat = base.fittedvalues.values
    resid = (d["dlnw"] - y_hat)

    betas = np.empty(B)
    ids = d["id"].values
    for b in range(B):
        # tirage Rademacher au niveau cluster (id) : +1 ou -1
        signs = pd.Series(rng.choice([-1,1], size=len(d)), index=d.index)
        # imposer même signe par id
        signs = signs.groupby(ids).transform("first")

        y_star = y_hat + resid.values * signs.values
        mod_b  = sm.WLS(y_star, X, weights=d["w"]).fit()
        betas[b] = mod_b.params[1]  # coefficient de 'did'

    beta_hat = base.params["did"]
    # p-value bilatérale bootstrap
    p_boot = (np.sum(np.abs(betas - betas.mean()) >= np.abs(beta_hat - betas.mean())) + 1) / (B + 1)
    return {"beta": beta_hat, "se_HC1": base.bse["did"], "p_asym": base.pvalues["did"], "p_wild": p_boot}

# ========== Lancer pour LIMACT puis ADMHAND ==========
d_lim = make_delta_data(df_panel_sal, "did_it_lim")
d_adm = make_delta_data(df_panel_sal, "did_it_adm")

res_boot_lim = wild_cluster_bootstrap_delta(d_lim, B=999)
res_boot_adm = wild_cluster_bootstrap_delta(d_adm, B=999)

print("Wild cluster bootstrap (Δln salaire) – LIMACT:", res_boot_lim)
print("Wild cluster bootstrap (Δln salaire) – ADMHAND:", res_boot_adm)

# ---------- Construction Δ-log salaire propre ----------
def make_delta_data(df, did_col):
    # garder uniquement vagues 1 et 6
    sub = df[df["RGI"].isin([1, 6])].copy()

    # moyenne pondérée par individu-vague
    agg = sub.groupby(["id", "RGI"]).apply(
        lambda g: pd.Series({
            "ln_salaire": np.average(g["ln_salaire"], weights=g["w_final"]),
            did_col: g[did_col].max(),   # 1 si traité
            "w": g["w_final"].sum()
        })
    ).reset_index()

    # séparer v1 et v6
    w1 = agg[agg["RGI"] == 1].set_index("id")
    w6 = agg[agg["RGI"] == 6].set_index("id")

    # individus présents aux 2 vagues
    common = w1.index.intersection(w6.index)

    out = pd.DataFrame(index=common)
    out["dlnw"] = w6.loc[common, "ln_salaire"] - w1.loc[common, "ln_salaire"]
    out["did"]  = w6.loc[common, did_col]   # valeur du traitement à t=6
    out["w"]    = (w1.loc[common, "w"] + w6.loc[common, "w"]) / 2
    out = out.reset_index()

    return out

# ---------- Wild cluster bootstrap (Rademacher) ----------
def wild_cluster_bootstrap_delta(d, B=999, random_state=42):
    rng = np.random.default_rng(random_state)
    base = fit_delta(d)
    X = sm.add_constant(d[["did"]]).values
    y_hat = base.fittedvalues.values
    resid = (d["dlnw"] - y_hat)

    betas = np.empty(B)
    ids = d["id"].values
    for b in range(B):
        # tirage Rademacher par individu
        signs = pd.Series(rng.choice([-1, 1], size=len(d)), index=d.index)
        signs = signs.groupby(ids).transform("first")

        y_star = y_hat + resid.values * signs.values
        mod_b  = sm.WLS(y_star, X, weights=d["w"]).fit()
        betas[b] = mod_b.params[1]  # coeff did

    beta_hat = base.params["did"]
    p_boot = (np.sum(np.abs(betas - betas.mean()) >= np.abs(beta_hat - betas.mean())) + 1) / (B + 1)
    return {"beta": beta_hat, "se_HC1": base.bse["did"], "p_asym": base.pvalues["did"], "p_wild": p_boot}

# ========== Lancer pour LIMACT puis ADMHAND ==========
d_lim = make_delta_data(df_panel_sal, "did_it_lim")
d_adm = make_delta_data(df_panel_sal, "did_it_adm")

res_boot_lim = wild_cluster_bootstrap_delta(d_lim, B=999)
res_boot_adm = wild_cluster_bootstrap_delta(d_adm, B=999)

print("Wild cluster bootstrap (Δln salaire) – LIMACT:", res_boot_lim)
print("Wild cluster bootstrap (Δln salaire) – ADMHAND:", res_boot_adm)

#Hétérogénéités (sous-groupes)
def delta_by_group(df, did_col, group_col):
    out = []
    for g, sub in df.groupby(group_col):
        dd = make_delta_data(sub, did_col)
        if dd.shape[0] < 200:  # seuil simple
            continue
        m = fit_delta(dd)
        out.append([group_col, g, m.params["did"], m.bse["did"], m.pvalues["did"], dd.shape[0]])
    return pd.DataFrame(out, columns=["var","group","beta","se","p","N"])

# Exemples de coupes
tab_sexe_lim = delta_by_group(df_panel_sal, "did_it_lim", "Femme")
tab_dip_lim  = delta_by_group(df_panel_sal, "did_it_lim", "DIP_3")
tab_age_lim  = delta_by_group(df_panel_sal, "did_it_lim", "AGE_BIN_10")
tab_part_lim = delta_by_group(df_panel_sal, "did_it_lim", "Partiel")

print(tab_sexe_lim)
print(tab_dip_lim.head())
