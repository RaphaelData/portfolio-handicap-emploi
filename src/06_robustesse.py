#############################################################################################################

##################################   TEST DE ROBUSTESSE    ##############################################3###

##########################################################################################################3##

# ========= Util =========
from linearmodels.panel import PanelOLS
import statsmodels.api as sm
import pandas as pd

def wald_pretrend(res, names):
    # réutilise ta version si déjà définie
    import numpy as np
    from scipy.stats import chi2
    beta, V = res.params, res.cov
    names = [n for n in names if n in beta.index]
    if not names: return {"stat": float("nan"), "df": 0, "pvalue": float("nan")}
    A = pd.DataFrame(0.0, index=names, columns=beta.index)
    for n in names: A.loc[n, n] = 1.0 if n in beta.index else 0.0
    s = A.values @ beta.values
    AVAT = A.values @ V.values @ A.values.T
    stat = float(s.T @ np.linalg.inv(AVAT) @ s)
    df = len(names); p = 1 - chi2.cdf(stat, df)
    return {"stat": stat, "df": df, "pvalue": p}

def pick_extri(df):
    return "extri" if "extri" in df.columns else "EXTRI"

#1) Robustesse échantillon : exclure les temps partiels

# 2Robustesse fenêtre : [-2, +2] au lieu de [-3, +3]

# ----- ADMHAND strict -----
w_emp = pick_extri(es_emp_A)
keep_A = [c for c in ["tau_-2","tau_0","tau_1","tau_2"] if c in es_emp_A and es_emp_A[c].sum()>0]
tA = pd.Series(es_emp_A.index.get_level_values("RGI").astype(float), index=es_emp_A.index)

X_A_short = es_emp_A[keep_A].copy()
X_A_short["treated_trend"] = es_emp_A["first_t"].notna().astype(int) * (tA - tA.mean())

mod_A_short = PanelOLS(es_emp_A["y_emploi"], X_A_short,
                       entity_effects=True, time_effects=True,
                       weights=es_emp_A[w_emp], drop_absorbed=True)
res_A_short = mod_A_short.fit(cov_type="clustered", cluster_entity=True)
print("\n=== EVENT STUDY EMPLOI – ADMHAND strict (fenêtre [-2,+2]) ===")
print(res_A_short.summary)
print("Pré-tendance:", wald_pretrend(res_A_short, [c for c in keep_A if c.startswith("tau_-")]))

# ----- LIMACT strict -----
w_emp = pick_extri(es_emp_L)
keep_L = [c for c in ["tau_-2","tau_0","tau_1","tau_2"] if c in es_emp_L and es_emp_L[c].sum()>0]
tL = pd.Series(es_emp_L.index.get_level_values("RGI").astype(float), index=es_emp_L.index)

X_L_short = es_emp_L[keep_L].copy()
X_L_short["treated_trend"] = es_emp_L["first_t"].notna().astype(int) * (tL - tL.mean())

mod_L_short = PanelOLS(es_emp_L["y_emploi"], X_L_short,
                       entity_effects=True, time_effects=True,
                       weights=es_emp_L[w_emp], drop_absorbed=True)
res_L_short = mod_L_short.fit(cov_type="clustered", cluster_entity=True)
print("\n=== EVENT STUDY EMPLOI – LIMACT strict (fenêtre [-2,+2]) ===")
print(res_L_short.summary)
print("Pré-tendance:", wald_pretrend(res_L_short, [c for c in keep_L if c.startswith("tau_-")]))
