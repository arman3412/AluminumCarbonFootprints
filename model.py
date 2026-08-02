"""
Primary aluminium cradle-to-gate PCF model — matrix formulation + Monte Carlo
+ allocation experiment + CBAM financial layer.

Every numeric input is loaded from model_inputs.csv by
register row ID (R01..R32). 100% secondary data; illustrative archetypes.

Matrix formulation: g = B @ inv(A) @ f
 Foreground processes (columns of A) per PCR 2022:08 process tree:
   0 bauxite+alumina supply  (t alumina-equivalent bundle per t Al, aggregated)
   1 alumina transport
   2 electricity supply      (MWh)
   3 electrolysis(+anodes)   (t liquid Al)
   4 casthouse               (t ingot)  <- demand f
   5 pre-consumer scrap pool (t scrap)  <- allocation toggle lives here
 Background burdens are aggregated into B (kgCO2e per unit process output),
 sourced from EGA stage factors (R08-R12) and scenario grid factors (R02-R07).
 The scrap loop makes inv(A) non-trivial under the co-product interpretation.
"""
import csv, json, math
import numpy as np

rng = np.random.default_rng(42)
N = 10_000

#  register 
def load_register(path="model_inputs.csv"):
    reg = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            reg[row["id"]] = row
    return reg

REG = load_register()

def val(rid):
    v = REG[rid]["value"]
    if "|" in v: return [float(x) for x in v.split("|")]
    return float(v)

def draws(rid, n=N):
    # Sample n draws per the register's distribution; median preserved
    r = REG[rid]
    m = float(r["value"])
    if r["dist"] == "none" or not r["p_low"]:
        return np.full(n, m)
    lo, hi = float(r["p_low"]), float(r["p_high"])
    if r["dist"] == "uniform":
        return rng.uniform(lo, hi, n)
    # lognormal with median m; sigma set so [lo,hi] ~ central 90% band
    sigma = (math.log(hi) - math.log(lo)) / (2 * 1.645)
    return rng.lognormal(math.log(m), sigma, n)

SCEN = {  # scenario -> grid register row
    "S1_Quebec_hydro":  "R02", "S2_Norway_hydro": "R03", "S3_Iceland_hydro_geo": "R04",
    "S4_EU_mix": "R05", "S5_Gulf_gas_captive": "R06", "S6_Shandong_coal_captive": "R07",
}

# ---------- deterministic matrix model ----------
def build_A_B(grid_gpkwh, e_mwh, scrap_share=0.0, method="waste",
              coprod_frac=0.5, prim_burden=None):
    """A: technosphere (6x6), B: biosphere (1x6). Units per docstring.
    method: 'waste' (PCR 4.6.2 -> scrap burden-free) or
            'coproduct' (PCR 4.6.1 -> scrap carries coprod_frac of primary burden).
    """
    s = scrap_share
    A = np.eye(6)
    # electrolysis consumes alumina bundle, transport, electricity
    A[0, 3] = -1.0            # alumina bundle per t liquid Al (aggregated)
    A[1, 3] = -1.0            # transport service per t
    A[2, 3] = -e_mwh          # MWh per t liquid Al                     [R01]
    # casthouse consumes (1-s) liquid Al + s scrap per t ingot
    A[3, 4] = -(1.0 - s)
    A[5, 4] = -s
    # scrap pool "produces" scrap; burden set via B below
    B = np.zeros((1, 6))
    B[0, 0] = float(REG["R08"]["value"])            # bauxite+alumina    [R08]
    B[0, 1] = float(REG["R09"]["value"])            # alumina transport  [R09]
    B[0, 2] = grid_gpkwh                            # kg/MWh == g/kWh    [R02-R07]
    B[0, 3] = float(REG["R10"]["value"])            # non-electric electrolysis [R10]
    B[0, 4] = float(REG["R11"]["value"])            # casting (+remelt proxy R30) [R11]
    if method == "coproduct":
        # scrap carries coprod_frac x primary-route burden               [R32]
        B[0, 5] = coprod_frac * (prim_burden if prim_burden else 0.0)
    else:
        B[0, 5] = 0.0                               # waste interpretation: burden-free
    return A, B

def gwp(grid_gpkwh, e_mwh, **kw):
    A, B = build_A_B(grid_gpkwh, e_mwh, **kw)
    f = np.zeros(6); f[4] = 1.0                     # demand: 1 t ingot at casthouse gate
    return float(B @ np.linalg.inv(A) @ f)

# primary-route burden for the co-product toggle = same-scenario primary ingot GWP
def primary_gwp(grid, e): return gwp(grid, e, scrap_share=0.0)

# deterministic scenario results + anchors
det = {}
for name, rid in SCEN.items():
    g = val(rid); e = val("R01")
    total = gwp(g, e)
    det[name] = {
        "grid_gpkwh": g, "gwp_t": round(total/1000, 2),
        "electricity_share": round(e*g/total, 3),
        "cbam_direct_t": None,  # filled below
    }

# CBAM direct emissions per scenario. VERIFIED against Commission guidance for
# installation operators outside the EU [R31]: electricity emissions count as
# INDIRECT "irrespective of whether this electricity was produced within the
# installation or imported from outside". Aluminium is charged on direct only.
# => captive power is NOT charged. Direct = PFC + anode CO2 only [R12], for every
# scenario. (Earlier build wrongly added captive combustion; corrected 2026-07-31.)
for name in det:
    det[name]["cbam_direct_t"] = round(float(REG["R12"]["value"])/1000, 3)

# validation anchors
anchors = {
    "EGA_gas_UAE_report": val("R13")/1000, "Alba_EPD_Bahrain": val("R14")/1000,
    "Inalum_EPD_press_sum": (val("R16")+val("R17"))/1000,
    "model_S5_Gulf_gas": det["S5_Gulf_gas_captive"]["gwp_t"],
}

# Monte Carlo (within-scenario parameter uncertainty)
mc_results, spearman = {}, {}
for name, grid_rid in SCEN.items():
    X = {"R01": draws("R01"), grid_rid: draws(grid_rid),
         "R08": draws("R08"), "R09": draws("R09"),
         "R10": draws("R10"), "R11": draws("R11")}
    tot = (X["R08"] + X["R09"] + X["R01"]*X[grid_rid] + X["R10"] + X["R11"]) / 1000.0
    # (vectorised equivalent of the matrix model at scrap_share=0 — verified below)
    mc_results[name] = {"P5": round(float(np.percentile(tot, 5)), 2),
                        "P50": round(float(np.percentile(tot, 50)), 2),
                        "P95": round(float(np.percentile(tot, 95)), 2)}
    # Spearman rank contribution to variance
    def srank(a): return np.argsort(np.argsort(a))
    ranks_y = srank(tot); contrib = {}
    for rid, x in X.items():
        rho = np.corrcoef(srank(x), ranks_y)[0, 1]
        contrib[rid] = rho**2
    ssum = sum(contrib.values())
    spearman[name] = {rid: round(c/ssum, 3) for rid, c in contrib.items()}

# Verify the vectorised shortcut still agrees with the matrix model. 5% tolerance:
# the MC median sits slightly above the deterministic value because summing
# right-skewed (lognormal) draws shifts the median up. If the scrap loop is ever
# made cyclic, this shortcut stops being equivalent and must call gwp() directly.
for name, rid in SCEN.items():
    assert abs(mc_results[name]["P50"] - det[name]["gwp_t"]) / det[name]["gwp_t"] < 0.05

# allocation experiment 
# For each scenario x scrap share x method, compute ingot GWP.
alloc = []
for name, rid in SCEN.items():
    g, e = val(rid), val("R01")
    pb = primary_gwp(g, e)
    for s in val("R29"):
        for method, cf in [("waste", 0.0), ("coproduct_50", 0.5), ("coproduct_100", 1.0)]:
            m = "waste" if method == "waste" else "coproduct"
            t = gwp(g, e, scrap_share=s, method=m, coprod_frac=cf, prim_burden=pb)
            alloc.append({"scenario": name, "scrap_share": s, "method": method,
                          "gwp_t": round(t/1000, 2)})

# financial layer (produces Finding 3)
fin = {}
bench, eua = val("R18"), val("R19")
for name in det:
    d = det[name]["cbam_direct_t"]
    net = max(d - bench, 0.0)
    fin[name] = {"cbam_direct_t": d,
                 "net_exposure_t": round(net, 3),
                 "cbam_cost_eur_t": round(net * eua, 1)}
# value of uncertainty band (P5-P95 spread x EUA) — basis risk on total footprint
for name in det:
    band = mc_results[name]["P95"] - mc_results[name]["P5"]
    fin[name]["footprint_band_t"] = round(band, 2)
    fin[name]["band_value_eur_t_if_priced"] = round(band * eua, 1)

out = {"deterministic": det, "anchors": anchors, "monte_carlo": mc_results,
       "spearman_variance_shares": spearman, "allocation_experiment": alloc,
       "financial": fin, "register_rows_used": sorted({r for r in REG})}
print(json.dumps(out, indent=1))
with open("results.json", "w") as fh: json.dump(out, fh, indent=1)