"""Charts for the PCF model. Reads results.json; writes 2 PNGs."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

r = json.load(open("results.json"))
scen = list(r["monte_carlo"].keys())
labels = [s.split("_", 1)[1].replace("_", " ") for s in scen]

# Fig 1: MC bands + anchors
fig, ax = plt.subplots(figsize=(9, 5))
for i, s in enumerate(scen):
    mc = r["monte_carlo"][s]
    ax.errorbar(i, mc["P50"], yerr=[[mc["P50"]-mc["P5"]], [mc["P95"]-mc["P50"]]],
                fmt="o", capsize=6, lw=2, ms=8)
    ax.annotate(f'{mc["P50"]}', (i, mc["P50"]), textcoords="offset points",
                xytext=(10, 0), fontsize=9)
for name, v, c in [("EGA report (gas, UAE)", r["anchors"]["EGA_gas_UAE_report"], "tab:red"),
                   ("Alba EPD (gas, BH)", r["anchors"]["Alba_EPD_Bahrain"], "tab:orange"),
                   ("Inalum EPD (hydro, ID)", r["anchors"]["Inalum_EPD_press_sum"], "tab:green")]:
    ax.axhline(v, ls="--", lw=1, color=c); ax.annotate(name, (5.45, v), fontsize=8, color=c)
ax.set_xticks(range(len(scen))); ax.set_xticklabels(labels, rotation=20, ha="right")
ax.set_ylabel("t CO2e / t ingot (cradle-to-gate, P5–P50–P95)")
ax.set_title("Primary aluminium PCF by grid scenario — 10k-draw Monte Carlo\n"
             "(100% secondary data; illustrative archetypes — NOT an EPD)")
fig.tight_layout(); fig.savefig("fig1_scenarios.png", dpi=150)

# Fig 2: allocation experiment at 30% pre-consumer scrap
fig, ax = plt.subplots(figsize=(9, 5))
methods = ["waste", "coproduct_50", "coproduct_100"]
mlab = ["PCR §4.6.2: scrap = waste\n(burden-free)", "§4.6.1 co-product\n(50% of primary burden)",
        "§4.6.1 co-product\n(100% of primary burden)"]
w = 0.25
for j, m in enumerate(methods):
    ys = [next(a["gwp_t"] for a in r["allocation_experiment"]
               if a["scenario"] == s and a["method"] == m and a["scrap_share"] == 0.30)
          for s in scen]
    ax.bar([i + (j-1)*w for i in range(len(scen))], ys, width=w, label=mlab[j])
ax.set_xticks(range(len(scen))); ax.set_xticklabels(labels, rotation=20, ha="right")
ax.set_ylabel("t CO2e / t ingot at 30% pre-consumer scrap")
ax.set_title("Same metal, same rulebook, two permitted ways of counting recycled scrap\n"
             "Within any single producer, the choice moves the reported figure by up to 41%")
ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig("fig2_allocation.png", dpi=150)
print("charts written")