#!/usr/bin/env python3
"""
Gera dois painéis de publicação (300 DPI) com fontes ampliadas para leitura nítida em LaTeX:
  1. panel_1pn_vs_25pn_1000x1000.(png|pdf): Bacias 1000x1000, Wada, Expoente alpha e OTOC
  2. panel_bell_qfi_ablation.(png|pdf): Bell-CHSH, QFI e Ablação Relativística
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.ticker import ScalarFormatter, NullFormatter

plt.rcParams.update({
    "font.size": 15.0,
    "axes.labelsize": 16.5,
    "xtick.labelsize": 14.0,
    "ytick.labelsize": 14.0,
    "legend.fontsize": 12.2,
    "axes.linewidth": 1.3,
    "font.family": "serif"
})

BASE_DIR     = "RQI_Circumbinary_1PN_vs_25PN_1000x1000"
CSV_1PN      = os.path.join(BASE_DIR, "01_grid_basins", "basin_grid_1pn_1000x1000.csv")
CSV_25PN     = os.path.join(BASE_DIR, "01_grid_basins", "basin_grid_25pn_1000x1000.csv")
DIAG_FILE    = os.path.join(BASE_DIR, "01_grid_basins", "comparative_1pn_vs_25pn_diagnostics.txt")
SCALING_FILE = os.path.join(BASE_DIR, "01_grid_basins", "uncertainty_scaling_1pn_vs_25pn.csv")
ABL_FULL_CSV = os.path.join(BASE_DIR, "03_relativistic_ablation", "grid_ablation_full_25pn_400x400.csv")
ABL_NOTD_CSV = os.path.join(BASE_DIR, "03_relativistic_ablation", "grid_ablation_no_tdil_25pn_400x400.csv")
ABL_SUM_CSV  = os.path.join(BASE_DIR, "03_relativistic_ablation", "ablation_summary_table.csv")
SWEEP_FILE   = os.path.join(BASE_DIR, "04_parameter_sweeps", "plasma_decoherence_sweep_1pn_vs_25pn.csv")

FIG1_PNG     = os.path.join(BASE_DIR, "05_figures", "panel_1pn_vs_25pn_1000x1000.png")
FIG1_PDF     = os.path.join(BASE_DIR, "05_figures", "panel_1pn_vs_25pn_1000x1000.pdf")
FIG2_PNG     = os.path.join(BASE_DIR, "05_figures", "panel_bell_qfi_ablation.png")
FIG2_PDF     = os.path.join(BASE_DIR, "05_figures", "panel_bell_qfi_ablation.pdf")

diag = {}
with open(DIAG_FILE, "r") as f:
    for raw_line in f:
        line = raw_line.strip()
        if not line or line.startswith("=") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        try:
            diag[k.strip()] = float(v.strip())
        except ValueError:
            continue

df1  = pd.read_csv(CSV_1PN).sort_values(["ix", "iz"])
df25 = pd.read_csv(CSV_25PN).sort_values(["ix", "iz"])

r0_vals = np.sort(df25["r0"].unique())
z0_vals = np.sort(df25["z0"].unique())
nx, nz  = len(r0_vals), len(z0_vals)

out_1pn   = df1["outcome"].values.reshape(nx, nz).T
out_25pn  = df25["outcome"].values.reshape(nx, nz).T
q_25pn    = df25["q_regime"].values.reshape(nx, nz).T
en_1pn    = df1["E_N_final"].values.reshape(nx, nz).T
en_25pn   = df25["E_N_final"].values.reshape(nx, nz).T
delta_en  = en_25pn - en_1pn
otoc_25pn = df25["C_OTOC_final"].values.reshape(nx, nz).T
chsh_25pn = df25["S_CHSH_final"].values.reshape(nx, nz).T
qfi_25pn  = df25["QFI_rr"].values.reshape(nx, nz).T

# ==============================================================================
# PAINEL 1: Bacias 1000x1000, Wada, Expoente alpha e OTOC (3x3)
# ==============================================================================
fig1, axes = plt.subplots(3, 3, figsize=(20.5, 15.8), constrained_layout=True)
cmap_orb = ListedColormap(["#1b1f3b", "#d62828", "#2a9d8f", "#f4a261"])

ax = axes[0, 0]
im0 = ax.pcolormesh(r0_vals, z0_vals, out_1pn, cmap=cmap_orb, vmin=0.5, vmax=4.5, shading="auto", rasterized=True)
cbar0 = fig1.colorbar(im0, ax=ax, ticks=[1, 2, 3, 4], pad=0.02)
cbar0.ax.set_yticklabels([r"$m_1$", r"$m_2$", "CBD", "Jet"])
cbar0.ax.tick_params(labelsize=13.5)
ax.set_xlabel(r"Initial Radius $r_0 / r_g$")
ax.set_ylabel(r"Initial Height $z_0 / r_g$")
ax.text(0.04, 0.92, "(a) 1PN Conservative", transform=ax.transAxes, fontweight="bold", fontsize=15.0,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", alpha=0.90, edgecolor="none"))
ax.text(0.04, 0.05, rf"$W={diag['Orb1PN_W_Daza']:.2f},\ \alpha={diag['Orb1PN_alpha']:.2f}$",
        transform=ax.transAxes, fontsize=13.5, bbox=dict(boxstyle="round,pad=0.24", facecolor="white", alpha=0.90, edgecolor="none"))

ax = axes[0, 1]
im1 = ax.pcolormesh(r0_vals, z0_vals, out_25pn, cmap=cmap_orb, vmin=0.5, vmax=4.5, shading="auto", rasterized=True)
cbar1 = fig1.colorbar(im1, ax=ax, ticks=[1, 2, 3, 4], pad=0.02)
cbar1.ax.set_yticklabels([r"$m_1$", r"$m_2$", "CBD", "Jet"])
cbar1.ax.tick_params(labelsize=13.5)
ax.set_xlabel(r"Initial Radius $r_0 / r_g$")
ax.set_ylabel(r"Initial Height $z_0 / r_g$")
ax.text(0.04, 0.92, "(b) 2.5PN Inspiral", transform=ax.transAxes, fontweight="bold", fontsize=15.0,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", alpha=0.90, edgecolor="none"))
ax.text(0.04, 0.05, rf"$W={diag['Orb25PN_W_Daza']:.2f},\ \alpha={diag['Orb25PN_alpha']:.2f}$",
        transform=ax.transAxes, fontsize=13.5, bbox=dict(boxstyle="round,pad=0.24", facecolor="white", alpha=0.90, edgecolor="none"))

ax = axes[0, 2]
cmap_q = ListedColormap(["#3a0ca3", "#f72585", "#00b4d8", "#adb5bd"])
im2 = ax.pcolormesh(r0_vals, z0_vals, q_25pn, cmap=cmap_q, vmin=0.5, vmax=4.5, shading="auto", rasterized=True)
cbar2 = fig1.colorbar(im2, ax=ax, ticks=[1, 2, 3, 4], pad=0.02)
cbar2.ax.set_yticklabels(["Cap+Ent", "Cap+ESD", "Esc+Ent", "Esc+ESD"])
cbar2.ax.tick_params(labelsize=13.5)
ax.set_xlabel(r"Initial Radius $r_0 / r_g$")
ax.set_ylabel(r"Initial Height $z_0 / r_g$")
ax.text(0.04, 0.92, "(c) Quantum Basins (2.5PN)", transform=ax.transAxes, fontweight="bold", fontsize=15.0,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", alpha=0.90, edgecolor="none"))
ax.text(0.04, 0.05, rf"$W_Q={diag['Q25PN_W_Daza']:.2f},\ \alpha_Q={diag['Q25PN_alpha']:.2f}$",
        transform=ax.transAxes, fontsize=13.5, bbox=dict(boxstyle="round,pad=0.24", facecolor="white", alpha=0.90, edgecolor="none"))

ax = axes[1, 0]
vmax_d = max(0.25, float(np.nanpercentile(np.abs(delta_en), 99)))
norm_d = TwoSlopeNorm(vmin=-vmax_d, vcenter=0.0, vmax=vmax_d)
im3 = ax.pcolormesh(r0_vals, z0_vals, delta_en, cmap="RdBu_r", norm=norm_d, shading="auto", rasterized=True)
cbar3 = fig1.colorbar(im3, ax=ax, pad=0.02)
cbar3.set_label(r"$\Delta E_{\mathcal{N}} = E_{\mathcal{N}}^{(2.5\mathrm{PN})} - E_{\mathcal{N}}^{(1\mathrm{PN})}$", fontsize=15.0)
cbar3.ax.tick_params(labelsize=13.5)
ax.set_xlabel(r"Initial Radius $r_0 / r_g$")
ax.set_ylabel(r"Initial Height $z_0 / r_g$")
ax.text(0.04, 0.92, "(d)", transform=ax.transAxes, fontweight="bold", fontsize=16.0,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", alpha=0.90, edgecolor="none"))

ax = axes[1, 1]
im4 = ax.pcolormesh(r0_vals, z0_vals, en_25pn, cmap="magma", vmin=0.0, vmax=1.0, shading="auto", rasterized=True)
cbar4 = fig1.colorbar(im4, ax=ax, pad=0.02)
cbar4.set_label(r"Log. Negativity $E_{\mathcal{N}}^{(2.5\mathrm{PN})}(T_{\max})$", fontsize=15.0)
cbar4.ax.tick_params(labelsize=13.5)
ax.set_xlabel(r"Initial Radius $r_0 / r_g$")
ax.set_ylabel(r"Initial Height $z_0 / r_g$")
ax.text(0.04, 0.92, "(e)", transform=ax.transAxes, fontweight="bold", fontsize=16.0,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", alpha=0.90, edgecolor="none"))

ax = axes[1, 2]
im5 = ax.pcolormesh(r0_vals, z0_vals, otoc_25pn, cmap="inferno", vmin=0.0, vmax=2.0, shading="auto", rasterized=True)
cbar5 = fig1.colorbar(im5, ax=ax, pad=0.02)
cbar5.set_label(r"Quantum OTOC $C_{\mathrm{OTOC}}^{(2.5\mathrm{PN})}(T_{\max})$", fontsize=15.0)
cbar5.ax.tick_params(labelsize=13.5)
ax.set_xlabel(r"Initial Radius $r_0 / r_g$")
ax.set_ylabel(r"Initial Height $z_0 / r_g$")
ax.text(0.04, 0.92, "(f)", transform=ax.transAxes, fontweight="bold", fontsize=16.0,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", alpha=0.90, edgecolor="none"))

ax = axes[2, 0]
traj_specs = [
    ("grazing_plunge", "Grazing Plunge", "#d62828"),
    ("cbd_dense",      "Dense CBD",      "#2a9d8f"),
    ("wada_edge",      "Wada Edge",      "#7209b7")
]
for tag, label, color in traj_specs:
    s1  = pd.read_csv(os.path.join(BASE_DIR, "02_time_series", f"series_1pn_{tag}.csv"))
    s25 = pd.read_csv(os.path.join(BASE_DIR, "02_time_series", f"series_25pn_{tag}.csv"))
    ax.plot(s25["t"], s25["E_N"], color=color, linestyle="-", linewidth=2.2, label=f"{label} (2.5PN)")
    ax.plot(s1["t"],  s1["E_N"],  color=color, linestyle="--", linewidth=1.6, alpha=0.8)
ax.set_xlabel(r"Coordinate Time $t / t_g$")
ax.set_ylabel(r"Logarithmic Negativity $E_{\mathcal{N}}(t)$")
ax.set_ylim(-0.04, 1.06)
ax.grid(True, linestyle=":", alpha=0.5)
leg_g = ax.legend(loc="lower left", bbox_to_anchor=(0.02, 0.03), fontsize=12.0,
                  frameon=True, framealpha=0.92, edgecolor="#CCCCCC")
leg_g.set_zorder(10)
ax.text(0.04, 0.92, "(g)", transform=ax.transAxes, fontweight="bold", fontsize=16.0,
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", alpha=0.90, edgecolor="none"))

ax = axes[2, 1]
df_sc = pd.read_csv(SCALING_FILE).iloc[:4]
ax.loglog(df_sc["epsilon"], df_sc["f_eps_orb_1pn"],  "o--", color="#264653", linewidth=1.9, markersize=6,
          label=rf"Orb 1PN ($\alpha={diag['Orb1PN_alpha']:.3f}$)")
ax.loglog(df_sc["epsilon"], df_sc["f_eps_orb_25pn"], "o-",  color="#1b1f3b", linewidth=2.2, markersize=6,
          label=rf"Orb 2.5PN ($\alpha={diag['Orb25PN_alpha']:.3f}$)")
ax.loglog(df_sc["epsilon"], df_sc["f_eps_q_1pn"],    "s--", color="#00b4d8", linewidth=1.9, markersize=6,
          label=rf"Q 1PN ($\alpha_Q={diag['Q1PN_alpha']:.3f}$)")
ax.loglog(df_sc["epsilon"], df_sc["f_eps_q_25pn"],   "s-",  color="#7209b7", linewidth=2.2, markersize=6,
          label=rf"Q 2.5PN ($\alpha_Q={diag['Q25PN_alpha']:.3f}$)")
ax.set_xticks(df_sc["epsilon"].values)
ax.xaxis.set_major_formatter(ScalarFormatter())
ax.xaxis.set_minor_formatter(NullFormatter())
ax.tick_params(axis="both", which="both", labelsize=13.5)
ax.set_xlabel(r"Perturbation Scale $\epsilon / r_g$")
ax.set_ylabel(r"Uncertainty Fraction $f(\epsilon)$")
ax.grid(True, which="both", linestyle=":", alpha=0.5)
ax.legend(loc="lower right", fontsize=11.8, frameon=True, framealpha=0.92)
ax.text(0.04, 0.92, "(h)", transform=ax.transAxes, fontweight="bold", fontsize=16.0)

ax = axes[2, 2]
df_sw = pd.read_csv(SWEEP_FILE)
ax.plot(df_sw["gamma_phi0"], df_sw["W_q_1pn"],  "o--", color="#00b4d8", linewidth=2.0, markersize=6, label=r"$W_Q$ (1PN)")
ax.plot(df_sw["gamma_phi0"], df_sw["W_q_25pn"], "s-",  color="#7209b7", linewidth=2.2, markersize=6, label=r"$W_Q$ (2.5PN)")
ax.plot(df_sw["gamma_phi0"], df_sw["q_flip_frac"], "^:", color="#d62828", linewidth=2.1, markersize=6, label=r"$\Delta_Q$ (R-Tipping Flip)")
ax.set_xlabel(r"Plasma Dephasing $\gamma_{\phi,0}$")
ax.set_ylabel(r"Quantum Wada $W_Q$ / Flip Fraction")
ax.grid(True, linestyle=":", alpha=0.5)
ax.legend(loc="best", fontsize=12.0, frameon=True, framealpha=0.92)
ax.text(0.04, 0.92, "(i)", transform=ax.transAxes, fontweight="bold", fontsize=16.0)

fig1.savefig(FIG1_PNG, dpi=300, bbox_inches="tight")
fig1.savefig(FIG1_PDF, bbox_inches="tight")
plt.close(fig1)

# ==============================================================================
# PAINEL 2: Bell-CHSH, Informação de Fisher Quântica (QFI) e Ablação GR (2x3)
# ==============================================================================
fig2, axes2 = plt.subplots(2, 3, figsize=(20.0, 11.0), constrained_layout=True)

ax = axes2[0, 0]
im_b = ax.pcolormesh(r0_vals, z0_vals, chsh_25pn, cmap="viridis", vmin=1.0, vmax=2.83, shading="auto", rasterized=True)
ax.contour(r0_vals, z0_vals, chsh_25pn, levels=[2.0], colors=["white"], linewidths=1.4, linestyles="--")
cbar_b = fig2.colorbar(im_b, ax=ax, pad=0.02)
cbar_b.set_label(r"Bell-CHSH Parameter $S_{\mathrm{CHSH}}^{(2.5\mathrm{PN})}$", fontsize=15.0)
cbar_b.ax.tick_params(labelsize=13.5)
ax.set_xlabel(r"Initial Radius $r_0 / r_g$")
ax.set_ylabel(r"Initial Height $z_0 / r_g$")
ax.text(0.04, 0.92, "(a) Bell Non-Locality", transform=ax.transAxes, fontweight="bold", fontsize=15.0,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", alpha=0.90, edgecolor="none"))

ax = axes2[0, 1]
log_qfi = np.log10(1.0 + np.maximum(qfi_25pn, 0.0))
im_q = ax.pcolormesh(r0_vals, z0_vals, log_qfi, cmap="cividis", shading="auto", rasterized=True)
cbar_q = fig2.colorbar(im_q, ax=ax, pad=0.02)
cbar_q.set_label(r"Quantum Fisher Info $\log_{10}(1 + \mathcal{F}_Q)$", fontsize=15.0)
cbar_q.ax.tick_params(labelsize=13.5)
ax.set_xlabel(r"Initial Radius $r_0 / r_g$")
ax.set_ylabel(r"Initial Height $z_0 / r_g$")
ax.text(0.04, 0.92, "(b) Inspiral QFI Sensitivity", transform=ax.transAxes, fontweight="bold", fontsize=15.0,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", alpha=0.90, edgecolor="none"))

ax = axes2[0, 2]
df_af = pd.read_csv(ABL_FULL_CSV).sort_values(["ix", "iz"])
df_an = pd.read_csv(ABL_NOTD_CSV).sort_values(["ix", "iz"])
ra_vals = np.sort(df_af["r0"].unique())
za_vals = np.sort(df_af["z0"].unique())
nxa, nza = len(ra_vals), len(za_vals)
delta_redshift = (df_af["E_N_final"].values - df_an["E_N_final"].values).reshape(nxa, nza).T
vmax_r = max(0.15, float(np.nanpercentile(np.abs(delta_redshift), 99)))
norm_r = TwoSlopeNorm(vmin=-vmax_r, vcenter=0.0, vmax=vmax_r)
im_r = ax.pcolormesh(ra_vals, za_vals, delta_redshift, cmap="PuOr_r", norm=norm_r, shading="auto", rasterized=True)
cbar_r = fig2.colorbar(im_r, ax=ax, pad=0.02)
cbar_r.set_label(r"$\Delta E_{\mathcal{N}}^{\mathrm{GR}} = E_{\mathcal{N}}(\mathrm{GR}) - E_{\mathcal{N}}(d\tau_A/dt=1)$", fontsize=15.0)
cbar_r.ax.tick_params(labelsize=13.5)
ax.set_xlabel(r"Initial Radius $r_0 / r_g$")
ax.set_ylabel(r"Initial Height $z_0 / r_g$")
ax.text(0.04, 0.92, "(c) Redshift Shielding", transform=ax.transAxes, fontweight="bold", fontsize=15.0,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", alpha=0.90, edgecolor="none"))

ax = axes2[1, 0]
for tag, label, color in traj_specs:
    s25 = pd.read_csv(os.path.join(BASE_DIR, "02_time_series", f"series_25pn_{tag}.csv"))
    ax.plot(s25["t"], s25["S_CHSH"], color=color, linewidth=2.2, label=label)
ax.axhline(2.0, color="black", linestyle="--", linewidth=1.5, label=r"Classical Bound ($S_{\mathrm{CHSH}}=2$)")
ax.set_xlabel(r"Coordinate Time $t / t_g$")
ax.set_ylabel(r"Bell-CHSH Parameter $S_{\mathrm{CHSH}}(t)$")
ax.set_ylim(0.8, 2.95)
ax.grid(True, linestyle=":", alpha=0.5)
ax.legend(loc="lower left", fontsize=12.0, frameon=True, framealpha=0.92)
ax.text(0.04, 0.92, "(d)", transform=ax.transAxes, fontweight="bold", fontsize=16.0)

ax = axes2[1, 1]
df_abl = pd.read_csv(ABL_SUM_CSV)
x_idx = np.arange(len(df_abl))
w_bar = 0.26
ax.bar(x_idx - w_bar, df_abl["mean_EN"], width=w_bar, color="#3a0ca3", label=r"$\langle E_{\mathcal{N}} \rangle$")
ax.bar(x_idx,         df_abl["bell_viol_frac"], width=w_bar, color="#00b4d8", label=r"$P(S_{\mathrm{CHSH}}>2)$")
ax.bar(x_idx + w_bar, df_abl["W_Q"], width=w_bar, color="#f72585", label=r"$W_Q$ (Quantum Wada)")
ax.set_xticks(x_idx)
ax.set_xticklabels(["Full 2.5PN", "No Redshift", "Zero Spin", "Static 1PN"], rotation=14, fontsize=13.5)
ax.set_ylabel("Metric Value")
ax.set_ylim(0.0, 1.32)
ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.grid(True, axis="y", linestyle=":", alpha=0.5)
leg_e = ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.99), fontsize=12.0,
                  frameon=True, framealpha=0.92, edgecolor="#CCCCCC")
leg_e.set_zorder(10)
ax.text(0.04, 0.92, "(e)", transform=ax.transAxes, fontweight="bold", fontsize=16.0)

ax = axes2[1, 2]
ax.plot(df_sw["gamma_phi0"], df_sw["bell_viol_1pn"],  "o--", color="#00b4d8", linewidth=2.0, markersize=6, label=r"$P(S_{\mathrm{CHSH}}>2)$ (1PN)")
ax.plot(df_sw["gamma_phi0"], df_sw["bell_viol_25pn"], "s-",  color="#3a0ca3", linewidth=2.2, markersize=6, label=r"$P(S_{\mathrm{CHSH}}>2)$ (2.5PN)")
ax.set_xlabel(r"Plasma Dephasing $\gamma_{\phi,0}$")
ax.set_ylabel(r"Bell Violation Fraction $P(S_{\mathrm{CHSH}}>2)$")
ax.grid(True, linestyle=":", alpha=0.5)
ax2 = ax.twinx()
ax2.plot(df_sw["gamma_phi0"], np.log10(1.0 + df_sw["mean_QFI_25pn"]), "^:", color="#e76f51", linewidth=2.1, markersize=6, label=r"$\log_{10}(1+\langle\mathcal{F}_Q\rangle)$")
ax2.set_ylabel(r"Mean QFI $\log_{10}(1+\langle\mathcal{F}_Q\rangle)$", color="#e76f51", fontsize=16.5)
ax2.tick_params(axis="y", labelsize=14.0)
lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=12.0, frameon=True, framealpha=0.92)
ax.text(0.04, 0.92, "(f)", transform=ax.transAxes, fontweight="bold", fontsize=16.0)

fig2.savefig(FIG2_PNG, dpi=300, bbox_inches="tight")
fig2.savefig(FIG2_PDF, bbox_inches="tight")
plt.close(fig2)

print(f"Painéis salvos com sucesso em:\n  1. {FIG1_PNG}\n  2. {FIG2_PNG}")
