<div align="center">

# `horizons-rqi`

### Quantum Wada Boundaries and Relativistic Coherence Shielding in Inspiralling Black Hole Binaries

[![DOI](https://zenodo.org/badge/github/1494468127.svg)](https://doi.org/10.5281/zenodo.25139228)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Julia](https://img.shields.io/badge/Julia-1.10%2B-9558B2.svg?logo=julia&logoColor=white)](https://julialang.org/)
[![CUDA.jl](https://img.shields.io/badge/CUDA.jl-GPU%20Accelerated-76B900.svg?logo=nvidia&logoColor=white)](https://cuda.juliagpu.org/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)

</div>

---

## Overview

**`horizons-rqi`** is a GPU-accelerated semiclassical open-quantum simulation suite written in **Julia/CUDA** with **Python** publication-grade visualization tools. It investigates how strong-field post-Newtonian gravity ($1\mathrm{PN}$/$2.5\mathrm{PN}$), gravitational-wave inspiral, and magnetized advection-dominated accretion flow (ADAF) turbulence govern bipartite quantum correlations around supermassive black hole binaries.

A charged spin-$\frac{1}{2}$ probe ($A$) follows relativistic classical worldlines through a magnetized circumbinary disk while initially entangled in a Bell singlet state $\vert{}\Psi^-\rangle$ with a distant inertial qubit ($B$) in asymptotically flat vacuum. Local unitary spin precession (T-BMT + geodetic + Lense–Thirring) and Markovian plasma decoherence are synchronized to the distant observer's coordinate time $t = \tau_B$ via the canonical post-Newtonian lapse factor:

$$\frac{d\tau_A}{dt} = \sqrt{1 - 2\Phi_{\mathrm{eff}}(\mathbf{r}_A, t) - v_A^2 + 2\left(\mathbf{h}(\mathbf{r}_A, t)\cdot\mathbf{v}_A\right)}$$

$$\frac{d\hat{\rho}_{AB}}{dt} = -i\left[\hat{H}_{AB}(t), \hat{\rho}_{AB}\right] + \left(\frac{d\tau_A}{dt}\right)\sum_{k \in \{\phi,-,+\}}\mathcal{D}[\hat{L}_k(t)]\hat{\rho}_{AB}$$

---

## Scientific Highlights

| Physical Mechanism | Diagnostic / Metric | Key Finding |
| :--- | :--- | :--- |
| **Quantum Wada Topology** | $W_Q$, $\alpha_Q$, $d_B^{(Q)} = 2 - \alpha_Q$ | Classical chaotic scattering imprints onto entanglement survival ($W_Q = 0.31$, $d_B^{(Q)} = 1.57$) above $\gamma_{\phi,0}^{\mathrm{crit}} \approx 0.025$. |
| **Relativistic Coherence Shielding** | $\Delta E_{\mathcal{N}}^{\mathrm{GR}}$ ablation ($d\tau_A/dt < 1$ vs. $1$) | Gravitational redshift and kinematic time dilation suppress proper-time Lindblad dissipation, increasing $\langle E_{\mathcal{N}} \rangle$ by $31\%$ and $P(S_{\mathrm{CHSH}}>2)$ by $36\%$. |
| **BNSD vs. ESD Hierarchy** | $t_{\mathrm{BNSD}} / t_{\mathrm{ESD}}$ | Closed-form X-state reduction establishes $t_{\mathrm{BNSD}} < t_{\mathrm{ESD}}$ ($t_{\mathrm{BNSD}}/t_{\mathrm{ESD}} \approx 0.45\text{--}0.50$), forming an entangled yet Bell-local shell around the cavity. |
| **2.5PN Inspiral & Metrology** | $\Delta_Q$, $\mathcal{F}_Q(\epsilon_{\mathrm{RR}})$, $C_{\mathrm{OTOC}}$ | Contracting tidal cavities ($r_{\mathrm{cav}} = 2a(t)$) induce non-autonomous outcome tipping ($\Delta_Q \approx 4.5\%$) and localize QFI sensitivity and OTOC fringes along fractal Wada ridges. |
| **Astrophysical Isomorphism** | Bloch $\mathbf{P}(t) \leftrightarrow$ Stokes $\mathbf{s}$ | Reduced single-qubit dynamics maps structurally onto covariant polarized radiative transfer in magnetized ADAF plasmas (constant-intensity limit). |

---

## Repository Structure

```text
horizons-rqi/
├── README.md
├── LICENSE
├── CITATION.cff
├── .gitignore
├── requirements.txt
├── src/
│   └── rqi_circumbinary_1pn_vs_25pn_cuda.jl     # Main GPU/CPU simulation & convergence suite
├── scripts/
│   └── plot_rqi_1pn_vs_25pn_panel_v2.py         # 300 DPI publication figure generator
└── figures/
    ├── panel_1pn_vs_25pn_1000x1000.pdf          # Classical & quantum basins, OTOC, alpha, sweep
    ├── panel_bell_qfi_ablation.pdf              # Bell-CHSH, QFI, and GR ablation suite
    └── panel_convergence_validation.pdf         # RK4 dt, QFI delta_eps, and Wada w_r tests
```

---

## Installation & Requirements

### 1. Julia Simulation Engine
- **Julia** $\ge 1.10$
- **NVIDIA GPU** with CUDA support *(an automatic multithreaded CPU fallback is included when no CUDA device is detected)*

```bash
julia -e 'using Pkg; Pkg.add(["CUDA", "StaticArrays"])'
```

### 2. Python Plotting Environment
- **Python** $\ge 3.10$

```bash
pip install -r requirements.txt
```

---

## Reproducing the Results

1. **Run the full $1000 \times 1000$ CUDA pipeline** *(includes incremental checkpointing, relativistic ablation, plasma dephasing sweep, and convergence tests)*:

```bash
julia src/rqi_circumbinary_1pn_vs_25pn_cuda.jl
```

All outputs are written to `RQI_Circumbinary_1PN_vs_25PN_1000x1000/`.

2. **Generate the 300 DPI publication figures (PNG & PDF)**:

```bash
python3 scripts/plot_rqi_1pn_vs_25pn_panel_v2.py
```

Figures are exported to `RQI_Circumbinary_1PN_vs_25PN_1000x1000/05_figures/`.

---

## Citation

If you use `horizons-rqi` in your research, please cite the software via [`CITATION.cff`](CITATION.cff) or the Zenodo record:

```bibtex
@software{ribeiro2026horizonsrqi,
  author       = {Ribeiro, Mauricio A.},
  title        = {horizons-rqi: Quantum Wada Boundaries and Relativistic Coherence Shielding in Inspiralling Black Hole Binaries},
  year         = {2026},
  publisher    = {Zenodo},
  version      = {v1.0.0},
  doi          = {10.5281/zenodo.25139228},
  url          = {[https://doi.org/10.5281/zenodo.25139228](https://doi.org/10.5281/zenodo.25139228)}
}
```

---

## License

Released under the **MIT License**. See [LICENSE](LICENSE) for full terms.
