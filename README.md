Initial public release of **horizons-rqi**, accompanying the manuscript *"Quantum Wada Boundaries and Relativistic Coherence Shielding in Inspiralling Black Hole Binaries"*.

### Included in v1.0.0
- **Julia/CUDA simulation engine (`src/rqi_circumbinary_1pn_vs_25pn_cuda.jl`):** Coupled $1\mathrm{PN}$/$2.5\mathrm{PN}$ EIH orbital dynamics, T-BMT spin precession ($g = 2.0023$), and proper-time GKSL master equation on $1000 \times 1000$ meridional grids.
- **Diagnostics & Ablation:** Logarithmic negativity, Bell–CHSH nonlocality, single-qubit OTOC, centered finite-difference QFI, canonical Grebogi basin/boundary entropy ($S_b$, $S_{bb}$), uncertainty exponent ($\alpha \pm \mathrm{SE}$), and Daza Wada merging ($W_{\mathrm{Daza}}$).
- **Convergence Validation:** Automated RK4 time-step ($\Delta t$), QFI step ($\delta\epsilon$), and Wada neighborhood radius ($w_r$) convergence tests.
- **Visualization (`scripts/plot_rqi_1pn_vs_25pn_panel_v2.py`):** 300 DPI publication figure generator (PNG & PDF).
