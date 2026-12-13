#!/usr/bin/env julia
# ==============================================================================
# RQI-CIRCUMBINARY-1PN-VS-2.5PN-CUDA (Synchronized with Revised LaTeX Model)
# Relativistic Charged Particle in a Circumbinary Accretion Disk Entangled with
# a Distant Inertial Qubit: EIH 1PN + Burke-Thorne 2.5PN + T-BMT + GKSL + QFI
# ==============================================================================

using CUDA
using StaticArrays
using LinearAlgebra
using Printf
using Dates

# ------------------------------------------------------------------------------
# 1. Árvore de Diretórios e Checkpoints Incrementais
# ------------------------------------------------------------------------------
function create_output_tree(base_dir::String)
    dirs = Dict(
        "root"     => base_dir,
        "ckpt"     => joinpath(base_dir, "00_checkpoints"),
        "basins"   => joinpath(base_dir, "01_grid_basins"),
        "series"   => joinpath(base_dir, "02_time_series"),
        "ablation" => joinpath(base_dir, "03_relativistic_ablation"),
        "sweeps"   => joinpath(base_dir, "04_parameter_sweeps"),
        "figs"     => joinpath(base_dir, "05_figures")
    )
    for (_, path) in dirs
        mkpath(path)
    end
    return dirs
end

function read_grid_checkpoint(ckpt_txt::String, csv_path::String, nx::Int, nz::Int)
    if !isfile(ckpt_txt) || !isfile(csv_path)
        return 0
    end
    saved_ix = 0
    saved_nx = 0
    saved_nz = 0
    for line in eachline(ckpt_txt)
        parts = split(strip(line), '=')
        length(parts) == 2 || continue
        key, val = strip(parts[1]), strip(parts[2])
        if key == "last_completed_ix"
            saved_ix = parse(Int, val)
        elseif key == "nx"
            saved_nx = parse(Int, val)
        elseif key == "nz"
            saved_nz = parse(Int, val)
        end
    end
    if saved_nx == nx && saved_nz == nz && 0 < saved_ix <= nx
        return saved_ix
    end
    return 0
end

function write_grid_checkpoint(ckpt_txt::String, last_ix::Int, nx::Int, nz::Int)
    open(ckpt_txt, "w") do io
        println(io, "timestamp=", Dates.format(now(), "yyyy-mm-ddTHH:MM:SS"))
        println(io, "nx=", nx)
        println(io, "nz=", nz)
        println(io, "last_completed_ix=", last_ix)
        flush(io)
    end
end

function read_sweep_checkpoint(ckpt_txt::String, csv_path::String, total_pts::Int)
    if !isfile(ckpt_txt) || !isfile(csv_path)
        return 0
    end
    saved_idx = 0
    saved_tot = 0
    for line in eachline(ckpt_txt)
        parts = split(strip(line), '=')
        length(parts) == 2 || continue
        key, val = strip(parts[1]), strip(parts[2])
        if key == "last_completed_idx"
            saved_idx = parse(Int, val)
        elseif key == "total_pts"
            saved_tot = parse(Int, val)
        end
    end
    if saved_tot == total_pts && 0 < saved_idx <= total_pts
        return saved_idx
    end
    return 0
end

function write_sweep_checkpoint(ckpt_txt::String, last_idx::Int, total_pts::Int)
    open(ckpt_txt, "w") do io
        println(io, "timestamp=", Dates.format(now(), "yyyy-mm-ddTHH:MM:SS"))
        println(io, "total_pts=", total_pts)
        println(io, "last_completed_idx=", last_idx)
        flush(io)
    end
end

# ------------------------------------------------------------------------------
# 2. Parâmetros Físicos Adimensionais (G = M = c = hbar = k_B = 1)
# ------------------------------------------------------------------------------
struct SimParams
    rad_reaction::Float64 # epsilon_RR in [0, 1]
    enable_tdil::Bool     # true: dtau_A/dt relativístico | false: dtau_A/dt = 1
    compute_qfi::Bool     # true: diferenças centradas +/- delta_eps para QFI
    m1::Float64           # Massa do BH primário (m1 + m2 = 1)
    m2::Float64           # Massa do BH secundário
    eta::Float64          # Razão de massa simétrica m1*m2
    chi1::Float64         # Spin adimensional do BH 1
    chi2::Float64         # Spin adimensional do BH 2
    r_cap1::Float64       # Raio de captura efetivo de m1
    r_cap2::Float64       # Raio de captura efetivo de m2
    a0::Float64           # Separação inicial do binário (em r_g)
    e_bin::Float64        # Excentricidade orbital do binário
    a_merger::Float64     # Separação de corte de coalescência
    r_esc::Float64        # Raio de escape / jato polar
    q_tilde::Float64      # Acoplamento magnético q B0 / m_A
    g_factor::Float64     # Fator giromagnético da partícula A
    n0::Float64           # Escala de densidade eletrônica [M^-3]
    b_pol::Float64        # Amplitude normalizada do campo poloidal
    b_tor::Float64        # Amplitude normalizada do campo toroidal
    nu_drag0::Float64     # Coeficiente de arrasto colisional [M^2]
    gamma_phi0::Float64   # Acoplamento de defasagem pura [M^2]
    gamma_rel0::Float64   # Acoplamento de relaxação térmica [M^2]
    temp0::Float64        # Escala de temperatura do plasma [M^-1]
    s_dens::Float64       # Expoente radial de densidade ADAF
    p_temp::Float64       # Expoente radial de temperatura ADAF
    h_aspect::Float64     # Razão de aspecto vertical H/r
    eps_esd::Float64      # Limiar unificado de ESD e persistência (10^-4)
    dt::Float64           # Passo de integração RK4
    n_steps::Int32        # Número máximo de passos temporais
end

function build_params(;
    rad_reaction = 1.0,
    enable_tdil = true,
    compute_qfi = false,
    q_mass = 0.65,
    chi1 = 0.75,
    chi2 = 0.55,
    a0 = 11.5,
    e_bin = 0.12,
    q_tilde = 0.48,
    g_factor = 2.0023,
    n0 = 1.0,
    b_pol = 1.0,
    b_tor = 0.70,
    nu_drag0 = 0.0022,
    gamma_phi0 = 0.042,
    gamma_rel0 = 0.0105,
    temp0 = 0.25,
    s_dens = 1.5,
    p_temp = 1.0,
    h_aspect = 0.35,
    eps_esd = 1e-4,
    dt = 0.025,
    t_max = 360.0
)
    m1 = 1.0 / (1.0 + q_mass)
    m2 = q_mass / (1.0 + q_mass)
    eta = m1 * m2
    r_cap1 = max(2.8 * m1, 0.45)
    r_cap2 = max(2.8 * m2, 0.35)
    return SimParams(
        rad_reaction, enable_tdil, compute_qfi,
        m1, m2, eta, chi1, chi2, r_cap1, r_cap2,
        a0, e_bin, 5.2, 65.0,
        q_tilde, g_factor, n0, b_pol, b_tor,
        nu_drag0, gamma_phi0, gamma_rel0, temp0,
        s_dens, p_temp, h_aspect, eps_esd,
        dt, Int32(round(t_max / dt))
    )
end

@inline function with_rad_reaction(p::SimParams, rr::Float64)
    return SimParams(
        rr, p.enable_tdil, false,
        p.m1, p.m2, p.eta, p.chi1, p.chi2, p.r_cap1, p.r_cap2,
        p.a0, p.e_bin, p.a_merger, p.r_esc,
        p.q_tilde, p.g_factor, p.n0, p.b_pol, p.b_tor,
        p.nu_drag0, p.gamma_phi0, p.gamma_rel0, p.temp0,
        p.s_dens, p.p_temp, p.h_aspect, p.eps_esd,
        p.dt, p.n_steps
    )
end

# ------------------------------------------------------------------------------
# 3. Funções Auxiliares Puras de Álgebra Matricial (Compatíveis com GPU)
# ------------------------------------------------------------------------------
@inline function safe_normalize(v::SVector{3,Float64})
    n = sqrt(dot(v, v))
    return n > 1e-12 ? (v / n) : SVector{3,Float64}(0.0, 0.0, 1.0)
end

@inline function kron2(A::SMatrix{2,2,ComplexF64,4}, B::SMatrix{2,2,ComplexF64,4})
    return SMatrix{4,4,ComplexF64,16}(
        A[1,1]*B[1,1], A[2,1]*B[1,1], A[1,1]*B[2,1], A[2,1]*B[2,1],
        A[1,2]*B[1,1], A[2,2]*B[1,1], A[1,2]*B[2,1], A[2,2]*B[2,1],
        A[1,1]*B[1,2], A[2,1]*B[1,2], A[1,1]*B[2,2], A[2,1]*B[2,2],
        A[1,2]*B[1,2], A[2,2]*B[1,2], A[1,2]*B[2,2], A[2,2]*B[2,2]
    )
end

# ------------------------------------------------------------------------------
# 4. Dinâmica do Binário: Peters-Mathews + Frequência 1PN (Blanchet 2014)
# ------------------------------------------------------------------------------
@inline function binary_rhs(a_bin::Float64, phi_bin::Float64, p::SimParams)
    a_safe = max(a_bin, p.a_merger)
    da_dt = 0.0
    if p.rad_reaction != 0.0
        e2 = p.e_bin * p.e_bin
        f_ecc = (1.0 + (73.0 / 24.0) * e2 + (37.0 / 96.0) * e2 * e2) / ((1.0 - e2)^3.5)
        da_dt = -p.rad_reaction * (64.0 / 5.0) * p.eta * f_ecc / (a_safe^3)
    end
    # Sinal positivo padrão na correção 1PN de frequência orbital (Blanchet 2014)
    omega_bin = sqrt(1.0 / (a_safe^3)) * (1.0 + 0.5 * (3.0 - p.eta) / a_safe)
    return da_dt, omega_bin
end

@inline function binary_bh_states(a_bin::Float64, phi_bin::Float64, p::SimParams)
    da_dt, omega_bin = binary_rhs(a_bin, phi_bin, p)
    cp = cos(phi_bin)
    sp = sin(phi_bin)

    r1 = SVector{3,Float64}(-p.m2 * a_bin * cp, -p.m2 * a_bin * sp, 0.0)
    r2 = SVector{3,Float64}( p.m1 * a_bin * cp,  p.m1 * a_bin * sp, 0.0)

    v1 = SVector{3,Float64}(
        -p.m2 * (da_dt * cp - a_bin * omega_bin * sp),
        -p.m2 * (da_dt * sp + a_bin * omega_bin * cp),
        0.0
    )
    v2 = SVector{3,Float64}(
         p.m1 * (da_dt * cp - a_bin * omega_bin * sp),
         p.m1 * (da_dt * sp + a_bin * omega_bin * cp),
        0.0
    )
    return r1, v1, r2, v2
end

# ------------------------------------------------------------------------------
# 5. Perfil do Disco Circumbinário, Lapso Canônico e Equações EIH 1PN + 2.5PN
# ------------------------------------------------------------------------------
@inline function circumbinary_plasma_profile(
    r_vec::SVector{3,Float64},
    a_bin::Float64,
    phi_bin::Float64,
    p::SimParams
)
    x, y, z = r_vec[1], r_vec[2], r_vec[3]
    r = sqrt(x*x + y*y + z*z)
    r_eff = max(r, 2.5)
    h_disk = p.h_aspect * r_eff

    r_cav = 2.0 * a_bin
    cav_arg = clamp((r - r_cav) / max(0.35 * a_bin, 0.5), -30.0, 30.0)
    f_cav = 1.0 / (1.0 + exp(-cav_arg))

    r_ref = 6.0
    ne_cbd = f_cav * (r_ref / r_eff)^p.s_dens * exp(-0.5 * (z / h_disk)^2)

    r1, _, r2, _ = binary_bh_states(a_bin, phi_bin, p)
    d1 = max(sqrt(dot(r_vec - r1, r_vec - r1)), p.r_cap1)
    d2 = max(sqrt(dot(r_vec - r2, r_vec - r2)), p.r_cap2)
    ne_mini1 = 0.35 * p.m1 * exp(-0.5 * (d1 / (0.45 * a_bin))^2) * exp(-0.5 * (z / (0.25 * d1))^2)
    ne_mini2 = 0.35 * p.m2 * exp(-0.5 * (d2 / (0.45 * a_bin))^2) * exp(-0.5 * (z / (0.25 * d2))^2)

    ne = p.n0 * (ne_cbd + ne_mini1 + ne_mini2)
    tpl = p.temp0 * (r_ref / r_eff)^p.p_temp * (1.0 + 0.4 * (1.0 - f_cav))
    return r, d1, d2, ne, max(tpl, 1e-4)
end

@inline function circumbinary_em_fields(
    r_vec::SVector{3,Float64},
    a_bin::Float64,
    phi_bin::Float64,
    p::SimParams
)
    x, y, z = r_vec[1], r_vec[2], r_vec[3]
    r = max(sqrt(x*x + y*y + z*z), 2.0)
    rho_cyl = max(sqrt(x*x + y*y), 1e-6)
    r_ref = 6.0

    pref_p = p.b_pol * (r_ref / r)^3
    bx_p = 3.0 * pref_p * x * z / (r * r)
    by_p = 3.0 * pref_p * y * z / (r * r)
    bz_p = pref_p * (3.0 * z * z / (r * r) - 1.0)

    h_disk = p.h_aspect * r
    r_cav = 2.0 * a_bin
    cav_arg = clamp((r - r_cav) / max(0.35 * a_bin, 0.5), -30.0, 30.0)
    f_cav = 1.0 / (1.0 + exp(-cav_arg))
    env_tor = p.b_tor * f_cav * (r_ref / r)^2 * exp(-0.5 * (z / h_disk)^2)
    bx_t = -env_tor * (y / rho_cyl)
    by_t =  env_tor * (x / rho_cyl)

    r1, _, r2, _ = binary_bh_states(a_bin, phi_bin, p)
    dr1 = r_vec - r1
    dr2 = r_vec - r2
    d1 = max(sqrt(dot(dr1, dr1)), 1.2)
    d2 = max(sqrt(dot(dr2, dr2)), 1.0)
    b_bh1 = (0.45 * p.b_pol * p.m1 * (r_ref / d1)^3) * SVector{3,Float64}(
        3.0 * dr1[1] * dr1[3] / (d1 * d1),
        3.0 * dr1[2] * dr1[3] / (d1 * d1),
        3.0 * dr1[3] * dr1[3] / (d1 * d1) - 1.0
    )
    b_bh2 = (0.45 * p.b_pol * p.m2 * (r_ref / d2)^3) * SVector{3,Float64}(
        3.0 * dr2[1] * dr2[3] / (d2 * d2),
        3.0 * dr2[2] * dr2[3] / (d2 * d2),
        3.0 * dr2[3] * dr2[3] / (d2 * d2) - 1.0
    )

    B = SVector{3,Float64}(bx_p + bx_t, by_p + by_t, bz_p) + b_bh1 + b_bh2

    v_kep = sqrt(1.0 / r) * exp(-0.5 * (z / h_disk)^2)
    v_pl = SVector{3,Float64}(-v_kep * (y / rho_cyl), v_kep * (x / rho_cyl), 0.0)
    E = -cross(v_pl, B)
    return B, E, v_pl
end

@inline function proper_time_rate_binary(
    r_vec::SVector{3,Float64},
    v_vec::SVector{3,Float64},
    a_bin::Float64,
    phi_bin::Float64,
    p::SimParams
)
    !p.enable_tdil && return 1.0
    r1, _, r2, _ = binary_bh_states(a_bin, phi_bin, p)
    dr1 = r_vec - r1
    dr2 = r_vec - r2
    d1 = max(sqrt(dot(dr1, dr1)), 1.5)
    d2 = max(sqrt(dot(dr2, dr2)), 1.2)
    v2 = min(dot(v_vec, v_vec), 0.96)

    # Potencial newtoniano efetivo Phi_eff e potencial gravitomagnético h (coeficiente canônico 2)
    phi_eff = p.m1 / d1 + p.m2 / d2
    h_dot_v = (2.0 * p.chi1 * p.m1^2 / (d1^3)) * (dr1[1] * v_vec[2] - dr1[2] * v_vec[1]) +
              (2.0 * p.chi2 * p.m2^2 / (d2^3)) * (dr2[1] * v_vec[2] - dr2[2] * v_vec[1])
    val = 1.0 - 2.0 * phi_eff - v2 + 2.0 * h_dot_v
    return sqrt(max(val, 1e-6))
end

@inline function orbital_rhs_pn(
    r_vec::SVector{3,Float64},
    v_vec::SVector{3,Float64},
    a_bin::Float64,
    phi_bin::Float64,
    p::SimParams
)
    r, _, _, ne, _ = circumbinary_plasma_profile(r_vec, a_bin, phi_bin, p)
    r_safe = max(r, 2.0)
    v2 = min(dot(v_vec, v_vec), 0.96)
    gamma_lor = 1.0 / sqrt(1.0 - v2)

    r1, v1, r2, v2_bh = binary_bh_states(a_bin, phi_bin, p)
    dr1 = r_vec - r1
    dr2 = r_vec - r2
    d1 = max(sqrt(dot(dr1, dr1)), 1.2)
    d2 = max(sqrt(dot(dr2, dr2)), 1.0)
    d1_3 = d1^3
    d2_3 = d2^3

    r12_vec = r1 - r2
    r12 = max(sqrt(dot(r12_vec, r12_vec)), 1.0)
    r12_3 = r12^3
    a_bh1 = -(p.m2 / r12_3) * r12_vec
    a_bh2 =  (p.m1 / r12_3) * r12_vec

    # 1. Aceleração 1PN completa de Einstein-Infeld-Hoffmann (m_A -> 0; Poisson & Will Eq. 9.126)
    phi_eff = p.m1 / d1 + p.m2 / d2
    v1_sq = dot(v1, v1)
    v2_sq = dot(v2_bh, v2_bh)
    d1_v1_n = dot(dr1, v1) / d1
    d2_v2_n = dot(dr2, v2_bh) / d2

    br1 = 1.0 - 4.0 * phi_eff - p.m2 / r12 + v2 + 2.0 * v1_sq -
          4.0 * dot(v_vec, v1) - 1.5 * (d1_v1_n^2) + 0.5 * dot(dr1, a_bh1)
    br2 = 1.0 - 4.0 * phi_eff - p.m1 / r12 + v2 + 2.0 * v2_sq -
          4.0 * dot(v_vec, v2_bh) - 1.5 * (d2_v2_n^2) + 0.5 * dot(dr2, a_bh2)

    a_1pn = -(p.m1 / d1_3) * dr1 * br1 +
             (p.m1 / d1_3) * dot(dr1, 4.0 * v_vec - 3.0 * v1) * (v_vec - v1) +
             3.5 * (p.m1 / d1) * a_bh1 -
             (p.m2 / d2_3) * dr2 * br2 +
             (p.m2 / d2_3) * dot(dr2, 4.0 * v_vec - 3.0 * v2_bh) * (v_vec - v2_bh) +
             3.5 * (p.m2 / d2) * a_bh2

    # 2. Arrasto gravitomagnético de Lense-Thirring definido no referencial do CM (v_A)
    J1 = SVector{3,Float64}(0.0, 0.0, p.chi1 * p.m1^2)
    J2 = SVector{3,Float64}(0.0, 0.0, p.chi2 * p.m2^2)
    a_lt1 = (2.0 / d1_3) * ((3.0 * J1[3] * dr1[3] / (d1 * d1)) * cross(dr1, v_vec) + cross(v_vec, J1))
    a_lt2 = (2.0 / d2_3) * ((3.0 * J2[3] * dr2[3] / (d2 * d2)) * cross(dr2, v_vec) + cross(v_vec, J2))

    # 3. Reação de radiação 2.5PN de Burke-Thorne / Iyer-Will (dimensionalmente consistente [M^-1])
    a_25pn = SVector{3,Float64}(0.0, 0.0, 0.0)
    if p.rad_reaction != 0.0
        rv = dot(r_vec, v_vec)
        a_25pn = -p.rad_reaction * (8.0 / 5.0) * (p.eta / (r_safe^3)) *
                 ((3.0 * v2 + 2.0 / r_safe) * v_vec - (rv / (r_safe^2)) * r_vec)
    end

    # 4. Aceleração coordenada de Lorentz e arrasto relativístico do plasma (fator 1/gamma_A)
    B, E, v_pl = circumbinary_em_fields(r_vec, a_bin, phi_bin, p)
    a_em   = (p.q_tilde / gamma_lor) * (E + cross(v_vec, B) - dot(v_vec, E) * v_vec)
    a_drag = -(p.nu_drag0 / gamma_lor) * ne * (v_vec - v_pl)

    return v_vec, a_1pn + a_lt1 + a_lt2 + a_25pn + a_em + a_drag
end

# ------------------------------------------------------------------------------
# 6. Precessão de Spin (T-BMT + Geodésica/LT no CM) e Canal GKSL
# ------------------------------------------------------------------------------
@inline function spin_precession_binary(
    r_vec::SVector{3,Float64},
    v_vec::SVector{3,Float64},
    a_bin::Float64,
    phi_bin::Float64,
    p::SimParams
)
    v2 = min(dot(v_vec, v_vec), 0.96)
    gamma_lor = 1.0 / sqrt(1.0 - v2)
    B, E, _ = circumbinary_em_fields(r_vec, a_bin, phi_bin, p)

    g_anom = 0.5 * p.g_factor - 1.0
    c1 = gamma_lor * (g_anom + 1.0 / gamma_lor)
    c2 = g_anom * (gamma_lor^2 / (gamma_lor + 1.0))
    c3 = gamma_lor * (0.5 * p.g_factor - gamma_lor / (gamma_lor + 1.0))
    omega_bmt = -p.q_tilde * (c1 * B - c2 * dot(v_vec, B) * v_vec - c3 * cross(v_vec, E))

    r1, _, r2, _ = binary_bh_states(a_bin, phi_bin, p)
    dr1 = r_vec - r1
    dr2 = r_vec - r2
    d1 = max(sqrt(dot(dr1, dr1)), 1.2)
    d2 = max(sqrt(dot(dr2, dr2)), 1.0)
    d1_3 = d1^3
    d2_3 = d2^3

    # Precessão geodésica e Lense-Thirring no referencial do CM (v_A)
    omega_geo = (1.5 * p.m1 / d1_3) * cross(dr1, v_vec) +
                (1.5 * p.m2 / d2_3) * cross(dr2, v_vec)

    J1 = SVector{3,Float64}(0.0, 0.0, p.chi1 * p.m1^2)
    J2 = SVector{3,Float64}(0.0, 0.0, p.chi2 * p.m2^2)
    omega_lt = (1.0 / d1_3) * ((3.0 * J1[3] * dr1[3] / (d1 * d1)) * dr1 - J1) +
               (1.0 / d2_3) * ((3.0 * J2[3] * dr2[3] / (d2 * d2)) * dr2 - J2)

    return omega_bmt + omega_geo + omega_lt
end

@inline function local_lindblad_operators(
    r_vec::SVector{3,Float64},
    v_vec::SVector{3,Float64},
    a_bin::Float64,
    phi_bin::Float64,
    p::SimParams
)
    _, _, _, ne, tpl = circumbinary_plasma_profile(r_vec, a_bin, phi_bin, p)
    dtau_dt = proper_time_rate_binary(r_vec, v_vec, a_bin, phi_bin, p)
    omega = spin_precession_binary(r_vec, v_vec, a_bin, phi_bin, p)
    w_mag = sqrt(dot(omega, omega))

    sx = SMatrix{2,2,ComplexF64,4}(0.0+0im, 1.0+0im, 1.0+0im, 0.0+0im)
    sy = SMatrix{2,2,ComplexF64,4}(0.0+0im, 0.0+1im, 0.0-1im, 0.0+0im)
    sz = SMatrix{2,2,ComplexF64,4}(1.0+0im, 0.0+0im, 0.0+0im, -1.0+0im)

    hA = 0.5 * (omega[1] * sx + omega[2] * sy + omega[3] * sz)

    n_hat = (w_mag > 1e-12) ? (omega / w_mag) : SVector{3,Float64}(0.0, 0.0, 1.0)
    ref_v = (abs(n_hat[3]) < 0.9) ? SVector{3,Float64}(0.0, 0.0, 1.0) : SVector{3,Float64}(1.0, 0.0, 0.0)
    e1 = safe_normalize(cross(n_hat, ref_v))
    e2 = cross(n_hat, e1)

    sig_n = n_hat[1] * sx + n_hat[2] * sy + n_hat[3] * sz
    sig_1 = e1[1] * sx + e1[2] * sy + e1[3] * sz
    sig_2 = e2[1] * sx + e2[2] * sy + e2[3] * sz
    sig_plus  = 0.5 * (sig_1 + im * sig_2)
    sig_minus = 0.5 * (sig_1 - im * sig_2)

    g_phi = p.gamma_phi0 * ne
    g_0   = p.gamma_rel0 * ne
    x_th  = clamp(w_mag / tpl, 1e-4, 50.0)
    n_th  = 1.0 / (exp(x_th) - 1.0)

    c_phi   = sqrt(g_phi) * sig_n
    c_minus = sqrt(g_0 * (n_th + 1.0)) * sig_minus
    c_plus  = sqrt(g_0 * n_th) * sig_plus

    return dtau_dt, hA, c_phi, c_minus, c_plus
end

@inline function gksl_step_2x2(
    M::SMatrix{2,2,ComplexF64,4},
    dtau_dt::Float64,
    hA::SMatrix{2,2,ComplexF64,4},
    c_phi::SMatrix{2,2,ComplexF64,4},
    c_minus::SMatrix{2,2,ComplexF64,4},
    c_plus::SMatrix{2,2,ComplexF64,4}
)
    comm = -im * (hA * M - M * hA)
    d1 = c_phi * M * c_phi' - 0.5 * (c_phi' * c_phi * M + M * c_phi' * c_phi)
    d2 = c_minus * M * c_minus' - 0.5 * (c_minus' * c_minus * M + M * c_minus' * c_minus)
    d3 = c_plus * M * c_plus' - 0.5 * (c_plus' * c_plus * M + M * c_plus' * c_plus)
    return dtau_dt * (comm + d1 + d2 + d3)
end

@inline function gksl_step_4x4(
    rho::SMatrix{4,4,ComplexF64,16},
    dtau_dt::Float64,
    hA::SMatrix{2,2,ComplexF64,4},
    c_phi::SMatrix{2,2,ComplexF64,4},
    c_minus::SMatrix{2,2,ComplexF64,4},
    c_plus::SMatrix{2,2,ComplexF64,4}
)
    id2 = SMatrix{2,2,ComplexF64,4}(1.0+0im, 0.0+0im, 0.0+0im, 1.0+0im)
    H_ab = kron2(hA, id2)
    L1 = kron2(c_phi, id2)
    L2 = kron2(c_minus, id2)
    L3 = kron2(c_plus, id2)

    comm = -im * (H_ab * rho - rho * H_ab)
    d1 = L1 * rho * L1' - 0.5 * (L1' * L1 * rho + rho * L1' * L1)
    d2 = L2 * rho * L2' - 0.5 * (L2' * L2 * rho + rho * L2' * L2)
    d3 = L3 * rho * L3' - 0.5 * (L3' * L3 * rho + rho * L3' * L3)
    return dtau_dt * (comm + d1 + d2 + d3)
end

# ------------------------------------------------------------------------------
# 7. Passos RK4 Acoplados
# ------------------------------------------------------------------------------
@inline function coupled_rk4_step_orbital_rho(
    r::SVector{3,Float64},
    v::SVector{3,Float64},
    a_bin::Float64,
    phi_bin::Float64,
    rho::SMatrix{4,4,ComplexF64,16},
    p::SimParams
)
    dt = p.dt

    kr1, kv1 = orbital_rhs_pn(r, v, a_bin, phi_bin, p)
    ka1, kp1 = binary_rhs(a_bin, phi_bin, p)
    dtau1, hA1, cp1, cm1, cpl1 = local_lindblad_operators(r, v, a_bin, phi_bin, p)
    drho1 = gksl_step_4x4(rho, dtau1, hA1, cp1, cm1, cpl1)

    r2 = r + 0.5 * dt * kr1; v2 = v + 0.5 * dt * kv1
    a2 = a_bin + 0.5 * dt * ka1; phi2 = phi_bin + 0.5 * dt * kp1
    kr2, kv2 = orbital_rhs_pn(r2, v2, a2, phi2, p)
    ka2, kp2 = binary_rhs(a2, phi2, p)
    dtau2, hA2, cp2, cm2, cpl2 = local_lindblad_operators(r2, v2, a2, phi2, p)
    drho2 = gksl_step_4x4(rho + 0.5 * dt * drho1, dtau2, hA2, cp2, cm2, cpl2)

    r3 = r + 0.5 * dt * kr2; v3 = v + 0.5 * dt * kv2
    a3 = a_bin + 0.5 * dt * ka2; phi3 = phi_bin + 0.5 * dt * kp2
    kr3, kv3 = orbital_rhs_pn(r3, v3, a3, phi3, p)
    ka3, kp3 = binary_rhs(a3, phi3, p)
    dtau3, hA3, cp3, cm3, cpl3 = local_lindblad_operators(r3, v3, a3, phi3, p)
    drho3 = gksl_step_4x4(rho + 0.5 * dt * drho2, dtau3, hA3, cp3, cm3, cpl3)

    r4 = r + dt * kr3; v4 = v + dt * kv3
    a4 = a_bin + dt * ka3; phi4 = phi_bin + dt * kp3
    kr4, kv4 = orbital_rhs_pn(r4, v4, a4, phi4, p)
    ka4, kp4 = binary_rhs(a4, phi4, p)
    dtau4, hA4, cp4, cm4, cpl4 = local_lindblad_operators(r4, v4, a4, phi4, p)
    drho4 = gksl_step_4x4(rho + dt * drho3, dtau4, hA4, cp4, cm4, cpl4)

    r_next = r + (dt / 6.0) * (kr1 + 2.0 * kr2 + 2.0 * kr3 + kr4)
    v_next = v + (dt / 6.0) * (kv1 + 2.0 * kv2 + 2.0 * kv3 + kv4)
    a_next = max(a_bin + (dt / 6.0) * (ka1 + 2.0 * ka2 + 2.0 * ka3 + ka4), p.a_merger)
    phi_next = phi_bin + (dt / 6.0) * (kp1 + 2.0 * kp2 + 2.0 * kp3 + kp4)

    rho_next = rho + (dt / 6.0) * (drho1 + 2.0 * drho2 + 2.0 * drho3 + drho4)
    rho_herm = 0.5 * (rho_next + rho_next')
    tr_val = real(rho_herm[1,1] + rho_herm[2,2] + rho_herm[3,3] + rho_herm[4,4])
    rho_norm = rho_herm / max(tr_val, 1e-15)

    return r_next, v_next, a_next, phi_next, rho_norm
end

@inline function coupled_rk4_step_all(
    r::SVector{3,Float64},
    v::SVector{3,Float64},
    a_bin::Float64,
    phi_bin::Float64,
    rho::SMatrix{4,4,ComplexF64,16},
    m_id::SMatrix{2,2,ComplexF64,4},
    m_x::SMatrix{2,2,ComplexF64,4},
    m_y::SMatrix{2,2,ComplexF64,4},
    m_z::SMatrix{2,2,ComplexF64,4},
    p::SimParams
)
    dt = p.dt

    kr1, kv1 = orbital_rhs_pn(r, v, a_bin, phi_bin, p)
    ka1, kp1 = binary_rhs(a_bin, phi_bin, p)
    dtau1, hA1, cp1, cm1, cpl1 = local_lindblad_operators(r, v, a_bin, phi_bin, p)
    drho1 = gksl_step_4x4(rho, dtau1, hA1, cp1, cm1, cpl1)
    dmid1 = gksl_step_2x2(m_id, dtau1, hA1, cp1, cm1, cpl1)
    dmx1  = gksl_step_2x2(m_x,  dtau1, hA1, cp1, cm1, cpl1)
    dmy1  = gksl_step_2x2(m_y,  dtau1, hA1, cp1, cm1, cpl1)
    dmz1  = gksl_step_2x2(m_z,  dtau1, hA1, cp1, cm1, cpl1)

    r2 = r + 0.5 * dt * kr1; v2 = v + 0.5 * dt * kv1
    a2 = a_bin + 0.5 * dt * ka1; phi2 = phi_bin + 0.5 * dt * kp1
    kr2, kv2 = orbital_rhs_pn(r2, v2, a2, phi2, p)
    ka2, kp2 = binary_rhs(a2, phi2, p)
    dtau2, hA2, cp2, cm2, cpl2 = local_lindblad_operators(r2, v2, a2, phi2, p)
    drho2 = gksl_step_4x4(rho + 0.5 * dt * drho1, dtau2, hA2, cp2, cm2, cpl2)
    dmid2 = gksl_step_2x2(m_id + 0.5 * dt * dmid1, dtau2, hA2, cp2, cm2, cpl2)
    dmx2  = gksl_step_2x2(m_x  + 0.5 * dt * dmx1,  dtau2, hA2, cp2, cm2, cpl2)
    dmy2  = gksl_step_2x2(m_y  + 0.5 * dt * dmy1,  dtau2, hA2, cp2, cm2, cpl2)
    dmz2  = gksl_step_2x2(m_z  + 0.5 * dt * dmz1,  dtau2, hA2, cp2, cm2, cpl2)

    r3 = r + 0.5 * dt * kr2; v3 = v + 0.5 * dt * kv2
    a3 = a_bin + 0.5 * dt * ka2; phi3 = phi_bin + 0.5 * dt * kp2
    kr3, kv3 = orbital_rhs_pn(r3, v3, a3, phi3, p)
    ka3, kp3 = binary_rhs(a3, phi3, p)
    dtau3, hA3, cp3, cm3, cpl3 = local_lindblad_operators(r3, v3, a3, phi3, p)
    drho3 = gksl_step_4x4(rho + 0.5 * dt * drho2, dtau3, hA3, cp3, cm3, cpl3)
    dmid3 = gksl_step_2x2(m_id + 0.5 * dt * dmid2, dtau3, hA3, cp3, cm3, cpl3)
    dmx3  = gksl_step_2x2(m_x  + 0.5 * dt * dmx2,  dtau3, hA3, cp3, cm3, cpl3)
    dmy3  = gksl_step_2x2(m_y  + 0.5 * dt * dmy2,  dtau3, hA3, cp3, cm3, cpl3)
    dmz3  = gksl_step_2x2(m_z  + 0.5 * dt * dmz2,  dtau3, hA3, cp3, cm3, cpl3)

    r4 = r + dt * kr3; v4 = v + dt * kv3
    a4 = a_bin + dt * ka3; phi4 = phi_bin + dt * kp3
    kr4, kv4 = orbital_rhs_pn(r4, v4, a4, phi4, p)
    ka4, kp4 = binary_rhs(a4, phi4, p)
    dtau4, hA4, cp4, cm4, cpl4 = local_lindblad_operators(r4, v4, a4, phi4, p)
    drho4 = gksl_step_4x4(rho + dt * drho3, dtau4, hA4, cp4, cm4, cpl4)
    dmid4 = gksl_step_2x2(m_id + dt * dmid3, dtau4, hA4, cp4, cm4, cpl4)
    dmx4  = gksl_step_2x2(m_x  + dt * dmx3,  dtau4, hA4, cp4, cm4, cpl4)
    dmy4  = gksl_step_2x2(m_y  + dt * dmy3,  dtau4, hA4, cp4, cm4, cpl4)
    dmz4  = gksl_step_2x2(m_z  + dt * dmz3,  dtau4, hA4, cp4, cm4, cpl4)

    r_next = r + (dt / 6.0) * (kr1 + 2.0 * kr2 + 2.0 * kr3 + kr4)
    v_next = v + (dt / 6.0) * (kv1 + 2.0 * kv2 + 2.0 * kv3 + kv4)
    a_next = max(a_bin + (dt / 6.0) * (ka1 + 2.0 * ka2 + 2.0 * ka3 + ka4), p.a_merger)
    phi_next = phi_bin + (dt / 6.0) * (kp1 + 2.0 * kp2 + 2.0 * kp3 + kp4)

    rho_next = rho + (dt / 6.0) * (drho1 + 2.0 * drho2 + 2.0 * drho3 + drho4)
    rho_herm = 0.5 * (rho_next + rho_next')
    tr_val = real(rho_herm[1,1] + rho_herm[2,2] + rho_herm[3,3] + rho_herm[4,4])
    rho_norm = rho_herm / max(tr_val, 1e-15)

    mid_next = m_id + (dt / 6.0) * (dmid1 + 2.0 * dmid2 + 2.0 * dmid3 + dmid4)
    mx_next  = m_x  + (dt / 6.0) * (dmx1  + 2.0 * dmx2  + 2.0 * dmx3  + dmx4)
    my_next  = m_y  + (dt / 6.0) * (dmy1  + 2.0 * dmy2  + 2.0 * dmy3  + dmy4)
    mz_next  = m_z  + (dt / 6.0) * (dmz1  + 2.0 * dmz2  + 2.0 * dmz3  + dmz4)

    return r_next, v_next, a_next, phi_next, rho_norm, mid_next, mx_next, my_next, mz_next
end

# ------------------------------------------------------------------------------
# 8. Eigensolvers Zero-Allocation, Bell-CHSH, QFI (Centrada), Fidelidade e OTOC
# ------------------------------------------------------------------------------
@inline function herm4_eigen(M::SMatrix{4,4,ComplexF64,16})
    d1 = real(M[1,1]); d2 = real(M[2,2]); d3 = real(M[3,3]); d4 = real(M[4,4])
    a12 = M[1,2]; a13 = M[1,3]; a14 = M[1,4]
    a23 = M[2,3]; a24 = M[2,4]; a34 = M[3,4]

    v1 = SVector{4,ComplexF64}(1.0+0im, 0.0+0im, 0.0+0im, 0.0+0im)
    v2 = SVector{4,ComplexF64}(0.0+0im, 1.0+0im, 0.0+0im, 0.0+0im)
    v3 = SVector{4,ComplexF64}(0.0+0im, 0.0+0im, 1.0+0im, 0.0+0im)
    v4 = SVector{4,ComplexF64}(0.0+0im, 0.0+0im, 0.0+0im, 1.0+0im)

    for _ in 1:8
        r = abs(a12)
        if r > 1e-15
            u = a12 / r; uc = conj(u)
            tau = (d2 - d1) / (2.0 * r)
            t = (tau >= 0.0 ? 1.0 : -1.0) / (abs(tau) + sqrt(1.0 + tau * tau))
            c = 1.0 / sqrt(1.0 + t * t); s = c * t
            d1 -= t * r; d2 += t * r; a12 = 0.0 + 0im
            x = uc * a13; y = a23; a13 = c * x - s * y; a23 = s * x + c * y
            x = uc * a14; y = a24; a14 = c * x - s * y; a24 = s * x + c * y
            nv1 = c * v1 - (s * uc) * v2; nv2 = (s * u) * v1 + c * v2; v1 = nv1; v2 = nv2
        end
        r = abs(a13)
        if r > 1e-15
            u = a13 / r; uc = conj(u)
            tau = (d3 - d1) / (2.0 * r)
            t = (tau >= 0.0 ? 1.0 : -1.0) / (abs(tau) + sqrt(1.0 + tau * tau))
            c = 1.0 / sqrt(1.0 + t * t); s = c * t
            d1 -= t * r; d3 += t * r; a13 = 0.0 + 0im
            x = uc * a12; y = conj(a23); a12 = c * x - s * y; a23 = conj(s * x + c * y)
            x = uc * a14; y = a34; a14 = c * x - s * y; a34 = s * x + c * y
            nv1 = c * v1 - (s * uc) * v3; nv3 = (s * u) * v1 + c * v3; v1 = nv1; v3 = nv3
        end
        r = abs(a14)
        if r > 1e-15
            u = a14 / r; uc = conj(u)
            tau = (d4 - d1) / (2.0 * r)
            t = (tau >= 0.0 ? 1.0 : -1.0) / (abs(tau) + sqrt(1.0 + tau * tau))
            c = 1.0 / sqrt(1.0 + t * t); s = c * t
            d1 -= t * r; d4 += t * r; a14 = 0.0 + 0im
            x = uc * a12; y = conj(a24); a12 = c * x - s * y; a24 = conj(s * x + c * y)
            x = uc * a13; y = conj(a34); a13 = c * x - s * y; a34 = conj(s * x + c * y)
            nv1 = c * v1 - (s * uc) * v4; nv4 = (s * u) * v1 + c * v4; v1 = nv1; v4 = nv4
        end
        r = abs(a23)
        if r > 1e-15
            u = a23 / r; uc = conj(u)
            tau = (d3 - d2) / (2.0 * r)
            t = (tau >= 0.0 ? 1.0 : -1.0) / (abs(tau) + sqrt(1.0 + tau * tau))
            c = 1.0 / sqrt(1.0 + t * t); s = c * t
            d2 -= t * r; d3 += t * r; a23 = 0.0 + 0im
            x = uc * conj(a12); y = conj(a13); a12 = conj(c * x - s * y); a13 = conj(s * x + c * y)
            x = uc * a24; y = a34; a24 = c * x - s * y; a34 = s * x + c * y
            nv2 = c * v2 - (s * uc) * v3; nv3 = (s * u) * v2 + c * v3; v2 = nv2; v3 = nv3
        end
        r = abs(a24)
        if r > 1e-15
            u = a24 / r; uc = conj(u)
            tau = (d4 - d2) / (2.0 * r)
            t = (tau >= 0.0 ? 1.0 : -1.0) / (abs(tau) + sqrt(1.0 + tau * tau))
            c = 1.0 / sqrt(1.0 + t * t); s = c * t
            d2 -= t * r; d4 += t * r; a24 = 0.0 + 0im
            x = uc * conj(a12); y = conj(a14); a12 = conj(c * x - s * y); a14 = conj(s * x + c * y)
            x = uc * conj(a23); y = conj(a34); a23 = conj(c * x - s * y); a34 = conj(s * x + c * y)
            nv2 = c * v2 - (s * uc) * v4; nv4 = (s * u) * v2 + c * v4; v2 = nv2; v4 = nv4
        end
        r = abs(a34)
        if r > 1e-15
            u = a34 / r; uc = conj(u)
            tau = (d4 - d3) / (2.0 * r)
            t = (tau >= 0.0 ? 1.0 : -1.0) / (abs(tau) + sqrt(1.0 + tau * tau))
            c = 1.0 / sqrt(1.0 + t * t); s = c * t
            d3 -= t * r; d4 += t * r; a34 = 0.0 + 0im
            x = uc * conj(a13); y = conj(a14); a13 = conj(c * x - s * y); a14 = conj(s * x + c * y)
            x = uc * conj(a23); y = conj(a24); a23 = conj(c * x - s * y); a24 = conj(s * x + c * y)
            nv3 = c * v3 - (s * uc) * v4; nv4 = (s * u) * v3 + c * v4; v3 = nv3; v4 = nv4
        end
    end

    V = SMatrix{4,4,ComplexF64,16}(
        v1[1], v1[2], v1[3], v1[4],
        v2[1], v2[2], v2[3], v2[4],
        v3[1], v3[2], v3[3], v3[4],
        v4[1], v4[2], v4[3], v4[4]
    )
    return (d1, d2, d3, d4), V
end

@inline function sym3_top2_eigenvalues(M::SMatrix{3,3,Float64,9})
    d1 = M[1,1]; d2 = M[2,2]; d3 = M[3,3]
    a12 = M[1,2]; a13 = M[1,3]; a23 = M[2,3]

    for _ in 1:6
        if abs(a12) > 1e-15
            tau = (d2 - d1) / (2.0 * a12)
            t = (tau >= 0.0 ? 1.0 : -1.0) / (abs(tau) + sqrt(1.0 + tau * tau))
            c = 1.0 / sqrt(1.0 + t * t); s = c * t
            d1 -= t * a12; d2 += t * a12; a12 = 0.0
            x = a13; y = a23; a13 = c * x - s * y; a23 = s * x + c * y
        end
        if abs(a13) > 1e-15
            tau = (d3 - d1) / (2.0 * a13)
            t = (tau >= 0.0 ? 1.0 : -1.0) / (abs(tau) + sqrt(1.0 + tau * tau))
            c = 1.0 / sqrt(1.0 + t * t); s = c * t
            d1 -= t * a13; d3 += t * a13; a13 = 0.0
            x = a12; y = a23; a12 = c * x - s * y; a23 = s * x + c * y
        end
        if abs(a23) > 1e-15
            tau = (d3 - d2) / (2.0 * a23)
            t = (tau >= 0.0 ? 1.0 : -1.0) / (abs(tau) + sqrt(1.0 + tau * tau))
            c = 1.0 / sqrt(1.0 + t * t); s = c * t
            d2 -= t * a23; d3 += t * a23; a23 = 0.0
            x = a12; y = a13; a12 = c * x - s * y; a13 = s * x + c * y
        end
    end

    if d1 < d2; d1, d2 = d2, d1; end
    if d2 < d3; d2, d3 = d3, d2; end
    if d1 < d2; d1, d2 = d2, d1; end
    return max(d1, 0.0), max(d2, 0.0)
end

@inline function compute_bell_chsh(rho::SMatrix{4,4,ComplexF64,16})
    sx = SMatrix{2,2,ComplexF64,4}(0.0+0im, 1.0+0im, 1.0+0im, 0.0+0im)
    sy = SMatrix{2,2,ComplexF64,4}(0.0+0im, 0.0+1im, 0.0-1im, 0.0+0im)
    sz = SMatrix{2,2,ComplexF64,4}(1.0+0im, 0.0+0im, 0.0+0im, -1.0+0im)
    paulis = (sx, sy, sz)

    T = @MMatrix zeros(Float64, 3, 3)
    for i in 1:3, j in 1:3
        P_ij = kron2(paulis[i], paulis[j])
        acc = 0.0
        for a in 1:4, b in 1:4
            acc += real(rho[a, b] * P_ij[b, a])
        end
        T[i, j] = acc
    end
    Tm = SMatrix{3,3,Float64,9}(T)
    M = transpose(Tm) * Tm
    l1, l2 = sym3_top2_eigenvalues(M)
    return 2.0 * sqrt(l1 + l2)
end

@inline function compute_quantum_fisher_info_centered(
    rho::SMatrix{4,4,ComplexF64,16},
    rho_plus::SMatrix{4,4,ComplexF64,16},
    rho_minus::SMatrix{4,4,ComplexF64,16},
    delta_theta::Float64
)
    drho = (rho_plus - rho_minus) / (2.0 * delta_theta)
    evals, V = herm4_eigen(rho)
    G = V' * drho * V

    fq = 0.0
    for j in 1:4, k in 1:4
        denom = max(evals[j], 0.0) + max(evals[k], 0.0)
        if denom > 1e-11
            fq += 2.0 * abs2(G[j, k]) / denom
        end
    end
    return max(fq, 0.0)
end

@inline function compute_uhlmann_fidelity(
    rho0::SMatrix{4,4,ComplexF64,16},
    rho1::SMatrix{4,4,ComplexF64,16}
)
    evals0, V0 = herm4_eigen(rho0)
    s1 = ComplexF64(sqrt(max(evals0[1], 0.0)), 0.0)
    s2 = ComplexF64(sqrt(max(evals0[2], 0.0)), 0.0)
    s3 = ComplexF64(sqrt(max(evals0[3], 0.0)), 0.0)
    s4 = ComplexF64(sqrt(max(evals0[4], 0.0)), 0.0)
    D_sqrt = SMatrix{4,4,ComplexF64,16}(
        s1, 0.0+0im, 0.0+0im, 0.0+0im,
        0.0+0im, s2, 0.0+0im, 0.0+0im,
        0.0+0im, 0.0+0im, s3, 0.0+0im,
        0.0+0im, 0.0+0im, 0.0+0im, s4
    )
    sqrt_rho0 = V0 * D_sqrt * V0'
    M = sqrt_rho0 * rho1 * sqrt_rho0
    M_herm = 0.5 * (M + M')
    mu, _ = herm4_eigen(M_herm)
    tr_sqrt = sqrt(max(mu[1], 0.0)) + sqrt(max(mu[2], 0.0)) +
              sqrt(max(mu[3], 0.0)) + sqrt(max(mu[4], 0.0))
    return clamp(tr_sqrt * tr_sqrt, 0.0, 1.0)
end

@inline function partial_transpose_A(rho::SMatrix{4,4,ComplexF64,16})
    return SMatrix{4,4,ComplexF64,16}(
        rho[1,1], rho[2,1], rho[1,3], rho[2,3],
        rho[1,2], rho[2,2], rho[1,4], rho[2,4],
        rho[3,1], rho[4,1], rho[3,3], rho[4,3],
        rho[3,2], rho[4,2], rho[3,4], rho[4,4]
    )
end

@inline function compute_otoc_scrambling(
    m_id::SMatrix{2,2,ComplexF64,4},
    m_x::SMatrix{2,2,ComplexF64,4},
    m_y::SMatrix{2,2,ComplexF64,4},
    m_z::SMatrix{2,2,ComplexF64,4}
)
    c0 = 0.5 * real(m_id[1,1] - m_id[2,2])
    cx = 0.5 * real(m_x[1,1]  - m_x[2,2])
    cy = 0.5 * real(m_y[1,1]  - m_y[2,2])
    cz = 0.5 * real(m_z[1,1]  - m_z[2,2])

    sx = SMatrix{2,2,ComplexF64,4}(0.0+0im, 1.0+0im, 1.0+0im, 0.0+0im)
    sy = SMatrix{2,2,ComplexF64,4}(0.0+0im, 0.0+1im, 0.0-1im, 0.0+0im)
    sz = SMatrix{2,2,ComplexF64,4}(1.0+0im, 0.0+0im, 0.0+0im, -1.0+0im)
    id2 = SMatrix{2,2,ComplexF64,4}(1.0+0im, 0.0+0im, 0.0+0im, 1.0+0im)

    w_t = c0 * id2 + cx * sx + cy * sy + cz * sz
    prod = w_t * sz * w_t * sz
    f_otoc = 0.5 * real(prod[1,1] + prod[2,2])
    return clamp(1.0 - f_otoc, 0.0, 2.0)
end

@inline function quantum_metrics_all(
    rho::SMatrix{4,4,ComplexF64,16},
    m_id::SMatrix{2,2,ComplexF64,4},
    m_x::SMatrix{2,2,ComplexF64,4},
    m_y::SMatrix{2,2,ComplexF64,4},
    m_z::SMatrix{2,2,ComplexF64,4}
)
    rho_ta = partial_transpose_A(rho)
    (l1, l2, l3, l4), _ = herm4_eigen(rho_ta)
    tr_norm = abs(l1) + abs(l2) + abs(l3) + abs(l4)
    e_neg = max(0.0, log2(max(tr_norm, 1.0)))

    (e1, e2, e3, e4), _ = herm4_eigen(rho)
    s_ab = 0.0
    for ev in (e1, e2, e3, e4)
        if ev > 1e-14
            s_ab -= ev * log2(ev)
        end
    end

    a00 = real(rho[1,1] + rho[2,2]); a11 = real(rho[3,3] + rho[4,4])
    a01 = rho[1,3] + rho[2,4]
    disc_a = sqrt(max(0.0, (a00 - a11)^2 + 4.0 * abs2(a01)))
    la1 = 0.5 * (a00 + a11 + disc_a); la2 = 0.5 * (a00 + a11 - disc_a)
    s_a = (la1 > 1e-14 ? -la1 * log2(la1) : 0.0) + (la2 > 1e-14 ? -la2 * log2(la2) : 0.0)

    b00 = real(rho[1,1] + rho[3,3]); b11 = real(rho[2,2] + rho[4,4])
    b01 = rho[1,2] + rho[3,4]
    disc_b = sqrt(max(0.0, (b00 - b11)^2 + 4.0 * abs2(b01)))
    lb1 = 0.5 * (b00 + b11 + disc_b); lb2 = 0.5 * (b00 + b11 - disc_b)
    s_b = (lb1 > 1e-14 ? -lb1 * log2(lb1) : 0.0) + (lb2 > 1e-14 ? -lb2 * log2(lb2) : 0.0)

    mut_info = max(0.0, s_a + s_b - s_ab)
    c_otoc   = compute_otoc_scrambling(m_id, m_x, m_y, m_z)
    s_chsh   = compute_bell_chsh(rho)
    return e_neg, s_a, mut_info, c_otoc, s_chsh
end

@inline function initial_quantum_states()
    rho0 = SMatrix{4,4,ComplexF64,16}(
        0.0+0im,  0.0+0im,  0.0+0im, 0.0+0im,
        0.0+0im,  0.5+0im, -0.5+0im, 0.0+0im,
        0.0+0im, -0.5+0im,  0.5+0im, 0.0+0im,
        0.0+0im,  0.0+0im,  0.0+0im, 0.0+0im
    )
    m_id = SMatrix{2,2,ComplexF64,4}(1.0+0im, 0.0+0im, 0.0+0im, 1.0+0im)
    m_x  = SMatrix{2,2,ComplexF64,4}(0.0+0im, 1.0+0im, 1.0+0im, 0.0+0im)
    m_y  = SMatrix{2,2,ComplexF64,4}(0.0+0im, 0.0+1im, 0.0-1im, 0.0+0im)
    m_z  = SMatrix{2,2,ComplexF64,4}(1.0+0im, 0.0+0im, 0.0+0im, -1.0+0im)
    return rho0, m_id, m_x, m_y, m_z
end

# ------------------------------------------------------------------------------
# 9. Kernel CUDA Principal (Órbita + Lindblad + OTOC + Bell-CHSH + QFI Centrada)
# ------------------------------------------------------------------------------
function rqi_circumbinary_chunk_kernel!(
    r0_chunk, z0_grid,
    out_outcome, out_eneg, out_tesd, out_otoc, out_chsh, out_qfi, out_mut, out_tau, out_rho,
    p::SimParams, chunk_nx::Int32, nz::Int32
)
    ix = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    iz = (blockIdx().y - 1) * blockDim().y + threadIdx().y

    if ix <= chunk_nx && iz <= nz
        r0 = r0_chunk[ix]
        z0 = z0_grid[iz]

        r_sph = sqrt(r0 * r0 + z0 * z0)
        v_phi = 0.93 * sqrt(1.0 / max(r_sph, 4.0))
        v_z0  = 0.07 * (z0 / max(r_sph, 1.0))

        r_vec = SVector{3,Float64}(r0, 0.0, z0)
        v_vec = SVector{3,Float64}(0.0, v_phi, v_z0)
        a_bin = p.a0
        phi_bin = 0.0

        rho, m_id, m_x, m_y, m_z = initial_quantum_states()

        # Diferenças finitas centradas em epsilon_RR +/- delta_theta (delta_theta = 10^-4)
        delta_theta = 1e-4
        p_plus  = with_rad_reaction(p, p.rad_reaction + delta_theta)
        p_minus = with_rad_reaction(p, p.rad_reaction - delta_theta)

        r_p = r_vec; v_p = v_vec; a_p = a_bin; phi_p = phi_bin; rho_p = rho
        r_m = r_vec; v_m = v_vec; a_m = a_bin; phi_m = phi_bin; rho_m = rho
        plus_active  = p.compute_qfi
        minus_active = p.compute_qfi

        outcome = Int32(3)
        t_esd   = -1.0
        tau_acc = 0.0

        for step in 1:p.n_steps
            tau_acc += proper_time_rate_binary(r_vec, v_vec, a_bin, phi_bin, p) * p.dt
            r_vec, v_vec, a_bin, phi_bin, rho, m_id, m_x, m_y, m_z = coupled_rk4_step_all(
                r_vec, v_vec, a_bin, phi_bin, rho, m_id, m_x, m_y, m_z, p
            )

            if plus_active
                r_p, v_p, a_p, phi_p, rho_p = coupled_rk4_step_orbital_rho(
                    r_p, v_p, a_p, phi_p, rho_p, p_plus
                )
                r1p, _, r2p, _ = binary_bh_states(a_p, phi_p, p_plus)
                if sqrt(dot(r_p - r1p, r_p - r1p)) <= p.r_cap1 ||
                   sqrt(dot(r_p - r2p, r_p - r2p)) <= p.r_cap2 ||
                   sqrt(dot(r_p, r_p)) >= p.r_esc
                    plus_active = false
                end
            end

            if minus_active
                r_m, v_m, a_m, phi_m, rho_m = coupled_rk4_step_orbital_rho(
                    r_m, v_m, a_m, phi_m, rho_m, p_minus
                )
                r1m, _, r2m, _ = binary_bh_states(a_m, phi_m, p_minus)
                if sqrt(dot(r_m - r1m, r_m - r1m)) <= p.r_cap1 ||
                   sqrt(dot(r_m - r2m, r_m - r2m)) <= p.r_cap2 ||
                   sqrt(dot(r_m, r_m)) >= p.r_esc
                    minus_active = false
                end
            end

            if t_esd < 0.0 && (step % Int32(12) == Int32(0))
                en_now, _, _, _, _ = quantum_metrics_all(rho, m_id, m_x, m_y, m_z)
                if en_now <= p.eps_esd
                    t_esd = step * p.dt
                end
            end

            r1, _, r2, _ = binary_bh_states(a_bin, phi_bin, p)
            d1 = sqrt(dot(r_vec - r1, r_vec - r1))
            d2 = sqrt(dot(r_vec - r2, r_vec - r2))
            r_now = sqrt(dot(r_vec, r_vec))

            if d1 <= p.r_cap1
                outcome = Int32(1)
                break
            elseif d2 <= p.r_cap2
                outcome = Int32(2)
                break
            elseif r_now >= p.r_esc
                outcome = Int32(4)
                break
            end
        end

        en_fin, _, mut_fin, otoc_fin, chsh_fin = quantum_metrics_all(rho, m_id, m_x, m_y, m_z)
        qfi_fin = p.compute_qfi ? compute_quantum_fisher_info_centered(rho, rho_p, rho_m, delta_theta) : 0.0

        if t_esd < 0.0 && en_fin <= p.eps_esd
            t_esd = p.n_steps * p.dt
        end

        out_outcome[ix, iz] = outcome
        out_eneg[ix, iz]    = en_fin
        out_tesd[ix, iz]    = t_esd
        out_otoc[ix, iz]    = otoc_fin
        out_chsh[ix, iz]    = chsh_fin
        out_qfi[ix, iz]     = qfi_fin
        out_mut[ix, iz]     = mut_fin
        out_tau[ix, iz]     = tau_acc
        out_rho[ix, iz]     = rho
    end
    return nothing
end

# ------------------------------------------------------------------------------
# 10. Kernels CUDA para Parâmetro de Wada (W) e Expoente de Incerteza (alpha)
# ------------------------------------------------------------------------------
function basin_active_mask_kernel!(basin, state_counts, nx::Int32, nz::Int32)
    ix = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    iz = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    if ix <= nx && iz <= nz
        st = basin[ix, iz]
        if Int32(1) <= st <= Int32(4)
            CUDA.atomic_add!(pointer(state_counts, st), Int32(1))
        end
    end
    return nothing
end

function grebogi_uncertainty_and_wada_kernel!(
    basin,
    d_tested,
    d_uncertain,
    d_bnd_total,
    d_bnd_wada,
    active_mask::UInt8,
    wada_radius::Int32,
    nx::Int32,
    nz::Int32
)
    ix = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    iz = (blockIdx().y - 1) * blockDim().y + threadIdx().y

    if ix <= nx && iz <= nz
        c = basin[ix, iz]
        if Int32(1) <= c <= Int32(4)
            scales = (Int32(1), Int32(2), Int32(4), Int32(8), Int32(16))
            for k in 1:5
                s = scales[k]
                if ix > s && ix <= nx - s && iz > s && iz <= nz - s
                    CUDA.atomic_add!(pointer(d_tested, k), Int32(1))
                    is_unc = (basin[ix - s, iz] != c) ||
                             (basin[ix + s, iz] != c) ||
                             (basin[ix, iz - s] != c) ||
                             (basin[ix, iz + s] != c)
                    if is_unc
                        CUDA.atomic_add!(pointer(d_uncertain, k), Int32(1))
                    end
                end
            end

            if ix > wada_radius && ix <= nx - wada_radius && iz > wada_radius && iz <= nz - wada_radius
                is_slim_bnd = (basin[ix - Int32(1), iz] != c) ||
                              (basin[ix + Int32(1), iz] != c) ||
                              (basin[ix, iz - Int32(1)] != c) ||
                              (basin[ix, iz + Int32(1)] != c)
                if is_slim_bnd
                    CUDA.atomic_add!(pointer(d_bnd_total, c), Int32(1))
                    mask = UInt8(0)
                    for dx in (-wada_radius):wada_radius, dz in (-wada_radius):wada_radius
                        nb = basin[ix + dx, iz + dz]
                        if Int32(1) <= nb <= Int32(4)
                            mask |= (UInt8(1) << (nb - Int32(1)))
                        end
                    end
                    if (mask & active_mask) == active_mask
                        CUDA.atomic_add!(pointer(d_bnd_wada, c), Int32(1))
                    end
                end
            end
        end
    end
    return nothing
end

function ols_uncertainty_exponent(eps_vals::Vector{Float64}, f_vals::Vector{Float64})
    xs = Float64[]
    ys = Float64[]
    for i in 1:min(4, length(eps_vals))
        if f_vals[i] > 1e-12 && f_vals[i] < 1.0 - 1e-12
            push!(xs, log(eps_vals[i]))
            push!(ys, log(f_vals[i]))
        end
    end
    n = length(xs)
    if n < 2
        return 0.0, 0.0, 0.0
    end
    xm = sum(xs) / n
    ym = sum(ys) / n
    sxx = sum((x - xm)^2 for x in xs)
    syy = sum((y - ym)^2 for y in ys)
    sxy = sum((xs[i] - xm) * (ys[i] - ym) for i in 1:n)
    if sxx <= 1e-15
        return 0.0, 0.0, 0.0
    end
    alpha = clamp(sxy / sxx, 0.0, 1.0)
    r2 = syy > 1e-15 ? clamp((sxy^2) / (sxx * syy), 0.0, 1.0) : 1.0
    rss = sum((ys[i] - (ym + alpha * (xs[i] - xm)))^2 for i in 1:n)
    se_alpha = n > 2 ? sqrt(max(rss / (n - 2), 0.0) / sxx) : 0.0
    return alpha, se_alpha, r2
end

function compute_all_basin_diagnostics(
    basin_mat::Matrix{Int32},
    dr::Float64;
    box_size::Int = 5
)
    nx, nz = size(basin_mat)
    wada_radius = nx >= 500 ? Int32(3) : Int32(2)

    nbx = div(nx, box_size)
    nbz = div(nz, box_size)
    total_boxes = nbx * nbz
    sb_sum = 0.0
    boundary_boxes = 0
    wada3_boxes = 0

    for bx in 1:nbx, bz in 1:nbz
        xs = (bx - 1) * box_size + 1
        zs = (bz - 1) * box_size + 1
        sub = @view basin_mat[xs:(xs + box_size - 1), zs:(zs + box_size - 1)]
        n_tot = length(sub)

        s_box = 0.0
        n_states = 0
        for state_id in Int32(1):Int32(4)
            c = count(==(state_id), sub)
            if c > 0
                prob = c / n_tot
                s_box -= prob * log(prob)
                n_states += 1
            end
        end
        sb_sum += s_box
        if n_states > 1
            boundary_boxes += 1
            if n_states >= 3
                wada3_boxes += 1
            end
        end
    end

    # Definição canônica de Daza et al. (2016, Eq. 4): S_bb = S_b / N_b
    sb     = sb_sum / max(total_boxes, 1)
    sbb    = boundary_boxes > 0 ? (sb / boundary_boxes) : 0.0
    w_box3 = boundary_boxes > 0 ? (wada3_boxes / boundary_boxes) : 0.0

    scales_int = [1, 2, 4, 8, 16]
    eps_vals = [s * dr for s in scales_int]
    tested_h = zeros(Int32, 5)
    unc_h    = zeros(Int32, 5)
    bnd_tot  = zeros(Int32, 4)
    bnd_wada = zeros(Int32, 4)
    st_cnt   = zeros(Int32, 4)

    if CUDA.functional()
        d_basin = CuArray(basin_mat)
        d_st    = CUDA.zeros(Int32, 4)
        threads = (16, 16)
        blocks  = (cld(nx, threads[1]), cld(nz, threads[2]))

        @cuda threads=threads blocks=blocks basin_active_mask_kernel!(
            d_basin, d_st, Int32(nx), Int32(nz)
        )
        CUDA.synchronize()
        st_cnt = Array(d_st)

        active_mask = UInt8(0)
        for b in 1:4
            if st_cnt[b] > 0
                active_mask |= (UInt8(1) << (b - 1))
            end
        end

        d_tested = CUDA.zeros(Int32, 5)
        d_unc    = CUDA.zeros(Int32, 5)
        d_btot   = CUDA.zeros(Int32, 4)
        d_bwada  = CUDA.zeros(Int32, 4)

        @cuda threads=threads blocks=blocks grebogi_uncertainty_and_wada_kernel!(
            d_basin, d_tested, d_unc, d_btot, d_bwada,
            active_mask, wada_radius, Int32(nx), Int32(nz)
        )
        CUDA.synchronize()

        tested_h = Array(d_tested)
        unc_h    = Array(d_unc)
        bnd_tot  = Array(d_btot)
        bnd_wada = Array(d_bwada)
    else
        for b in 1:4
            st_cnt[b] = Int32(count(==(Int32(b)), basin_mat))
        end
        active_mask = UInt8(0)
        for b in 1:4
            st_cnt[b] > 0 && (active_mask |= (UInt8(1) << (b - 1)))
        end
        wr = Int(wada_radius)
        for ix in 1:nx, iz in 1:nz
            c = basin_mat[ix, iz]
            (1 <= c <= 4) || continue
            for (k, s) in enumerate(scales_int)
                if ix > s && ix <= nx - s && iz > s && iz <= nz - s
                    tested_h[k] += 1
                    if basin_mat[ix - s, iz] != c || basin_mat[ix + s, iz] != c ||
                       basin_mat[ix, iz - s] != c || basin_mat[ix, iz + s] != c
                        unc_h[k] += 1
                    end
                end
            end
            if ix > wr && ix <= nx - wr && iz > wr && iz <= nz - wr
                if basin_mat[ix - 1, iz] != c || basin_mat[ix + 1, iz] != c ||
                   basin_mat[ix, iz - 1] != c || basin_mat[ix, iz + 1] != c
                    bnd_tot[c] += 1
                    mask = UInt8(0)
                    for dx in (-wr):wr, dz in (-wr):wr
                        nb = basin_mat[ix + dx, iz + dz]
                        (1 <= nb <= 4) && (mask |= (UInt8(1) << (nb - 1)))
                    end
                    if (mask & active_mask) == active_mask
                        bnd_wada[c] += 1
                    end
                end
            end
        end
    end

    f_eps = [tested_h[k] > 0 ? Float64(unc_h[k]) / Float64(tested_h[k]) : 0.0 for k in 1:5]
    alpha, se_alpha, r2_alpha = ols_uncertainty_exponent(eps_vals, f_eps)
    d_box = 2.0 - alpha

    n_active = count(>(0), st_cnt)
    w_daza = 0.0
    if n_active >= 3
        w_sum = 0.0
        w_cnt = 0
        for b in 1:4
            if st_cnt[b] > 0 && bnd_tot[b] > 0
                w_sum += Float64(bnd_wada[b]) / Float64(bnd_tot[b])
                w_cnt += 1
            end
        end
        w_daza = w_cnt > 0 ? (w_sum / w_cnt) : 0.0
    end

    return (
        sb = sb, sbb = sbb, alpha = alpha, se_alpha = se_alpha,
        r2_alpha = r2_alpha, d_box = d_box, w_daza = w_daza, w_box3 = w_box3,
        n_active = n_active, eps_vals = eps_vals, f_eps = f_eps
    )
end

# ------------------------------------------------------------------------------
# 11. Execução em GPU com Checkpoint Incremental
# ------------------------------------------------------------------------------
function execute_chunk_gpu_or_cpu(r0_sub::Vector{Float64}, z0_vec::Vector{Float64}, p::SimParams)
    cnx = length(r0_sub)
    nz  = length(z0_vec)

    if CUDA.functional()
        d_r0   = CuArray(r0_sub)
        d_z0   = CuArray(z0_vec)
        d_out  = CUDA.zeros(Int32, cnx, nz)
        d_en   = CUDA.zeros(Float64, cnx, nz)
        d_esd  = CUDA.zeros(Float64, cnx, nz)
        d_otoc = CUDA.zeros(Float64, cnx, nz)
        d_chsh = CUDA.zeros(Float64, cnx, nz)
        d_qfi  = CUDA.zeros(Float64, cnx, nz)
        d_mut  = CUDA.zeros(Float64, cnx, nz)
        d_tau  = CUDA.zeros(Float64, cnx, nz)
        d_rho  = CuArray{SMatrix{4,4,ComplexF64,16}}(undef, cnx, nz)

        threads = (16, 16)
        blocks  = (cld(cnx, threads[1]), cld(nz, threads[2]))
        @cuda threads=threads blocks=blocks rqi_circumbinary_chunk_kernel!(
            d_r0, d_z0, d_out, d_en, d_esd, d_otoc, d_chsh, d_qfi, d_mut, d_tau, d_rho,
            p, Int32(cnx), Int32(nz)
        )
        CUDA.synchronize()
        return Array(d_out), Array(d_en), Array(d_esd), Array(d_otoc), Array(d_chsh), Array(d_qfi), Array(d_mut), Array(d_tau), Array(d_rho)
    else
        out_m  = zeros(Int32, cnx, nz)
        en_m   = zeros(Float64, cnx, nz)
        esd_m  = zeros(Float64, cnx, nz)
        otoc_m = zeros(Float64, cnx, nz)
        chsh_m = zeros(Float64, cnx, nz)
        qfi_m  = zeros(Float64, cnx, nz)
        mut_m  = zeros(Float64, cnx, nz)
        tau_m  = zeros(Float64, cnx, nz)
        rho_m_arr = Matrix{SMatrix{4,4,ComplexF64,16}}(undef, cnx, nz)

        delta_theta = 1e-4
        p_plus  = with_rad_reaction(p, p.rad_reaction + delta_theta)
        p_minus = with_rad_reaction(p, p.rad_reaction - delta_theta)

        Threads.@threads for ix in 1:cnx
            for iz in 1:nz
                r0 = r0_sub[ix]; z0 = z0_vec[iz]
                r_sph = sqrt(r0^2 + z0^2)
                r_vec = SVector{3,Float64}(r0, 0.0, z0)
                v_vec = SVector{3,Float64}(0.0, 0.93 * sqrt(1.0 / max(r_sph, 4.0)), 0.07 * (z0 / max(r_sph, 1.0)))
                a_bin = p.a0; phi_bin = 0.0
                rho, m_id, m_x, m_y, m_z = initial_quantum_states()

                r_p = r_vec; v_p = v_vec; a_p = a_bin; phi_p = phi_bin; rho_p = rho
                r_m = r_vec; v_m = v_vec; a_m = a_bin; phi_m = phi_bin; rho_m = rho
                plus_active  = p.compute_qfi
                minus_active = p.compute_qfi
                outcome = Int32(3); t_esd = -1.0; tau_acc = 0.0

                for step in 1:p.n_steps
                    tau_acc += proper_time_rate_binary(r_vec, v_vec, a_bin, phi_bin, p) * p.dt
                    r_vec, v_vec, a_bin, phi_bin, rho, m_id, m_x, m_y, m_z = coupled_rk4_step_all(
                        r_vec, v_vec, a_bin, phi_bin, rho, m_id, m_x, m_y, m_z, p
                    )
                    if plus_active
                        r_p, v_p, a_p, phi_p, rho_p = coupled_rk4_step_orbital_rho(r_p, v_p, a_p, phi_p, rho_p, p_plus)
                        r1p, _, r2p, _ = binary_bh_states(a_p, phi_p, p_plus)
                        if sqrt(dot(r_p - r1p, r_p - r1p)) <= p.r_cap1 ||
                           sqrt(dot(r_p - r2p, r_p - r2p)) <= p.r_cap2 ||
                           sqrt(dot(r_p, r_p)) >= p.r_esc
                            plus_active = false
                        end
                    end
                    if minus_active
                        r_m, v_m, a_m, phi_m, rho_m = coupled_rk4_step_orbital_rho(r_m, v_m, a_m, phi_m, rho_m, p_minus)
                        r1m, _, r2m, _ = binary_bh_states(a_m, phi_m, p_minus)
                        if sqrt(dot(r_m - r1m, r_m - r1m)) <= p.r_cap1 ||
                           sqrt(dot(r_m - r2m, r_m - r2m)) <= p.r_cap2 ||
                           sqrt(dot(r_m, r_m)) >= p.r_esc
                            minus_active = false
                        end
                    end
                    if t_esd < 0.0 && (step % 12 == 0)
                        en_now, _, _, _, _ = quantum_metrics_all(rho, m_id, m_x, m_y, m_z)
                        en_now <= p.eps_esd && (t_esd = step * p.dt)
                    end
                    r1, _, r2, _ = binary_bh_states(a_bin, phi_bin, p)
                    if sqrt(dot(r_vec - r1, r_vec - r1)) <= p.r_cap1; outcome = Int32(1); break; end
                    if sqrt(dot(r_vec - r2, r_vec - r2)) <= p.r_cap2; outcome = Int32(2); break; end
                    if sqrt(dot(r_vec, r_vec)) >= p.r_esc; outcome = Int32(4); break; end
                end
                en_fin, _, mut_fin, otoc_fin, chsh_fin = quantum_metrics_all(rho, m_id, m_x, m_y, m_z)
                qfi_fin = p.compute_qfi ? compute_quantum_fisher_info_centered(rho, rho_p, rho_m, delta_theta) : 0.0
                (t_esd < 0.0 && en_fin <= p.eps_esd) && (t_esd = p.n_steps * p.dt)
                out_m[ix, iz] = outcome; en_m[ix, iz] = en_fin; esd_m[ix, iz] = t_esd
                otoc_m[ix, iz] = otoc_fin; chsh_m[ix, iz] = chsh_fin; qfi_m[ix, iz] = qfi_fin
                mut_m[ix, iz] = mut_fin; tau_m[ix, iz] = tau_acc; rho_m_arr[ix, iz] = rho
            end
        end
        return out_m, en_m, esd_m, otoc_m, chsh_m, qfi_m, mut_m, tau_m, rho_m_arr
    end
end

function run_grid_with_checkpoint(
    p::SimParams, label_tag::String, csv_path::String, ckpt_txt::String;
    nx::Int = 1000, nz::Int = 1000, chunk_rows::Int = 25
)
    r0_vec = collect(range(3.5, 28.0, length=nx))
    z0_vec = collect(range(-11.0, 11.0, length=nz))
    dr = r0_vec[2] - r0_vec[1]

    start_ix = read_grid_checkpoint(ckpt_txt, csv_path, nx, nz)
    if start_ix == 0
        open(csv_path, "w") do io
            println(io, "ix,iz,r0,z0,outcome,q_regime,E_N_final,t_ESD,C_OTOC_final,S_CHSH_final,QFI_rr,I_AB,tau_A")
            flush(io)
        end
    else
        @printf("-> [%s] Checkpoint encontrado: retomando da linha %d / %d\n", label_tag, start_ix + 1, nx)
    end

    ix_curr = start_ix + 1
    while ix_curr <= nx
        ix_end = min(ix_curr + chunk_rows - 1, nx)
        r0_sub = r0_vec[ix_curr:ix_end]
        out_c, en_c, esd_c, otoc_c, chsh_c, qfi_c, mut_c, tau_c, _ = execute_chunk_gpu_or_cpu(r0_sub, z0_vec, p)

        open(csv_path, "a") do io
            for local_i in eachindex(r0_sub)
                gx = ix_curr + local_i - 1
                for iz in eachindex(z0_vec)
                    # Limiar unificado eps_esd = 10^-4
                    q_reg = (out_c[local_i, iz] == Int32(1) || out_c[local_i, iz] == Int32(2)) ?
                            (en_c[local_i, iz] > p.eps_esd ? Int32(1) : Int32(2)) :
                            (en_c[local_i, iz] > p.eps_esd ? Int32(3) : Int32(4))
                    @printf(io, "%d,%d,%.5f,%.5f,%d,%d,%.6f,%.4f,%.6f,%.6f,%.6e,%.6f,%.4f\n",
                            gx, iz, r0_vec[gx], z0_vec[iz],
                            out_c[local_i, iz], q_reg, en_c[local_i, iz], esd_c[local_i, iz],
                            otoc_c[local_i, iz], chsh_c[local_i, iz], qfi_c[local_i, iz],
                            mut_c[local_i, iz], tau_c[local_i, iz])
                end
            end
            flush(io)
        end

        write_grid_checkpoint(ckpt_txt, ix_end, nx, nz)
        @printf("   [%s Checkpoint] Linhas %d..%d / %d salvas.\n", label_tag, ix_curr, ix_end, nx)
        ix_curr = ix_end + 1
    end

    out_full  = Matrix{Int32}(undef, nx, nz)
    q_full    = Matrix{Int32}(undef, nx, nz)
    en_full   = Matrix{Float64}(undef, nx, nz)
    otoc_full = Matrix{Float64}(undef, nx, nz)
    chsh_full = Matrix{Float64}(undef, nx, nz)
    qfi_full  = Matrix{Float64}(undef, nx, nz)

    open(csv_path, "r") do io
        readline(io)
        for line in eachline(io)
            it = eachsplit(line, ',')
            s1, st = iterate(it); gx = parse(Int, s1)
            s2, st = iterate(it, st); gz = parse(Int, s2)
            _, st  = iterate(it, st)
            _, st  = iterate(it, st)
            s5, st = iterate(it, st); out_full[gx, gz]  = parse(Int32, s5)
            s6, st = iterate(it, st); q_full[gx, gz]    = parse(Int32, s6)
            s7, st = iterate(it, st); en_full[gx, gz]   = parse(Float64, s7)
            _, st  = iterate(it, st)
            s9, st = iterate(it, st); otoc_full[gx, gz] = parse(Float64, s9)
            s10, st = iterate(it, st); chsh_full[gx, gz] = parse(Float64, s10)
            s11, _  = iterate(it, st); qfi_full[gx, gz]  = parse(Float64, s11)
        end
    end
    return out_full, q_full, en_full, otoc_full, chsh_full, qfi_full, dr
end

function save_trajectory_series_pn(filepath::String, r0::Float64, z0::Float64, p::SimParams)
    r_sph = sqrt(r0^2 + z0^2)
    r_vec = SVector{3,Float64}(r0, 0.0, z0)
    v_vec = SVector{3,Float64}(0.0, 0.93 * sqrt(1.0 / max(r_sph, 4.0)), 0.07 * (z0 / max(r_sph, 1.0)))
    a_bin = p.a0; phi_bin = 0.0
    rho, m_id, m_x, m_y, m_z = initial_quantum_states()
    tau_acc = 0.0

    open(filepath, "w") do io
        println(io, "t,tau_A,a_bin,r_A,z_A,E_N,C_OTOC,S_CHSH,S_A,I_AB")
        for step in 0:p.n_steps
            if step % 6 == 0
                en, sa, mut, otoc, chsh = quantum_metrics_all(rho, m_id, m_x, m_y, m_z)
                @printf(io, "%.4f,%.4f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n",
                        step * p.dt, tau_acc, a_bin, sqrt(dot(r_vec, r_vec)), r_vec[3],
                        en, otoc, chsh, sa, mut)
            end
            r1, _, r2, _ = binary_bh_states(a_bin, phi_bin, p)
            if sqrt(dot(r_vec - r1, r_vec - r1)) <= p.r_cap1 ||
               sqrt(dot(r_vec - r2, r_vec - r2)) <= p.r_cap2 ||
               sqrt(dot(r_vec, r_vec)) >= p.r_esc
                break
            end

            tau_acc += proper_time_rate_binary(r_vec, v_vec, a_bin, phi_bin, p) * p.dt
            r_vec, v_vec, a_bin, phi_bin, rho, m_id, m_x, m_y, m_z = coupled_rk4_step_all(
                r_vec, v_vec, a_bin, phi_bin, rho, m_id, m_x, m_y, m_z, p
            )
        end
        flush(io)
    end
end

# ------------------------------------------------------------------------------
# 12. Pipeline Completo
# ------------------------------------------------------------------------------
function run_and_save_all()
    dirs = create_output_tree("RQI_Circumbinary_1PN_vs_25PN_1000x1000")
    NX, NZ = 1000, 1000

    p_1pn  = build_params(rad_reaction=0.0, enable_tdil=true, compute_qfi=false)
    p_25pn = build_params(rad_reaction=1.0, enable_tdil=true, compute_qfi=true)

    println("=== [1/5] Grade 1000x1000 Conservativa EIH 1PN (Estática) ===")
    t0 = time()
    csv_1pn  = joinpath(dirs["basins"], "basin_grid_1pn_1000x1000.csv")
    ckpt_1pn = joinpath(dirs["ckpt"], "grid_1pn_checkpoint.txt")
    out_1pn, q_1pn, en_1pn, otoc_1pn, chsh_1pn, _, dr = run_grid_with_checkpoint(
        p_1pn, "1PN", csv_1pn, ckpt_1pn; nx=NX, nz=NZ, chunk_rows=25
    )
    diag_orb_1pn = compute_all_basin_diagnostics(out_1pn, dr; box_size=5)
    diag_q_1pn   = compute_all_basin_diagnostics(q_1pn, dr; box_size=5)
    @printf("1PN concluído em %.2f s | W_orb=%.4f, alpha_orb=%.4f | W_Q=%.4f, alpha_Q=%.4f\n",
            time() - t0, diag_orb_1pn.w_daza, diag_orb_1pn.alpha, diag_q_1pn.w_daza, diag_q_1pn.alpha)

    println("=== [2/5] Grade 1000x1000 Dissipativa 2.5PN + Bell-CHSH + QFI ===")
    t1 = time()
    csv_25pn  = joinpath(dirs["basins"], "basin_grid_25pn_1000x1000.csv")
    ckpt_25pn = joinpath(dirs["ckpt"], "grid_25pn_checkpoint.txt")
    out_25pn, q_25pn, en_25pn, otoc_25pn, chsh_25pn, qfi_25pn, _ = run_grid_with_checkpoint(
        p_25pn, "2.5PN", csv_25pn, ckpt_25pn; nx=NX, nz=NZ, chunk_rows=25
    )
    diag_orb_25pn = compute_all_basin_diagnostics(out_25pn, dr; box_size=5)
    diag_q_25pn   = compute_all_basin_diagnostics(q_25pn, dr; box_size=5)
    @printf("2.5PN concluído em %.2f s | W_orb=%.4f, alpha_orb=%.4f | W_Q=%.4f, alpha_Q=%.4f\n",
            time() - t1, diag_orb_25pn.w_daza, diag_orb_25pn.alpha, diag_q_25pn.w_daza, diag_q_25pn.alpha)

    n_tot = Float64(NX * NZ)
    orb_flip_frac   = count(i -> out_1pn[i] != out_25pn[i], eachindex(out_1pn)) / n_tot
    q_flip_frac     = count(i -> q_1pn[i]   != q_25pn[i],   eachindex(q_1pn))   / n_tot
    bell_viol_1pn   = count(>(2.0), chsh_1pn)  / n_tot
    bell_viol_25pn  = count(>(2.0), chsh_25pn) / n_tot
    mean_d_en       = sum(en_25pn .- en_1pn) / n_tot
    mean_d_otoc     = sum(otoc_25pn .- otoc_1pn) / n_tot
    mean_qfi_25pn   = sum(qfi_25pn) / n_tot

    diag_txt = joinpath(dirs["basins"], "comparative_1pn_vs_25pn_diagnostics.txt")
    open(diag_txt, "w") do io
        println(io, "=== COMPARATIVE FRACTAL, WADA, BELL-CHSH, QFI & R-TIPPING DIAGNOSTICS (1000x1000) ===")
        @printf(io, "Orb1PN_Sb=%.6f\nOrb1PN_Sbb=%.6e\nOrb1PN_alpha=%.6f\nOrb1PN_se_alpha=%.6f\nOrb1PN_R2=%.6f\nOrb1PN_dBox=%.6f\nOrb1PN_W_Daza=%.6f\nOrb1PN_W_box3=%.6f\n",
                diag_orb_1pn.sb, diag_orb_1pn.sbb, diag_orb_1pn.alpha, diag_orb_1pn.se_alpha, diag_orb_1pn.r2_alpha, diag_orb_1pn.d_box, diag_orb_1pn.w_daza, diag_orb_1pn.w_box3)
        @printf(io, "Q1PN_Sb=%.6f\nQ1PN_Sbb=%.6e\nQ1PN_alpha=%.6f\nQ1PN_se_alpha=%.6f\nQ1PN_R2=%.6f\nQ1PN_dBox=%.6f\nQ1PN_W_Daza=%.6f\nQ1PN_W_box3=%.6f\n",
                diag_q_1pn.sb, diag_q_1pn.sbb, diag_q_1pn.alpha, diag_q_1pn.se_alpha, diag_q_1pn.r2_alpha, diag_q_1pn.d_box, diag_q_1pn.w_daza, diag_q_1pn.w_box3)
        @printf(io, "Orb25PN_Sb=%.6f\nOrb25PN_Sbb=%.6e\nOrb25PN_alpha=%.6f\nOrb25PN_se_alpha=%.6f\nOrb25PN_R2=%.6f\nOrb25PN_dBox=%.6f\nOrb25PN_W_Daza=%.6f\nOrb25PN_W_box3=%.6f\n",
                diag_orb_25pn.sb, diag_orb_25pn.sbb, diag_orb_25pn.alpha, diag_orb_25pn.se_alpha, diag_orb_25pn.r2_alpha, diag_orb_25pn.d_box, diag_orb_25pn.w_daza, diag_orb_25pn.w_box3)
        @printf(io, "Q25PN_Sb=%.6f\nQ25PN_Sbb=%.6e\nQ25PN_alpha=%.6f\nQ25PN_se_alpha=%.6f\nQ25PN_R2=%.6f\nQ25PN_dBox=%.6f\nQ25PN_W_Daza=%.6f\nQ25PN_W_box3=%.6f\n",
                diag_q_25pn.sb, diag_q_25pn.sbb, diag_q_25pn.alpha, diag_q_25pn.se_alpha, diag_q_25pn.r2_alpha, diag_q_25pn.d_box, diag_q_25pn.w_daza, diag_q_25pn.w_box3)
        @printf(io, "Rtipping_orb_flip_fraction=%.6f\nRtipping_quantum_flip_fraction=%.6f\nRtipping_mean_delta_EN=%.6f\nRtipping_mean_delta_OTOC=%.6f\n",
                orb_flip_frac, q_flip_frac, mean_d_en, mean_d_otoc)
        @printf(io, "Bell_violation_fraction_1PN=%.6f\nBell_violation_fraction_25PN=%.6f\nMean_QFI_25PN=%.6e\n",
                bell_viol_1pn, bell_viol_25pn, mean_qfi_25pn)
        flush(io)
    end

    scaling_csv = joinpath(dirs["basins"], "uncertainty_scaling_1pn_vs_25pn.csv")
    open(scaling_csv, "w") do io
        println(io, "epsilon,f_eps_orb_1pn,f_eps_q_1pn,f_eps_orb_25pn,f_eps_q_25pn")
        for k in eachindex(diag_orb_1pn.eps_vals)
            @printf(io, "%.6f,%.6f,%.6f,%.6f,%.6f\n",
                    diag_orb_1pn.eps_vals[k],
                    diag_orb_1pn.f_eps[k], diag_q_1pn.f_eps[k],
                    diag_orb_25pn.f_eps[k], diag_q_25pn.f_eps[k])
        end
        flush(io)
    end

    println("=== [3/5] Séries Temporais Comparativas (1PN vs. 2.5PN + Bell-CHSH) ===")
    regimes = [
        ("grazing_plunge", 6.2,  2.3),
        ("cbd_dense",     16.5,  0.6),
        ("wada_edge",     11.4,  4.2)
    ]
    for (tag, r_init, z_init) in regimes
        save_trajectory_series_pn(joinpath(dirs["series"], "series_1pn_$(tag).csv"),  r_init, z_init, p_1pn)
        save_trajectory_series_pn(joinpath(dirs["series"], "series_25pn_$(tag).csv"), r_init, z_init, p_25pn)
    end

    println("=== [4/5] Suíte de Ablação Relativística (Redshift dtau/dt & Spin Lense-Thirring) ===")
    NX_ABL, NZ_ABL = 400, 400
    ablation_models = [
        ("full_25pn",      "Full GR + 2.5PN",           build_params(rad_reaction=1.0, enable_tdil=true,  chi1=0.75, chi2=0.55)),
        ("no_tdil_25pn",   "No Redshift (dtau/dt = 1)", build_params(rad_reaction=1.0, enable_tdil=false, chi1=0.75, chi2=0.55)),
        ("zero_spin_25pn", "Zero BH Spin (chi = 0)",    build_params(rad_reaction=1.0, enable_tdil=true,  chi1=0.0,  chi2=0.0)),
        ("static_1pn",     "Static 1PN Cavity",         build_params(rad_reaction=0.0, enable_tdil=true,  chi1=0.75, chi2=0.55))
    ]
    abl_summary_csv = joinpath(dirs["ablation"], "ablation_summary_table.csv")
    abl_tex_path    = joinpath(dirs["ablation"], "ablation_table.tex")
    open(abl_summary_csv, "w") do io_csv
        println(io_csv, "model_id,label,mean_EN,bell_viol_frac,mean_CHSH,mean_OTOC,Sb_Q,alpha_Q,W_Q")
        open(abl_tex_path, "w") do io_tex
            println(io_tex, "\\begin{table}[t]")
            println(io_tex, "\\centering")
            println(io_tex, "\\caption{Relativistic ablation diagnostics across \$400 \\times 400\$ circumbinary trajectories.}")
            println(io_tex, "\\label{tab:relativistic_ablation}")
            println(io_tex, "\\begin{tabular}{lccccccc}")
            println(io_tex, "\\hline\\hline")
            println(io_tex, "Model & \$\\langle E_{\\mathcal{N}} \\rangle\$ & \$P(S_{\\mathrm{CHSH}}>2)\$ & \$\\langle S_{\\mathrm{CHSH}} \\rangle\$ & \$\\langle C_{\\mathrm{OTOC}} \\rangle\$ & \$S_b^{(Q)}\$ & \$\\alpha_Q\$ & \$W_Q\$ \\\\")
            println(io_tex, "\\hline")

            for (mid, mlabel, mparams) in ablation_models
                m_csv  = joinpath(dirs["ablation"], "grid_ablation_$(mid)_400x400.csv")
                m_ckpt = joinpath(dirs["ckpt"], "ablation_$(mid)_checkpoint.txt")
                _, q_a, en_a, ot_a, ch_a, _, dr_a = run_grid_with_checkpoint(
                    mparams, "ABL:$mid", m_csv, m_ckpt; nx=NX_ABL, nz=NZ_ABL, chunk_rows=25
                )
                dq_a = compute_all_basin_diagnostics(q_a, dr_a; box_size=4)
                m_en   = sum(en_a) / length(en_a)
                b_frac = count(>(2.0), ch_a) / Float64(length(ch_a))
                m_chsh = sum(ch_a) / length(ch_a)
                m_otoc = sum(ot_a) / length(ot_a)

                @printf(io_csv, "%s,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n",
                        mid, mlabel, m_en, b_frac, m_chsh, m_otoc, dq_a.sb, dq_a.alpha, dq_a.w_daza)
                @printf(io_tex, "%s & %.3f & %.3f & %.3f & %.3f & %.3f & %.3f & %.3f \\\\\n",
                        mlabel, m_en, b_frac, m_chsh, m_otoc, dq_a.sb, dq_a.alpha, dq_a.w_daza)
            end
            println(io_tex, "\\hline\\hline")
            println(io_tex, "\\end{tabular}")
            println(io_tex, "\\end{table}")
        end
    end

    println("=== [5/5] Varredura Paramétrica Comparativa (1PN vs. 2.5PN + Bell + QFI + Fidelidade) ===")
    sweep_csv  = joinpath(dirs["sweeps"], "plasma_decoherence_sweep_1pn_vs_25pn.csv")
    sweep_ckpt = joinpath(dirs["ckpt"], "sweep_checkpoint_state.txt")
    gamma_vals = collect(range(0.005, 0.080, length=12))
    n_sw = length(gamma_vals)
    start_sw = read_sweep_checkpoint(sweep_ckpt, sweep_csv, n_sw)

    if start_sw == 0
        open(sweep_csv, "w") do io
            println(io, "step_idx,gamma_phi0," *
                        "mean_EN_1pn,bell_viol_1pn,Sb_q_1pn,alpha_q_1pn,W_q_1pn," *
                        "mean_EN_25pn,bell_viol_25pn,mean_QFI_25pn,mean_fidelity_01,Sb_q_25pn,alpha_q_25pn,W_q_25pn,q_flip_frac")
            flush(io)
        end
    else
        @printf("-> Retomando varredura paramétrica do ponto %d / %d\n", start_sw + 1, n_sw)
    end

    r0_sw = collect(range(3.5, 28.0, length=240))
    z0_sw = collect(range(-11.0, 11.0, length=240))
    dr_sw = r0_sw[2] - r0_sw[1]

    for idx in (start_sw + 1):n_sw
        g_val = gamma_vals[idx]
        ps_1  = build_params(rad_reaction=0.0, enable_tdil=true, compute_qfi=false, gamma_phi0=g_val, gamma_rel0=0.25 * g_val)
        ps_25 = build_params(rad_reaction=1.0, enable_tdil=true, compute_qfi=true,  gamma_phi0=g_val, gamma_rel0=0.25 * g_val)

        o1, e1, _, _, ch1, _, _, _, rho1        = execute_chunk_gpu_or_cpu(r0_sw, z0_sw, ps_1)
        o25, e25, _, _, ch25, qfi25, _, _, rho25 = execute_chunk_gpu_or_cpu(r0_sw, z0_sw, ps_25)

        q1  = Matrix{Int32}(undef, size(o1))
        q25 = Matrix{Int32}(undef, size(o25))
        fid_sum = 0.0
        for k in eachindex(o1)
            q1[k]  = (o1[k] == Int32(1) || o1[k] == Int32(2))   ? (e1[k] > ps_1.eps_esd ? Int32(1) : Int32(2))  : (e1[k] > ps_1.eps_esd ? Int32(3) : Int32(4))
            q25[k] = (o25[k] == Int32(1) || o25[k] == Int32(2)) ? (e25[k] > ps_25.eps_esd ? Int32(1) : Int32(2)) : (e25[k] > ps_25.eps_esd ? Int32(3) : Int32(4))
            fid_sum += compute_uhlmann_fidelity(rho1[k], rho25[k])
        end

        dq1      = compute_all_basin_diagnostics(q1, dr_sw; box_size=4)
        dq25     = compute_all_basin_diagnostics(q25, dr_sw; box_size=4)
        flip_q   = count(k -> q1[k] != q25[k], eachindex(q1)) / Float64(length(q1))
        mean_fid = fid_sum / Float64(length(q1))

        open(sweep_csv, "a") do io
            @printf(io, "%d,%.5f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6e,%.6f,%.6f,%.6f,%.6f,%.6f\n",
                    idx, g_val,
                    sum(e1)/length(e1), count(>(2.0), ch1)/Float64(length(ch1)), dq1.sb, dq1.alpha, dq1.w_daza,
                    sum(e25)/length(e25), count(>(2.0), ch25)/Float64(length(ch25)), sum(qfi25)/length(qfi25),
                    mean_fid, dq25.sb, dq25.alpha, dq25.w_daza, flip_q)
            flush(io)
        end
        write_sweep_checkpoint(sweep_ckpt, idx, n_sw)
        @printf("   [Sweep %d/%d] gamma=%.4f | Bell(2.5PN)=%.3f | F(rho0,rho1)=%.4f | W_Q=%.3f\n",
                idx, n_sw, g_val, count(>(2.0), ch25)/Float64(length(ch25)), mean_fid, dq25.w_daza)
    end

    println("Concluído! Todos os resultados e tabelas LaTeX salvos em: ", dirs["root"])
end

run_and_save_all()
