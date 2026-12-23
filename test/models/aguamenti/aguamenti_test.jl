using FastHydrology
using FastHydrology: AguamentiParams, sheet_flux, film_flux, sheet_saturation_flux, sheet_N_for_flux,
    channel_discharge, channel_N_for_flux, canal_depth, canal_discharge, canal_N_for_flux, critical_flux,
    onset_flux, channel_growth_rate, total_flux, saddle_node_flux, flux_balance_root, regime_pressure,
    canal_cover_pressure, canal_cover, canal_saturation_flux, film_saturation_flux, grounding_line_correction, advance_channel_indicator, steady_channel_indicator,
    till_void_ratio, till_stress, till_bounds, till_consolidation_time, till_relax, till_stress_after_exchange,
    AGUAMENTI_UPLIFT, AGUAMENTI_PRESSURIZED, AGUAMENTI_FREE_SURFACE, AGUAMENTI_DRY,
    AGUAMENTI_COLD, AGUAMENTI_NOT_GROUNDED
using FastHydrology: GROUNDED, LAND, OCEAN
using Test

const YR = 365.25 * 86400

# A small ice-sheet margin: thickness decreasing towards an ocean row at i = Nx, bed sloping down.
function aguamenti_margin(Nx = 12, Ny = 6; bump = 0.0)
    grid = ArrayHydroGrid(Nx, Ny, (0.0, Nx * 5e3), (0.0, Ny * 5e3))
    L = Nx * grid.dx
    h = [600.0 + 1400.0 * sqrt(max(0.0, 1 - (i - 0.5) * grid.dx / L)) for i in 1:Nx, j in 1:Ny]
    b = [-100.0 - 200.0 * (i - 0.5) * grid.dx / L + bump * sin(j) for i in 1:Nx, j in 1:Ny]
    mask = fill(GROUNDED, Nx, Ny); mask[end, :] .= OCEAN
    return grid, HydroState(grid, HydroMask(mask), h, b)
end

# The same grid with the ice a height `hab` above flotation everywhere and a bed rising towards the
# ocean (so the water still flows seawards): Eq. (20) then caps N at rho_i g h + rho_sw g b, about
# rho_i g hab, the only place where N falls below the stress of the till away from the floor.
function aguamenti_afloat(Nx = 12, Ny = 6; hab = 15.0, rho_i = 917.0, rho_sw = 1028.0)
    grid = ArrayHydroGrid(Nx, Ny, (0.0, Nx * 5e3), (0.0, Ny * 5e3))
    L = Nx * grid.dx
    b = [-300.0 + 200.0 * (i - 0.5) * grid.dx / L for i in 1:Nx, j in 1:Ny]
    h = -b .* (rho_sw / rho_i) .+ hab
    mask = fill(GROUNDED, Nx, Ny); mask[end, :] .= OCEAN
    return grid, HydroState(grid, HydroMask(mask), h, b)
end

aguamenti_model(grid; kappa = 0.0, u_b = 100.0, G = 0.1, kwargs...) =
    AguamentiHydroModel(grid, fill(kappa, grid.Nx, grid.Ny), fill(u_b / YR, grid.Nx, grid.Ny),
                        fill(2.4e-24, grid.Nx, grid.Ny), fill(G, grid.Nx, grid.Ny), zeros(grid.Nx, grid.Ny); kwargs...)

aguamenti_model32() = (o = ones(Float32, 3, 3); AguamentiHydroModel(ArrayHydroGrid(3, 3, (0f0, 3f3), (0f0, 3f3); T = Float32),
    0f0 .* o, 3f-6 .* o, 2.4f-24 .* o, 0.1f0 .* o, 0f0 .* o))

# Without K24's smoothing: for the tests of single mechanisms on hand-built margins (dissipation rule,
# weighted routing, till exchange), whose set-ups were chosen for the unsmoothed routing. The default
# (smoothing 10) is tested in "K24 smoothing: 10 by default, ...".
aguamenti_model0(grid; kwargs...) = aguamenti_model(grid; coupling_length_kamb86 = 0.0, kwargs...)

# The same parameters with some fields changed (no model needed).
aguamenti_remake(p; kw...) = typeof(p)((haskey(kw, f) ? kw[f] : getfield(p, f) for f in fieldnames(typeof(p)))...)

# Deterministic draws in [0, 1) for the random combinations of Table B1 (an additive recurrence, one
# irrational step per parameter), and their log-uniform scaling.
aguamenti_draw(n, k) = mod(n * sqrt((2, 3, 5, 7, 11, 13, 17, 19, 23, 29)[k]), 1.0)
aguamenti_logu(u, lo, hi) = lo * (hi / lo)^u

@testset "Aguamenti" begin

    grid1 = ArrayHydroGrid(3, 3, (0.0, 3e3), (0.0, 3e3))
    p = aguamenti_model(grid1).params
    A = 2.4e-24
    u_b = 100 / YR

    @testset "element library: values quoted in the paper" begin
        # Saturation flux of the sheet at Psi = 100 Pa/m: 2e4 m2/a (Sect. 3.4.1), laminar limit k_d h_r^3 Psi.
        @test isapprox(sheet_saturation_flux(p, 100.0) * YR, 2e4; rtol = 0.15)
        @test sheet_saturation_flux(p, 1e-6) ≈ p.k_d * p.h_r^3 * 1e-6 rtol = 1e-6
        # The film saturates at 10-300 m2/a.
        @test 10 <= FastHydrology.film_saturation_flux(p, 100.0) * YR <= 300
        # Canal: 1.5 cm deep at D_s = 2 mm, Psi = 100; N_s^e = 0.17 MPa at 1e3 m2/a and 0.04 MPa at 1e5 m2/a.
        @test canal_depth(p, 100.0, 2e-3) ≈ 0.0146 rtol = 0.01
        @test isapprox(canal_N_for_flux(p, 1e3 / YR, 100.0, A, 2e-3), 0.17e6; rtol = 0.1)
        @test isapprox(canal_N_for_flux(p, 1e5 / YR, 100.0, A, 2e-3), 0.04e6; rtol = 0.15)
        # Hewitt's critical discharge (laminar): rho_i L_w u_b h_r / (2 l_r Psi), 1e6-1e8 m2/a at 100 m/a.
        q_A = critical_flux(p, 100.0, u_b)
        @test 1e6 <= q_A * YR <= 1e8
        p_lam = aguamenti_model(grid1; Re_c = 1e30).params
        @test critical_flux(p_lam, 100.0, u_b) ≈ p.rho_i * p.L_w * u_b * p.h_r / (2 * p.l_r * 100.0) rtol = 1e-8
        # q_Lambda > q_h,sat, i.e. the sheet is stable up to the onset q_on = q_h,sat, unless
        # u_b < 2 k_d h_r^2 l_r Psi^2 / (rho_i L_w) (0.4 m/a at Psi = 100, laminar; 0.2 m/a with the Reynolds correction).
        u_crit = 2 * p.k_d * p.h_r^2 * p.l_r * 100.0^2 / (p.rho_i * p.L_w)
        @test isapprox(u_crit * YR, 0.4; rtol = 0.05)
        @test onset_flux(p_lam, 100.0) == sheet_saturation_flux(p_lam, 100.0)
        @test critical_flux(p_lam, 100.0, 1.01u_crit) > onset_flux(p_lam, 100.0) > critical_flux(p_lam, 100.0, 0.99u_crit)
        @test critical_flux(p, 100.0, 0.21 / YR) > onset_flux(p, 100.0) > critical_flux(p, 100.0, 0.18 / YR)
        @test critical_flux(p, 1000.0, 6 / YR) > onset_flux(p, 1000.0) > critical_flux(p, 1000.0, 5 / YR)
        # Channel growth time at onset: 0.2 a (Psi = 1000), 6 a (100), 360 a (10).
        for (Psi, t) in ((1000.0, 0.2), (100.0, 6.0), (10.0, 360.0))
            q_on = onset_flux(p, Psi)
            @test isapprox(1 / channel_growth_rate(p, q_on, Psi) / YR, t; rtol = 0.25)
            @test channel_growth_rate(p, prevfloat(q_on), Psi) == 0     # stable below saturation
        end
    end

    @testset "element library: monotonicity, scalings, inverses" begin
        Ns = exp10.(range(3, 7; length = 30))
        qh = [sheet_flux(p, N, 100.0, u_b, A) for N in Ns]
        Qh = [channel_discharge(p, N, 100.0, A) for N in Ns]
        Qs = [canal_discharge(p, N, 100.0, A, 2e-3) for N in Ns]
        @test issorted(qh; rev = true) && all(>(0), qh)
        @test issorted(Qh)
        @test issorted(Qs; rev = true)
        @test sheet_flux(p, 1e-3, 100.0, u_b, A) ≈ sheet_saturation_flux(p, 100.0) rtol = 1e-9
        # Q_h ~ N^15 Psi^-7 and Q_s ~ N^-3 Psi^-1 (n = 3, alpha = 5/4, beta = 3/2)
        @test channel_discharge(p, 2e6, 100.0, A) / channel_discharge(p, 1e6, 100.0, A) ≈ 2^15 rtol = 1e-9
        @test channel_discharge(p, 1e6, 200.0, A) / channel_discharge(p, 1e6, 100.0, A) ≈ 2.0^-7 rtol = 1e-9
        @test canal_discharge(p, 2e5, 100.0, A, 2e-3) / canal_discharge(p, 1e5, 100.0, A, 2e-3) ≈ 2.0^-3 rtol = 1e-9
        @test canal_discharge(p, 1e5, 200.0, A, 2e-3) / canal_discharge(p, 1e5, 100.0, A, 2e-3) ≈ 0.5 rtol = 1e-9
        # Inverses (Eqs. 11b, 13b, 16d)
        N = 2e6
        @test channel_N_for_flux(p, channel_discharge(p, N, 100.0, A) / p.l_h, 100.0, A) ≈ N rtol = 1e-9
        @test canal_N_for_flux(p, canal_discharge(p, N, 100.0, A, 2e-3) / p.l_s, 100.0, A, 2e-3) ≈ N rtol = 1e-9
        @test sheet_N_for_flux(p, sheet_flux(p, N, 100.0, u_b, A), 100.0, u_b, A) ≈ N rtol = 1e-6
        @test sheet_N_for_flux(p, 2 * sheet_saturation_flux(p, 100.0), 100.0, u_b, A) == 0
        # A channel at 1e4 m2/a and Psi = 100 has an effective pressure of order MPa (Fig. 4b)
        @test 0.5e6 < channel_N_for_flux(p, 1e4 / YR, 100.0, A) < 3e6
        # No sliding: closed cavities, no sheet flux for N > 0
        @test sheet_flux(p, 1e5, 100.0, 0.0, A) == 0
    end

    @testset "flux balance: roots and branches (Fig. 7)" begin
        Psi, p_i = 100.0, 917 * 9.81 * 2000
        q_sat = sheet_saturation_flux(p, Psi)
        q_sn, N_m = saddle_node_flux(p, 0.0, Psi, u_b, A, 2e-3)
        @test 0 < q_sn <= q_sat
        # q_sat / q_sn is 1.0, 1.5 and 51 at Psi = 10, 100 and 1000 (Appendix D4)
        for (Psi_, ratio) in ((10.0, 1.0), (100.0, 1.5), (1000.0, 51.0))
            qs, _ = saddle_node_flux(p, 0.0, Psi_, u_b, A, 2e-3)
            @test isapprox(sheet_saturation_flux(p, Psi_) / qs, ratio; rtol = 0.3)
        end
        # Sheet only, q = 0.25 q_sat: a unique pressurized root
        q = 0.25q_sat
        N_star, chan = flux_balance_root(p, q, 0.0, 0.0, Psi, u_b, A, 2e-3, p_i, q_sn)
        @test !chan && 0 < N_star < p_i
        @test total_flux(p, N_star, 0.0, 0.0, Psi, u_b, A, 2e-3) ≈ q rtol = 1e-6
        # Above saturation without channels: no root (uplift); with channels: the channelized root
        q = 1.6q_sat
        N0, _ = flux_balance_root(p, q, 0.0, 0.0, Psi, u_b, A, 2e-3, p_i, q_sn)
        @test N0 == 0
        N1, chan = flux_balance_root(p, q, 1.0, 0.0, Psi, u_b, A, 2e-3, p_i, q_sn)
        @test chan && N1 > N_m
        @test total_flux(p, N1, 1.0, 0.0, Psi, u_b, A, 2e-3) ≈ q rtol = 1e-6
        @test regime_pressure(p, N0, p_i) == (min(p.N_f, p_i), AGUAMENTI_UPLIFT)
        # Bistable band: the channelized root lies above the sheet root
        if q_sn < 0.7q_sat
            q = 0.7q_sat
            Ns, _ = flux_balance_root(p, q, 0.0, 0.0, Psi, u_b, A, 2e-3, p_i, q_sn)
            Nc, chan = flux_balance_root(p, q, 1.0, 0.0, Psi, u_b, A, 2e-3, p_i, q_sn)
            @test chan && Nc > Ns > 0
        end
        # A closing channel (q < q_sn): below the minimum of q_tot(N; chi), held at its minimiser; without a
        # channel, the sheet branch
        Nc, chan = flux_balance_root(p, 0.5q_sn, 1.0, 0.0, Psi, u_b, A, 2e-3, p_i, q_sn)
        @test chan
        @test Nc ≈ N_m rtol = 1e-12
        _, chan = flux_balance_root(p, 0.5q_sn, 0.0, 0.0, Psi, u_b, A, 2e-3, p_i, q_sn)
        @test !chan
        # Soft bed: always a root, decreasing in q
        Na, _ = flux_balance_root(p, 1e2 / YR, 0.0, 1.0, Psi, u_b, A, 2e-3, p_i, 0.0)
        Nb, _ = flux_balance_root(p, 1e4 / YR, 0.0, 1.0, Psi, u_b, A, 2e-3, p_i, 0.0)
        @test 0 < Nb < Na
        # Regimes, Eq. (19): N_inf = min(p_i, max(N*, N_f)), N_f = 40 kPa
        @test p.N_f == 40e3
        @test regime_pressure(p, 0.0, 2e6) == (40e3, AGUAMENTI_UPLIFT)          # no root
        @test regime_pressure(p, 2e4, 2e6) == (40e3, AGUAMENTI_UPLIFT)          # root below the floor
        @test regime_pressure(p, 5e4, 2e6) == (5e4, AGUAMENTI_PRESSURIZED)
        @test regime_pressure(p, 1e6, 2e6) == (1e6, AGUAMENTI_PRESSURIZED)
        @test regime_pressure(p, 3e6, 2e6) == (2e6, AGUAMENTI_FREE_SURFACE)
        @test regime_pressure(p, 0.0, 3e4) == (3e4, AGUAMENTI_UPLIFT)           # thin ice: capped at p_i
        # Canal cover, Eq. (16): w/l_s = (N_c/N)^n, N_c independent of Psi
        N_c = canal_cover_pressure(p, A, 2e-3)
        h_s = canal_depth(p, 100.0, 2e-3)
        @test N_c ≈ (p.k_can * (h_s * 100.0)^1.5 / (p.rho_i * p.L_w * p.c_e * A * p.l_s))^(1 / p.n) rtol = 1e-12
        @test canal_cover(p, N_c, A, 2e-3) ≈ 1 rtol = 1e-12
        @test canal_cover(p, 2N_c, A, 2e-3) ≈ 2.0^(-p.n) rtol = 1e-12
        # Grounding-line correction: 0 at flotation, -> N_inf far upstream
        hf = 1000.0; bf = -p.rho_i * hf / p.rho_sw
        @test grounding_line_correction(p, 1e6, hf, bf) ≈ 0 atol = 1e-6
        @test grounding_line_correction(p, 1e6, 2000.0, 0.0) ≈ 1e6 rtol = 1e-6
        # in between: erf(sqrt(pi)/2) = 0.789908 where phi0, relative to sea level, equals N_inf
        h_1 = (1e6 + p.rho_sw * p.g * 300.0) / (p.rho_i * p.g)
        @test grounding_line_correction(p, 1e6, h_1, -300.0) ≈ 0.7899083 * 1e6 rtol = 1e-6
    end

    @testset "channel conductivity: force balance of a semicircular channel" begin
        # K follows from Psi S = (f/8) rho_w u^2 P, with S = pi r^2/2 the section and P = (pi + 2) r the wetted perimeter,
        # and Q = u S = K S^alpha Psi^(beta - 1)
        for f in (0.05, 0.1, 0.195), r in (0.1, 1.0, 5.0), Psi in (10.0, 1000.0)
            pf = aguamenti_model(grid1; f = f).params
            S, P = pi * r^2 / 2, (pi + 2) * r
            Q = pf.K_h * S^pf.alpha * Psi^(pf.beta - 1)
            @test Psi * S ≈ f / 8 * pf.rho_w * (Q / S)^2 * P rtol = 1e-12
        end
        # k_c = 0.1 of GlaDS in SHMIP is f = 0.195; the canals use the same f
        @test aguamenti_model(grid1; f = 0.195).params.K_h ≈ 0.1 rtol = 1e-3
        @test p.k_can ≈ sqrt(8 / (p.rho_w * p.f)) rtol = 1e-14
        # the K24 model uses the same K by default
        @test aguamenti_model(grid1).routing.K == aguamenti_model(grid1).params.K_h
    end

    @testset "channel indicator (Eq. 21)" begin
        L0 = 1 / YR
        # growth from 0 at Lambda_0 for one e-folding time
        @test advance_channel_indicator(p, 0.0, 2.0, 1.0, 0.5, L0, 1e6, A, YR) ≈ 1 - exp(-1) rtol = 1e-12
        # decay at the creep rate c_e A N^n
        b = p.c_e * A * 1e6^3
        @test advance_channel_indicator(p, 1.0, 0.1, 1.0, 0.5, L0, 1e6, A, 1 / b) ≈ exp(-1) rtol = 1e-12
        # bistable band: unchanged
        @test advance_channel_indicator(p, 0.3, 0.7, 1.0, 0.5, L0, 1e6, A, YR) == 0.3
        @test advance_channel_indicator(p, 1e-3, 0.1, 1.0, 0.5, L0, 1e6, A, 100 / b) == 0
        @test steady_channel_indicator(0.0, 2.0, 1.0, 0.5) == 1
        @test steady_channel_indicator(1.0, 0.1, 1.0, 0.5) == 0
        @test steady_channel_indicator(1.0, 0.7, 1.0, 0.5) == 1
        @test steady_channel_indicator(0.0, 0.7, 1.0, 0.5) == 0
    end

    @testset "closing channels (Sect. 3.6): a fraction chi of the channel flux, N continuous" begin
        FH = FastHydrology
        Psi, p_i, D_s = 100.0, 917 * 9.81 * 1500, 0.0
        q_sn, N_sn = saddle_node_flux(p, 0.0, Psi, u_b, A, D_s)
        q_on = onset_flux(p, Psi)
        sheet(q) = flux_balance_root(p, q, 0.0, 0.0, Psi, u_b, A, D_s, p_i, q_sn)[1]
        # (b) chi = 1 and q >= q_sn: the channelized branch, as before (the larger root of q_tot(N; 1))
        for q in (q_sn, 1.2q_sn, 0.9q_on)
            N, chan = flux_balance_root(p, q, 1.0, 0.0, Psi, u_b, A, D_s, p_i, q_sn; N_sn)
            @test chan && N >= N_sn * (1 - 1e-6) && N == FH.channelized_root(p, q, 1.0, 0.0, Psi, u_b, A, D_s, p_i; minimum = (N_sn, q_sn))
        end
        # the closing root: q_tot(N; chi) = q on the sheet side of its minimum, or the minimiser; the sheet
        # root as chi -> 0 (so the chi_min cutoff causes no jump)
        for (q, chi) in ((0.6q_sn, 0.5), (0.9q_sn, 0.1), (0.95q_sn, 0.9), (0.3q_sn, 0.02))
            f = N -> total_flux(p, N, chi, 0.0, Psi, u_b, A, D_s)
            N_m, q_m = FH.log_brent_min(f, p.N_lo, p.N_hi, 2 * p.root_iters)
            N, chan = flux_balance_root(p, q, chi, 0.0, Psi, u_b, A, D_s, p_i, q_sn; N_sn)
            @test chan
            if q_m >= q
                @test N ≈ min(N_m, p_i) rtol = 1e-12
            else
                @test f(N) ≈ q rtol = 1e-8
                @test N <= N_m && N >= sheet(q)
            end
        end
        @test FH.closing_root(p, 0.6q_sn, p.chi_min, 0.0, Psi, u_b, A, D_s, p_i) ≈ sheet(0.6q_sn) rtol = 1e-5
        # (a) one cell, q falling from above q_sn to below it while chi decays by creep (closure time 0.065 a):
        # N has no jump (the largest change per step shrinks with dt, like that of the fold of the channelized
        # branch it leaves), and ends on the sheet root once chi reaches 0
        function closing_run(dt; closing = true)
            chi, N, Ns = 1.0, 1.05N_sn, Float64[]
            for k in 1:round(Int, 3YR / dt)
                q = q_sn * max(1.05 - 0.15 * k * dt / YR, 0.8)
                chi = advance_channel_indicator(p, chi, q, q_on, q_sn, channel_growth_rate(p, q, Psi), N, A, dt)
                N_star, _ = flux_balance_root(p, q, closing || q >= q_sn ? chi : 0.0, 0.0, Psi, u_b, A, D_s, p_i, q_sn; N_sn)
                N = regime_pressure(p, N_star, p_i)[1]
                push!(Ns, N)
            end
            return maximum(abs, diff(Ns)) / (maximum(Ns) - minimum(Ns)), N, chi
        end
        j3, N_end, chi_end = closing_run(1e-3YR)
        j4, _, _ = closing_run(1e-4YR)
        @test j4 < 0.05 && j4 < 0.5j3
        @test chi_end == 0
        @test N_end ≈ sheet(0.8q_sn) rtol = 1e-12
        # (the sheet branch at once, as before: a jump of ~0.43 of the range that does not shrink with dt)
        @test closing_run(1e-4YR; closing = false)[1] > 0.4
    end

    @testset "till reservoir (Sect. 3.5)" begin
        @test till_void_ratio(p, 0.2e6) ≈ 0.41 atol = 0.01
        @test till_stress(p, till_void_ratio(p, 3e5)) ≈ 3e5 rtol = 1e-12
        @test p.C_t ≈ 0.12 / log(10) rtol = 1e-12          # Eq. (18a) in ln: 0.12 per decade
        # Eq. (19c): T_t = 3.2 a (k_t = 1e-16) and 320 a (1e-18) for the default h_t = 5 m, N_t = 0.1 MPa
        @test isapprox(till_consolidation_time(p, 1e5, 5.0, 1e-16) / YR, 3.2; rtol = 0.05)
        @test isapprox(till_consolidation_time(p, 1e5, 5.0, 1e-18) / YR, 320; rtol = 0.05)
        @test till_consolidation_time(p, 1e5, 5.0, 1e-16) * p.B ≈
              p.C_t * (1 - FastHydrology.till_water_content(p, 1e5)) * 25 * p.eta_w / (2e-16 * 1e5) rtol = 1e-12
        Nmin, Nmax = till_bounds(p, 1e7)
        @test till_void_ratio(p, Nmin) ≈ p.e_max && till_void_ratio(p, Nmax) ≈ p.e_min
        @test till_bounds(p, 1e5)[2] == 1e5
        # Relaxation towards N, exponential with T_t; water absorbed when N_t > N
        T_t = till_consolidation_time(p, 3e5, 5.0, 1e-16)
        N_new, demand, dN_u, stiffness = till_relax(p, 3e5, 1e5, T_t, 5.0, 1e-16, 1e7, 0.0)
        @test N_new ≈ 1e5 + 2e5 * exp(-1) rtol = 1e-12
        @test demand > 0 && dN_u == 0
        # the exchange is the change of the stored water, and applied in full it gives the same stress
        @test demand * T_t ≈ 5.0 / p.B * log((1 + till_void_ratio(p, N_new)) / (1 + till_void_ratio(p, 3e5))) rtol = 1e-12
        @test till_stress_after_exchange(p, 3e5, demand, T_t, 5.0, 1e7) ≈ N_new rtol = 1e-10
        # The exchange rate at the start matches Eq. (19a) for a short step
        dt = 1e-4 * T_t
        _, d, _, _ = till_relax(p, 3e5, 1e5, dt, 5.0, 1e-16, 1e7, 0.0)
        @test d ≈ FastHydrology.till_exchange_rate(p, 3e5, 1e5, 5.0, 1e-16) rtol = 1e-3
        # Undrained response: B = 0.8, 1 m/a thinning lowers N_t by 1.8 kPa/a; for a short step without
        # exchanging water, over longer ones the till then relaxes back towards N, taking up water (Eq. 19b)
        dt = 1e-3YR
        N_new, demand, dN_u, _ = till_relax(p, 3e5, 3e5, dt, 5.0, 1e-16, 1e7, -1 / YR)
        @test -dN_u / dt * YR ≈ 0.2 * p.rho_i * p.g rtol = 1e-10
        @test isapprox(-dN_u / dt * YR, 1.8e3; rtol = 0.01)
        @test N_new ≈ 3e5 + dN_u rtol = 1e-6
        @test abs(demand) * dt < 1e-3 * abs(dN_u) / stiffness
        N_new, demand, dN_u, _ = till_relax(p, 3e5, 3e5, 100T_t, 5.0, 1e-16, 1e7, -1 / YR)
        @test N_new ≈ 3e5 - 0.2 * p.rho_i * p.g * T_t / YR rtol = 1e-8     # N_t^dagger, Eq. (28a)
        @test demand < 0          # thinning lowers N_t below N: the till releases water
        # Eqs. (28a)-(28b) are the exact solution of Eq. (19b) for N, T_t and dH/dt held over the step
        FH = FastHydrology
        for (N_t, N, dH, dtk) in ((3e5, 1e5, -3 / YR, 0.7YR), (1e5, 4e5, 2 / YR, 3YR), (2e5, 2e5, 5 / YR, 0.1YR))
            c = FH.till_relax_coefficients(p, N_t, dtk, 5.0, 1e-16, 1e7, dH)
            drive = (1 - p.B) * p.rho_i * p.g * dH
            n = 20_000; h = dtk / n; x = N_t
            for _ in 1:n            # RK4 for N_t
                f(y) = -(y - N) / c.T_t + drive
                k1 = f(x); k2 = f(x + h / 2 * k1); k3 = f(x + h / 2 * k2); k4 = f(x + h * k3)
                x += h / 6 * (k1 + 2k2 + 2k3 + k4)
            end
            N_new, _ = FH.till_relax_to(p, c, N)
            @test N_new ≈ x rtol = 1e-9
        end
        # Eq. (29): the exchange of Eq. (28c), applied in full, takes the till to the Eq. (28b) value, for
        # any step and ice-load change; a bounded exchange leaves the till where it applies less
        for N_t in (2e4, 1e5, 1e6), N_lag in (0.0, 5e4, 2e5, 1e6, 3e6), k_t in (1e-18, 1e-16, 1e-14),
            dtk in (0.01YR, YR, 10YR), dH in (0.0, -2 / YR, 2 / YR)
            c = FH.till_relax_coefficients(p, N_t, dtk, 5.0, k_t, 1e7, dH)
            N_rel, ex = FH.till_relax_to(p, c, N_lag)
            @test FH.till_lagged_exchange(p, c, N_lag) == ex
            @test till_stress_after_exchange(p, N_t, ex, dtk, 5.0, 1e7, c.dN_u) ≈ N_rel rtol = 1e-10
            @test ex >= -c.release_max * (1 + 1e-12)
            dH == 0 && @test min(N_t, clamp(N_lag, c.N_min, c.N_max)) * (1 - 1e-10) <= N_rel <=
                             max(N_t, clamp(N_lag, c.N_min, c.N_max)) * (1 + 1e-10)
            ex > 0 && @test till_stress_after_exchange(p, N_t, ex / 2, dtk, 5.0, 1e7, c.dN_u) >= N_rel
        end
        c = FH.till_relax_coefficients(p, 3e5, YR, 5.0, 1e-16, 1e7, 0.0)
        @test FH.till_lagged_exchange(p, c, 0.0) ≈ FH.till_lagged_exchange(p, c, c.N_min) rtol = 1e-12
        @test FH.till_lagged_exchange(p, c, 3e5) == 0
        # Eq. (27): the till releases at most the water that brings it to N_max, and then is there
        @test c.release_max ≈ 5.0 / p.B * log((1 + till_void_ratio(p, 3e5)) / (1 + till_void_ratio(p, c.N_max))) / YR rtol = 1e-12
        @test till_stress_after_exchange(p, 3e5, -c.release_max, YR, 5.0, 1e7) ≈ c.N_max rtol = 1e-10
        # Stable for a step far longer than T_t: the till reaches N
        N_new, _, _, _ = till_relax(p, 3e5, 1e5, 1e4 * T_t, 5.0, 1e-16, 1e7, 0.0)
        @test N_new ≈ 1e5 rtol = 1e-10
    end

    @testset "till step: the water exchanged is conserved for any step" begin
        FH = FastHydrology
        h_t, k_t = 5.0, 1e-16
        # the storage law and its inverse
        for N_a in (1e3, 1e5, 1.7e6), N_b in (50.0, 2e5, 1.5e6)
            w = FH.till_water_uptake(p, N_a, N_b - N_a, h_t)
            @test w ≈ h_t / p.B * log((1 + till_void_ratio(p, N_b)) / (1 + till_void_ratio(p, N_a))) rtol = 1e-10
            @test FH.till_stress_after_uptake(p, N_a, w, h_t) ≈ N_b rtol = 1e-10
        end
        # it is the integral of Eq. (19a) along Eq. (19b) with T_t of the current N_t
        x, N, n = 3e5, 1e5, 20_000
        dt = 5YR; h = dt / n; w = 0.0
        f(y) = -(y - N) / till_consolidation_time(p, y, h_t, k_t)
        for _ in 1:n
            k1 = f(x); k2 = f(x + h / 2 * k1); k3 = f(x + h / 2 * k2); k4 = f(x + h * k3)
            xn = x + h / 6 * (k1 + 2k2 + 2k3 + k4)
            w += h / 2 * (FH.till_exchange_rate(p, x, N, h_t, k_t) + FH.till_exchange_rate(p, xn, N, h_t, k_t))
            x = xn
        end
        @test w ≈ FH.till_water_uptake(p, 3e5, x - 3e5, h_t) rtol = 1e-7
        # a cycle N = 0.3 -> 0.1 -> 0.3 MPa gives back the water it took, and the same water for any step
        up = Float64[]
        for dt in (0.1YR, YR, 10YR, 100YR)
            N_t, w = 3e5, 0.0
            for N in (1e5, 3e5)
                for _ in 1:ceil(Int, 300YR / dt)
                    N_t, d, _, _ = till_relax(p, N_t, N, dt, h_t, k_t, 1e7, 0.0)
                    w += d * dt
                end
                N == 1e5 && push!(up, w)
            end
            @test N_t ≈ 3e5 rtol = 1e-6
            @test abs(w) < 1e-6 * up[end]
        end
        @test all(w -> isapprox(w, up[1]; rtol = 1e-6), up)
        # drained by freeze-on from a loose state, the till gives the water it holds above N_max and no more
        for dt in (0.1YR, YR, 100YR)
            N_t, w = 1e3, 0.0
            for _ in 1:20
                c = FH.till_relax_coefficients(p, N_t, dt, h_t, k_t, 1e7, 0.0)
                w += c.release_max * dt
                N_t = till_stress_after_exchange(p, N_t, -c.release_max, dt, h_t, 1e7)
            end
            @test w ≈ h_t / p.B * log((1 + p.e_r) / (1 + p.e_min)) rtol = 1e-10        # 1.64 m
        end
        # the undrained increment exchanges no water
        N_new, demand, dN_u, _ = till_relax(p, 3e5, 3e5, 10YR, h_t, 1e-30, 1e7, -1 / YR)
        @test N_new ≈ 3e5 + dN_u rtol = 1e-10
        @test abs(demand) * 10YR < 1e-10
        # Float32: the exchange of a short step is not lost to round-off
        p32 = AguamentiHydroModel(ArrayHydroGrid(3, 3, (0.0f0, 3f3), (0.0f0, 3f3); T = Float32), zeros(Float32, 3, 3), fill(1f-6, 3, 3),
                                  fill(2.4f-24, 3, 3), zeros(Float32, 3, 3), zeros(Float32, 3, 3)).params
        c32 = FH.till_relax_coefficients(p32, 3f5, Float32(1e-3YR), 5f0, 1f-16, 1f7, 0f0)
        @test FH.till_relax_to(p32, c32, 1f5)[2] ≈ FH.till_exchange_rate(p, 3e5, 1e5, h_t, k_t) rtol = 1e-2
    end

    @testset "steady state: hard, soft and mixed beds" begin
        grid, state = aguamenti_margin()
        g = (2:grid.Nx-1, :)
        for kappa in (0.0, 0.3, 0.7, 1.0)
            m = aguamenti_model(grid; kappa = kappa, max_iters = 50)
            @test FastHydrology.solve_aguamenti!(m, grid, state, FastHydrology.SteadyMode())
            @test all(isfinite, state.N) && all(isfinite, state.W)
            p_i = m.p_i
            @test all(0 .<= state.N .<= p_i .+ 1e-6)
            @test all(state.N[end, :] .== 0)
            @test all(m.regime[end, :] .== AGUAMENTI_NOT_GROUNDED)
            # Upstream of the boundary layer N is N_inf, which respects the floor and the bounds
            @test all(m.N_inf[g...] .>= min.(p.N_f, p_i[g...]) .- 1e-6)
            @test all(m.N_inf[g...] .<= p_i[g...] .+ 1e-6)
            @test all(m.mdot_t .== 0)                               # till in equilibrium
            wet = (m.dry .== 0) .& (state.mask .== GROUNDED)
            @test all(m.N_t[I] ≈ clamp(m.N_wet[I], till_bounds(p, p_i[I])...) for I in findall(wet))
            # the flux balance holds where the root is pressurized
            pr = findall(==(AGUAMENTI_PRESSURIZED), m.regime)
            for I in pr
                qt = total_flux(m.params, m.N_star[I], m.chi[I], m.kappa[I], m.Psi[I], m.abs_v_b[I], m.A_visc[I], m.D_s[I])
                @test qt ≈ m.q[I] rtol = 1e-5
            end
        end
    end

    @testset "steady state: channels form in uplift and keep their hysteresis" begin
        grid, state = aguamenti_margin()
        m = aguamenti_model(grid; G = 20.0)    # strong melt on a small domain: fluxes above saturation
        update_steady_state!(m, grid, state)
        @test any(m.chi .== 1)
        @test all(m.chi[(m.q .>= m.q_on) .& (state.mask .== GROUNDED)] .== 1)
        @test all(m.chi[(m.q .< m.q_sn) .& (state.mask .== GROUNDED)] .== 0)
        # starting from chi = 1 everywhere, cells in the bistable band keep their channel
        m1 = aguamenti_model(grid; G = 20.0, chi0 = 1.0)
        update_steady_state!(m1, grid, state)
        band = (m.q .>= m.q_sn) .& (m.q .< m.q_on) .& (state.mask .== GROUNDED)
        @test all(m1.chi[band] .>= m.chi[band])
    end

    @testset "time steps: mass conservation, till, dry and cold cells" begin
        grid, state = aguamenti_margin()
        Nx, Ny = grid.Nx, grid.Ny
        cold = zeros(Nx, Ny); cold[1, 1] = 1; cold[3, 2] = 1
        m = aguamenti_model(grid; kappa = 0.8, k_t = 1e-17, cold = cold, N_t0 = 2e6, G = 5.0)
        for _ in 1:3
            step!(m, grid, state, 0.5YR)
        end
        r = m.routing
        area = grid.dx * grid.dy
        # Water budget of the step: supply = outflow to the ocean + till uptake + refreezing
        supply = sum(r.mdot_total[i, j] / p.rho_w for i in 1:Nx-1, j in 1:Ny if cold[i, j] == 0) * area
        outflow = sum(r.psi_out[Nx - 1, :])
        sinks = sum((m.kappa .* m.mdot_t)[1:Nx-1, :]) * area + sum(m.refreeze) * area
        @test supply ≈ outflow + sinks rtol = 1e-8
        # Cold cells: dry, no flux, the dry N
        @test m.regime[1, 1] == AGUAMENTI_COLD && m.dry[1, 1] == 1 && m.q[1, 1] == 0
        k32 = m.kappa[3, 2]
        @test 0 < k32 < 1 && state.N[3, 2] ≈ (1 - k32) * m.p_i[3, 2] + k32 * min(m.N_t[3, 2], m.p_i[3, 2])
        # inflow from upstream refreezes in a cold cell (hard bed, so the till takes none of it)
        mc = aguamenti_model(grid; cold = cold)
        step!(mc, grid, state, YR)
        @test mc.refreeze[3, 2] > 0 && mc.q[3, 2] == 0 && state.N[3, 2] == mc.p_i[3, 2]
        supply = sum(mc.mdot_total[i, j] / p.rho_w for i in 1:Nx-1, j in 1:Ny if cold[i, j] == 0) * area
        @test supply ≈ sum(mc.psi_out[Nx - 1, :]) + sum(mc.refreeze) * area rtol = 1e-8
        # An over-consolidated till absorbs water (positive exchange) and softens
        @test any(m.mdot_t .> 0)
        @test all(isfinite, m.N_t) && all(isfinite, state.N)
        Nmin = till_bounds(p, 0.0)[1]
        @test all(Nmin - 1e-9 .<= m.N_t[1:Nx-1, :] .<= m.p_i[1:Nx-1, :] .+ 1e-6)

        # A permeable till fed by enough water reaches N within a few steps
        m2 = aguamenti_model(grid; kappa = 1.0, k_t = 1e-13, N_t0 = 3e5, G = 5.0)
        for _ in 1:4
            step!(m2, grid, state, YR)
        end
        wet = (m2.dry .== 0) .& (state.mask .== GROUNDED)
        @test count(wet) > 0
        @test maximum(abs.(m2.N_t[wet] .- clamp.(state.N[wet], Nmin, Inf)) ./ state.N[wet]) < 1e-3
        # ... while a supply below the till's demand is absorbed entirely (dry cells), and N_t falls towards N.
        # The till only takes all the water where the N of a cell left without water is below N_t: with
        # the bounds of Eq. (19) that N is close to p_i on the margin, so the ice is put near flotation,
        # where Eq. (20) lowers it.
        _, s5 = aguamenti_afloat()
        m5 = aguamenti_model(grid; kappa = 1.0, k_t = 1e-13, N_t0 = 5e5, G = 0.5)
        Nt_prev = copy(m5.N_t)
        for _ in 1:3
            step!(m5, grid, s5, YR)
            @test all(m5.N_t[1:Nx-1, :] .< Nt_prev[1:Nx-1, :])
            Nt_prev .= m5.N_t
        end
        @test all(m5.dry[1:Nx-1, :] .== 1) && all(m5.q .== 0)
        @test m5.mdot_t[1:Nx-1, :] ≈ m5.mdot_total[1:Nx-1, :] ./ p.rho_w rtol = 1e-10

        # A dry cell: a till that can absorb more than the supply takes all of it (near flotation, as above)
        _, s3 = aguamenti_afloat(; hab = 100.0)
        m3 = aguamenti_model(grid; kappa = 1.0, k_t = 1e-14, N_t0 = 9e6, G = 0.02)
        step!(m3, grid, s3, 0.1YR)
        @test any(m3.dry .== 1)
        d = findall((m3.dry .== 1) .& (m3.cold .== 0) .& (s3.mask .== GROUNDED))
        @test all(s3.N[d] .== min.(m3.N_t[d], m3.p_i[d]))
        @test all(m3.regime[d] .== AGUAMENTI_DRY)

        # Undrained response under thinning, no exchange possible (impermeable till)
        m4 = aguamenti_model(grid; kappa = 1.0, k_t = 1e-30, N_t0 = 3e5)
        dH = fill(-1 / YR, Nx, Ny)
        step!(m4, grid, state, YR; dH_dt = dH)
        @test m4.N_t[2, 2] ≈ 3e5 - 0.2 * p.rho_i * p.g rtol = 1e-6
        @test_throws ArgumentError step!(m4, grid, state, -1.0)
    end

    @testset "steady state: a fixed point of a step (till in equilibrium, freeze-on drained)" begin
        # A mixed bed, pressurized, with N inside the till bounds: the step's till uptake must relax
        # towards the N the cell gets (the routing's own q conversion), and a freeze-on cell's till is drained.
        grid, state = aguamenti_margin(; bump = 30.0)
        Nx, Ny = grid.Nx, grid.Ny
        G = 5.0
        for freeze_on in (false, true), qc in (QFromFaceAverage(), QFromOutflow())
            q_T = zeros(Nx, Ny)
            freeze_on && (q_T[1:2, 1:2] .= G + 0.3)       # conduction above the geothermal flux: freeze-on
            m = AguamentiHydroModel(grid, fill(0.3, Nx, Ny), fill(30 / YR, Nx, Ny), fill(2.4e-24, Nx, Ny),
                                    fill(G, Nx, Ny), q_T; k_t = 1e-14, routing_options = (; q_conversion = qc))
            update_steady_state!(m, grid, state)
            g = state.mask .== GROUNDED
            fz = g .& (m.freeze_deficit .> 0)
            @test (count(fz) > 0) == freeze_on && all(m.dry[fz] .== 1)
            @test all(m.N_t[I] == till_bounds(p, m.p_i[I])[2] for I in findall(fz))
            wet = g .& (m.dry .== 0)
            Nmin, Nmax = till_bounds(p, maximum(m.p_i))
            @test count(wet .& (Nmin .< state.N .< Nmax)) > 0
            Nt0, N0 = copy(m.N_t), copy(state.N)
            for _ in 1:3
                step!(m, grid, state, YR)
            end
            @test maximum(abs.(m.N_t[g] .- Nt0[g]) ./ max.(Nt0[g], 1e4)) < 1e-6
            @test maximum(abs.(state.N[g] .- N0[g]) ./ max.(N0[g], 1e4)) < 1e-6
        end
    end

    @testset "time steps: channel growth and decay" begin
        grid, state = aguamenti_margin()
        m = aguamenti_model(grid; G = 20.0)
        step!(m, grid, state, 1.0)
        grow = findall((m.q .>= m.q_on) .& (state.mask .== GROUNDED))
        @test !isempty(grow)
        chi1 = copy(m.chi)
        for _ in 1:20
            step!(m, grid, state, 5YR)
        end
        @test all(m.chi[grow] .>= chi1[grow])
        @test maximum(m.chi) > 0.5
        # switch the supply off: channels can no longer be sustained and decay
        set_aguamenti_inputs!(m; G = fill(1e-4, grid.Nx, grid.Ny))
        chi_before = copy(m.chi)
        step!(m, grid, state, 0.01YR)
        # (c) a closing channel (0 < chi, q < q_sn) carries the fraction chi of its flux, chi Q_h/l_h
        closing = findall((state.mask .== GROUNDED) .& (m.chi .> 0) .& (m.q_in .< m.q_sn))
        @test !isempty(closing)
        for c in closing
            @test m.q_ch[c] ≈ m.chi[c] * channel_discharge(p, max(m.N_wet[c], p.N_lo), m.Psi[c], m.A_visc[c]) / p.l_h rtol = 1e-12
            @test m.q_ch[c] > 0
        end
        for _ in 1:50
            step!(m, grid, state, 10YR)
        end
        @test sum(m.chi) < sum(chi_before)
    end

    @testset "dissipation rule: the flux of the dissipation melt held within a solve" begin
        @test aguamenti_model0(aguamenti_margin()[1]).dissipation_rule isa HeldDissipation
        @test HeldDissipation().after == 10
        @test_throws ArgumentError HeldDissipation(; after = 1)
        # a solve that converges before `after` sweeps is the same with either rule
        g2, s_free = aguamenti_margin(); _, s_held = aguamenti_margin()
        mf = aguamenti_model0(g2; G = 20.0, dissipation_rule = FreeDissipation())
        mh = aguamenti_model0(g2; G = 20.0)
        for dt in (1.0, 5YR, 5YR)
            step!(mf, g2, s_free, dt); step!(mh, g2, s_held, dt)
            @test mf.info.converged && mh.info.converged && mh.info.iters < 10
            @test !mh.info.dissipation_held && isnan(mh.info.res_diss) && !mf.info.dissipation_held
            @test s_free.N == s_held.N && mf.chi == mh.chi
        end
        # the failure it fixes: with till (kappa = 0.7) the first step, of 1 s, of the bumped margin (G = 2) keeps
        # moving with the free rule (a residual of 2 rtol, at the resolution of the uptake root for so short a step);
        # the default holds the dissipation flux at sweep 10 and converges
        for kap in (0.7,)
            gf, sf = aguamenti_margin(; bump = 100.0); gh, sh = aguamenti_margin(; bump = 100.0)
            mf1 = aguamenti_model0(gf; kappa = kap, G = 2.0, dissipation_rule = FreeDissipation())
            mh1 = aguamenti_model0(gh; kappa = kap, G = 2.0)
            step!(mf1, gf, sf, 1.0); step!(mh1, gh, sh, 1.0)
            @test !mf1.info.converged && mf1.info.iters == mf1.max_iters
            @test mh1.info.converged && mh1.info.iters <= HeldDissipation().after + 1
            @test mh1.info.dissipation_held && mh1.info.res_diss < 1e-4
            @test maximum(abs.(sh.N .- sf.N)) <= 1e-4 * maximum(abs, sf.N)
        end
        # held from sweep 2: the dissipation melt is that of the held flux, and the gap is reported
        g3, s3 = aguamenti_margin()
        m2 = aguamenti_model0(g3; G = 20.0, dissipation_rule = HeldDissipation(; after = 2))
        for dt in (1.0, 5YR)
            step!(m2, g3, s3, dt)
            @test m2.info.converged
            if m2.info.iters >= 2
                @test m2.info.dissipation_held && 0 <= m2.info.res_diss < 1
            end
            @test all(isfinite, s3.N)
        end
    end

    @testset "friction heat against conduction: no switching between wet and dry" begin
        F = FastHydrology
        yr = 365.25 * 86400.0
        Nx, Ny, dx = 21, 3, 1e4
        grid = ArrayHydroGrid(Nx, Ny, (0.0, Nx * dx), (0.0, Ny * dx))
        mask = fill(GROUNDED, Nx, Ny); mask[end, :] .= OCEAN
        g = mask .== GROUNDED
        b = [-100.0 - 10i for i in 1:Nx, j in 1:Ny]
        h = [g[i, j] ? 400 + 1800 * sqrt(1 - (i - 0.5) / Nx) : 0.0 for i in 1:Nx, j in 1:Ny]
        o = ones(Nx, Ny)
        law = RegularizedCoulombSlidingLaw(c_till = 0.3)
        build(kappa, ub, qT; kw...) = (HydroState(grid, HydroMask(mask), copy(h), copy(b)),
            AguamentiHydroModel(grid, kappa .* o, ub / yr .* o, 2.4e-24 .* o, 0.05 .* o, qT .* o; sliding_law = law, k_t = 1e-15, kw...))
        # the water balance of the cells, with the frictional melt at the N they end with: the largest error, relative to
        # the friction and conduction themselves (their difference, the melt, can vanish)
        function balance_error(s, m)
            r = m.routing; tp = r.routing_tape
            inflow = zeros(Nx, Ny)
            for k in eachindex(tp.w)
                tp.src_i[k] == 0 || (inflow[tp.dst_i[k], tp.dst_j[k]] += tp.w[k] * m.psi_out[tp.src_i[k], tp.src_j[k]])
            end
            tau_b = F.calc_tau_b.(Ref(law), s.N, r.abs_v_b)
            melt = (r.mdot_total .+ (tau_b .- r.tau_b) .* r.abs_v_b ./ r.L_w) ./ m.rho_w
            err = inflow .+ (melt .+ m.freeze_deficit .- m.kappa .* m.mdot_t) .* dx^2 .- m.psi_out
            heat = (abs.(r.mdot_fixed) .+ tau_b .* r.abs_v_b ./ r.L_w) ./ m.rho_w
            return maximum(abs, err[g]) / (maximum(heat[g]) * dx^2)
        end
        partly = 0
        for kappa in (0.0, 0.05, 0.5, 1.0), (ub, qT) in ((1.0, 0.06), (2.0, 0.08), (5.0, 0.12), (100.0, 0.12))
            ends = Matrix{Float64}[]
            for dt in (0.25, 1.0)
                s, m = build(kappa, ub, qT)
                @test F.solve_aguamenti!(m, grid, s, F.SteadyMode())
                ok = true; jump = 0.0
                for k in 1:round(Int, 20 / dt)
                    N0 = copy(s.N)
                    step!(m, grid, s, dt * yr)
                    ok &= m.info.converged
                    k * dt > 10 && (jump = max(jump, maximum(abs, s.N .- N0)))
                end
                @test ok
                @test jump < 1e5                              # with lagged friction: up to p_i, every step
                push!(ends, copy(s.N))
                partly += count(m.partial[g] .!= 0)
                @test balance_error(s, m) <= 1e-9
                # partly wet: nothing flows out, and N lies between the wet and the dry value
                for c in findall(m.partial .!= 0)
                    @test m.psi_out[c] == 0 && m.regime[c] == F.AGUAMENTI_PARTLY_WET && 0 < s.N[c] <= m.p_i[c]
                end
            end
            @test ends[1] ≈ ends[2] rtol = 0.02               # the state does not depend on the time step
        end
        @test partly > 0
        # Channels that close within a step, where the supply stops: the till, which sees the channels of the step's start,
        # asks for all the water of a cell whose N, with the channels closed, would let it release some. No water is lost.
        for kappa in (0.02, 0.3), dt in (0.02, 0.1)
            s, m = build(kappa, 100.0, 0.05 - 3.0 / yr * 1000 * 3.35e5)          # 3 m/yr of melt: channels
            @test F.solve_aguamenti!(m, grid, s, F.SteadyMode()) && any(m.chi .== 1)
            set_aguamenti_inputs!(m; q_T = (0.05 + 0.1 / yr * 3.35e8) .* o)       # now the bed loses more heat than it gets
            closed = false
            for _ in 1:5
                chi = copy(m.chi)
                step!(m, grid, s, dt * yr)
                closed |= any((m.partial .!= 0) .& (m.chi .< chi))
                @test m.info.converged
                @test balance_error(s, m) <= 1e-7             # the accuracy of N and the outflow
            end
            @test closed
        end
        # the steady state does not depend on the N the solve starts from
        sa, ma = build(0.0, 2.0, 0.08); sb, mb = build(0.0, 2.0, 0.08); sb.N .= 8e6 .* g
        update_steady_state!(ma, grid, sa); update_steady_state!(mb, grid, sb)
        @test sa.N ≈ sb.N rtol = 1e-6
        # without an N-dependent law, or without sliding, the two options are the same
        for kw in ((; sliding_law = NoFrictionSlidingLaw()), (; sliding_law = PrescribedFieldSlidingLaw(grid, 1e5 .* o)))
            s1, m1 = build(0.3, 20.0, 0.0; kw...); s2, m2 = build(0.3, 20.0, 0.0; kw..., lagged_friction = true)
            update_steady_state!(m1, grid, s1); update_steady_state!(m2, grid, s2)
            @test s1.N == s2.N
        end
        # the scalar shear stress of the cell balance is that of the field version, for every law
        for l in (law, PowerPlasticSlidingLaw(c_till = 0.4, q = 0.25), RegularizedCoulombFieldSlidingLaw(grid, 0.3 .* o),
                  ShaktiRegularizedCoulombSlidingLaw(grid, 2.4e-24 .* o, 0.4))
            s, m = build(0.0, 50.0, 0.0; sliding_law = l)
            s.N .= 1e6 .* g
            F.update_tau_b!(m.routing, s, m.routing.sliding_law)
            @test m.routing.tau_b[5, 2] ≈ F.cell_tau_b(m.routing.sliding_law, 1e6, m.routing.abs_v_b[5, 2], 5, 2)
        end
    end

    @testset "routing options, sliding coupling and N_from_ub!" begin
        grid, state = aguamenti_margin()
        mh = aguamenti_model(grid; routing_potential = HydraulicRouting(), max_iters = 200)
        @test FastHydrology.solve_aguamenti!(mh, grid, state, FastHydrology.SteadyMode())
        Nh = copy(state.N)
        mg = aguamenti_model(grid)
        update_steady_state!(mg, grid, state)
        @test all(isfinite, Nh)
        # with a regularized Coulomb law the frictional heat depends on N: solved per cell with its water (default),
        ms = aguamenti_model(grid; sliding_law = RegularizedCoulombSlidingLaw(c_till = 0.5), max_iters = 100)
        @test !ms.lagged_friction
        @test FastHydrology.solve_aguamenti!(ms, grid, state, FastHydrology.SteadyMode())
        @test any(ms.Q_b .> 0)
        N_joint = copy(state.N)
        # or from the N the solve starts from, held during the solve: repeated calls reach the same state
        ml = aguamenti_model(grid; sliding_law = RegularizedCoulombSlidingLaw(c_till = 0.5), lagged_friction = true)
        @test ml.lagged_friction
        state.N .= 0
        update_steady_state!(ml, grid, state)
        @test all(ml.tau_b[state.mask .== GROUNDED] .== 0)        # N = 0 going in: no friction this call
        for _ in 1:30
            update_steady_state!(ml, grid, state)
        end
        @test maximum(abs, state.N .- N_joint) <= 1e-4 * maximum(N_joint)
        tau_held = copy(ml.tau_b)
        update_steady_state!(ml, grid, state)
        @test ml.info.converged
        @test ml.tau_b == tau_held || maximum(abs, ml.tau_b .- tau_held) <= 1e-4 * maximum(tau_held)
        @test N_responds_to_ub(ms)
        N0 = copy(state.N)
        N_from_ub!(ms, grid, state, fill(200 / YR, grid.Nx, grid.Ny))
        pr = findall(==(AGUAMENTI_PRESSURIZED), ms.regime)
        @test !isempty(pr)
        @test all(state.N[pr] .>= N0[pr])    # faster sliding opens cavities: the same flux at higher N
        # a host that refreshes the thickness in place between solves: the overburden follows it
        h0 = copy(state.h)
        state.h .*= 0.9
        N_from_ub!(ms, grid, state, fill(200 / YR, grid.Nx, grid.Ny))
        @test ms.p_i ≈ ms.params.rho_i * ms.params.g .* state.h
        @test all(state.N[state.mask .== GROUNDED] .<= ms.p_i[state.mask .== GROUNDED] .* (1 + 1e-12))
        state.h .= h0
        @test_throws ArgumentError aguamenti_model(grid; kappa = 1.5)
        @test_throws ArgumentError aguamenti_model(grid; routing_options = (psi_out_algorithm = RecursivePsiOut(),))
    end

    @testset "no sliding: no channel until the sheet is saturated, N tends to the floor" begin
        grid, state = aguamenti_margin()
        function run(v; steps = 0)
            local m = AguamentiHydroModel(grid, zeros(grid.Nx, grid.Ny), v, fill(A, grid.Nx, grid.Ny), fill(0.05, grid.Nx, grid.Ny),
                                          zeros(grid.Nx, grid.Ny); dissipation_melt = false)
            local s = deepcopy(state)
            steps == 0 ? update_steady_state!(m, grid, s) : foreach(_ -> step!(m, grid, s, 100YR), 1:steps)
            return m, s
        end
        rows(v) = (ub = fill(u_b, grid.Nx, grid.Ny); ub[1, :] .= v; ub)       # an ice divide: the first row does not slide
        m, s = run(rows(0.0)); mr, sr = run(rows(u_b))
        @test all(m.q[1, :] .> 0) && all(m.q_on[1, :] .> m.q[1, :])
        @test m.q_on == mr.q_on                                               # the onset does not depend on sliding
        @test all(m.chi .== 0) && all(m.N_inf[1, :] .== p.N_f)
        @test s.N[2:end, :] == sr.N[2:end, :]                                 # the sliding ice is not affected
        # N -> 0 (the floor) continuously as u_b -> 0, as u_b^(1/3)
        N(v) = run(rows(v))[1].N_star[1, 1]
        @test N(1e-3u_b) ≈ N(u_b) / 10 rtol = 1e-3
        @test N(1e-9u_b) < p.N_f && N(0.0) == 0
        # time stepping gives the same state as the steady solve
        mt, st = run(rows(0.0); steps = 20)
        @test all(mt.chi .== 0)
        @test st.N ≈ s.N rtol = 1e-6
        # ice at rest: no channels; and no channel in a cell without water
        m0, s0 = run(zeros(grid.Nx, grid.Ny))
        gr = state.mask .== GROUNDED
        @test all(m0.q[gr] .< m0.q_on[gr]) && all(m0.chi .== 0) && all(m0.N_inf[gr] .== p.N_f)
        md = aguamenti_model(grid; u_b = 0.0, G = 0.0); sd = deepcopy(state); update_steady_state!(md, grid, sd)
        @test all(md.chi .== 0) && all(md.q_on[gr] .> 0)
    end

    @testset "mixed beds: channels form when the sheet, the film and the canals are saturated" begin
        D_s = 2e-3
        # the canals are saturated when they are as wide as their spacing, whatever A, l_s and N_f
        for Psi in (1.0, 10.0, 100.0, 1000.0), D in (5e-4, 2e-3, 1e-2)
            for (q, A_) in ((p, A), (aguamenti_remake(p; l_s = 100.0), 1e-25))
                N_c = canal_cover_pressure(q, A_, D)
                @test canal_cover(q, N_c, A_, D) ≈ 1 rtol = 1e-12
                @test canal_saturation_flux(q, Psi, D) ≈ canal_discharge(q, N_c, Psi, A_, D) / q.l_s rtol = 1e-12
            end
            @test onset_flux(p, 0.0, Psi, D) == onset_flux(p, Psi) == sheet_saturation_flux(p, Psi)
            soft = film_saturation_flux(p, Psi) + canal_saturation_flux(p, Psi, D)
            @test onset_flux(p, 0.3, Psi, D) ≈ 0.7 * sheet_saturation_flux(p, Psi) + 0.3 * soft rtol = 1e-14
            @test onset_flux(aguamenti_remake(p; N_f = 1e5), 0.3, Psi, D) == onset_flux(p, 0.3, Psi, D)
        end
        # values quoted in the paper [m2/a] for kappa = 0.5: canals delay the onset on gentle slopes, not on steep ones
        for (Psi, q) in ((10.0, 7.9e5), (100.0, 9.0e4), (1000.0, 6.3e4))
            @test onset_flux(p, 0.5, Psi, D_s) * YR ≈ q rtol = 0.01
        end
        # a channel can be sustained at the onset flux: q_sn <= q_on (additive recurrence over the ranges)
        lu(x, a, b) = a * (b / a)^x
        ratio = maximum(1:2000) do n
            k = 0.01 + 0.98aguamenti_draw(n, 1); Psi = lu(aguamenti_draw(n, 2), 1, 3000); u = lu(aguamenti_draw(n, 3), 1, 3000) / YR
            A_ = lu(aguamenti_draw(n, 4), 1e-25, 5e-24); D = lu(aguamenti_draw(n, 5), 5e-4, 1e-2)
            saddle_node_flux(p, k, Psi, u, A_, D)[1] / onset_flux(p, k, Psi, D)
        end
        @test ratio < 1
        # the growth rate at the onset is that of a hard bed at its own onset, and it is 0 below
        for k in (0.1, 0.5, 0.9), Psi in (10.0, 100.0, 1000.0)
            q_on = onset_flux(p, k, Psi, D_s)
            @test channel_growth_rate(p, q_on, Psi, q_on) ≈ channel_growth_rate(p, onset_flux(p, Psi), Psi) rtol = 1e-12
            @test channel_growth_rate(p, 0.999q_on, Psi, q_on) == 0
        end
        # a model: the onset of every cell, and no channel while the canals carry the water that the sheet cannot carry
        grid, state = aguamenti_margin()
        m = aguamenti_model(grid; kappa = 0.5, G = 200.0, dissipation_melt = false); s = deepcopy(state); update_steady_state!(m, grid, s)
        g = findall(state.mask .== GROUNDED)
        @test all(m.q_on[c] == onset_flux(m.params, 0.5, m.Psi[c], m.D_s[c]) for c in g)
        between = [c for c in g if sheet_saturation_flux(m.params, m.Psi[c]) <= m.q[c] < m.q_on[c]]
        @test !isempty(between) && all(m.chi[between] .== 0)
        @test all(c -> m.q_sn[c] <= m.q_on[c], g)
    end

    @testset "developing channels: a fraction chi of the developed flux, N continuous for every kappa" begin
        FH = FastHydrology
        p_i, D_s = 917 * 9.81 * 1500, 2e-3
        chis = range(0, 1; length = 201)
        for kappa in (0.0, 1e-3, 0.5), (Psi, fac) in ((100.0, 1.05), (100.0, 1.6), (10.0, 1.2), (1000.0, 1.2), (100.0, 0.9))
            q = fac * onset_flux(p, kappa, Psi, D_s)
            q_sn, N_sn = saddle_node_flux(p, kappa, Psi, u_b, A, D_s)
            @test q_sn < q
            root(chi) = flux_balance_root(p, q, chi, kappa, Psi, u_b, A, D_s, p_i, q_sn; N_sn)[1]
            N_0, N_1 = root(0.0), root(1.0)
            Ns = root.(chis)
            @test issorted(Ns) && Ns[1] == N_0 && Ns[end] == N_1 > 1e5
            # both ends are limits: no jump when the channel starts or when it is developed
            @test abs(root(1e-9) - N_0) < 1.0
            @test root(1 - 1e-9) ≈ N_1 rtol = 1e-4
            # water balance: the channel's share and the other elements carry q, unless the ice is uplifted
            for chi in (0.1, 0.5, 0.9)
                N = root(chi)
                q_ch = FH.developing_channel_flux(p, q, chi, kappa, Psi, u_b, A, D_s, q_sn; N_sn)
                @test q_ch ≈ chi * channel_discharge(p, N_1, Psi, A) / p.l_h rtol = 1e-10     # N_1 to ~1e-12, Q_h ~ N^15
                if N > 0
                    @test total_flux(p, N, 0.0, kappa, Psi, u_b, A, D_s) + (1 - kappa) * q_ch ≈ q rtol = 1e-8
                else
                    @test total_flux(p, p.N_lo, 0.0, kappa, Psi, u_b, A, D_s) + (1 - kappa) * q_ch <= q
                end
            end
        end
        # a trace of till changes nothing
        q = 1.6onset_flux(p, 100.0)
        for chi in (0.3, 0.7, 0.9, 0.99)
            N = map((0.0, 1e-5)) do kappa
                q_sn, N_sn = saddle_node_flux(p, kappa, 100.0, u_b, A, D_s)
                regime_pressure(p, flux_balance_root(p, q, chi, kappa, 100.0, u_b, A, D_s, p_i, q_sn; N_sn)[1], p_i)[1]
            end
            @test N[1] ≈ N[2] rtol = 1e-2
        end
        # a model in time steps: N rises to its steady value as the channels grow, and the result does not hinge on dt
        function grow(kappa, dt, t_end)
            grid, state = aguamenti_margin()
            m = aguamenti_model(grid; kappa, G = 200.0, dissipation_melt = false)
            conv = true
            for _ in 1:round(Int, t_end / dt)
                step!(m, grid, state, dt); conv &= m.info.converged
            end
            return m, state, grid, conv
        end
        for kappa in (0.0, 1e-3)
            m1, s1, _, c1 = grow(kappa, 1YR, 6YR); m2, s2, _, c2 = grow(kappa, 0.25YR, 6YR)
            @test c1 && c2
            dev = findall((0.05 .< m1.chi .< 0.95) .& (m1.q .>= m1.q_on) .& (s1.mask .== GROUNDED))
            @test !isempty(dev)
            @test maximum(abs, m1.chi[dev] .- m2.chi[dev]) < 0.05
            @test maximum(abs, s1.N[dev] .- s2.N[dev]) < 0.1maximum(s1.N)
            c = dev[1]
            @test m1.q_ch[c] > 0
        end
    end

    @testset "developing channels under thin ice (p_i < N_1): N rises to p_i as chi -> 1" begin
        FH = FastHydrology
        D_s = 2e-3
        for kappa in (0.0, 0.5), (Psi, fac, H) in ((100.0, 1.8, 150.0), (300.0, 4.0, 250.0), (1000.0, 9.0, 500.0))
            q = fac * onset_flux(p, kappa, Psi, D_s)
            p_i = 917 * 9.81 * H
            q_sn, N_sn = saddle_node_flux(p, kappa, Psi, u_b, A, D_s)
            root(chi, p_i) = flux_balance_root(p, q, chi, kappa, Psi, u_b, A, D_s, p_i, q_sn; N_sn)[1]
            N_1 = root(1.0, 1e9)                       # the developed channel under thick ice
            kappa == 0 && @test N_1 > p_i              # the case of this test on a hard bed
            # the overburden caps N, it does not change what the channel carries
            for chi in (0.0, 0.3, 0.6, 0.9, 0.97, 0.99, 0.999, 1 - 1e-9, prevfloat(1.0), 1.0)
                @test root(chi, p_i) ≈ min(root(chi, 1e9), p_i) rtol = 1e-9
            end
            @test root(prevfloat(1.0), p_i) ≈ min(N_1, p_i) rtol = 1e-6
            q_ch = FH.developing_channel_flux(p, q, 0.9, kappa, Psi, u_b, A, D_s, q_sn; N_sn)
            @test q_ch ≈ 0.9 * channel_discharge(p, N_1, Psi, A) / p.l_h rtol = 1e-9
            # the same in single precision, where Q_h ~ N^15 overflows far above N_1
            p32 = aguamenti_model32().params
            q32, N32 = saddle_node_flux(p32, Float32(kappa), Float32(Psi), Float32(u_b), Float32(A), Float32(D_s))
            N = flux_balance_root(p32, Float32(q), 0.99f0, Float32(kappa), Float32(Psi), Float32(u_b), Float32(A), Float32(D_s), Float32(p_i), q32; N_sn = N32)[1]
            @test N ≈ root(0.99, p_i) rtol = 1e-3
        end
        # a land margin in time steps: channels that open under the thin ice of the terminus end at the steady N
        Nx, Ny, dx = 26, 3, 2e3
        grid = ArrayHydroGrid(Nx, Ny, (0.0, Nx * dx), (0.0, Ny * dx))
        x = [(i - 0.5) * dx for i in 1:Nx, _ in 1:Ny]
        h = @. max(6 * (sqrt(max((Nx - 1) * dx - x, 0) + 5e3) - sqrt(5e3)) + 1, 0)
        mask = fill(GROUNDED, Nx, Ny); mask[end, :] .= LAND; h[end, :] .= 0
        state = HydroState(grid, HydroMask(mask), h, zeros(Nx, Ny))
        new() = aguamenti_model0(grid; G = 20.0, dissipation_melt = false)
        ms, ss = new(), deepcopy(state); update_steady_state!(ms, grid, ss)
        thin = findall((mask .== GROUNDED) .& (ms.chi .== 1) .& (ss.N .>= 0.999 .* ms.p_i))
        @test length(thin) >= 3                        # developed channels whose N is the overburden
        mt, st = new(), deepcopy(state)
        for _ in 1:200
            step!(mt, grid, st, 0.5YR)
        end
        @test all(mt.chi[thin] .> 0.99)
        @test st.N[thin] ≈ ss.N[thin] rtol = 1e-2
    end

    @testset "steady channel state: none in dry cells, none below the saddle node" begin
        # q_on < q_sn: the channel that opens cannot be sustained
        @test steady_channel_indicator(0.0, 0.7, 0.5, 1.0) == 0 && steady_channel_indicator(1.0, 0.7, 0.5, 1.0) == 0
        @test steady_channel_indicator(0.0, 1.1, 0.5, 1.0) == 1
        # no water, no channel, whatever the thresholds
        @test steady_channel_indicator(1.0, 0.0, 0.0, 0.0) == 0
        # cells without sliding and without water
        grid, state = aguamenti_margin()
        ub = fill(u_b, grid.Nx, grid.Ny); ub[1:3, :] .= 0
        G = zeros(grid.Nx, grid.Ny); G[6:end, :] .= 0.1
        cold = zeros(grid.Nx, grid.Ny); cold[8, 2] = 1       # a cold cell that receives water
        for chi0 in (0.0, 1.0)
            m = AguamentiHydroModel(grid, zeros(grid.Nx, grid.Ny), ub, fill(A, grid.Nx, grid.Ny), G, zeros(grid.Nx, grid.Ny); chi0, cold)
            update_steady_state!(m, grid, state)
            g = state.mask .== GROUNDED
            dry = g .& (m.dry .!= 0)
            @test dry[1, 1] && dry[8, 2] && m.q_in[8, 2] > 0
            @test all(m.chi[dry] .== 0) && all(m.q_ch[dry] .== 0)
            @test all(m.chi[g .& (m.q .< m.q_sn)] .== 0)
        end
        # a soft bed has no channels, whatever the initial state
        m = AguamentiHydroModel(grid, ones(grid.Nx, grid.Ny), ub, fill(A, grid.Nx, grid.Ny), fill(5.0, grid.Nx, grid.Ny), zeros(grid.Nx, grid.Ny); chi0 = 1.0)
        update_steady_state!(m, grid, state)
        @test all(m.chi[state.mask .== GROUNDED] .== 0)
        m.chi .= 1; step!(m, grid, state, YR)
        @test all(m.chi[state.mask .== GROUNDED] .== 0)
    end
    @testset "steady state: dry cells with till take no grounding-line correction" begin
        # ice near flotation, where Eq. (20) lowers N in every cell; no water in the upper half
        grid, state = aguamenti_afloat(; hab = 60.0)
        Nx, Ny = grid.Nx, grid.Ny
        for kappa in (0.5, 1.0)
            G = zeros(Nx, Ny); G[7:end, :] .= 0.5
            m = AguamentiHydroModel(grid, fill(kappa, Nx, Ny), fill(u_b, Nx, Ny), fill(A, Nx, Ny), G, zeros(Nx, Ny); coupling_length_kamb86 = 0.0)
            update_steady_state!(m, grid, state)
            g = state.mask .== GROUNDED
            dry, wet = findall(g .& (m.dry .!= 0)), findall(g .& (m.dry .== 0))
            @test length(dry) == 6Ny && !isempty(wet)
            @test all(m.N_wet[c] < 0.9 * till_bounds(p, m.p_i[c])[2] for c in dry)       # the correction would lower them
            @test all(m.N_t[c] == till_bounds(p, m.p_i[c])[2] for c in dry)
            @test all(state.N[c] ≈ (1 - kappa) * m.p_i[c] + kappa * min(m.N_t[c], m.p_i[c]) for c in dry)
            @test all(state.N[c] == m.N_wet[c] for c in wet)                             # wet cells keep it
            # and the state is steady: a step leaves it
            N0 = copy(state.N)
            step!(m, grid, state, YR)
            @test all(state.N[c] ≈ N0[c] for c in dry)
        end
    end
    @testset "dry cells: the mean of rock (p_i) and till (N_t) over the bed" begin
        dn = FastHydrology.dry_effective_pressure
        @test dn(0.0, NaN, 2e7) == 2e7 && dn(1.0, 1.5e6, 2e7) == 1.5e6 && dn(1.0, 3e7, 2e7) == 2e7
        @test dn(0.25, 1.6e6, 2e7) ≈ 0.75 * 2e7 + 0.25 * 1.6e6
        @test dn(1e-9, 1.6e6, 2e7) ≈ dn(0.0, 1.6e6, 2e7) rtol = 1e-8        # continuous for a trace of till
        # a bed without water, in steady state and in steps, with both till exchanges: nothing moves
        grid, state = aguamenti_margin()
        g = findall(==(GROUNDED), state.mask)
        for kappa in (1e-6, 0.3, 1.0), te in (FastHydrology.ImplicitTillExchange(), LaggedTillExchange())
            m = aguamenti_model(grid; kappa, G = 0.0, till_exchange = te)
            update_steady_state!(m, grid, state)
            @test all(m.dry[g] .== 1)
            N_max = [till_bounds(p, m.p_i[c])[2] for c in g]
            @test m.N_t[g] == N_max
            @test state.N[g] ≈ @. (1 - kappa) * m.p_i[g] + kappa * min(N_max, m.p_i[g])
            N0 = copy(state.N)
            for _ in 1:3
                step!(m, grid, state, YR)
                @test maximum(abs, m.demand[g]) <= 1e-20 && maximum(abs, m.mdot_t[g]) <= 1e-20      # the till is not drained towards p_i
            end
            @test m.N_t[g] ≈ N_max && state.N[g] ≈ N0[g]
        end
    end

    @testset "review fixes" begin
        grid, state = aguamenti_margin()
        Nx, Ny = grid.Nx, grid.Ny
        # Dry cells of a mixed bed no longer flip between wet and dry within a step
        m = aguamenti_model(grid; kappa = 0.3, G = 10.0, k_t = 1e-14, N_t0 = 1.7e6, max_iters = 60)
        @test FastHydrology.solve_aguamenti!(m, grid, state, FastHydrology.StepMode(0.1YR, nothing))
        # ... nor do whole flow lines on a longer margin (the till uptake is solved cell by cell in routing order)
        gl = ArrayHydroGrid(80, 4, (0.0, 400e3), (0.0, 20e3))
        hl = [600.0 + 2400.0 * sqrt(max(0.0, 1 - (i - 0.5) / 80)) for i in 1:80, j in 1:4]
        bl = [-100.0 - 200.0 * (i - 0.5) / 80 for i in 1:80, j in 1:4]
        ml = fill(GROUNDED, 80, 4); ml[end, :] .= OCEAN
        sl = HydroState(gl, HydroMask(ml), hl, bl)
        mm = aguamenti_model(gl; kappa = 0.4, G = 0.3, k_t = 1e-15, max_iters = 60)
        update_steady_state!(mm, gl, sl)
        mm.N_t .= 1.7e6
        @test FastHydrology.solve_aguamenti!(mm, gl, sl, FastHydrology.StepMode(0.05YR, nothing))

        # Freeze-on: no release where there is no till, and no more than the till holds (Eq. 9b)
        qT = zeros(Nx, Ny); qT[1:3, :] .= 0.3
        for (kappa, Nt0) in ((0.0, nothing), (1.0, 1e9))
            mf = AguamentiHydroModel(grid, fill(kappa, Nx, Ny), fill(u_b, Nx, Ny), fill(A, Nx, Ny), fill(0.05, Nx, Ny), qT; N_t0 = Nt0)
            step!(mf, grid, state, YR)
            @test mf.dry[2, 2] == 1
            @test mf.mdot_t[2, 2] ≈ 0 atol = 1e-20
            @test mf.freeze_deficit[2, 2] > 0
        end
        # The till follows the exchange applied, Eq. (29)
        mt = aguamenti_model(grid; kappa = 1.0, k_t = 1e-15, N_t0 = 1e6, G = 0.5)
        Nt0 = copy(mt.N_t)
        step!(mt, grid, state, YR)
        g = 1:Nx-1
        @test mt.N_t[g, :] ≈ till_stress_after_exchange.(Ref(p), Nt0[g, :], mt.mdot_t[g, :], YR, mt.h_t[g, :], mt.p_i[g, :]) rtol = 1e-12

        # The dissipation melt is q Psi >= 0, also in a hollow of the potential
        gridb, stateb = aguamenti_margin(bump = 30.0)
        md = aguamenti_model(gridb; G = 1.0)
        update_steady_state!(md, gridb, stateb)
        @test all(>=(0), md.Q_diss)

        # Steady chi depends on the indicator before the solve and the converged q, not on the iteration path
        ma = aguamenti_model(grid; G = 20.0)
        update_steady_state!(ma, grid, state)
        mb = aguamenti_model(grid; G = 20.0)
        state.N .= 5e6
        update_steady_state!(mb, grid, state)
        @test ma.chi == mb.chi
        @test all(ma.chi .== steady_channel_indicator.(0.0, ma.q_in, ma.q_on, ma.q_sn) .* (stateb.mask .== GROUNDED))

        # Diagnostic element fluxes: the channel term is zero off the channelized branch
        @test all(ma.q_ch[ma.chi .== 0] .== 0)
        # Keywords of K24 that Aguamenti does not use are rejected
        @test_throws ArgumentError aguamenti_model(grid; routing_options = (sensible_heat = true,))
        @test aguamenti_model(grid; routing_options = (q_max = 1.0,)) isa AguamentiHydroModel
    end

    @testset "weighted routing (Eq. 26)" begin
        FH = FastHydrology
        @test aguamenti_model0(grid1).routing_potential isa GeometricRouting
        @test_throws UndefKeywordError WeightedRouting()                  # no default strength of the feedback
        @test WeightedRouting(0.2) == WeightedRouting(; gamma0 = 0.2)
        @test_throws ArgumentError WeightedRouting(-0.1)
        # gamma0 = 0 is GeometricRouting
        grid, sa = aguamenti_margin(bump = 20.0)
        _, sb = aguamenti_margin(bump = 20.0)
        mg = aguamenti_model0(grid; kappa = 0.3, G = 20.0)
        mw = aguamenti_model0(grid; kappa = 0.3, G = 20.0, routing_potential = WeightedRouting(0.0))
        for _ in 1:3
            step!(mg, grid, sa, 2YR)
            step!(mw, grid, sb, 2YR)
        end
        @test sa.N == sb.N && mg.q == mw.q && mg.chi == mw.chi
        @test mw.info.routing_builds == 1 && mw.info.G_gamma == 0 && mw.info.clipped == 0
        # A step builds the graph once, from chi^(j) and N^(j-1); steady solves rebuild it every sweep
        m = aguamenti_model0(grid; kappa = 0.3, G = 20.0, routing_potential = WeightedRouting(0.5), max_iters = 200)
        # (here channels form in uplift and the graph cycles: it is held after max_iters ÷ 2 sweeps, the
        # fluxes and N then settle on the held graph, but the routing has not, so the solve reports that it
        # did not converge: res_route = 0.34 > rtol, against res_q, res_N ~ 1.6e-7)
        @test !FH.solve_aguamenti!(m, grid, sb, FH.SteadyMode())
        @test !m.info.converged && m.info.iters < m.max_iters
        @test m.info.routing_builds == m.max_iters ÷ 2 && m.info.res_route > 0.1
        @test m.info.res_q <= m.rtol && m.info.res_N <= m.rtol
        @test all(isfinite, sb.N)
        # route_rtol: a held graph within route_rtol of the final N counts as converged (default 0: never)
        @test WeightedRouting(0.5).route_rtol == 0 && WeightedRouting(; gamma0 = 0.5, route_rtol = 0.5) == WeightedRouting(0.5, 0.5)
        @test_throws ArgumentError WeightedRouting(0.5, -0.1)
        _, st = aguamenti_margin(bump = 20.0)
        mt = aguamenti_model0(grid; kappa = 0.3, G = 20.0, routing_potential = WeightedRouting(0.5, 0.5), max_iters = 200)
        @test FH.solve_aguamenti!(mt, grid, st, FH.SteadyMode())
        @test mt.info.converged && mt.info.res_route <= 0.5
        _, st = aguamenti_margin(bump = 20.0)
        mt = aguamenti_model0(grid; kappa = 0.3, G = 20.0, routing_potential = WeightedRouting(0.5, 0.01), max_iters = 200)
        @test !FH.solve_aguamenti!(mt, grid, st, FH.SteadyMode())
        # route_qmin: res_route only over cells with q_in > route_qmin (default 0: every grounded cell)
        @test WeightedRouting(0.5).route_qmin == 0 && WeightedRouting(; gamma0 = 0.5, route_qmin = 1e-6) == WeightedRouting(0.5, 0.0, 1e-6)
        @test_throws ArgumentError WeightedRouting(0.5, 0.0, -1.0)
        qcut = 0.5 * maximum(m.q_in)
        rp = WeightedRouting(0.5, 0.0, qcut)
        Ns = maximum(sb.N[sb.mask .== GROUNDED])
        k = (sb.mask .== GROUNDED) .& (abs.(m.q_in) .> qcut)
        @test FH.routing_residual(m, rp, grid, sb, FH.SteadyMode(), Ns) ≈ maximum(abs.(m.N_route[k] .- sb.N[k])) / Ns
        @test FH.routing_residual(m, WeightedRouting(0.5, 0.0, 0.0), grid, sb, FH.SteadyMode(), Ns) ==
              FH.routing_residual(m, WeightedRouting(0.5), grid, sb, FH.SteadyMode(), Ns)
        # a threshold above every flux leaves no cell: the held graph counts as settled
        _, st = aguamenti_margin(bump = 20.0)
        mt = aguamenti_model0(grid; kappa = 0.3, G = 20.0, routing_potential = WeightedRouting(0.5, 0.0, 1e3), max_iters = 200)
        @test FH.solve_aguamenti!(mt, grid, st, FH.SteadyMode())
        @test mt.info.converged && mt.info.res_route == 0
        # with a weaker feedback the graph settles on the N it produces
        _, sc = aguamenti_margin(bump = 20.0)
        mc = aguamenti_model0(grid; kappa = 0.3, G = 5.0, routing_potential = WeightedRouting(0.5), max_iters = 100)
        @test FH.solve_aguamenti!(mc, grid, sc, FH.SteadyMode())
        @test mc.info.converged && mc.info.routing_builds == mc.info.iters
        @test mc.routing_relaxation * mc.info.res_route <= mc.rtol
        @test isnan(mg.info.res_route)
        # gamma0 > 0 changes the graph: the step's correction is Eq. (26) at chi^(j) and N^(j-1), and the
        # routed flux differs from the geometric one (by most of max q on this bumpy margin)
        _, sg = aguamenti_margin(bump = 20.0)
        _, sw = aguamenti_margin(bump = 20.0)
        mg2 = aguamenti_model0(grid; kappa = 0.3, G = 20.0)
        mw2 = aguamenti_model0(grid; kappa = 0.3, G = 20.0, routing_potential = WeightedRouting(0.5))
        for k in 1:3
            step!(mg2, grid, sg, 2YR)
            step!(mw2, grid, sw, 2YR)
            C = copy(mw2.route_corr)
            FH.weighted_routing_correction!(mw2, grid, sw, 0.5, mw2.chi_start, mw2.N_lag)
            @test C == mw2.route_corr
            # (the first step from a fresh state has N^(j-1) = state.N = 0, so no correction)
            @test k == 1 ? all(C .== 0) : any(C .> 0)
        end
        @test maximum(abs.(mg2.q .- mw2.q)) > 0.1 * maximum(mg2.q)
        for _ in 1:3
            step!(m, grid, sb, 2YR)
            @test m.info.routing_builds == 1 && isfinite(m.info.G_gamma)
        end
        @test all(isfinite, sb.N)
        # The clip (Eq. 26c): below gamma0 (1 - chi) N, 0 where chi = 1, every face within min(Psi) d / sqrt(2)
        Nx, Ny = grid.Nx, grid.Ny
        chi = zeros(Nx, Ny); chi[3:5, 2:3] .= 1
        Nr = [p_i * (0.2 + 0.8 * isodd(i + j)) for (p_i, i, j) in ((m.p_i[i, j], i, j) for i in 1:Nx, j in 1:Ny)]
        FH.weighted_routing_correction!(m, grid, sb, 0.5, chi, Nr)
        C, P, g = m.route_corr, m.Psi, sb.mask .== GROUNDED
        @test m.info.G_gamma > 1 && m.info.clipped > 0
        @test all(C .<= 0.5 .* (1 .- chi) .* Nr .* g .+ 1e-9) && all(C[chi .== 1] .== 0) && all(C[.!g] .== 0)
        s = 1 / sqrt(2)
        for j in 1:Ny, i in 1:Nx
            g[i, j] || continue
            i < Nx && g[i + 1, j] && @test abs(C[i + 1, j] - C[i, j]) <= min(P[i, j], P[i + 1, j]) * s * grid.dx * (1 + 1e-12)
            j < Ny && g[i, j + 1] && @test abs(C[i, j + 1] - C[i, j]) <= min(P[i, j], P[i, j + 1]) * s * grid.dy * (1 + 1e-12)
        end
        # ... and the largest such field: every clipped cell is held by a neighbour at the bound
        for j in 1:Ny, i in 1:Nx
            (g[i, j] && C[i, j] < 0.5 * (1 - chi[i, j]) * Nr[i, j] - 1e-6) || continue
            held = false
            for (a, b, d) in ((i - 1, j, grid.dx), (i + 1, j, grid.dx), (i, j - 1, grid.dy), (i, j + 1, grid.dy))
                (1 <= a <= Nx && 1 <= b <= Ny && g[a, b]) || continue
                held |= C[i, j] ≈ C[a, b] + min(P[i, j], P[a, b]) * s * d
            end
            @test held
        end
        # the gradient the routing sees never exceeds Psi, with either of K24's stencils: the face one
        # (the default with Warner) and the centred one (each centred component within Psi/sqrt(2))
        r = m.routing
        phi0 = copy(r.phi0)
        r.phi0 .= C
        @test r.gradient_discretization isa FH.FaceGradient
        for gd in (FH.FaceGradient(), FH.CentredGradient())
            FH.update_true_gradient_magnitude!(r, grid, gd)
            @test all(r.abs_grad_phi0[g] .<= P[g] .* (1 + 1e-9))
        end
        r.phi0 .= phi0
        FH.update_true_gradient_magnitude!(r, grid, r.gradient_discretization)
        alloc(f, args...) = (f(args...); @allocated f(args...))
        @test alloc(FH.weighted_routing_correction!, m, grid, sb, 0.5, chi, Nr) == 0
    end

    @testset "channel indicator before the flux balance (Sect. 4)" begin
        grid, state = aguamenti_margin()
        m = aguamenti_model(grid; G = 20.0)
        # the first step from chi = 0 already uses the channels it grows: the channel term is in the balance
        step!(m, grid, state, 2YR)
        @test any(m.chi .> 0) && any(m.q_ch .> 0)
        for _ in 1:2
            chi0, N0 = copy(m.chi), copy(state.N)
            dt = 3YR
            step!(m, grid, state, dt)
            for c in findall(state.mask .== GROUNDED)
                q = m.q[c]
                chi = advance_channel_indicator(m.params, chi0[c], q, m.q_on[c], m.q_sn[c],
                                                channel_growth_rate(m.params, q, m.Psi[c], m.q_on[c]), N0[c], m.A_visc[c], dt)
                @test m.chi[c] ≈ chi rtol = 1e-12 atol = 1e-14
            end
            @test m.chi_start == chi0 && m.N_lag == N0
        end
    end

    @testset "till exchange: implicit (default) and lagged (Eqs. 27-28)" begin
        grid, state = aguamenti_margin()
        Nx, Ny = grid.Nx, grid.Ny
        area = grid.dx * grid.dy
        @test aguamenti_model(grid).till_exchange isa ImplicitTillExchange
        # Implicit: a wet cell's till follows Eq. (28a) towards the N of the end of the step, with the
        # undrained term after the decay
        mi = aguamenti_model(grid; kappa = 1.0, k_t = 1e-14, N_t0 = 6e5, G = 5.0)
        update_steady_state!(mi, grid, state)
        mi.N_t .= 6e5
        dH = fill(-2 / YR, Nx, Ny)
        dt = 0.5YR
        Nt0 = copy(mi.N_t)
        step!(mi, grid, state, dt; dH_dt = dH)
        wet = findall((mi.dry .== 0) .& (state.mask .== GROUNDED))
        @test !isempty(wet)
        for c in wet
            T_t = till_consolidation_time(p, Nt0[c], mi.h_t[c], mi.k_t[c])
            Nmin, Nmax = till_bounds(p, mi.p_i[c])
            N_dag = clamp(mi.N_wet[c], Nmin, Nmax) + (1 - p.B) * p.rho_i * p.g * dH[c] * T_t     # Eq. (28a)
            @test mi.N_t[c] ≈ N_dag + (Nt0[c] - N_dag) * exp(-dt / T_t) rtol = 1e-6                # Eq. (28b)
        end

        # Lagged: Eq. (28b) at N^(j-1), bounded by the water available and by the water the till holds
        for (Nt_start, G) in ((1.5e6, 0.3), (1.5e6, 5.0), (2e4, 5.0))
            ml = aguamenti_model(grid; kappa = 1.0, k_t = 1e-14, N_t0 = Nt_start, G = G, till_exchange = LaggedTillExchange())
            @test ml.till_exchange isa LaggedTillExchange
            update_steady_state!(ml, grid, state)
            ml.N_t .= Nt_start
            N_lag, Nt0 = copy(state.N), copy(ml.N_t)
            @test FastHydrology.solve_aguamenti!(ml, grid, state, FastHydrology.StepMode(dt, nothing))
            gr = findall((state.mask .== GROUNDED))
            for c in gr
                co = FastHydrology.till_relax_coefficients(p, Nt0[c], dt, ml.h_t[c], ml.k_t[c], ml.p_i[c], 0.0)
                @test ml.demand[c] ≈ FastHydrology.till_lagged_exchange(p, co, N_lag[c]) rtol = 1e-12
                @test ml.mdot_t[c] >= -ml.release_max[c] * (1 + 1e-12)
                if ml.dry[c] == 0
                    @test ml.mdot_t[c] ≈ max(ml.demand[c], -ml.release_max[c]) rtol = 1e-12
                else
                    @test ml.mdot_t[c] <= ml.demand[c]       # all the water available, no more than asked for
                end
            end
            # the water budget closes and the till stores exactly the exchange
            supply = sum(ml.mdot_total[i, j] / p.rho_w for i in 1:Nx-1, j in 1:Ny) * area
            @test supply ≈ sum(ml.psi_out[Nx - 1, :]) + sum(ml.mdot_t[1:Nx-1, :]) * area rtol = 1e-8
            if Nt_start < 1e5
                @test any(ml.mdot_t[1:Nx-1, :] .< 0)        # a loose till releases water
            elseif G < 1
                @test any(ml.dry[1:Nx-1, :] .== 1)         # a dense one takes all of a small supply
            end
        end
        # the step itself, and the bounded release within the till bounds
        ml = aguamenti_model(grid; kappa = 1.0, k_t = 1e-14, N_t0 = 2e4, G = 5.0, till_exchange = LaggedTillExchange())
        for _ in 1:3
            step!(ml, grid, state, dt)
        end
        Nmin = till_bounds(p, 0.0)[1]
        @test all(Nmin - 1e-9 .<= ml.N_t[1:Nx-1, :] .<= ml.p_i[1:Nx-1, :] .+ 1e-6)
        @test all(ml.freeze_deficit .>= 0)
        # the water the till has gained is the exchange applied, by the storage law
        for Nt_start in (1.5e6, 2e4)
            _, sl = aguamenti_margin()
            ml = aguamenti_model(grid; kappa = 1.0, k_t = 1e-14, N_t0 = Nt_start, G = 5.0, till_exchange = LaggedTillExchange())
            update_steady_state!(ml, grid, sl)
            ml.N_t .= Nt_start
            Nt0 = copy(ml.N_t)
            step!(ml, grid, sl, dt)
            @test any(ml.mdot_t .!= 0)
            for c in findall(sl.mask .== GROUNDED)
                Nmin, Nmax = till_bounds(p, ml.p_i[c])
                Nmin < ml.N_t[c] < Nmax || continue
                @test FastHydrology.till_water_uptake(p, Nt0[c], ml.N_t[c] - Nt0[c], ml.h_t[c]) ≈ ml.mdot_t[c] * dt rtol = 1e-8
            end
        end
        # for short steps the two exchanges agree to first order: the lagged one relaxes the till towards
        # N^(j-1) (here the steady N), the implicit one towards the N of the end of the step. On a soft bed
        # N follows the flux (the canal root, Eq. 19), which the uptake changes: here by ~7%, so the
        # demands, proportional to N_t - N, differ by ~1%
        res = map((ImplicitTillExchange(), LaggedTillExchange())) do te
            _, s1 = aguamenti_margin()
            m1 = aguamenti_model(grid; kappa = 1.0, k_t = 1e-17, N_t0 = 1e6, G = 5.0, till_exchange = te)
            update_steady_state!(m1, grid, s1)
            m1.N_t .= 1e6
            step!(m1, grid, s1, 0.01YR)
            copy(m1.N_t), copy(m1.mdot_t)
        end
        gr = findall(state.mask .== GROUNDED)
        @test maximum(abs.(res[1][1][gr] .- res[2][1][gr])) <= 2e-2 * maximum(abs.(res[1][1][gr] .- 1e6))
        @test maximum(abs.(res[1][2][gr] .- res[2][2][gr])) <= 2e-2 * maximum(abs.(res[1][2][gr]))
        @test maximum(abs.(res[1][1][gr] .- 1e6)) > 0
        # the lagged uptake functor of the replay does not allocate
        lu = FastHydrology.till_uptake(ml.till_exchange, ml, state, FastHydrology.StepMode(dt, nothing), area)
        @test lu isa FastHydrology.LaggedUptake
        lu(2, 2, 1.0)
        @test (@allocated lu(2, 2, 1.0)) == 0
        # the implicit uptake holds chi^(j) by default (StepStartChi), the latest chi with LatestChi
        @test ImplicitTillExchange().chi isa StepStartChi
        ms = aguamenti_model(grid)
        @test FastHydrology.till_uptake(ms.till_exchange, ms, state, FastHydrology.StepMode(dt, nothing), area).chi === ms.chi_start
        mlc = aguamenti_model(grid; till_exchange = ImplicitTillExchange(; chi = LatestChi()))
        @test FastHydrology.till_uptake(mlc.till_exchange, mlc, state, FastHydrology.StepMode(dt, nothing), area).chi === mlc.chi

        # Implicit, with channels forming along mixed-bed flow lines: the till of a wet cell relaxes
        # towards the N of the cell and does not overshoot it. (With the channel indicator advanced inside
        # the uptake root at q(W - u dx dy), a release opened channels and raised N, a spurious root:
        # N_t jumped 1.2 MPa past N.) The tolerance covers the branch jumps of N(q). With the default
        # StepStartChi the till relaxes towards the N at chi^(j): where a channel opens within the step
        # (chi from 0), it lags the final N by that step, so there the bound applies with LatestChi only.
        for chiopt in (StepStartChi(), LatestChi())
            grid, state = aguamenti_margin(16, 8; bump = 20.0)
            Nx, Ny = grid.Nx, grid.Ny
            kappa = [j <= 4 ? 0.0 : (j <= 6 ? 0.4 : 1.0) for i in 1:Nx, j in 1:Ny]
            G = [j <= 4 ? 12.0 : j <= 6 ? 3.0 : 0.4 for i in 1:Nx, j in 1:Ny]      # enough for channels over the mixed bed
            mc = AguamentiHydroModel(grid, kappa, fill(100 / YR, Nx, Ny), fill(2.4e-24, Nx, Ny), G, zeros(Nx, Ny);
                                     k_t = 1e-15, N_t0 = 1.2e6, coupling_length_kamb86 = 0.0, till_exchange = ImplicitTillExchange(; chi = chiopt))
            for _ in 1:4
                Nt0, chi0 = copy(mc.N_t), copy(mc.chi)
                step!(mc, grid, state, 0.25YR)
                @test mc.info.converged
                for c in findall((state.mask .== GROUNDED) .& (mc.dry .== 0) .& (mc.kappa .> 0))
                    chiopt isa StepStartChi && chi0[c] == 0 && mc.chi[c] > 0 && continue
                    @test min(Nt0[c], state.N[c]) - 2e5 <= mc.N_t[c] <= max(Nt0[c], state.N[c]) + 2e5
                end
            end
            @test any(mc.chi[:, 5:6] .> 0)
        end
    end

    @testset "root finders" begin
        FH = FastHydrology
        # Brent: smooth root, to the tolerance; a jump across zero (no root): the g >= 0 side of the jump
        g = x -> x^3 - 2
        @test FH.brent_root(g, 0.0, 2.0, g(0.0), g(2.0), 1e-13, 100) ≈ cbrt(2) atol = 1e-12
        step_g = x -> x < 0.3 ? 1.0 : -1.0
        for (a, b) in ((0.0, 1.0), (0.29, 0.31), (-5.0, 0.9))
            x = FH.brent_root(step_g, a, b, step_g(a), step_g(b), 1e-12, 200; nonnegative = true)
            @test step_g(x) >= 0
            @test 0.3 - x < 1e-10
        end
        # log-log root of the element laws, against the bisection it replaced
        f = N -> total_flux(p, N, 0.0, 0.3, 100.0, 30 / YR, 2.4e-24, 2e-3)
        for q in (1e-6, 1e-4, 1e-2)
            f(p.N_lo) > q > f(1e8) || continue
            Nb = FH.log_bisect(N -> f(N) - q, p.N_lo, 1e8, 200)
            Nr = FH.log_flux_root(f, q, p.N_lo, 1e8, 60)
            @test Nr ≈ Nb rtol = 1e-10
        end
        # Brent minimiser: the saddle node of the golden section it replaced
        fc = N -> total_flux(p, N, 1.0, 0.0, 100.0, 30 / YR, 2.4e-24, 2e-3)
        Ng, qg = FH.log_golden_min(fc, p.N_lo, p.N_hi, 200)
        Nm, qm = FH.log_brent_min(fc, p.N_lo, p.N_hi, 120)
        @test qm ≈ qg rtol = 1e-10
        @test Nm ≈ Ng rtol = 1e-4
        # the cached saddle node used by the flux balance is the one saddle_node_flux finds
        grid, state = aguamenti_margin()
        m = aguamenti_model(grid)
        update_steady_state!(m, grid, state)
        gr = findall((state.mask .== GROUNDED) .& (m.kappa .< 1))
        for c in gr[1:min(end, 20)]
            q_sn, N_sn = saddle_node_flux(m.params, m.kappa[c], m.Psi[c], m.abs_v_b[c], m.A_visc[c], m.D_s[c])
            @test m.q_sn[c] == q_sn
            @test m.N_sn[c] == N_sn
        end
    end


    # ---------------------------------------------------------------------------------------------
    # Verification of manuscript v2 (Sect. 5.1, Tables 4 and B1, Appendix A, Fig. 9) and its options
    # (Table B2: turbulent sheet law, channels disabled).
    # ---------------------------------------------------------------------------------------------

    @testset "v2 Sect. 5.1 / Table B1: single-element inverses, Eqs. (11b), (13b), (16d)" begin
        # 2000 draws over the ranges of Table B1; the numerical root of q(N) = q (log-space Brent, as in the
        # flux balance) reproduces the closed-form inverse to a relative error below 2e-10 (v2: Newton in
        # ln N; achieved here ~5e-13 for the sheet, ~4e-15 for channel and canal).
        F = FastHydrology
        for law in (LaminarTurbulentSheetLaw(), TurbulentSheetLaw())
            p0 = aguamenti_model(grid1; sheet_law = law).params
            err_sheet = err_channel = err_canal = 0.0
            for n in 1:2000
                d(k) = aguamenti_draw(n, k)
                Psi = aguamenti_logu(d(1), 10.0, 1e3)
                ub = aguamenti_logu(d(2), 1.0, 1e3) / YR
                pn = aguamenti_remake(p0; k_d = aguamenti_logu(d(3), 1e-3, 1e-1), h_r = aguamenti_logu(d(4), 0.05, 0.5),
                                      l_r = aguamenti_logu(d(5), 1.0, 10.0), l_h = aguamenti_logu(d(6), 2e3, 2e4),
                                      l_s = aguamenti_logu(d(7), 1e2, 1e3))
                # sheet: 1e-3 to 0.98 of its saturation flux, Eq. (11b)
                q = aguamenti_logu(d(8), 1e-3, 0.98) * sheet_saturation_flux(pn, Psi)
                N_c = sheet_N_for_flux(pn, q, Psi, ub, A)
                N_n = F.log_flux_root(N -> sheet_flux(pn, N, Psi, ub, A), q, pn.N_lo, pn.N_hi, pn.root_iters)
                err_sheet = max(err_sheet, abs(N_n / N_c - 1))
                # channel, Eq. (13b), and canal, Eq. (16d): 1e-6 to 1e-1 m2/s
                q = aguamenti_logu(d(9), 1e-6, 1e-1)
                N_n = F.log_flux_root(N -> channel_discharge(pn, N, Psi, A) / pn.l_h, q, pn.N_lo, pn.N_hi, pn.root_iters)
                err_channel = max(err_channel, abs(N_n / channel_N_for_flux(pn, q, Psi, A) - 1))
                q = aguamenti_logu(d(10), 1e-6, 1e-1)
                N_n = F.log_flux_root(N -> canal_discharge(pn, N, Psi, A, 2e-3) / pn.l_s, q, pn.N_lo, pn.N_hi, pn.root_iters)
                err_canal = max(err_canal, abs(N_n / canal_N_for_flux(pn, q, Psi, A, 2e-3) - 1))
            end
            @test err_sheet < 2e-10
            @test err_channel < 2e-10
            @test err_canal < 2e-10
        end
    end

    # Laminar hard-bed scaling of Appendix A2-A3: nu = N/N*_h with N*_h = (u_b/(l_r c_d A))^(1/n), and
    # J = (1 + nu^3)^-3 + chi K nu^15 with K = Q_h(N*_h)/(l_h q_h,sat). The saddle node (Eq. A3):
    # K = (3/5) nu_m^-12 (1 + nu_m^3)^-4 and J_sn = (1 + (8/5) nu_m^3) (1 + nu_m^3)^-4.
    sn_K(nu) = 0.6 * nu^-12 / (1 + nu^3)^4
    sn_J(nu) = (1 + 1.6 * nu^3) / (1 + nu^3)^4
    p_lam = aguamenti_model(grid1; Re_c = 1e30).params
    N_star_h = (u_b / (p_lam.l_r * p_lam.c_d * A))^(1 / p_lam.n)

    @testset "v2 Appendix A3: saddle-node flux against the parametric solution, Eq. (A3)" begin
        # 25 values of nu_m in [0.1, 10] (Table B1), i.e. K from 6e11 to 6e-25 (36 orders of magnitude),
        # set through l_h (the 36 orders of magnitude are those of the formula, not a check). v2 quotes a
        # relative error of 1e-14 with a minimisation tolerance of 1e-12. The code's minimiser
        # (log_brent_min, Brent in x = ln N) stops at the tolerance sqrt(eps) (1 + |x|), about 2e-7 at
        # N ~ 2 MPa (|x| ~ 14.5), not at sqrt(eps): N_m is found to ~1e-7 (about 7 sqrt(eps)) and q_sn, flat
        # there, to ~1e-12 (worst 7.4e-13).
        Psi = 100.0
        q_sat = sheet_saturation_flux(p_lam, Psi)
        @test N_star_h ≈ 2.07e6 rtol = 0.01
        for nu in exp10.(range(-1, 1; length = 25))
            K = sn_K(nu)
            pK = aguamenti_remake(p_lam; l_h = channel_discharge(p_lam, N_star_h, Psi, A) / (K * q_sat))
            q_sn, N_m = saddle_node_flux(pK, 0.0, Psi, u_b, A, 2e-3)
            @test q_sn / q_sat ≈ sn_J(nu) rtol = 2e-12
            @test N_m / N_star_h ≈ nu rtol = 1e-6
        end
    end

    @testset "v2 Appendix A3: hysteresis ratios q_h,sat/q_sn" begin
        # The gradients 10, 100, 1000 Pa/m of Fig. 9b correspond to K = 7.2e9, 72, 7.2e-7 (K ~ Psi^-8 K_h^-4; v2 used
        # K24's K_h, 1.45 times larger, and quoted K = 1.6e9, 16, 1.6e-7 and ratios of 2.0, 240, 1.7 and 80) ...
        nu_of_K(K) = exp(FastHydrology.brent_root(x -> log(sn_K(exp(x))) - log(K), log(1e-2), log(1e2),
                                                  log(sn_K(1e-2)) - log(K), log(sn_K(1e2)) - log(K), 1e-14, 200))
        for (Psi, K_v2, ratio_lam, ratio_re) in ((10.0, 7.18e9, 1.0, 1.0), (100.0, 71.8, 1.72, 1.49), (1000.0, 7.18e-7, 145.5, 50.8))
            q_sat = sheet_saturation_flux(p_lam, Psi)
            K = channel_discharge(p_lam, N_star_h, Psi, A) / (p_lam.l_h * q_sat)
            @test K ≈ K_v2 rtol = 0.02
            # ... and to hysteresis ratios 1.0, 1.72 and 145.5 in the laminar limit (Eq. A3) ...
            @test 1 / sn_J(nu_of_K(K)) ≈ ratio_lam rtol = 0.03
            q_sn, _ = saddle_node_flux(p_lam, 0.0, Psi, u_b, A, 2e-3)
            @test q_sat / q_sn ≈ 1 / sn_J(nu_of_K(K)) rtol = 1e-10
            # ... reduced to 1.5 and 51 by the Reynolds correction (defaults, u_b = 100 m/a; regression values pinned).
            q_sn, _ = saddle_node_flux(p, 0.0, Psi, u_b, A, 2e-3)
            @test sheet_saturation_flux(p, Psi) / q_sn ≈ ratio_re rtol = (Psi == 1000.0 ? 0.05 : 0.02)
            @test sheet_saturation_flux(p, Psi) / q_sn ≈ Dict(10.0 => 1.006737, 100.0 => 1.493815, 1000.0 => 50.83869)[Psi] rtol = 1e-5
        end
        # Channel growth time at onset for Psi = 1000 Pa/m: v2 quotes 0.2 a, the code gives 0.156 a
        # (22 % below; the element-library test accepts it at rtol 0.25). Pinned as a regression value.
        @test 1 / channel_growth_rate(p, onset_flux(p, 1000.0), 1000.0) / YR ≈ 0.156365 rtol = 1e-5
    end

    @testset "v2 Sect. 3.6 / Fig. 9a: hard-bed bifurcation at Psi = 100 Pa/m, u_b = 100 m/a" begin
        Psi, p_i, D_s = 100.0, 1e7, 2e-3
        q_sat = sheet_saturation_flux(p, Psi)
        q_sn, N_sn = saddle_node_flux(p, 0.0, Psi, u_b, A, D_s)
        q_on = onset_flux(p, Psi)
        @test q_sat * YR ≈ 2e4 rtol = 0.15       # "2e4 m2/a" (code: 2.26e4)
        @test q_sn * YR ≈ 1.5e4 rtol = 0.02      # 1.5e4 m2/a (v2, with K24's K_h: 1.3e4)
        @test q_on == q_sat                      # q_Lambda lies above q_h,sat (Fig. 9 caption)
        @test critical_flux(p, Psi, u_b) > q_sat
        @test 1 / channel_growth_rate(p, q_on, Psi) / YR ≈ 6 rtol = 0.05   # "1/Lambda_0 = 6 a" (code: 5.8)
        # beyond q_h,sat the cell lies on the channelized branch at about 1.46 MPa (v2, with K24's K_h: 1.6 MPa)
        N_ch, channelized = flux_balance_root(p, 1.0001q_sat, 1.0, 0.0, Psi, u_b, A, D_s, p_i, q_sn; N_sn)
        @test channelized
        @test N_ch ≈ 1.46e6 rtol = 0.01
        # The hysteresis loop (arrows of Fig. 9a), with the steady indicator of Eq. (21): the flux rises
        # from 0.5 q_sn to 1.5 q_h,sat and falls back.
        qs = q_sat .* exp10.(range(log10(0.5q_sn / q_sat), log10(1.5); length = 201))
        function sweep(qpath, chi)
            out = Tuple{Float64, Float64, Float64}[]
            for q in qpath
                chi = steady_channel_indicator(chi, q, q_on, q_sn)
                N, _ = flux_balance_root(p, q, chi, 0.0, Psi, u_b, A, D_s, p_i, q_sn; N_sn)
                push!(out, (q, chi, N))
            end
            return out, chi
        end
        up, chi = sweep(qs, 0.0)
        down, _ = sweep(reverse(qs), chi)
        down = reverse(down)
        for ((q, chi_u, N_u), (_, chi_d, N_d)) in zip(up, down)
            if q < q_sn                          # sheet only, both ways
                @test chi_u == chi_d == 0 && N_u == N_d && N_u > 0
            elseif q < q_on                      # bistable band: sheet going up, channels coming down
                @test chi_u == 0 && chi_d == 1
                @test N_d > N_u > 0
            else                                 # channelized both ways (uplift only while channels develop)
                @test chi_u == chi_d == 1 && N_u == N_d && N_u > 1e6
            end
        end
    end

    @testset "v2 Table B1: till reservoir under a periodic N, exponential step of Eq. (28a)" begin
        # T_t = 10 a, N(t) = 0.3 + 0.1 sin(2 pi t/P) MPa, P = 100 a, three periods, N_t(0) = 0.3 MPa. Exact
        # solution of dN_t/dt = -(N_t - N)/T_t: N_t = N_0 + a (sin wt - w T_t cos wt)/(1 + (w T_t)^2) + C e^(-t/T_t).
        T_t, P, a = 10YR, 100YR, 0.1e6
        w = 2pi / P
        N_of(t) = 0.3e6 + a * sin(w * t)
        part(t) = 0.3e6 + a * (sin(w * t) - w * T_t * cos(w * t)) / (1 + (w * T_t)^2)
        exact(t) = part(t) + (0.3e6 - part(0.0)) * exp(-t / T_t)
        err = Dict{Float64, Float64}()
        for dt in (0.1YR, 1YR, 10YR, 100YR)
            N_t, e, e_first, e_last = 0.3e6, 0.0, 0.0, 0.0
            for k in 1:round(Int, 3P / dt)
                N_t = FastHydrology.till_exponential_step(N_t, N_of(k * dt), exp(-dt / T_t))
                d = abs(N_t - exact(k * dt))
                e = max(e, d)
                k * dt <= P && (e_first = max(e_first, d))
                k * dt > 2P && (e_last = max(e_last, d))
            end
            err[dt / YR] = e / a
            # stable: the error does not grow over the three periods (at dt = P it is 0.45 in both, equal
            # to 5e-5 relative)
            @test e_last <= e_first * (1 + 1e-4)
        end
        # 0.3 % and 3 % of the amplitude at dt = T_t/100 and T_t/10 (code: 0.266 % and 2.62 %), first order
        @test err[0.1] ≈ 0.003 rtol = 0.2
        @test err[1.0] ≈ 0.03 rtol = 0.2
        @test err[0.1] ≈ 0.0026619 rtol = 1e-3
        @test err[1.0] ≈ 0.026217 rtol = 1e-3
        @test 8 < err[1.0] / err[0.1] < 12
        @test err[10.0] < 1 && err[100.0] < 1
    end

    @testset "v2_fix Appendix A4: steady undrained offset under thinning, (1 - B) rho_i g r T_t" begin
        # r = 1 m/a: 3, 30 and 295 kPa for k_t = 1e-16, 1e-17, 1e-18 (h_t = 5 m), with T_t of Eq. (19c) at
        # N_t = 0.2 MPa, the value of the Fig. 6 caption (code: 2.955, 29.55, 295.5 kPa).
        r = 1 / YR
        rate = (1 - p.B) * p.rho_i * p.g * r
        for (k_t, offset) in ((1e-16, 3e3), (1e-17, 30e3), (1e-18, 295e3))
            T_t = till_consolidation_time(p, 0.2e6, 5.0, k_t)
            @test rate * T_t ≈ offset rtol = 0.02
            @test rate * T_t ≈ 2.364128e3 / p.B * (1e-16 / k_t) rtol = 1e-6
            # the exact step of Eqs. (28a)-(28b) holds the offset for any dt
            for dt in (T_t / 1000, T_t, 10T_t)
                N, N_t = 0.3e6, 0.3e6
                for _ in 1:round(Int, 40T_t / dt)
                    N_t = FastHydrology.till_exponential_step(N_t, N, exp(-dt / T_t), -rate * T_t)
                end
                @test N - N_t ≈ rate * T_t rtol = 1e-9
            end
        end
        # the full till step (T_t at the current N_t, bounds) settles at the offset of the T_t it ends with
        k_t, dt = 1e-16, 0.01YR
        T_t = till_consolidation_time(p, 0.2e6, 5.0, k_t)
        N = 0.2e6 + rate * T_t
        N_t = N
        for _ in 1:5000
            N_t, _, _, _ = till_relax(p, N_t, N, dt, 5.0, k_t, 1e7, -r)
        end
        @test N_t ≈ 0.2e6 rtol = 2e-3
        T_end = till_consolidation_time(p, N_t, 5.0, k_t)
        @test N - N_t ≈ rate * T_end rtol = 1e-6
        # N_t from 0.3 to 0.1 MPa (h_t = 5 m): v2_fix quotes 0.21 m of water taken up, the storage law
        # (1 - theta) h_t de (Appendix D3). Eqs. (19a)-(19c) exchange 1/B times the storage law,
        # (1 - theta) h_t de / B: 0.25 m over many short steps (an inconsistency of v2_fix, B = 0.8).
        e3, e1 = till_void_ratio(p, 0.3e6), till_void_ratio(p, 0.1e6)
        @test (1 - FastHydrology.till_water_content(p, 0.3e6)) * 5.0 * (e1 - e3) ≈ 0.2055 rtol = 1e-3
        dt, N_t, W = 0.01YR, 0.3e6, 0.0
        for _ in 1:20_000
            N_t, d, _, _ = till_relax(p, N_t, 0.1e6, dt, 5.0, k_t, 1e7, 0.0)
            W += d * dt
        end
        @test N_t ≈ 0.1e6 rtol = 1e-6
        @test W ≈ 5.0 * log((1 + e1) / (1 + e3)) / p.B rtol = 2e-3
        @test isapprox(W, 0.25; rtol = 0.02)
    end

    @testset "sheet law option: turbulent law of GlaDS (Table B2, Appendix D1)" begin
        F = FastHydrology
        law = TurbulentSheetLaw()
        @test law.k_s == 5e-3
        @test_throws ArgumentError TurbulentSheetLaw(; k_s = -1.0)
        pt = aguamenti_model(grid1; sheet_law = law).params
        @test pt.sheet_law isa TurbulentSheetLaw{Float64}
        @test p.sheet_law isa LaminarTurbulentSheetLaw
        # q = k_s h^(5/4) Psi^(1/2), and its saturation flux (Eq. 12a with this law)
        @test F.sheet_law_flux(pt, law, 0.05, 100.0) ≈ 5e-3 * 0.05^1.25 * 10 rtol = 1e-14
        @test sheet_saturation_flux(pt, 100.0) ≈ 5e-3 * pt.h_r^1.25 * 10 rtol = 1e-14
        @test F.film_saturation_flux(pt, 100.0) ≈ 5e-3 * pt.h_rs^1.25 * 10 rtol = 1e-14
        @test sheet_flux(pt, 1e-3, 100.0, u_b, A) ≈ sheet_saturation_flux(pt, 100.0) rtol = 1e-9
        # inverses: h(q) = (q/(k_s Psi^(1/2)))^(4/5) and N(q) of Eq. (11b)
        for q in (1e-6, 1e-4, 0.5 * sheet_saturation_flux(pt, 100.0))
            h = F.sheet_height_for_flux(pt, q, 100.0)
            @test F.sheet_law_flux(pt, law, h, 100.0) ≈ q rtol = 1e-13
            @test sheet_flux(pt, sheet_N_for_flux(pt, q, 100.0, u_b, A), 100.0, u_b, A) ≈ q rtol = 1e-12
        end
        @test sheet_N_for_flux(pt, 2 * sheet_saturation_flux(pt, 100.0), 100.0, u_b, A) == 0
        # elasticity d ln q/d ln h = 3 phi_1 (Eq. D1), for both laws; phi_2 = 3 phi_1 - 1
        for pp in (p, pt), q in (1e-6, 1e-3, 1e-1, 10.0)
            h = F.sheet_height_for_flux(pp, q, 100.0)
            d = 1e-6
            el = (log(F.sheet_law_flux(pp, pp.sheet_law, h * (1 + d), 100.0)) -
                  log(F.sheet_law_flux(pp, pp.sheet_law, h * (1 - d), 100.0))) / (log1p(d) - log1p(-d))
            phi1, phi2 = F.growth_factors(pp, pp.sheet_law, q)
            @test el ≈ 3phi1 rtol = 1e-7
            @test phi2 ≈ 3phi1 - 1 rtol = 1e-14
        end
        @test F.growth_factors(pt, law, 1.0) == (5 / 12, 1 / 4)
        # critical flux (Eq. C7): phi_2 q Psi = rho_i L_w u_b h_r/l_r with phi_2 = 1/4, eight times Hewitt's laminar value
        c = pt.rho_i * pt.L_w * u_b * pt.h_r / (pt.l_r * 100.0)
        @test critical_flux(pt, 100.0, u_b) ≈ 4c rtol = 1e-14
        @test critical_flux(pt, 100.0, u_b) ≈ 8 * critical_flux(p_lam, 100.0, u_b) rtol = 1e-8
        @test onset_flux(pt, 100.0) == sheet_saturation_flux(pt, 100.0) < critical_flux(pt, 100.0, u_b)
        # uplift: Lambda_0 = (5/4) q Psi/(rho_i L_w h_r), cavities as high as the obstacles (Part 1 Eq. 12a)
        q = 2 * sheet_saturation_flux(pt, 100.0)
        @test channel_growth_rate(pt, q, 100.0) ≈ 1.25 * q * 100.0 / (pt.rho_i * pt.L_w * pt.h_r) rtol = 1e-12
        # at the onset (q_on = q_h,sat here) the sheet is saturated, h = h_r: Lambda_0 is finite and positive,
        # (5/4) q_on Psi/(rho_i L_w h_r), so channels grow at a finite rate (no 1/0 at q = q_sat)
        for Psi in (10.0, 100.0, 1000.0)
            q_on = onset_flux(pt, Psi)
            @test q_on == sheet_saturation_flux(pt, Psi)
            L0 = channel_growth_rate(pt, q_on, Psi)
            @test isfinite(1 / L0) && L0 > 0
            @test L0 ≈ 1.25 * q_on * Psi / (pt.rho_i * pt.L_w * pt.h_r) rtol = 1e-12
        end
        # the saddle node exists and lies below the onset; type-stable evaluations
        q_sn, N_m = saddle_node_flux(pt, 0.0, 100.0, u_b, A, 2e-3)
        @test 0 < q_sn < onset_flux(pt, 100.0)
        @inferred sheet_flux(pt, 1e5, 100.0, u_b, A)
        @inferred channel_growth_rate(pt, 1e-3, 100.0)
        @inferred critical_flux(pt, 100.0, u_b)
        # a whole model with the turbulent law
        grid, state = aguamenti_margin()
        m = aguamenti_model(grid; G = 20.0, sheet_law = TurbulentSheetLaw(; k_s = 5e-3))
        update_steady_state!(m, grid, state)
        @test all(isfinite, state.N)
        @test m.info.converged
        step!(m, grid, state, YR)
        @test all(isfinite, m.N_t)
        # Float32: the law takes the model's float type
        g32 = ArrayHydroGrid(3, 3, (0.0f0, 3f3), (0.0f0, 3f3); T = Float32)
        m32 = AguamentiHydroModel(g32, zeros(Float32, 3, 3), fill(Float32(100 / YR), 3, 3), fill(2.4f-24, 3, 3),
                                  fill(0.1f0, 3, 3), zeros(Float32, 3, 3); sheet_law = TurbulentSheetLaw())
        @test m32.params.sheet_law isa TurbulentSheetLaw{Float32}
        @test sheet_saturation_flux(m32.params, 100.0f0) isa Float32
    end

    @testset "till exchange over the part of the cell that is till" begin
        # the exchange is per area of till: what the interface gets is what the till, kappa of the cell, loses
        F = FastHydrology
        Nx, Ny, dx = 11, 3, 1e4
        grid = ArrayHydroGrid(Nx, Ny, (0.0, Nx * dx), (0.0, Ny * dx))
        mask = fill(GROUNDED, Nx, Ny); mask[end, :] .= OCEAN
        g = mask .== GROUNDED
        b = [-100.0 - 10i for i in 1:Nx, j in 1:Ny]
        h = [g[i, j] ? 400 + 1800 * sqrt(1 - (i - 0.5) / Nx) : 0.0 for i in 1:Nx, j in 1:Ny]
        o = ones(Nx, Ny)
        soft_law = RegularizedCoulombSlidingLaw(c_till = 1e-12)          # negligible heat: the path of CellFriction
        build(kappa, melt; kw...) = (HydroState(grid, HydroMask(mask), copy(h), copy(b)),
            AguamentiHydroModel(grid, kappa .* o, 100 / YR .* o, 2.4e-24 .* o, 0.05 .* o, (0.05 - melt / YR * 1000 * 3.35e5) .* o;
                                k_t = 1e-15, dissipation_melt = false, kw...))
        # (N_t0, melt): the till drains, fills, takes all of a small supply, feeds a freezing bed
        for (N_t0, melt) in ((2e4, 1e-3), (1.5e6, 0.5), (1.5e6, 1e-3), (2e4, -5e-3)), kappa in (1e-3, 0.1, 0.5, 1.0),
            kw in ((;), (; till_exchange = LaggedTillExchange()), (; sliding_law = soft_law), (; sliding_law = soft_law, till_exchange = LaggedTillExchange()))
            s, m = build(kappa, melt; N_t0, kw...)
            ok = true; err = 0.0
            for _ in 1:5
                Nt0 = copy(m.N_t)
                step!(m, grid, s, YR)
                ok &= m.info.converged
                stored = [F.till_water_uptake(m.params, Nt0[c], m.N_t[c] - Nt0[c], m.h_t[c]) for c in findall(g)]     # [m] of till
                gained = (sum(m.mdot_total[g]) / m.rho_w + sum(m.freeze_deficit[g])) * dx^2 - sum(m.psi_out[Nx - 1, :])
                err = max(err, abs(gained * YR - kappa * sum(stored) * dx^2) / (abs(melt) * count(g) * dx^2 + kappa * sum(abs, stored) * dx^2))
            end
            @test ok
            @test err < 1e-7
        end
        # a bed with hardly any till behaves like a hard one (with the exchange over the whole cell: 0.04 against 4 MPa)
        for kw in ((;), (; sliding_law = soft_law))
            N = map((0.0, 1e-6)) do kappa
                s, m = build(kappa, 1e-3; N_t0 = 2e4, kw...)
                step!(m, grid, s, YR)
                s.N[g]
            end
            @test N[2] ≈ N[1] rtol = 1e-2
        end
        # A cell without water of its own stays dry, whatever the till holds: the till gives what freezes and no more, the
        # same with and without the friction solved in the cell and for both exchanges (the till used to drain into the
        # interface: N = 1.78 MPa after 50 a on the soft bed, against 0.025 MPa)
        for kappa in (0.1, 0.5, 1.0), melt in (-1e-3, -1e-2)
            ends = map(((;), (; till_exchange = LaggedTillExchange()), (; sliding_law = soft_law), (; sliding_law = soft_law, till_exchange = LaggedTillExchange()))) do kw
                s, m = build(kappa, melt; N_t0 = 2e4, kw...)
                for _ in 1:10
                    step!(m, grid, s, YR)
                    @test m.info.converged && all(==(1), m.dry[g]) && all(==(0), m.psi_out[g])
                    @test all(m.mdot_t[g] .>= melt / (kappa * YR) * (1 + 1e-6))
                end
                s.N[g]
            end
            @test all(N -> isapprox(N, ends[1]; rtol = 1e-6), ends)
        end
        # with a real friction law: a wet cell has water without the till's, where the till holds much and little
        fed = capped = 0
        for kappa in (0.1, 1.0), (ub, qT) in ((1.0, 0.08), (5.0, 0.06), (30.0, 0.12)), N_t0 in (2e4, 3e5), te in (ImplicitTillExchange(), LaggedTillExchange())
            law = RegularizedCoulombSlidingLaw(c_till = 0.3)
            s = HydroState(grid, HydroMask(mask), copy(h), copy(b))
            m = AguamentiHydroModel(grid, kappa .* o, ub / YR .* o, 2.4e-24 .* o, 0.05 .* o, qT .* o; sliding_law = law, k_t = 1e-15, N_t0, till_exchange = te)
            for _ in 1:10
                step!(m, grid, s, 0.5YR)
                @test m.info.converged
                r, tp = m.routing, m.routing.routing_tape
                inflow = zeros(Nx, Ny)
                for k in eachindex(tp.w)
                    tp.src_i[k] == 0 || (inflow[tp.dst_i[k], tp.dst_j[k]] += tp.w[k] * m.psi_out[tp.src_i[k], tp.src_j[k]])
                end
                tau_b = F.calc_tau_b.(Ref(law), s.N, r.abs_v_b)
                water = inflow .+ (r.mdot_total .+ (tau_b .- r.tau_b) .* r.abs_v_b ./ r.L_w) ./ m.rho_w .* dx^2
                heat = maximum((abs.(r.mdot_fixed) .+ tau_b .* r.abs_v_b ./ r.L_w)[g]) / m.rho_w * dx^2
                wet = g .& (m.psi_out .> 0)
                fed += count(wet .& (water .< -1e-7 * heat))
                capped += count(wet .& (abs.(water) .<= 1e-7 * heat) .& (m.psi_out .> 1e-6 * heat))
                @test maximum(abs, (water .+ (m.freeze_deficit .- m.kappa .* m.mdot_t) .* dx^2 .- m.psi_out)[g]) <= 1e-7 * heat
            end
        end
        @test fed == 0
        @test capped > 0                    # the till released only up to where the cell stops melting
        # no freeze-on deficit from round-off where the till covers all of it
        s, m = build(0.3, -5e-3; N_t0 = 2e4)
        step!(m, grid, s, YR)
        @test all(==(1), m.dry[g]) && all(==(0), m.freeze_deficit[g])
        @test m.mdot_t[g] ≈ m.mdot_total[g] ./ (0.3 * m.rho_w) rtol = 1e-12
    end

    @testset "options combined: weighted routing, lagged exchange, turbulent sheet, no channels" begin
        for T in (Float64, Float32)
            Nx, Ny = 12, 6
            grid = ArrayHydroGrid(Nx, Ny, (zero(T), T(Nx * 5e3)), (zero(T), T(Ny * 5e3)); T = T)
            L = Nx * grid.dx
            h = [T(600 + 1400 * sqrt(max(0.0, 1 - (i - 0.5) * grid.dx / L))) for i in 1:Nx, j in 1:Ny]
            b = [T(-100 - 200 * (i - 0.5) * grid.dx / L) for i in 1:Nx, j in 1:Ny]
            mask = fill(GROUNDED, Nx, Ny); mask[end, :] .= OCEAN
            state = HydroState(grid, HydroMask(mask), h, b)
            m = AguamentiHydroModel(grid, fill(T(0.3), Nx, Ny), fill(T(100 / YR), Nx, Ny), fill(T(2.4e-24), Nx, Ny),
                                    fill(T(5), Nx, Ny), zeros(T, Nx, Ny); routing_potential = WeightedRouting(T(0.5)),
                                    till_exchange = LaggedTillExchange(), sheet_law = TurbulentSheetLaw(), channels = false,
                                    k_t = 1e-15, rtol = T == Float32 ? 1e-4 : 1e-6)
            @test m.params.sheet_law isa TurbulentSheetLaw{T} && m.routing_potential isa WeightedRouting{T}
            update_steady_state!(m, grid, state)
            @test eltype(state.N) == T && all(isfinite, state.N)
            m.N_t .= T(1e6)                       # out of equilibrium: the lagged exchange is not zero
            g = state.mask .== GROUNDED
            area = grid.dx * grid.dy
            for k in 1:3
                step!(m, grid, state, T(0.5YR))
                # (the till releases water on the first step; it then sits at N_max, below N, and stops)
                k == 1 && @test any(m.mdot_t .< 0)
                @test m.info.converged
                @test all(isfinite, state.N) && all(isfinite, m.N_t) && eltype(m.N_t) == T
                @test all(m.chi .== 0) && all(m.q_ch .== 0)
                # the step's graph is Eq. (26) at N^(j-1), with chi^(j) = 0: gamma0 N^(j-1), clipped
                C = copy(m.route_corr)
                @test all(C[g] .<= T(0.5) .* m.N_lag[g] .* (1 + 10eps(T)))
                FastHydrology.weighted_routing_correction!(m, grid, state, T(0.5), m.chi_start, m.N_lag)
                @test C == m.route_corr
                # the water budget closes: supply = outflow to the ocean + till uptake
                supply = sum(m.mdot_total[i, j] / m.params.rho_w for i in 1:Nx-1, j in 1:Ny) * area
                @test supply ≈ sum(m.psi_out[Nx - 1, :]) + sum((m.kappa .* m.mdot_t)[1:Nx-1, :]) * area + sum(m.refreeze) * area rtol = (T == Float32 ? 1e-4 : 1e-8)
            end
        end
    end

    @testset "channels = false (Table B2, numerical laboratory)" begin
        grid, state = aguamenti_margin()
        @test_throws ArgumentError aguamenti_model(grid; channels = false, chi0 = 0.5)
        m_on = aguamenti_model(grid; G = 20.0)
        update_steady_state!(m_on, grid, state)
        @test any(m_on.chi .== 1)                 # the same set-up forms channels when they are on
        _, state_off = aguamenti_margin()
        m = aguamenti_model(grid; G = 20.0, channels = false)
        update_steady_state!(m, grid, state_off)
        g = state.mask .== GROUNDED
        @test all(m.chi .== 0)
        @test all(m.q_ch .== 0)
        @test all(isinf, m.q_on[g]) && all(m.q_sn .== 0) && all(m.N_sn .== 0)
        @test all(m.Lambda0 .== 0)
        # without channels the uplifted cells stay uplifted: N no higher than with channels
        @test all(state_off.N[g] .<= state.N[g] .+ 1e-6)
        for _ in 1:5
            step!(m, grid, state_off, 10YR)
        end
        @test all(m.chi .== 0)
        @test all(isfinite, state_off.N)
        # the flux balance never takes the channelized branch, whatever chi it is handed
        pn = aguamenti_remake(p; channels = false)
        q = 2 * sheet_saturation_flux(p, 100.0)
        @test flux_balance_root(pn, q, 1.0, 0.0, 100.0, u_b, A, 2e-3, 1e7, 0.0) == (0.0, false)
        @test flux_balance_root(p, q, 1.0, 0.0, 100.0, u_b, A, 2e-3, 1e7, 0.0)[2]
        @test saddle_node_flux(pn, 0.0, 100.0, u_b, A, 2e-3) == (0.0, 0.0)
    end

    @testset "Table B2 parameters can be passed" begin
        grid, state = aguamenti_margin()
        nx, ny = grid.Nx, grid.Ny
        m = AguamentiHydroModel(grid, zeros(nx, ny), fill(1e-6, nx, ny), fill(3.375e-24, nx, ny), fill(0.1, nx, ny),
                                zeros(nx, ny); rho_i = 910.0, N_f = 1e4, glen_n = 3, k_d = 0.01, h_r = 0.1, l_r = 2.0,
                                Re_c = 1000.0, l_h = 10e3, f = 0.1, h_rs = 0.02, l_rs = 0.5, D_s = 2e-3, S_c = 0.045,
                                drho_s = 1650.0, l_s = 300.0, sheet_law = TurbulentSheetLaw(; k_s = 5e-3),
                                channels = false)
        @test m.params.rho_i == 910 && m.params.n == 3 && m.params.N_f == 1e4
        @test all(m.A_visc .== 3.375e-24) && all(m.abs_v_b .== 1e-6)
        @test m.params.sheet_law.k_s == 5e-3 && !m.params.channels
        update_steady_state!(m, grid, state)
        @test all(isfinite, state.N)
    end

    @testset "Float32" begin
        grid = ArrayHydroGrid(8, 4, (0.0, 40e3), (0.0, 20e3); T = Float32)
        h = Float32[1500 - 100 * i for i in 1:8, j in 1:4]
        b = Float32[-100 - 10 * i for i in 1:8, j in 1:4]
        mask = fill(GROUNDED, 8, 4); mask[end, :] .= OCEAN
        state = HydroState(grid, HydroMask(mask), h, b)
        m = AguamentiHydroModel(grid, fill(0.5f0, 8, 4), fill(Float32(100 / YR), 8, 4), fill(2.4f-24, 8, 4),
                                fill(0.1f0, 8, 4), zeros(Float32, 8, 4); rtol = 1e-4)
        update_steady_state!(m, grid, state)
        @test eltype(state.N) == Float32
        @test all(isfinite, state.N)
        step!(m, grid, state, Float32(YR))
        @test all(isfinite, m.N_t)
    end

    @testset "Eq. (20) only on the water that drains to the ocean" begin
        grid, state = aguamenti_margin()
        gr = findall(==(GROUNDED), state.mask)
        # all of it reaches the ocean: Eq. (20) everywhere
        m = aguamenti_model(grid; kappa = 0.0, max_iters = 50)
        update_steady_state!(m, grid, state)
        @test all(m.marine[I] ≈ 1 for I in gr)
        @test all(m.N_wet[I] ≈ grounding_line_correction(m.params, m.N_inf[I], state.h[I], state.b[I]) for I in gr)
        # the same ice ending on land: N = N_inf (Eq. 19 already gives N <= p_i)
        mask = copy(state.mask); mask[end, :] .= LAND
        sl = HydroState(grid, HydroMask(mask), state.h, state.b)
        ml = aguamenti_model(grid; kappa = 0.0, max_iters = 50)
        update_steady_state!(ml, grid, sl)
        @test all(iszero, ml.marine)
        @test all(ml.N_wet[I] == ml.N_inf[I] for I in gr)
        @test all(isfinite, sl.N)
        # half the front on land: fractions in [0, 1], both outlets reached
        mask = copy(state.mask); mask[end, 1:3] .= LAND
        sh = HydroState(grid, HydroMask(mask), state.h, state.b)
        mh = aguamenti_model(grid; kappa = 0.0, max_iters = 50)
        update_steady_state!(mh, grid, sh)
        f = mh.marine[gr]
        @test all(0 .<= f .<= 1) && any(f .> 0.5) && any(f .< 0.5)
        @test all(mh.N_inf[I] >= mh.N_wet[I] - 1e-6 for I in gr)
    end

    @testset "outlet shares follow the routing weights, not the number of outlet neighbours" begin
        grid, state = aguamenti_margin()
        gr = findall(==(GROUNDED), state.mask)
        # a nunatak in the ice front, 1500 m high: next to grounded cells, but no water drains to it
        mask = copy(state.mask); b = copy(state.b); h = copy(state.h)
        i0 = grid.Nx - 1
        mask[i0, 3] = LAND; b[i0, 3] = 1500.0; h[i0, 3] = 0.0
        s = HydroState(grid, HydroMask(mask), h, b)
        run(st; kw...) = (m = aguamenti_model(grid; kappa = 0.0, max_iters = 50, coupling_length_kamb86 = 0.0, kw...); update_steady_state!(m, grid, st); m)
        for (scheme, qc) in ((Warner(), QFromFaceAverage()), (Warner(), QFromOutflow()), (Quinn(), QFromOutflow()),
                             (GDSWarner(), QFromFaceAverage()), (GDSWarner(), QFromOutflow()))
            m = run(s; routing_scheme = scheme, routing_options = (; q_conversion = qc))
            g = findall(==(GROUNDED), s.mask)
            @test all(m.marine[c] ≈ 1 for c in g if c[2] != 3)
            # the share of every cell is that of the water it routes: the ocean gets marine-weighted melt
            out = sum(m.marine[c] * m.mdot_total[c] for c in g) / p.rho_w * grid.dx * grid.dy
            W = m.routing.routing_tape.w8
            direct = sum(m.psi_out[c] * sum(W[d, c] for d in axes(W, 1)
                         if checkbounds(Bool, s.mask, c + CartesianIndex(FastHydrology.ROUTE_OFFSETS[d])) &&
                            s.mask[c + CartesianIndex(FastHydrology.ROUTE_OFFSETS[d])] == OCEAN; init = 0.0) for c in g)
            @test out ≈ direct rtol = 1e-10
        end
        # two land outlets, one of them high: the bound is the potential of the one the water leaves by
        mask = copy(state.mask); mask[end, :] .= LAND
        b = copy(state.b); b[i0, 3] = 1500.0; mask[i0, 3] = LAND
        sl = HydroState(grid, HydroMask(mask), h, b)
        m = run(sl)
        @test all(m.land_w[c] ≈ 1 for c in gr if sl.mask[c] == GROUNDED && c[2] != 3)
        @test all(m.phi_land[i0, j] ≈ p.rho_w * p.g * b[end, j] for j in (2, 4))
        @test all(m.phi_land[c] <= p.rho_w * p.g * maximum(b[sl.mask .== GROUNDED]) for c in gr if sl.mask[c] == GROUNDED && c[2] != 3)
    end

    @testset "K24 smoothing: 10 by default, fading out on coarse grids" begin
        grid, state = aguamenti_margin()                      # dx = 5 km, mean thickness ~1.4 km: 10 H = 14 km
        m = aguamenti_model(grid)
        @test m.routing.longcoupwater == 5.0                  # coupling_length_kamb86 = 10 by default
        m0 = aguamenti_model(grid; coupling_length_kamb86 = 0.0)
        s1 = deepcopy(state); s0 = deepcopy(state)
        update_steady_state!(m, grid, s1); update_steady_state!(m0, grid, s0)
        @test m.routing.phi0_filled != m0.routing.phi0_filled  # the smoothing acts on the routing potential
        @test all(isfinite, s1.N)
        # the same margin on 50 km cells: the weights reach 20 H = 28 km, less than a cell, so the default equals no smoothing
        Nx, Ny = 12, 6
        gc = ArrayHydroGrid(Nx, Ny, (0.0, Nx * 50e3), (0.0, Ny * 50e3))
        sc = HydroState(gc, HydroMask(copy(state.mask)), copy(state.h), copy(state.b))
        mc = aguamenti_model(gc); mc0 = aguamenti_model(gc; coupling_length_kamb86 = 0.0)
        a = deepcopy(sc); b = deepcopy(sc)
        update_steady_state!(mc, gc, a); update_steady_state!(mc0, gc, b)
        @test a.N == b.N && mc.q_in == mc0.q_in
        # no switch as the ice thickens past 10 H = dx: the smoothed potential changes little by little from no smoothing on
        H = sum(state.h[1:Nx-1, :]) / ((Nx - 1) * Ny)
        function smoothed(ratio)                              # ratio = 10 H / dx
            dx = 10H / ratio
            gr = ArrayHydroGrid(Nx, Ny, (0.0, Nx * dx), (0.0, Ny * dx))
            sr = HydroState(gr, HydroMask(copy(state.mask)), copy(state.h), copy(state.b)); mr = aguamenti_model(gr)
            update_steady_state!(mr, gr, sr)
            return copy(mr.routing.phi0_filled[1:Nx-1, :]), copy(mr.routing.phi0[1:Nx-1, :])
        end
        change(r) = ((s, phi0) = smoothed(r); maximum(abs, s .- phi0))
        ratios = 0.45:0.05:1.5
        steps = diff(change.(ratios))
        @test change(0.49) < 1e-6 && change(0.8) > 1e4       # [Pa]: round-off of the convolution, and a real change
        @test maximum(abs, steps) < 0.25 * change(1.5)        # with a switch at ratio 1 one step held most of it
    end

    @testset "a cell that becomes grounded starts as in a steady solve" begin
        coulomb = RegularizedCoulombSlidingLaw(c_till = 0.5)
        for kappa in (1.0, 0.5), kw in ((;), (; till_exchange = LaggedTillExchange()), (; sliding_law = coulomb, u_b = 1.0))
            grid, full = aguamenti_margin()
            back = copy(full.mask); back[9:11, :] .= OCEAN
            new = [CartesianIndex(i, j) for i in 9:11 for j in 1:6]
            # wet cells, dry cells (more conduction than geothermal heat, no water from upstream) and a cold one
            q_T = [j <= 2 ? 0.3 : 0.02 for i in 1:12, j in 1:6]; cold = falses(12, 6); cold[10, 5] = true
            mk() = (m = aguamenti_model(grid; kappa, cold, coupling_length_kamb86 = 0.0, kw...); set_aguamenti_inputs!(m; q_T); m)
            ref = deepcopy(full); mr = mk(); update_steady_state!(mr, grid, ref)
            @test any(I -> mr.dry[I] == 0, new) && any(I -> mr.dry[I] != 0 && mr.cold[I] == 0, new)
            s = deepcopy(full); s.mask .= back; m = mk(); update_steady_state!(m, grid, s)
            @test all(I -> m.regime[I] == FastHydrology.AGUAMENTI_NOT_GROUNDED, new)
            for I in new; m.N_t[I] = 2e3; m.chi[I] = 1; end        # what an earlier grounding may have left
            s.mask .= full.mask
            step!(m, grid, s, 0.1YR)
            @test all(I -> m.newly_grounded[I] == 1, new) && sum(m.newly_grounded) == length(new)
            for I in new
                N_min, N_max = FastHydrology.till_bounds(m.params, m.p_i[I])
                @test m.mdot_t[I] == 0
                if m.partial[I] == 0
                    @test m.N_t[I] ≈ (m.dry[I] != 0 ? N_max : clamp(s.N[I], N_min, N_max))
                end
                m.dry[I] != 0 && m.partial[I] == 0 && @test s.N[I] ≈ FastHydrology.dry_effective_pressure(kappa, N_max, m.p_i[I])
                @test m.dry[I] == 0 || m.chi[I] == 0
            end
            # N_from_ub! leaves the till alone, and in the next step the cells are like all others
            N_t = copy(m.N_t); N_from_ub!(m, grid, s, 2 .* m.abs_v_b)
            @test m.N_t == N_t
            N_from_ub!(m, grid, s, m.abs_v_b ./ 2)
            step!(m, grid, s, 0.1YR)
            @test all(iszero, m.newly_grounded)
            @test s.N[10, 5] ≈ ref.N[10, 5]                        # the cold cell
        end
        # the first solve is not a grounding: N_t0 holds
        grid, s = aguamenti_margin(); m = aguamenti_model(grid; kappa = 1.0, N_t0 = 5e4)
        step!(m, grid, s, 1.0)
        @test all(iszero, m.newly_grounded) && all(I -> isapprox(m.N_t[I], 5e4; rtol = 0.01), CartesianIndices((1:11, 1:6)))
    end

    @testset "land_outlet: the land water stays above its outlet" begin
        grid, state = aguamenti_margin()
        gr = findall(==(GROUNDED), state.mask)
        on_land(b_out) = (mask = copy(state.mask); mask[end, :] .= LAND; b = copy(state.b); b[end, :] .= b_out;
                          HydroState(grid, HydroMask(mask), state.h, b))
        run(st; kw...) = (m = aguamenti_model(grid; kappa = 0.0, max_iters = 50, kw...); update_steady_state!(m, grid, st); m)
        # outlet below the bed (the bed falls to the snout): the limit is inactive, N = N_inf as without it
        sl = on_land(state.b[end, 1] - 50)
        m0, m1 = run(sl; land_outlet = false), run(sl)
        @test all(m1.N_wet[I] == m1.N_inf[I] for I in gr)
        @test all(m1.phi_land[I] ≈ m1.rho_w * m1.g * (state.b[end, 1] - 50) for I in gr if I[1] == grid.Nx - 1)
        @test all(m1.land_w[I] ≈ 1 for I in gr)
        # outlet 500 m above the bed: an overdeepening behind the snout
        so = on_land(500.0)
        m0, m1 = run(so; land_outlet = false), run(so)
        @test m1.params.land_outlet                                             # the default
        p = m1.params
        dphi(I) = p.rho_i * p.g * so.h[I] + p.rho_w * p.g * (so.b[I] - 500.0)
        @test all(m0.N_wet[I] == m0.N_inf[I] for I in gr)                       # false: N_inf
        @test all(m1.N_wet[I] <= max(dphi(I), p.N_f) * (1 + 1e-12) for I in gr)
        @test any(m1.N_wet[I] < m1.N_inf[I] - 1e3 for I in gr)
        @test all(m1.phi_land[I] >= p.rho_w * p.g * 500.0 * (1 - 1e-12) for I in gr)
        @test m1.info.converged && all(isfinite, so.N)
        # a riegel: a grounded row 300 m above the outlet; the water upstream must cross it at p_w >= 0
        sr = on_land(0.0)
        b = copy(sr.b); b[end - 1, :] .= 300.0
        sr = HydroState(grid, HydroMask(Int.(sr.mask)), state.h, b)
        mr = run(sr; land_outlet = true)
        @test all(mr.phi_land[I] >= mr.rho_w * mr.g * 300.0 * (1 - 1e-12) for I in gr if I[1] < grid.Nx - 1)
        @test all(isapprox(mr.phi_land[I], 0; atol = 1e-6) for I in gr if I[1] == grid.Nx - 1)
        # all to the ocean: the option changes nothing
        ma, mb = run(state; land_outlet = false), run(state)
        @test ma.N_wet == mb.N_wet
        @test all(isinf, mb.phi_land[gr])
    end

    # At low N the total flux of a hard bed is flat, and in Float32 the round-off there looked like a slope
    @testset "saddle node in Float32 = Float64" begin
        p64, p32 = aguamenti_model(grid1).params, aguamenti_model32().params
        for Psi in (3.0, 30.0, 100.0, 1000.0), u_b in (1.0, 10.0, 100.0, 1000.0), kappa in (0.0, 0.5)
            q64, N64 = saddle_node_flux(p64, kappa, Psi, u_b / YR, 2.4e-24, 2e-3)
            q32, N32 = saddle_node_flux(p32, Float32(kappa), Float32(Psi), Float32(u_b / YR), 2.4f-24, 2f-3)
            @test q32 isa Float32 && N32 isa Float32
            @test q32 ≈ q64 rtol = 1e-4
            @test N32 ≈ N64 rtol = 1e-2                       # flat minimum: N_m is less certain than q_m
        end
    end

    # What the till can give for freeze-on is what it does give when the bed freezes as hard as it can
    @testset "freeze_on_capacity!: the water of the till" for kappa in (0.0, 0.3, 1.0)
        grid, state = aguamenti_margin()
        m = aguamenti_model0(grid; kappa)
        update_steady_state!(m, grid, state)
        m.N_t .= 2e4
        routed = FastHydrology.freeze_on_capacity!(zeros(12, 6), m.routing, grid, state)
        C = FastHydrology.freeze_on_capacity!(zeros(12, 6), m, grid, state, YR)
        g = state.mask .== GROUNDED
        @test all(kappa == 0 ? C[g] .== routed[g] : C[g] .> routed[g])
        @test all(C[.!g] .== routed[.!g])
        set_basal_terms!(m.routing; q_T = 1e3)                # W/m^2: more heat loss than any till can supply
        step!(m, grid, state, YR)
        given = -m.mdot_t .* kappa .* m.params.rho_w ./ m.params.rho_i
        @test all(isapprox.((C .- routed)[g], given[g]; rtol = 1e-8, atol = 1e-22))
        kappa > 0 && @test all(isapprox(m.N_t[I], till_bounds(m.params, m.p_i[I])[2]; rtol = 1e-8) for I in findall(g))
        @test_throws ArgumentError FastHydrology.freeze_on_capacity!(zeros(12, 6), m, grid, state, 0.0)
    end

    # N_from_ub! after the ice has thinned: a cell without water carries the new, smaller load
    @testset "N_from_ub! on thinner ice" for kappa in (0.0, 0.4)
        grid, state = aguamenti_margin()
        m = aguamenti_model0(grid; kappa, G = 0.0)
        step!(m, grid, state, YR)
        g = state.mask .== GROUNDED
        @test all(m.dry[g] .== 1)
        state.h .*= 0.9
        N = copy(N_from_ub!(m, grid, state, m.routing.abs_v_b))
        @test all(isapprox(N[I], FastHydrology.dry_effective_pressure(kappa, m.N_t[I], m.params.rho_i * m.params.g * state.h[I])) for I in findall(g))
    end

    # The mark of a partly wet cell is dropped when the cell turns cold
    @testset "a cold cell is not partly wet" begin
        grid, state = aguamenti_margin()
        m = aguamenti_model0(grid; kappa = 0.5, sliding_law = RegularizedCoulombSlidingLaw(c_till = 0.5))
        update_steady_state!(m, grid, state)
        m.partial[3, 3] = 1; m.N_dry[3, 3] = 12345.0
        m.cold[3, 3] = 1; m.dry[3, 3] = 1
        FastHydrology.update_sliding_pressure!(m, grid, state, true)
        N_max = till_bounds(m.params, m.p_i[3, 3])[2]
        @test m.partial[3, 3] == 0 && m.regime[3, 3] == AGUAMENTI_COLD
        @test m.N_t[3, 3] ≈ N_max
        @test state.N[3, 3] ≈ FastHydrology.dry_effective_pressure(0.5, N_max, m.p_i[3, 3])
    end
end
