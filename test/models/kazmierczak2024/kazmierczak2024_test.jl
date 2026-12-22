    @testset "KazmierczakHydroModel steady state" begin
        grid = ArrayHydroGrid(5, 5, (0.0, 500.0), (0.0, 500.0))
        mask = fill(GROUNDED, 5, 5); mask[end, :] .= OCEAN
        # A flat h/b gives a zero geometric-potential gradient everywhere, which is
        # degenerate for this flux-routing model (division by ~0 in the correction
        # factor). Use a sloped surface, as in any real ice-sheet domain.
        h    = [500.0 - 5.0 * i for i in 1:5, j in 1:5]
        b    = [-100.0 - 2.0 * j for i in 1:5, j in 1:5]
        state = HydroState(grid, HydroMask(mask), h, b)

        kappa   = zeros(5, 5)
        abs_v_b = fill(100.0 / (60^2 * 24 * 365.25), 5, 5)
        A_visc  = fill(1e-24, 5, 5)
        mdot    = fill(1e-6, 5, 5)
        G, q_T = mdot .* FastHydrology.KAZMIERCZAK_DEFAULT_L_W, zero(mdot)  # same melt, supplied as geothermal heat
        model = KazmierczakHydroModel(grid, kappa, abs_v_b, A_visc, G, q_T)

        sim = SteadyStateSimulation(model, grid, state)
        run!(sim)

        @test all(isfinite, state.N)
        @test all(isfinite, state.W)
        @test all(>=(0.0), state.N)
        @test all(>=(0.0), state.W)
        # W_min/W_max default to 0.0/Inf (no clamp -- see KazmierczakHydroModel's docstring), so there's
        # no clamp bound to check against defaults here; the water_thickness_algorithm testset below
        # passes explicit KORI-ULB-matching W_min/W_max to actually exercise the clamping logic.
    end

    @testset "water_thickness_algorithm keyword selects the update_W! closure" begin
        grid = ArrayHydroGrid(5, 5, (0.0, 500.0), (0.0, 500.0))
        mask = fill(GROUNDED, 5, 5); mask[end, :] .= OCEAN
        h    = [500.0 - 5.0 * i for i in 1:5, j in 1:5]
        b    = [-100.0 - 2.0 * j for i in 1:5, j in 1:5]

        kappa   = zeros(5, 5)
        abs_v_b = fill(100.0 / (60^2 * 24 * 365.25), 5, 5)
        A_visc  = fill(1e-24, 5, 5)
        mdot    = fill(1e-6, 5, 5)
        G, q_T = mdot .* FastHydrology.KAZMIERCZAK_DEFAULT_L_W, zero(mdot)  # same melt, supplied as geothermal heat

        # ArealConduitThickness is unclamped (it reports a real conduit-scale areal depth, not a
        # thin-sheet approximation), so only finiteness/non-negativity applies. DarcyWeisbachThickness
        # (both its default LocalGradient() and its MeanGradient() diagnostic variant) and
        # LaminarThickness (both gradient_convention options) all represent a thin sheet and are
        # clamped to [W_min, W_max] -- see AbstractWaterThicknessAlgorithm's docstring in model.jl.
        # There is deliberately no ConduitThickness option: model.H is a local conduit depth, not an
        # areal quantity, so it is not offered as a state.W closure (see
        # AbstractWaterThicknessAlgorithm's docstring) -- use model.H directly if you want that
        # quantity.
        for (algorithm, clamped) in (
            (ArealConduitThickness(), false),
            (DarcyWeisbachThickness(), true),
            (DarcyWeisbachThickness(gradient_convention = MeanGradient()), true),
            (LaminarThickness(), true),
            (LaminarThickness(gradient_convention = LocalGradient()), true),
        )
            state = HydroState(grid, HydroMask(mask), h, b)
            # W_min/W_max passed explicitly (KORI-ULB's own Wdmin/Wdmax) to actually exercise the
            # clamping logic below -- they default to 0.0/Inf (no clamp) otherwise.
            model = KazmierczakHydroModel(grid, kappa, abs_v_b, A_visc, G, q_T;
                                           water_thickness_algorithm = algorithm, dissipation_verbose = false,
                                           W_min = 1e-8, W_max = 0.015)
            sim = SteadyStateSimulation(model, grid, state)
            run!(sim)

            @test all(isfinite, state.W)
            @test all(>=(0.0), state.W)
            if clamped
                @test all(w -> model.W_min <= w <= model.W_max, state.W[mask .== GROUNDED])
            end
            @test all(==(0.0), state.W[mask .!= GROUNDED])   # W, like N, is 0 off the grounded mask
        end
    end

    @testset "KazmierczakHydroModel q clamp is per-year 1e5, not raw 1e5" begin
        # Regression test: KORI-ULB's own SubWaterFlux.m clamps its per-year-native flw at
        # 1e5 m2/yr (confirmed against a real KORI-ULB output file's flw field, which is genuinely
        # pinned at exactly 1e5 in the fastest-draining cells). q here is SI (m2/s), so the bare
        # literal 1e5 used to make this clamp a no-op (~3.16e7x too permissive to ever bind). Force
        # an extreme mdot so q would blow well past perYear2perSecond(1e5) unclamped, and check it's
        # actually capped there.
        grid = ArrayHydroGrid(5, 5, (0.0, 500.0), (0.0, 500.0))
        mask = fill(GROUNDED, 5, 5); mask[end, :] .= OCEAN
        h    = [500.0 - 5.0 * i for i in 1:5, j in 1:5]
        b    = [-100.0 - 2.0 * j for i in 1:5, j in 1:5]
        state = HydroState(grid, HydroMask(mask), h, b)

        kappa   = zeros(5, 5)
        abs_v_b = fill(100.0 / (60^2 * 24 * 365.25), 5, 5)
        A_visc  = fill(1e-24, 5, 5)
        mdot    = fill(1.0, 5, 5)  # extreme -- forces the routing algorithm well past the clamp
        G, q_T = mdot .* FastHydrology.KAZMIERCZAK_DEFAULT_L_W, zero(mdot)  # same melt, supplied as geothermal heat
        # q_max defaults to Inf (no clamp) since KazmierczakHydroModel no longer applies KORI-ULB's
        # bounds unasked -- pass it explicitly here, since that's exactly the value this regression
        # test exists to check the unit conversion of.
        q_max = perYear2perSecond(1e5)
        model = KazmierczakHydroModel(grid, kappa, abs_v_b, A_visc, G, q_T; q_max, dissipation_verbose = false)

        run!(SteadyStateSimulation(model, grid, state))

        @test all(<=(q_max), model.q)
        @test any(>=(q_max - 1e-12), model.q)
    end

    @testset "KazmierczakHydroModel dissipation melt term" begin
        # dissipation_melt toggles whether update_q! includes the |q * grad(phi0)| / L_w
        # source term (Eq. 3, Sec. 2.2.2 of Kazmierczak et al 2024, dropped there as negligible).
        grid = ArrayHydroGrid(5, 5, (0.0, 500.0), (0.0, 500.0))
        mask = fill(GROUNDED, 5, 5); mask[end, :] .= OCEAN
        h    = [500.0 - 5.0 * i for i in 1:5, j in 1:5]
        b    = [-100.0 - 2.0 * j for i in 1:5, j in 1:5]

        kappa   = zeros(5, 5)
        abs_v_b = fill(100.0 / (60^2 * 24 * 365.25), 5, 5)
        A_visc  = fill(1e-24, 5, 5)
        mdot    = fill(1e-6, 5, 5)
        G, q_T = mdot .* FastHydrology.KAZMIERCZAK_DEFAULT_L_W, zero(mdot)  # same melt, supplied as geothermal heat

        model_on  = KazmierczakHydroModel(grid, kappa, abs_v_b, A_visc, G, q_T; dissipation_melt = true, dissipation_verbose = false)
        model_off = KazmierczakHydroModel(grid, kappa, abs_v_b, A_visc, G, q_T; dissipation_melt = false, dissipation_verbose = false)

        # The on/off choice is resolved by multiple dispatch on this trait field, not a runtime Bool.
        @test model_on.dissipation_melt isa FastHydrology.DissipationMeltOn
        @test model_off.dissipation_melt isa FastHydrology.DissipationMeltOff

        run!(SteadyStateSimulation(model_on, grid, HydroState(grid, HydroMask(mask), h, b)))
        run!(SteadyStateSimulation(model_off, grid, HydroState(grid, HydroMask(mask), h, b)))

        # With the term off, the routing algorithm's source is exactly mdot.
        @test all(model_off.mdot_total .== model_off.mdot_fixed)

        # With the term on, mdot_total = mdot + |q * grad(phi0)| / L_w is pointwise >= mdot.
        @test all(model_on.mdot_total .>= model_on.mdot_fixed)

        q_on  = model_on.q
        q_off = model_off.q

        # The term has a real (if small) effect on the solution...
        @test q_on != q_off
        # ...consistent with the paper's own claim that it's negligible.
        @test maximum(abs.(q_on .- q_off)) / maximum(abs.(q_off)) < 0.05

        @test all(isfinite, model_on.q)
        @test all(isfinite, model_off.q)

        # max_dissipation_iters is a hard cap: it must not error even when it cuts the Picard
        # iteration off before convergence.
        model_capped = KazmierczakHydroModel(grid, kappa, abs_v_b, A_visc, G, q_T; max_dissipation_iters = 1, dissipation_verbose = false)
        run!(SteadyStateSimulation(model_capped, grid, HydroState(grid, HydroMask(mask), h, b)))
        @test all(isfinite, model_capped.q)
    end

    @testset "KazmierczakHydroModel melt rate from terms" begin
        # The water source is built from individual terms: mdot_fixed = (G - q_T)/L_w is the
        # fixed part, and mdot_total adds the frictional heat Q_b = tau_b*|u_b| and the dissipation
        # heat Q_diss, each kept as its own field [W/m2]. There is no way to supply a whole melt rate.
        grid = ArrayHydroGrid(5, 5, (0.0, 500.0), (0.0, 500.0))
        mask = fill(GROUNDED, 5, 5); mask[end, :] .= OCEAN
        h    = [500.0 - 5.0 * i for i in 1:5, j in 1:5]
        b    = [-100.0 - 2.0 * j for i in 1:5, j in 1:5]

        kappa   = zeros(5, 5)
        abs_v_b = fill(100.0 / (60^2 * 24 * 365.25), 5, 5)
        A_visc  = fill(1e-24, 5, 5)
        G       = fill(0.1, 5, 5)
        q_T     = fill(0.04, 5, 5)
        ws      = fill(2e-7, 5, 5)
        L_w     = FastHydrology.KAZMIERCZAK_DEFAULT_L_W

        # No friction (default law), no dissipation: mdot_total is exactly the fixed part
        model = KazmierczakHydroModel(grid, kappa, abs_v_b, A_visc, G, q_T; i_eb = ws,
                                      dissipation_melt = false, dissipation_verbose = false)
        @test model.mdot_fixed ≈ (G .- q_T) ./ L_w
        run!(SteadyStateSimulation(model, grid, HydroState(grid, HydroMask(mask), h, b)))
        @test all(==(0.0), model.Q_b)
        @test all(==(0.0), model.Q_diss)
        @test model.mdot_total ≈ model.mdot_fixed .+ ws

        # set_basal_terms! changes the given terms and the fixed part; unspecified terms are kept
        set_basal_terms!(model; G = fill(0.2, 5, 5))
        @test model.mdot_fixed ≈ (fill(0.2, 5, 5) .- q_T) ./ L_w
        @test model.q_T ≈ q_T
        @test model.i_eb ≈ ws

        # Prescribed friction and dissipation: both terms are kept as fields and added
        tau_b   = fill(5e4, 5, 5)
        model_f = KazmierczakHydroModel(grid, kappa, abs_v_b, A_visc, G, q_T;
                                        sliding_law = PrescribedFieldSlidingLaw(grid, tau_b),
                                        dissipation_melt = true, dissipation_verbose = false)
        run!(SteadyStateSimulation(model_f, grid, HydroState(grid, HydroMask(mask), h, b)))
        @test model_f.Q_b ≈ tau_b .* abs_v_b
        @test all(>=(0.0), model_f.Q_diss)
        @test any(>(0.0), model_f.Q_diss)
        @test model_f.mdot_total ≈
              model_f.mdot_fixed .+ (model_f.Q_b .+ model_f.Q_diss) ./ L_w

        # N-dependent law: tau_b and N couple with q, and friction enters the source every sweep
        reg_coulomb = RegularizedCoulombSlidingLaw(c_till = 0.5, q = 1/3, u0 = perYear2perSecond(100.0))
        model_c = KazmierczakHydroModel(grid, kappa, abs_v_b, A_visc, G, q_T;
                                        sliding_law = reg_coulomb, dissipation_melt = false,
                                        dissipation_verbose = false, qN_verbose = false)
        state_c = HydroState(grid, HydroMask(mask), h, b)
        run!(SteadyStateSimulation(model_c, grid, state_c))
        g = mask .== GROUNDED
        @test all(!=(0.0), model_c.tau_b[g])
        @test model_c.Q_b ≈ model_c.tau_b .* abs_v_b
        @test model_c.mdot_total ≈ model_c.mdot_fixed .+ model_c.Q_b ./ L_w
        @test all(>(0.0), state_c.N[g])
    end

    @testset "KazmierczakHydroModel sensible heat" begin
        # Q_sens = ct*cw*rho_w*(q . grad(p_w)), p_w = Po - N: off by default; on, it is solved in the
        # (q, N) loop and enters the source like the other terms. Water flowing toward lower water
        # pressure has to be warmed to stay at the melting point, so the term is negative here.
        n    = 12
        grid = ArrayHydroGrid(n, n, (0.0, 12e3), (0.0, 12e3))
        mask = fill(GROUNDED, n, n); mask[end, :] .= OCEAN
        h    = [1000.0 - 60.0 * i + 5.0 * sin(j) for i in 1:n, j in 1:n]
        b    = [-100.0 - 3.0 * i for i in 1:n, j in 1:n]
        args = (grid, zeros(n, n), fill(perYear2perSecond(100.0), n, n), fill(1e-24, n, n), fill(0.1, n, n), zeros(n, n))
        kw   = (; coupling_length_kamb86 = 0.0, dissipation_verbose = false, qN_verbose = false)
        grounded = mask .== GROUNDED
        solve(; kws...) = (m = KazmierczakHydroModel(args...; kw..., kws...);
                           st = HydroState(grid, HydroMask(mask), h, b); run!(SteadyStateSimulation(m, grid, st)); (m, st))

        m_off, st_off = solve()
        @test m_off.sensible_heat isa FastHydrology.SensibleHeatOff
        @test all(==(0.0), m_off.Q_sens)

        for disc in (FaceDissipation(), CellCentredDissipation())
            m_on, st_on = solve(sensible_heat = true, dissipation_discretization = disc)
            @test m_on.sensible_heat isa FastHydrology.SensibleHeatOn
            @test sum(m_on.Q_sens[grounded]) < 0
            @test all(==(0.0), m_on.Q_sens[.!grounded])
            @test m_on.mdot_total ≈ m_on.mdot_fixed .+ (m_on.Q_b .+ m_on.Q_diss .+ m_on.Q_sens) ./ m_on.L_w
            @test all(isfinite, st_on.N)

            # ct = 0 removes the term: same q and N as with it off (up to the loop tolerance)
            m_0, st_0 = solve(sensible_heat = true, dissipation_discretization = disc, ct = 0.0)
            @test all(==(0.0), m_0.Q_sens)
            m_ref, st_ref = solve(dissipation_discretization = disc)
            @test m_0.q ≈ m_ref.q rtol = 1e-8
            @test st_0.N ≈ st_ref.N rtol = 1e-8
        end
    end

    @testset "Sliding laws: calc_tau_b" begin
        N  = 1e5   # Pa
        vb = 200.0 / (60^2 * 24 * 365.25)  # m/s

        @test calc_tau_b(NoFrictionSlidingLaw(), N, vb) == 0.0

        law_w = WeertmanSlidingLaw(C = 1e7, q = 1/3)
        @test calc_tau_b(law_w, N, vb) ≈ 1e7 * vb^(1/3)
        # Independent of N.
        @test calc_tau_b(law_w, N, vb) == calc_tau_b(law_w, 2 * N, vb)

        law_pp = PowerPlasticSlidingLaw(c_till = 0.5, q = 1.0, u0 = perYear2perSecond(100.0))
        @test calc_tau_b(law_pp, N, vb) ≈ 0.5 * N * (vb / law_pp.u0)^1.0
        @test calc_tau_b(law_pp, 0.0, vb) == 0.0

        law_rc = RegularizedCoulombSlidingLaw(c_till = 0.5, q = 1/3, u0 = perYear2perSecond(100.0))
        @test calc_tau_b(law_rc, N, vb) ≈ 0.5 * N * (vb / (vb + law_rc.u0))^(1/3)
        # Saturates toward the Coulomb limit c_till * N as v_b -> infinity.
        @test calc_tau_b(law_rc, N, 1e10) ≈ 0.5 * N atol = 1e-3 * N
    end

    @testset "KazmierczakHydroModel with WeertmanSlidingLaw" begin
        # Weertman tau_b does not depend on N, so it needs no Picard loop: a single pass is exact.
        grid = ArrayHydroGrid(5, 5, (0.0, 500.0), (0.0, 500.0))
        mask = fill(GROUNDED, 5, 5); mask[end, :] .= OCEAN
        h    = [500.0 - 5.0 * i for i in 1:5, j in 1:5]
        b    = [-100.0 - 2.0 * j for i in 1:5, j in 1:5]
        state = HydroState(grid, HydroMask(mask), h, b)

        kappa   = zeros(5, 5)
        abs_v_b = fill(100.0 / (60^2 * 24 * 365.25), 5, 5)
        A_visc  = fill(1e-24, 5, 5)
        mdot    = fill(1e-6, 5, 5)
        G, q_T = mdot .* FastHydrology.KAZMIERCZAK_DEFAULT_L_W, zero(mdot)  # same melt, supplied as geothermal heat

        law   = WeertmanSlidingLaw(C = 1e7, q = 1/3)
        model = KazmierczakHydroModel(grid, kappa, abs_v_b, A_visc, G, q_T;
                                       sliding_law = law, dissipation_melt = false, dissipation_verbose = false)

        run!(SteadyStateSimulation(model, grid, state))

        @test all(isfinite, model.q)
        @test all(model.tau_b .≈ 1e7 .* model.abs_v_b .^ (1/3))
        @test all(model.mdot_total .>= model.mdot_fixed)
    end

    @testset "KazmierczakHydroModel with N-dependent sliding laws (q, N) coupling" begin
        # PowerPlasticSlidingLaw and RegularizedCoulombSlidingLaw make tau_b depend on N, which is
        # itself downstream of q, so resolve_q! widens its Picard loop to also update N each sweep
        # (see water_flux.jl). Exercise both laws, with and without the (independent) dissipation
        # melt term, and confirm the joint loop produces finite, physically sane results.
        grid = ArrayHydroGrid(5, 5, (0.0, 500.0), (0.0, 500.0))
        mask = fill(GROUNDED, 5, 5); mask[end, :] .= OCEAN
        h    = [500.0 - 5.0 * i for i in 1:5, j in 1:5]
        b    = [-100.0 - 2.0 * j for i in 1:5, j in 1:5]

        kappa   = zeros(5, 5)
        abs_v_b = fill(100.0 / (60^2 * 24 * 365.25), 5, 5)
        A_visc  = fill(1e-24, 5, 5)
        mdot    = fill(1e-6, 5, 5)
        G, q_T = mdot .* FastHydrology.KAZMIERCZAK_DEFAULT_L_W, zero(mdot)  # same melt, supplied as geothermal heat

        for law in (
            PowerPlasticSlidingLaw(c_till = 0.5, q = 1.0, u0 = perYear2perSecond(100.0)),
            RegularizedCoulombSlidingLaw(c_till = 0.5, q = 1/3, u0 = perYear2perSecond(100.0)),
        ), dissipation_melt in (false, true)

            model = KazmierczakHydroModel(grid, kappa, abs_v_b, A_visc, G, q_T;
                                           sliding_law = law, dissipation_melt = dissipation_melt,
                                           dissipation_verbose = false, qN_verbose = false)
            state = HydroState(grid, HydroMask(mask), h, b)
            run!(SteadyStateSimulation(model, grid, state))

            @test all(isfinite, state.N)
            @test all(isfinite, model.q)
            @test all(isfinite, model.tau_b)
            @test all(>=(0.0), state.N)
            @test all(>=(0.0), model.tau_b)
            # Frictional heating only adds to the background melt rate.
            @test all(model.mdot_total .>= model.mdot_fixed)
        end

        # max_qN_iters is a hard cap: it must not error even when it cuts the Picard
        # iteration off before convergence.
        model_capped = KazmierczakHydroModel(grid, kappa, abs_v_b, A_visc, G, q_T;
                                              sliding_law = PowerPlasticSlidingLaw(c_till = 0.5, q = 1.0, u0 = perYear2perSecond(100.0)),
                                              max_qN_iters = 1, qN_verbose = false)
        run!(SteadyStateSimulation(model_capped, grid, HydroState(grid, HydroMask(mask), h, b)))
        @test all(isfinite, model_capped.q)
    end

    @testset "KazmierczakHydroModel with a flat, zero-flux region" begin
        # Regression test: on real datasets (THWAITES), a few cells beyond the glacier extent
        # have h=b=0 (flat, zero geometric-potential gradient) and mask=0 (zero water flux).
        # update_S_inf! evaluated 0^(negative) * 0^(positive) = Inf * 0 = NaN there, since
        # (1-beta)/alpha < 0 for the default alpha, beta. Build a grid with such a flat/ungrounded
        # region and confirm N stays finite.
        grid = ArrayHydroGrid(10, 10, (0.0, 1000.0), (0.0, 1000.0))
        mask = [i <= 5 ? GROUNDED : OCEAN for i in 1:10, j in 1:10]
        h    = [i <= 5 ? 500.0 - 5.0 * i : 0.0 for i in 1:10, j in 1:10]
        b    = [i <= 5 ? -100.0 - 2.0 * j : 0.0 for i in 1:10, j in 1:10]
        state = HydroState(grid, HydroMask(mask), h, b)

        kappa   = zeros(10, 10)
        abs_v_b = fill(100.0 / (60^2 * 24 * 365.25), 10, 10)
        A_visc  = fill(1e-24, 10, 10)
        mdot    = fill(1e-6, 10, 10)
        G, q_T = mdot .* FastHydrology.KAZMIERCZAK_DEFAULT_L_W, zero(mdot)  # same melt, supplied as geothermal heat
        model = KazmierczakHydroModel(grid, kappa, abs_v_b, A_visc, G, q_T)

        sim = SteadyStateSimulation(model, grid, state)
        run!(sim)

        @test all(isfinite, model.S_inf)
        @test all(isfinite, state.N)
    end

    @testset "KazmierczakHydroModel with flux over a flat potential" begin
        # A flat plateau (constant h and b) carrying water routed from upstream: Q > 0 with
        # abs_grad_phi0 == 0 gave S_inf = H = Inf and N_inf = Inf/Inf = NaN, which max(., N_min) keeps.
        # The S_inf -> Inf limit is N_inf -> N_min. The fused update_N! and the standalone chain agree.
        for N_min in (0.0, 1e3), kappa_val in (0.0, 0.5, 1.0)
            grid = ArrayHydroGrid(20, 20, (0.0, 20e3), (0.0, 20e3))
            mask = [i < 20 ? GROUNDED : OCEAN for i in 1:20, j in 1:20]
            state = HydroState(grid, HydroMask(mask), fill(800.0, 20, 20), fill(-50.0, 20, 20))
            model = KazmierczakHydroModel(grid, fill(kappa_val, 20, 20), fill(1e-6, 20, 20), fill(1e-24, 20, 20),
                                          fill(0.1, 20, 20), zeros(20, 20); coupling_length_kamb86 = 0.0, N_min = N_min,
                                          dissipation_verbose = false)
            run!(SteadyStateSimulation(model, grid, state))
            flat = (mask .== GROUNDED) .& (model.abs_grad_phi0 .== 0) .& (model.Q .> 0)
            @test any(flat)
            @test all(isfinite, state.N)
            @test all(isfinite, model.N_inf)
            @test all(isinf, model.S_inf[flat]) && all(isinf, model.H[flat])
            @test all(==(N_min), model.N_inf[flat])

            N_fused = copy(state.N); Ninf_fused = copy(model.N_inf); H_fused = copy(model.H)
            FastHydrology.update_Q!(model, grid); FastHydrology.update_S_inf!(model, grid); FastHydrology.update_H!(model, grid)
            @. model.Po = model.rho_i * model.g * state.h
            FastHydrology.update_N_inf!(model, grid)
            g = mask .== GROUNDED
            @test model.N_inf[g] == Ninf_fused[g]
            @test model.H[g] == H_fused[g]
        end
    end

    @testset "Off-mask outputs are cleared when the mask changes" begin
        # After a grounding-line retreat, cells that were grounded kept their psi_out, q (QFromOutflow) and W.
        grid = ArrayHydroGrid(20, 20, (0.0, 20e3), (0.0, 20e3))
        h = [1000.0 - 20i for i in 1:20, j in 1:20]
        b = [-100.0 - 2j for i in 1:20, j in 1:20]
        mask = [i < 20 ? GROUNDED : OCEAN for i in 1:20, j in 1:20]
        for (scheme, alg, conv) in ((Warner(), TapedPsiOut(), nothing), (GDSWarner(), TapedPsiOut(), nothing),
                                    (Warner(), TapedPsiOut(), QFromOutflow()), (GDSWarner(), RecursivePsiOut(), nothing),
                                    (GDSWarner(), IterativePsiOut(), nothing))
            model = KazmierczakHydroModel(grid, zeros(20, 20), fill(1e-6, 20, 20), fill(1e-24, 20, 20), fill(0.1, 20, 20), zeros(20, 20);
                                          coupling_length_kamb86 = 0.0, routing_scheme = scheme, psi_out_algorithm = alg,
                                          q_conversion = conv, W_min = 1e-8, dissipation_verbose = false)
            state = HydroState(grid, HydroMask(mask), h, b)
            run!(SteadyStateSimulation(model, grid, state))
            retreated = copy(mask); retreated[15:19, :] .= OCEAN
            state.mask .= retreated
            run!(SteadyStateSimulation(model, grid, state))
            off = retreated .!= GROUNDED
            @test all(==(0), model.psi_out[off])
            @test all(==(0), model.q[off])
            @test all(==(0), state.W[off])
            @test all(==(0), state.N[off])
        end
    end

    @testset "update_q_from_psi_out! stays finite where corfac == 0" begin
        # A cell with an identically-zero potential gradient has corfac == 0; q = psi_out / corfac
        # was 0/0 = NaN there when psi_out == 0 (net refreezing).
        grid = ArrayHydroGrid(5, 5, (0.0, 500.0), (0.0, 500.0))
        state = HydroState(grid, HydroMask([i < 5 ? GROUNDED : OCEAN for i in 1:5, j in 1:5]), fill(500.0, 5, 5), fill(-100.0, 5, 5))
        model = KazmierczakHydroModel(grid, zeros(5, 5), fill(1e-6, 5, 5), fill(1e-24, 5, 5), fill(1e-6 * FastHydrology.KAZMIERCZAK_DEFAULT_L_W, 5, 5), zeros(5, 5);
                                       coupling_length_kamb86 = 0.0)
        model.corfac .= 0.0
        model.psi_out .= 0.0
        FastHydrology.update_q_from_psi_out!(model)
        @test all(==(0.0), model.q)
        model.psi_out .= 1.0
        FastHydrology.update_q_from_psi_out!(model)
        @test all(isfinite, model.q)
    end

    @testset "update_psi_out_iterative! matches recursive update_psi_out!" begin
        # update_psi_out_iterative! (water_flux.jl) is a stack-based rewrite of the recursive
        # accumulate_psi_out!/update_psi_out! flow-routing algorithm, meant to be a drop-in
        # equivalent (same visitation order: outer j-then-i loop, same 4-direction neighbour order),
        # not just a numerically-close one. Both write psi_out only for mask == 1 cells, in the same
        # per-cell 4-term summation order, so results should match exactly (not just approximately).
        # A roughly circular grounded region (rather than a filled rectangle) gives every cell a
        # different number/arrangement of grounded neighbours, exercising the boundary- and
        # masked-neighbour branches that a uniform mask never reaches.
        grid = ArrayHydroGrid(12, 12, (0.0, 1200.0), (0.0, 1200.0))
        mask = [((i - 6)^2 + (j - 7)^2 <= 25) ? GROUNDED : OCEAN for i in 1:12, j in 1:12]
        h    = [500.0 - 5.0 * i - 3.0 * j for i in 1:12, j in 1:12]
        b    = [-100.0 - 2.0 * j + 1.5 * i for i in 1:12, j in 1:12]
        state = HydroState(grid, HydroMask(mask), h, b)

        kappa   = zeros(12, 12)
        abs_v_b = fill(100.0 / (60^2 * 24 * 365.25), 12, 12)
        A_visc  = fill(1e-24, 12, 12)
        # A mix of melt (positive) and net-refreezing (negative) source cells, so the psi_out >= 0
        # clamp on net-refreezing cells is exercised.
        mdot    = [isodd(i + j) ? -1e-6 : 1e-6 for i in 1:12, j in 1:12]
        G, q_T = mdot .* FastHydrology.KAZMIERCZAK_DEFAULT_L_W, zero(mdot)  # same melt, supplied as geothermal heat

        model = KazmierczakHydroModel(grid, kappa, abs_v_b, A_visc, G, q_T; routing_scheme = GDSWarner())
        run!(SteadyStateSimulation(model, grid, state))

        psi_out_recursive = copy(model.psi_out)

        update_psi_out_iterative!(model, grid, state)
        psi_out_iterative = model.psi_out

        @test psi_out_iterative[mask .== GROUNDED] == psi_out_recursive[mask .== GROUNDED]
        @test all(>=(0.0), psi_out_recursive[mask .== GROUNDED])
        @test all(>=(0.0), psi_out_iterative[mask .== GROUNDED])
    end

    @testset "KazmierczakHydroModel psi_out_algorithm keyword dispatches recursive vs iterative" begin
        # End-to-end (not just a single psi_out sweep): route_psi_out! (water_flux.jl) dispatches on
        # model.psi_out_algorithm, set via the psi_out_algorithm keyword (RecursivePsiOut() by
        # default). Build two otherwise-identical models differing only in that keyword and confirm
        # a full run! (including the dissipation-melt Picard loop, so route_psi_out! is called
        # several times) converges to the same q and N.
        grid = ArrayHydroGrid(12, 12, (0.0, 1200.0), (0.0, 1200.0))
        mask = [((i - 6)^2 + (j - 7)^2 <= 25) ? GROUNDED : OCEAN for i in 1:12, j in 1:12]
        h    = [500.0 - 5.0 * i - 3.0 * j for i in 1:12, j in 1:12]
        b    = [-100.0 - 2.0 * j + 1.5 * i for i in 1:12, j in 1:12]

        kappa   = zeros(12, 12)
        abs_v_b = fill(100.0 / (60^2 * 24 * 365.25), 12, 12)
        A_visc  = fill(1e-24, 12, 12)
        mdot    = [isodd(i + j) ? -1e-6 : 1e-6 for i in 1:12, j in 1:12]
        G, q_T = mdot .* FastHydrology.KAZMIERCZAK_DEFAULT_L_W, zero(mdot)  # same melt, supplied as geothermal heat

        model_recursive = KazmierczakHydroModel(grid, kappa, abs_v_b, A_visc, G, q_T; psi_out_algorithm = RecursivePsiOut(), routing_scheme = GDSWarner())
        model_iterative = KazmierczakHydroModel(grid, kappa, abs_v_b, A_visc, G, q_T; psi_out_algorithm = IterativePsiOut(), routing_scheme = GDSWarner())

        @test model_recursive.psi_out_algorithm isa RecursivePsiOut
        @test model_iterative.psi_out_algorithm isa IterativePsiOut

        state_recursive = HydroState(grid, HydroMask(mask), h, b)
        state_iterative = HydroState(grid, HydroMask(mask), h, b)

        run!(SteadyStateSimulation(model_recursive, grid, state_recursive))
        run!(SteadyStateSimulation(model_iterative, grid, state_iterative))

        @test model_iterative.q[mask .== GROUNDED] == model_recursive.q[mask .== GROUNDED]
        @test state_iterative.N[mask .== GROUNDED] == state_recursive.N[mask .== GROUNDED]
    end

    @testset "TopologicalPsiOut matches RecursivePsiOut on acyclic (idealized) grids" begin
        # TopologicalPsiOut (Kahn's algorithm over the flow-direction dependency graph) is only exact
        # when that graph is genuinely acyclic -- true on smooth, monotonic synthetic grids like this
        # one, but NOT reliably true on real ice-sheet data (confirmed by explicit cycle detection on
        # a real Thwaites-2km dataset, at any longcoupwater -- see TopologicalPsiOut's docstring in
        # model.jl). This test only establishes exactness on the idealized case; it is not evidence
        # that TopologicalPsiOut is safe on real data, which is exactly why it errors by default
        # (allow_cycles = false) rather than silently degrading -- see the dedicated cycle-detection
        # testset below for that safety mechanism itself.
        grid = ArrayHydroGrid(12, 12, (0.0, 1200.0), (0.0, 1200.0))
        mask = [((i - 6)^2 + (j - 7)^2 <= 25) ? GROUNDED : OCEAN for i in 1:12, j in 1:12]
        h    = [500.0 - 5.0 * i - 3.0 * j for i in 1:12, j in 1:12]
        b    = [-100.0 - 2.0 * j + 1.5 * i for i in 1:12, j in 1:12]

        kappa   = zeros(12, 12)
        abs_v_b = fill(100.0 / (60^2 * 24 * 365.25), 12, 12)
        A_visc  = fill(1e-24, 12, 12)
        mdot    = [isodd(i + j) ? -1e-6 : 1e-6 for i in 1:12, j in 1:12]
        G, q_T = mdot .* FastHydrology.KAZMIERCZAK_DEFAULT_L_W, zero(mdot)  # same melt, supplied as geothermal heat

        for coupling_length_kamb86 in (10.0, 0.0) # the model's default (smoothing on) and smoothing off
            model_recursive   = KazmierczakHydroModel(grid, kappa, abs_v_b, A_visc, G, q_T; psi_out_algorithm = RecursivePsiOut(), coupling_length_kamb86, routing_scheme = GDSWarner())
            model_topological = KazmierczakHydroModel(grid, kappa, abs_v_b, A_visc, G, q_T; psi_out_algorithm = TopologicalPsiOut(), coupling_length_kamb86, routing_scheme = GDSWarner())

            state_recursive   = HydroState(grid, HydroMask(mask), h, b)
            state_topological = HydroState(grid, HydroMask(mask), h, b)

            run!(SteadyStateSimulation(model_recursive, grid, state_recursive))
            run!(SteadyStateSimulation(model_topological, grid, state_topological))

            @test isapprox(model_topological.q[mask .== GROUNDED], model_recursive.q[mask .== GROUNDED]; rtol = 1e-10)
            @test isapprox(state_topological.N[mask .== GROUNDED], state_recursive.N[mask .== GROUNDED]; rtol = 1e-10)
        end
    end

    @testset "TopologicalPsiOut cycle detection" begin
        # Deterministic unit test of the cycle-safety mechanism itself: real cycles in the
        # flow-direction graph are a real (if data-dependent) occurrence -- see the testset above --
        # but constructing one from legitimate h/b inputs isn't straightforward, so this directly
        # forces a mutual edge between two adjacent cells by overwriting their post-smoothing gradient
        # fields after the normal update_q! pre-routing steps have run, then calls
        # update_psi_out_topological! on that doctored state.
        grid = ArrayHydroGrid(5, 5, (0.0, 500.0), (0.0, 500.0))
        mask = fill(GROUNDED, 5, 5); mask[end, :] .= OCEAN
        h    = [500.0 - 5.0 * i for i in 1:5, j in 1:5]
        b    = [-100.0 - 2.0 * j for i in 1:5, j in 1:5]
        state = HydroState(grid, HydroMask(mask), h, b)

        kappa   = zeros(5, 5)
        abs_v_b = fill(100.0 / (60^2 * 24 * 365.25), 5, 5)
        A_visc  = fill(1e-24, 5, 5)
        mdot    = fill(1e-6, 5, 5)
        G, q_T = mdot .* FastHydrology.KAZMIERCZAK_DEFAULT_L_W, zero(mdot)  # same melt, supplied as geothermal heat

        model = KazmierczakHydroModel(grid, kappa, abs_v_b, A_visc, G, q_T; dissipation_verbose = false)
        FastHydrology.update_phi0!(model, grid, state)
        FastHydrology.potential_filling!(model, grid, state)
        FastHydrology.update_potential_gradients!(model, grid)
        FastHydrology.update_smoothed_potential_gradients!(model, grid, state)
        FastHydrology.update_tau_b!(model, state, model.sliding_law)
        model.mdot_total .= model.mdot_fixed

        # Force cells (2,2) and (3,2) to flow into each other: (2,2)'s gradient points toward (3,2)
        # (+x direction, i.e. minus_grad_phi0_sx > 0) and (3,2)'s gradient points back toward (2,2)
        # (-x direction), each with zero y-component so only the x-direction test matters.
        model.minus_grad_phi0_sx[2, 2] = 1.0
        model.minus_grad_phi0_sy[2, 2] = 0.0
        model.abs_grad_phi0_s[2, 2] = 1.0
        model.minus_grad_phi0_sx[3, 2] = -1.0
        model.minus_grad_phi0_sy[3, 2] = 0.0
        model.abs_grad_phi0_s[3, 2] = 1.0

        @test_throws ErrorException FastHydrology.update_psi_out_topological!(model, grid, state, false)

        # allow_cycles = true: same doctored (2,2)<->(3,2) cycle, but this time it should complete
        # (with a warning, not an error) and leave every other cell -- outside the forced cycle --
        # finite, since only (2,2)/(3,2) themselves are inside it.
        @test_logs (:warn, r"cycle") FastHydrology.update_psi_out_topological!(model, grid, state, true)
        @test all(isfinite, model.psi_out)
    end

    @testset "coupling_length_kamb86 maps onto Kamb & Echelmeyer's ice-thickness multiple" begin
        # coupling_length_kamb86 (not longcoupwater) is the public keyword: it *is* Kamb & Echelmeyer's
        # (1986) stress-gradient-coupling length, expressed directly as a multiple of ice thickness.
        # longcoupwater itself keeps its original, KORI-ULB-matching meaning internally
        # (longcoupwater = coupling_length_kamb86 / 2, since the kernel's true 2D area-weighted
        # effective coupling length works out to 2 * longcoupwater * mean_ice_thickness -- see
        # update_smoothed_potential_gradients! in water_flux.jl).
        grid = ArrayHydroGrid(5, 5, (0.0, 500.0), (0.0, 500.0))
        kappa   = zeros(5, 5)
        abs_v_b = fill(100.0 / (60^2 * 24 * 365.25), 5, 5)
        A_visc  = fill(1e-24, 5, 5)
        mdot    = fill(1e-6, 5, 5)
        G, q_T = mdot .* FastHydrology.KAZMIERCZAK_DEFAULT_L_W, zero(mdot)  # same melt, supplied as geothermal heat

        for coupling_length_kamb86 in (0.0, 1.5, 4.0, 7.0, 10.0, 12.0)
            model = KazmierczakHydroModel(grid, kappa, abs_v_b, A_visc, G, q_T; coupling_length_kamb86, dissipation_verbose = false)
            @test model.longcoupwater == coupling_length_kamb86 / 2
        end

        # Leaving it unspecified warns and falls back to the upper edge of Kamb & Echelmeyer's
        # ice-sheet range (10.0), i.e. longcoupwater = 5.0 internally -- the model's original default.
        local model_default
        @test_logs (:warn, r"coupling_length_kamb86 not specified") match_mode=:any begin
            model_default = KazmierczakHydroModel(grid, kappa, abs_v_b, A_visc, G, q_T; dissipation_verbose = false)
        end
        @test model_default.longcoupwater == 5.0

        # Negative values aren't physical (it is a length multiple, not a signed quantity) and are
        # rejected rather than silently accepted.
        @test_throws ArgumentError KazmierczakHydroModel(grid, kappa, abs_v_b, A_visc, G, q_T; coupling_length_kamb86 = -1.0, dissipation_verbose = false)
    end

    @testset "N_from_ub!: N for a new sliding speed with the routing held" begin
        grid = ArrayHydroGrid(7, 7, (0.0, 7000.0), (0.0, 7000.0))
        mask = fill(GROUNDED, 7, 7); mask[end, :] .= OCEAN
        h    = [800.0 - 20.0 * i + 5.0 * j for i in 1:7, j in 1:7]
        b    = [-100.0 - 8.0 * j + 3.0 * i for i in 1:7, j in 1:7]
        kappa   = zeros(7, 7)
        ub_slow = fill(50.0 / (60^2 * 24 * 365.25), 7, 7)
        ub_fast = fill(500.0 / (60^2 * 24 * 365.25), 7, 7)
        A_visc  = fill(1e-24, 7, 7)
        G       = fill(0.06, 7, 7)
        q_T     = fill(0.02, 7, 7)

        build(ub) = begin
            model = KazmierczakHydroModel(grid, kappa, ub, A_visc, G, q_T; dissipation_verbose = false)
            state = HydroState(grid, HydroMask(mask), h, b)
            run!(SteadyStateSimulation(model, grid, state))
            (model, state)
        end

        model, state = build(ub_slow)
        N_slow = copy(state.N)

        # Trait: K24 responds to u_b unless the sliding opening term is dropped; HAB does not
        @test N_responds_to_ub(model)
        @test !N_responds_to_ub(KazmierczakHydroModel(grid, kappa, ub_slow, A_visc, G, q_T; drainage_mode = EfficientOnly(), dissipation_verbose = false))
        @test !N_responds_to_ub(HABHydroModel(grid))

        # The same u_b reproduces the full update's N (the routing held is the one it used)
        N_from_ub!(model, grid, state, ub_slow)
        @test state.N == N_slow

        # A faster u_b opens more cavities: N changes, and with q independent of u_b (no friction)
        # it is exactly what a full update at the new u_b gives
        N_from_ub!(model, grid, state, ub_fast)
        @test model.abs_v_b == ub_fast
        _, state_fast = build(ub_fast)
        @test !(state.N ≈ N_slow)
        @test state.N ≈ state_fast.N rtol = 1e-12
    end

@testset "rho_sw in the erf argument of N (N = 0 at flotation)" begin
    Nx, Ny, dx = 20, 5, 1e3
    grid = ArrayHydroGrid(Nx, Ny, (0.0, Nx * dx), (0.0, Ny * dx))
    b = [-1000.0 - 0.02 * (i - 0.5) * dx - 0.005 * (j - 0.5) * dx for i in 1:Nx, j in 1:Ny]  # sloped: nonzero potential gradients
    h = fill(2000.0, Nx, Ny)
    i0 = 10
    h[i0, :] .= -1028.0 .* b[i0, :] ./ 917.0    # exactly at flotation in seawater of density 1028
    z = zeros(Nx, Ny)
    mdot = fill(1e-6, Nx, Ny)
    G = mdot .* FastHydrology.KAZMIERCZAK_DEFAULT_L_W
    function run(; kw...)
        m = KazmierczakHydroModel(grid, z, z .+ 1, z .+ 1e-24, G, z; coupling_length_kamb86 = 0.0,
                                  dissipation_melt = false, dissipation_verbose = false, kw...)
        s = HydroState(grid, HydroMask([i < Nx ? GROUNDED : OCEAN for i in 1:Nx, j in 1:Ny]), copy(h), copy(b))
        update_steady_state!(m, grid, s)
        return m, s
    end
    m1, s1 = run()
    m0, s0 = run(rho_sw = 1000.0)
    @test m1.rho_sw == 1028.0                   # default is the seawater flotation density
    @test m0.rho_sw == m0.rho_w
    @test s0.N[i0, 3] > 0.01 * m0.N_inf[i0, 3]  # rho_sw = rho_w (literal K24 Eq. 7) leaves N > 0 at flotation
    @test s1.N[i0, 3] < 1e-6 * m1.N_inf[i0, 3]  # default seawater density: N -> 0 at flotation
    @test all(isfinite, s1.N)
    @test all(s1.N .<= s0.N .+ 1e-9)           # b < 0: rho_sw only lowers the erf argument, never raises N
end

@testset "conduit_conductivity: corrected K by default, published K24 formula on request" begin
    Nx, Ny, dx = 30, 5, 5e3
    grid = ArrayHydroGrid(Nx, Ny, (0.0, Nx * dx), (0.0, Ny * dx))
    b = [-2e-3 * (i - 0.5) * dx for i in 1:Nx, j in 1:Ny]
    h = [2500.0 - 5e-3 * (i - 0.5) * dx for i in 1:Nx, j in 1:Ny]
    z = zeros(Nx, Ny); o = ones(Nx, Ny)
    G = fill(1e-6, Nx, Ny) .* FastHydrology.KAZMIERCZAK_DEFAULT_L_W
    function run(kappa; kw...)
        m = KazmierczakHydroModel(grid, kappa .* o, 1e-6 .* o, 1e-24 .* o, G, z; coupling_length_kamb86 = 0.0,
                                  dissipation_melt = false, dissipation_verbose = false, kw...)
        s = HydroState(grid, HydroMask([i < Nx ? GROUNDED : OCEAN for i in 1:Nx, j in 1:Ny]), copy(h), copy(b))
        update_steady_state!(m, grid, s)
        return m, s
    end
    old = (; conduit_conductivity = Schoof2010Conductivity())

    # Default: force balance Psi S = (f/8) rho_w u^2 P of a semicircle, S = pi r^2/2, P = (pi + 2) r, u = K S^(1/4) Psi^(1/2)
    for f in (0.05, 0.1, 0.195), r in (0.1, 5.0), Psi in (10.0, 1000.0)
        K = run(0.0; f)[1].K
        S, P = pi * r^2 / 2, (pi + 2) * r
        @test Psi * S ≈ f / 8 * 1000.0 * (K * S^(1 / 4) * Psi^(1 / 2))^2 * P rtol = 1e-12
    end
    # Published formula (K24, Kori-ULB's c3)
    @test run(0.0; old...)[1].K ≈ (2 / pi)^0.25 * sqrt((pi + 2) / (1000.0 * 0.1)) rtol = 1e-14
    r = run(0.0)[1].K / run(0.0; old...)[1].K
    @test r ≈ sqrt(4pi) / (pi + 2) rtol = 1e-12

    # N_inf ~ (H/S_inf)^(2/3) with S_inf ~ K^(-4/5): K^(4/15) for H ~ sqrt(S_inf), K^(8/15) for H = H_0; q does not change
    g = 5:Nx-1
    for (kappa, kw, e) in ((0.0, (;), 4 / 15), (1.0, (; drainage_mode = InefficientOnly()), 4 / 15), (1.0, (; drainage_mode = EfficientOnly()), 8 / 15))
        (m1, s1), (m0, s0) = run(kappa; kw...), run(kappa; kw..., old...)
        k = [m0.N_inf[i, j] < 0.999 * m0.Po[i, j] && m0.q[i, j] > 0 for i in 1:Nx, j in 1:Ny] .& [i in g for i in 1:Nx, j in 1:Ny]
        @test count(k) > 50
        @test m1.N_inf[k] ≈ m0.N_inf[k] .* r^e rtol = 1e-10
        @test m1.q == m0.q
    end

    # The default type of the grid is kept
    grid32 = ArrayHydroGrid(3, 3, (0f0, 3f3), (0f0, 3f3); T = Float32)
    e32 = ones(Float32, 3, 3)
    for c in (Werder2013Conductivity(), Schoof2010Conductivity())
        @test KazmierczakHydroModel(grid32, 0 * e32, e32, e32, e32, 0 * e32; coupling_length_kamb86 = 0.0, conduit_conductivity = c).K isa Float32
    end
end

@testset "No grounded cell: masked_mean is 0 and the model runs through" begin
    Nx, Ny, dx = 20, 15, 2e3
    grid = ArrayHydroGrid(Nx, Ny, (0.0, Nx * dx), (0.0, Ny * dx))
    b = [-2e-3 * (i - 0.5) * dx for i in 1:Nx, j in 1:Ny]
    z = zeros(Nx, Ny)
    G = fill(1e-6, Nx, Ny) .* FastHydrology.KAZMIERCZAK_DEFAULT_L_W
    @test masked_mean(grid, ones(Nx, Ny), fill(OCEAN, Nx, Ny)) == 0
    for lc in (0.0, 2.0), wt in (DarcyWeisbachThickness(), LaminarThickness(),
                                 DarcyWeisbachThickness(gradient_convention = LocalGradient()))
        m = KazmierczakHydroModel(grid, z, z .+ 1e-6, z .+ 1e-24, G, zero(G); coupling_length_kamb86 = lc,
                                  water_thickness_algorithm = wt, qN_verbose = false)
        s = HydroState(grid, HydroMask(fill(OCEAN, Nx, Ny)), fill(1000.0, Nx, Ny), b)
        update_steady_state!(m, grid, s)
        @test all(iszero, s.N) && all(iszero, m.q)
        @test all(isfinite, s.W)
    end
end
