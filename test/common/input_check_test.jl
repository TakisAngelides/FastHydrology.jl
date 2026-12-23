# Gaps (NaN or Inf) in what a solve reads: an error that names the field, before anything changes in the model.
@testset "Gaps in the inputs" begin
    F = FastHydrology
    yr = 365.25 * 86400
    Nx, Ny, dx = 14, 7, 1e4
    # a margin with hard, mixed and soft bed, ocean in the last two rows and a cell of another basin
    function setup(M; T = Float64, kwargs...)
        grid = ArrayHydroGrid(Nx, Ny, (0.0, Nx * dx), (0.0, Ny * dx); T)
        mask = fill(GROUNDED, Nx, Ny); mask[(end - 1):end, :] .= OCEAN; mask[1, 1] = OTHER_BASIN
        b = [-100.0 - 10i for i in 1:Nx, j in 1:Ny]
        h = [i < Nx - 1 ? 400 + 1800 * sqrt(1 - (i - 0.5) / Nx) + 5j : 0.0 for i in 1:Nx, j in 1:Ny]
        state = HydroState(grid, HydroMask(T.(mask)), T.(h), T.(b))
        M === HABHydroModel && return grid, state, HABHydroModel(grid)
        kappa = [j <= 2 ? 0.0 : j >= 6 ? 1.0 : 0.5 for i in 1:Nx, j in 1:Ny]
        field(x) = fill(T(x), Nx, Ny)
        quiet = M === KazmierczakHydroModel ? (; dissipation_verbose = false, qN_verbose = false, coupling_length_kamb86 = 10.0) : (;)
        return grid, state, M(grid, T.(kappa), field(100 / yr), field(2.4e-24), field(0.05), field(0.05 - 0.05 / yr * 3.35e8); quiet..., kwargs...)
    end
    message(f) = try f(); "no error" catch e; e isa ArgumentError ? e.msg : rethrow() end
    in_message(f, words...) = (m = message(f); all(w -> occursin(w, m), words) || (@info m words; false))
    solve!(m, g, s) = update_steady_state!(m, g, s)
    one_step!(m, g, s) = step!(m, g, s, yr)
    result(m, s) = m isa HABHydroModel ? (copy(s.N),) : (copy(s.N), copy(s.W), copy(m.q))
    K, A, H = KazmierczakHydroModel, AguamentiHydroModel, HABHydroModel
    G1 = ArrayHydroGrid(Nx, Ny, (0.0, Nx * dx), (0.0, Ny * dx))
    ones_(x) = fill(Float64(x), Nx, Ny)
    tau, c_till, lam = PrescribedFieldSlidingLaw(G1, ones_(5e4)), RegularizedCoulombFieldSlidingLaw(G1, ones_(0.3)), ShaktiRegularizedCoulombSlidingLaw(G1, ones_(2.4e-24), 0.3)
    stag(; T = Float64) = StaggeredFriction(ones_(70 / yr), ones_(70 / yr))

    # (model, options, solve, name in the message, the field)
    cases = Any[]
    for M in (K, A), (name, get) in ("h (" => (m, s) -> s.h, "b (" => (m, s) -> s.b, "z_sl" => (m, s) -> s.z_sl, "kappa" => (m, s) -> m.kappa,
                                     "abs_v_b" => (m, s) -> m.abs_v_b, "A_visc" => (m, s) -> m.A_visc, "i_eb" => (m, s) -> m.i_eb,
                                     "G (" => (m, s) -> m.G, "q_T" => (m, s) -> m.q_T, "mdot_fixed" => (m, s) -> m.mdot_fixed)
        push!(cases, (M, (;), solve!, name, get))
        M === A && push!(cases, (M, (;), one_step!, name, get))
    end
    for M in (K, A)
        push!(cases, (M, (; sliding_law = tau), solve!, "tau_b", (m, s) -> m.sliding_law.tau_b))
        push!(cases, (M, (; sliding_law = c_till), solve!, "c_till", (m, s) -> m.sliding_law.c_till))
        push!(cases, (M, (; sliding_law = lam), solve!, "lambda", (m, s) -> m.sliding_law.lambda))
        push!(cases, (M, (; sliding_law = c_till), solve!, "state.N", (m, s) -> s.N))
    end
    push!(cases, (K, (; sliding_law = tau, friction_discretization = stag()), solve!, "ux", (m, s) -> m.friction_discretization.ux))
    push!(cases, (A, (; sliding_law = tau, routing_options = (; friction_discretization = stag())), solve!, "uy", (m, s) -> m.friction_discretization.uy))
    for (name, get) in ("cold" => m -> m.cold, "chi" => m -> m.chi, "D_s" => m -> m.D_s, "h_t" => m -> m.h_t, "k_t" => m -> m.k_t, "N_t" => m -> m.N_t)
        push!(cases, (A, (;), one_step!, name, (m, s) -> get(m)))
    end
    for (name, get) in ("h (" => s -> s.h, "b (" => s -> s.b, "z_sl" => s -> s.z_sl)
        push!(cases, (H, (;), solve!, name, (m, s) -> get(s)))
    end

    @testset "$name, $(nameof(M))" for (M, options, run_!, name, get) in cases
        grid, state, model = setup(M; deepcopy(options)...)
        update_steady_state!(model, grid, state)
        clean_s, clean_m = deepcopy(state), deepcopy(model)
        run_!(clean_m, grid, clean_s)
        before = deepcopy((state, M === H ? nothing : model.workspace, M === A ? model.routing.workspace.q : nothing))
        f = get(model, state); good = f[8, 6]
        for bad in (NaN, Inf)
            f[8, 6] = bad
            @test in_message(() -> run_!(model, grid, state), name, "[8, 6]", string(bad), "1 ")
        end
        f[8, 6] = good
        # nothing was changed by the refused solves: with the gap filled the run goes on as if there had been none
        @test all(isequal(getfield(state, n), getfield(before[1], n)) for n in fieldnames(HydroState))
        run_!(model, grid, state)
        @test all(isequal.(result(model, state), result(clean_m, clean_s)))
        @test all(isfinite, state.N)
    end

    @testset "outside the grounded ice" begin
        for M in (K, A)
            # the smoothing takes h, b and z_sl from the whole grid: one gap in the ocean stopped all the water
            for (name, get) in ("h (" => s -> s.h, "b (" => s -> s.b, "z_sl" => s -> s.z_sl), c in (CartesianIndex(Nx, 7), CartesianIndex(1, 1))
                grid, state, model = setup(M)
                get(state)[c] = NaN
                @test in_message(() -> solve!(model, grid, state), name, "[$(c[1]), $(c[2])]", "every cell")
            end
            # the other inputs are not read there
            grid, state, model = setup(M; sliding_law = deepcopy(tau)); solve!(model, grid, state)
            _, sg, mg = setup(M; sliding_law = deepcopy(tau))
            out = sg.mask .!= GROUNDED
            for f in (mg.kappa, mg.abs_v_b, mg.A_visc, mg.G, mg.q_T, mg.i_eb, mg.mdot_fixed, mg.sliding_law.tau_b); f[out] .= NaN; end
            solve!(mg, grid, sg)
            @test all(isequal.(result(mg, sg), result(model, state)))
            # unless the friction is averaged over the neighbours
            options = M === K ? (; friction_discretization = stag()) : (; routing_options = (; friction_discretization = stag()))
            grid, state, model = setup(M; sliding_law = deepcopy(tau), options...)
            model.abs_v_b[Nx, 7] = NaN
            @test in_message(() -> solve!(model, grid, state), "abs_v_b", "[$Nx, 7]")
            # N as well, if the sliding law depends on it (e.g. set to NaN off the ice for a plot)
            for (law, read) in ((c_till, true), (tau, false))
                grid, state, model = setup(M; sliding_law = deepcopy(law), options...); solve!(model, grid, state)
                N = copy(state.N); state.N[state.mask .!= GROUNDED] .= NaN
                if read
                    @test in_message(() -> solve!(model, grid, state), "state.N", "every cell")
                else
                    solve!(model, grid, state)
                    @test state.N ≈ N rtol = 1e-5
                end
            end
        end
        # height above buoyancy: every cell on its own
        grid, state, model = setup(H); solve!(model, grid, state)
        _, sg, mg = setup(H); sg.b[Nx, 7] = NaN; solve!(mg, grid, sg)
        @test sg.N[sg.mask .== GROUNDED] == state.N[state.mask .== GROUNDED]
    end

    @testset "till data" begin
        # not read on a hard bed (j <= 2), nor by a steady solve
        grid, state, model = setup(A); solve!(model, grid, state); sg, mg = deepcopy(state), deepcopy(model)
        for f in (mg.h_t, mg.k_t, mg.D_s, mg.N_t); f[:, 1:2] .= NaN; end
        dH = fill(-1 / yr, Nx, Ny); dHg = copy(dH); dHg[:, 1:2] .= NaN
        step!(model, grid, state, yr; dH_dt = dH); step!(mg, grid, sg, yr; dH_dt = dHg)
        @test all(isequal.(result(mg, sg), result(model, state)))
        dH[8, 6] = NaN
        @test in_message(() -> step!(model, grid, state, yr; dH_dt = dH), "dH_dt", "[8, 6]")
        # a till without thickness gave NaN in N_t, one without permeability a wrong exchange
        for (name, f) in (("h_t", model.h_t), ("k_t", model.k_t))
            good = f[8, 6]; f[8, 6] = 0
            @test in_message(() -> one_step!(model, grid, state), name, "[8, 6]", "positive")
            f[8, 6] = good
        end
        # a cold cell exchanges nothing: neither is read there
        cold = [i == 8 && j == 6 for i in 1:Nx, j in 1:Ny]
        _, sc, mc = setup(A; cold); solve!(mc, grid, sc); s0, m0 = deepcopy(sc), deepcopy(mc)
        mc.h_t[8, 6] = 0; mc.k_t[8, 6] = NaN; dH[8, 6] = NaN; dH0 = replace(dH, NaN => 0.0)
        step!(mc, grid, sc, yr; dH_dt = dH); step!(m0, grid, s0, yr; dH_dt = dH0)
        @test all(isequal.(result(mc, sc), result(m0, s0)))
        solve!(model, grid, state)
        @test all(isfinite, state.N)
        # a gap in the thermal mask is not a cold cell
        for cold in ([i == 8 && j == 6 ? NaN : 0.0 for i in 1:Nx, j in 1:Ny],)
            _, s2, m2 = setup(A; cold)
            @test in_message(() -> solve!(m2, grid, s2), "cold", "[8, 6]")
            set_aguamenti_inputs!(m2; cold = falses(Nx, Ny)); solve!(m2, grid, s2)
            @test all(iszero, m2.cold)
            set_aguamenti_inputs!(m2; cold = cold)
            @test in_message(() -> solve!(m2, grid, s2), "cold", "[8, 6]")
        end
    end

    @testset "N for a new sliding speed" begin
        for M in (K, A)
            grid, state, model = setup(M); solve!(model, grid, state)
            u = copy(model.abs_v_b); u[8, 6] = NaN; N = copy(state.N)
            @test in_message(() -> N_from_ub!(model, grid, state, u), "abs_v_b", "[8, 6]")
            @test state.N == N && all(isfinite, model.abs_v_b)            # the good speed is kept
            @test_throws DimensionMismatch N_from_ub!(model, grid, state, u[1:(end - 1), :])
            u[8, 6] = 100 / yr; u[Nx, 7] = NaN              # not read in the ocean
            N_from_ub!(model, grid, state, u)
            @test all(isfinite, state.N)
            for (name, f) in (("h (", state.h), ("A_visc", model.A_visc), ("kappa", model.kappa), (M === A ? (("D_s", model.D_s), ("N_t", model.N_t)) : ())...)
                good = f[8, 6]; f[8, 6] = NaN
                @test in_message(() -> N_from_ub!(model, grid, state, u), name, "[8, 6]")
                f[8, 6] = good
            end
            N = copy(state.N)
            N_from_ub!(model, grid, state, 100 / yr)             # one speed for all cells
            @test state.N == N
        end
    end

    @testset "a NaN kept from the last solve" begin
        # the flux of the last solve is the first guess for the melt by dissipation: a NaN in it stayed for good
        for (M, options) in ((K, (;)), (K, (; routing_scheme = Warner())), (K, (; routing_scheme = Warner(), sensible_heat = true)), (A, (;)), (A, (; routing_potential = HydraulicRouting(), max_iters = 200)),
                             (A, (; routing_options = (; dissipation_discretization = FaceDissipation()))))
            grid, state, model = setup(M; options...); solve!(model, grid, state)
            N = copy(state.N)
            M === K ? (model.q[8, 6] = NaN) : (model.q_in[8, 6] = NaN; model.N_route[8, 6] = NaN; model.N_wet[8, 6] = NaN)
            for f in (model.routing_tape.diss, model.routing_tape.Fx, model.routing_tape.Fy); isempty(f) || (f[8, 6] = NaN); end
            solve!(model, grid, state)
            @test all(isfinite, model.q)
            @test state.N ≈ N rtol = 1e-5
        end
        # a solve with NaN does not count as converged
        grid, state, model = setup(A; sliding_law = RegularizedCoulombSlidingLaw(c_till = NaN), lagged_friction = true)
        @test_logs (:warn, r"did not converge.*NaN") match_mode = :any solve!(model, grid, state)
        @test !model.info.converged
        for T in (Float32, Float64), k in 1:3
            g = ArrayHydroGrid(3, 1, (0.0, 3.0), (0.0, 1.0); T)
            v = reshape(T[1, 2, 3], 3, 1); w = copy(v); w[k] = NaN; mask = zeros(T, 3, 1)
            @test isequal((masked_max_abs(g, w, mask), masked_max_abs_diff(g, v, w, mask)), (T(NaN), T(NaN)))
            mask[k] = OCEAN
            @test masked_max_abs(g, w, mask) === (k == 3 ? T(2) : T(3)) && masked_max_abs_diff(g, v, w, mask) === T(0)
        end
    end

    @testset "ice at rest" begin
        # u / (u + |N|^n lambda) is 0/0 where u_b = 0 and N = 0, as in a new state
        for (M, options) in ((K, (;)), (A, (;)), (A, (; lagged_friction = true)))
            grid, state, model = setup(M; sliding_law = deepcopy(lam), options...)
            model.abs_v_b[1:3, :] .= 0
            solve!(model, grid, state)
            @test all(isfinite, state.N) && all(isfinite, model.q) && all(iszero, model.Q_b[1:3, :])
        end
        @test F.speed_ratio(0.0, 0.0) == 0 && F.speed_ratio(2.0, 3.0) == 2.0 / 5.0 && F.speed_ratio(0.0f0, 1.0f0) === 0.0f0
    end
end
