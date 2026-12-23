"""
Exercises `output.jl`/`checkpoint.jl`: periodic NetCDF output (including resume-after-trim) and
full-state checkpoint save/restore. Included at top level from `runtests.jl` (no naming collisions
with `FastHydrology`'s own exports, unlike `shakti_ext_test.jl`).

Follows the coupled-driver pattern this capability exists for (see e.g. Kryonomos.jl's MISMIP
scripts): a caller-owned loop calls `run!` on a `SteadyStateSimulation` each iteration and decides
itself when to call `write_output!`/`save_checkpoint`, since `SteadyStateSimulation` has no
internal loop of its own to hook a fixed interval into (see `AbstractOutputWriter`'s docstring).
"""

@testset "NetCDFOutputWriter: write, close, read back" begin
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
    model = KazmierczakHydroModel(grid, kappa, abs_v_b, A_visc, G, q_T; coupling_length_kamb86 = 0.0, dissipation_verbose = false)
    sim = SteadyStateSimulation(model, grid, state)

    mktempdir() do dir
        path = joinpath(dir, "out.nc")
        writer = NetCDFOutputWriter(path, grid, [:N, :W, :mdot])
        @test writer isa AbstractOutputWriter

        expected_N = Vector{Array{Float64, 2}}(undef, 3)
        for k in 1:3
            run!(sim)
            write_output!(writer, k, Float64(k), (N = state.N, W = state.W, mdot = model.mdot_fixed))
            expected_N[k] = copy(state.N)
        end
        close_output!(writer)

        NCDataset(path, "r") do ds
            @test Array(ds["step"]) == [1, 2, 3]
            @test Array(ds["time"]) == [1.0, 2.0, 3.0]
            @test size(ds["N"]) == (5, 5, 3)
            for k in 1:3
                @test ds["N"][:, :, k] == expected_N[k]
            end
        end
    end
end

@testset "NetCDFOutputWriter: overwrite keyword" begin
    grid = ArrayHydroGrid(5, 5, (0.0, 500.0), (0.0, 500.0))
    mktempdir() do dir
        path = joinpath(dir, "out.nc")
        writer = NetCDFOutputWriter(path, grid, [:N])
        close_output!(writer)

        @test_throws ErrorException NetCDFOutputWriter(path, grid, [:N]; overwrite = false)

        # overwrite = true (the default) should succeed and start a fresh (empty) file.
        writer2 = NetCDFOutputWriter(path, grid, [:N])
        close_output!(writer2)
        NCDataset(path, "r") do ds
            @test size(ds["step"], 1) == 0
        end
    end
end

@testset "NetCDFOutputWriter: resume_step trims a partial write past the checkpoint" begin
    # Mirrors the incident this capability was built for: a checkpoint saved at step 3, but the
    # output file already has slices up through step 5 written by the time the process was killed
    # -- resuming from the step-3 checkpoint must not leave duplicate/orphaned slices for steps
    # 4-5 once the caller's loop replays them.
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
    model = KazmierczakHydroModel(grid, kappa, abs_v_b, A_visc, G, q_T; coupling_length_kamb86 = 0.0, dissipation_verbose = false)
    sim = SteadyStateSimulation(model, grid, state)

    mktempdir() do dir
        path = joinpath(dir, "out.nc")
        writer = NetCDFOutputWriter(path, grid, [:N, :W])
        for k in 1:5
            run!(sim)
            write_output!(writer, k, Float64(k), (N = state.N, W = state.W))
        end
        close_output!(writer)

        # Resume as if only a step-3 checkpoint survived: steps 4-5 must be dropped before the
        # caller's loop re-does (and re-writes) them.
        writer2 = NetCDFOutputWriter(path, grid, [:N, :W]; resume_step = 3)
        for k in 4:6
            run!(sim)
            write_output!(writer2, k, Float64(k), (N = state.N, W = state.W))
        end
        close_output!(writer2)

        NCDataset(path, "r") do ds
            @test Array(ds["step"]) == [1, 2, 3, 4, 5, 6]
            @test Array(ds["time"]) == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        end
    end
end

@testset "NetCDFOutputWriter: resume_step with nothing to trim" begin
    # No slices past resume_step exist -- _trim_output_after! should be a no-op, not corrupt or
    # empty the file.
    grid = ArrayHydroGrid(5, 5, (0.0, 500.0), (0.0, 500.0))
    mktempdir() do dir
        path = joinpath(dir, "out.nc")
        writer = NetCDFOutputWriter(path, grid, [:N])
        for k in 1:3
            write_output!(writer, k, Float64(k), (N = zeros(5, 5) .+ k,))
        end
        close_output!(writer)

        writer2 = NetCDFOutputWriter(path, grid, [:N]; resume_step = 3)
        write_output!(writer2, 4, 4.0, (N = fill(4.0, 5, 5),))
        close_output!(writer2)

        NCDataset(path, "r") do ds
            @test Array(ds["step"]) == [1, 2, 3, 4]
        end
    end
end

@testset "NetCDFOutputWriter: missing field errors" begin
    grid = ArrayHydroGrid(5, 5, (0.0, 500.0), (0.0, 500.0))
    mktempdir() do dir
        path = joinpath(dir, "out.nc")
        writer = NetCDFOutputWriter(path, grid, [:N, :W])
        write_output!(writer, 1, 1.0, (N = zeros(5, 5), W = zeros(5, 5)))
        @test_throws ErrorException write_output!(writer, 2, 2.0, (N = ones(5, 5),))
        close_output!(writer)
        # neither does a field of the wrong shape (NetCDF would take a transposed one and scramble it)
        g2 = ArrayHydroGrid(4, 3, (0.0, 400.0), (0.0, 300.0))
        path2 = joinpath(dir, "shape.nc")
        w2 = NetCDFOutputWriter(path2, g2, [:N])
        write_output!(w2, 1, 1.0, (N = ones(4, 3),))
        write_output!(w2, 2, 2.0, (N = ones(4, 3, 1),))
        for bad in (ones(3, 4), ones(12), ones(4, 4), 1.0)
            @test_throws DimensionMismatch write_output!(w2, 3, 3.0, (N = bad,))
        end
        close_output!(w2)
        @test NCDataset(ds -> Array(ds["step"]), path2) == [1, 2]
        NCDataset(path) do ds   # all or nothing: the failed call added no slice
            @test Array(ds["step"]) == [1]
            @test Array(ds["time"]) == [1.0]
        end
    end
end

@testset "save_checkpoint/load_checkpoint!: round-trip on HydroState" begin
    grid = ArrayHydroGrid(5, 5, (0.0, 500.0), (0.0, 500.0))
    mask = fill(GROUNDED, 5, 5); mask[end, :] .= OCEAN
    h    = [500.0 - 5.0 * i for i in 1:5, j in 1:5]
    b    = [-100.0 - 2.0 * j for i in 1:5, j in 1:5]
    state = HydroState(grid, HydroMask(mask), h, b; z_sl = [0.1 * i - j for i in 1:5, j in 1:5])

    kappa   = zeros(5, 5)
    abs_v_b = fill(100.0 / (60^2 * 24 * 365.25), 5, 5)
    A_visc  = fill(1e-24, 5, 5)
    mdot    = fill(1e-6, 5, 5)
    G, q_T = mdot .* FastHydrology.KAZMIERCZAK_DEFAULT_L_W, zero(mdot)  # same melt, supplied as geothermal heat
    model = KazmierczakHydroModel(grid, kappa, abs_v_b, A_visc, G, q_T; coupling_length_kamb86 = 0.0, dissipation_verbose = false)
    run!(SteadyStateSimulation(model, grid, state))

    mktempdir() do dir
        path = joinpath(dir, "ckpt.nc")
        save_checkpoint(path, state, 42, 123.5)

        fresh = HydroState(grid, HydroMask(zeros(5, 5)), zeros(5, 5), zeros(5, 5))
        step, time = load_checkpoint!(fresh, path)

        @test step == 42
        @test time == 123.5
        @test fresh.mask == state.mask
        @test fresh.h    == state.h
        @test fresh.b    == state.b
        @test fresh.z_sl == state.z_sl != zeros(5, 5)
        @test fresh.N    == state.N
        @test fresh.W    == state.W

        # another grid is an error, not a broadcast
        small = ArrayHydroGrid(5, 1, (0.0, 500.0), (0.0, 100.0))
        one_row = HydroState(small, HydroMask(mask[:, 1:1]), h[:, 1:1], b[:, 1:1])
        path_row = joinpath(dir, "row.nc")
        save_checkpoint(path_row, one_row, 1, 1.0)
        @test_throws DimensionMismatch load_checkpoint!(fresh, path_row)
        @test fresh.h == state.h

        # a file from before the sea level (and perhaps the present mask codes): read, with a warning
        old = joinpath(dir, "old.nc")
        NCDataset(old, "c") do ds
            defDim(ds, "xc", 5); defDim(ds, "yc", 5)
            ds.attrib["step"] = 3; ds.attrib["time"] = 1.5
            for name in (:mask, :h, :b, :N, :W)
                defVar(ds, String(name), Float64, ("xc", "yc"))[:, :] = Array{Float64}(getfield(state, name))
            end
        end
        @test_logs (:warn, r"mask codes") load_checkpoint!(fresh, old)
        @test fresh.z_sl == state.z_sl
    end
end

@testset "save_checkpoint: atomic write leaves no partial .tmp file behind" begin
    grid = ArrayHydroGrid(5, 5, (0.0, 500.0), (0.0, 500.0))
    mask = fill(GROUNDED, 5, 5); mask[end, :] .= OCEAN
    h    = fill(500.0, 5, 5)
    b    = fill(-100.0, 5, 5)
    state = HydroState(grid, HydroMask(mask), h, b)

    mktempdir() do dir
        path = joinpath(dir, "ckpt.nc")
        save_checkpoint(path, state, 1, 1.0)
        @test isfile(path)
        @test !isfile(path * ".tmp")

        # Overwriting an existing checkpoint (as a periodic checkpoint_every call would) must also
        # leave no stray temp file and must fully replace the old content.
        state.N .= 999.0 # not a real HydroState field mutation path, just to change something checkable
        save_checkpoint(path, state, 2, 2.0)
        @test !isfile(path * ".tmp")

        fresh = HydroState(grid, HydroMask(zeros(5, 5)), zeros(5, 5), zeros(5, 5))
        step, time = load_checkpoint!(fresh, path)
        @test step == 2
        @test time == 2.0
    end
end

@testset "save_checkpoint/load_checkpoint! on ArrayHydroGrid (plain-array fields)" begin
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
    model = KazmierczakHydroModel(grid, kappa, abs_v_b, A_visc, G, q_T; coupling_length_kamb86 = 0.0, dissipation_verbose = false)
    run!(SteadyStateSimulation(model, grid, state))

    mktempdir() do dir
        path = joinpath(dir, "ckpt.nc")
        save_checkpoint(path, state, 7, 7.0)

        fresh = HydroState(grid, HydroMask(zeros(5, 5)), zeros(5, 5), zeros(5, 5))
        step, time = load_checkpoint!(fresh, path)

        @test step == 7
        @test time == 7.0
        @test fresh.N == state.N
        @test fresh.W == state.W
        @test fresh.mask == state.mask
    end
end

@testset "A checkpoint with `model` continues an Aguamenti run exactly" begin
    YR = 365.25 * 86400
    Nx, Ny = 18, 7
    # A margin with hard, mixed and soft bed, two cold cells, and an outlet on land that lies higher than the bed
    # upstream of it, so that the water there needs a pressure (`phi_land`). Upstream, soft cells the till keeps dry: under
    # freeze-on (`cooling` above the geothermal 0.1 W/m2), or with little water (`scale`), which the till then absorbs
    function setup(; T = Float64, scale = 1, cooling = 0.12, speed = 100, kwargs...)
        grid = ArrayHydroGrid(Nx, Ny, T.((0, 9e4)), T.((0, 3.5e4)); T = T)
        h = [600 + 1400 * sqrt(1 - (i - 0.5) / Nx) for i in 1:Nx, j in 1:Ny]
        b = [-100 - 200 * (i - 0.5) / Nx + 15 * sin(1.3j + 0.4i) for i in 1:Nx, j in 1:Ny]
        mask = fill(GROUNDED, Nx, Ny); mask[end, :] .= OCEAN; mask[end, 1:2] .= LAND
        b[end, 1:2] .= 400
        kappa = [j <= 2 ? 0.0 : j >= 6 ? 1.0 : 0.5 for i in 1:Nx, j in 1:Ny]
        supply = [500 * scale * (1 + 0.8 * sin(i + 2j)) / YR for i in 1:Nx, j in 1:Ny]
        supply[1:4, 3:7] .= 0
        q_T = [i <= 4 && j >= 3 ? cooling : 0.02 for i in 1:Nx, j in 1:Ny]
        model = AguamentiHydroModel(grid, T.(kappa), fill(T(speed / YR), Nx, Ny), fill(T(2.4e-24), Nx, Ny), fill(T(0.1), Nx, Ny), T.(q_T);
                                    i_eb = T.(supply), cold = [i in 8:9 && j == 4 for i in 1:Nx, j in 1:Ny], N_t0 = 3e5, kwargs...)
        return grid, HydroState(grid, HydroMask(T.(mask)), T.(h), T.(b)), model
    end
    steps!(model, grid, state, n) = for _ in 1:n; step!(model, grid, state, 0.2 * YR); end
    result(model, state) = copy.((state.N, state.W, model.N_t, model.chi, model.q, model.mdot_t, model.regime))
    dry_soft(model) = (model.dry .> 0) .& (model.kappa .> 0) .& (model.cold .== 0)
    absorbing(model) = dry_soft(model) .& (model.mdot_t .> 0)
    partly_wet(model) = (model.partial .> 0) .& (model.kappa .> 0)
    # what may follow in a driver: steps, or first N for the new speeds of a velocity solve
    after_steps(model, grid, state) = (steps!(model, grid, state, 3); result(model, state))
    # (N_from_ub! does not touch the flux and the till exchange, which are there again after a step)
    after_ub(model, grid, state) = (N_from_ub!(model, grid, state, 1.3f0 .* model.abs_v_b); copy.((state.N, state.W, model.regime)))
    after_ub_steps(model, grid, state) = (after_ub(model, grid, state); after_steps(model, grid, state))

    coulomb = RegularizedCoulombSlidingLaw(c_till = 0.5)
    mktempdir() do dir
        path = joinpath(dir, "ckpt.nc")
        for (kwargs, has) in ((;) => dry_soft, (; T = Float32, rtol = 1e-4) => dry_soft,
                              (; till_exchange = LaggedTillExchange(), scale = 0.01, cooling = 0.02) => absorbing,
                              (; till_exchange = LaggedTillExchange()) => dry_soft,
                              (; routing_potential = HydraulicRouting(), coupling_length_kamb86 = 0.0) => nothing,
                              (; routing_options = (; dissipation_discretization = FaceDissipation())) => dry_soft,
                              (; sliding_law = coulomb) => nothing,
                              (; sliding_law = coulomb, speed = 1, scale = 0.2) => partly_wet)
            grid, state, model = setup(; kwargs...)
            has === partly_wet && update_steady_state!(model, grid, state)      # else the till releases water for years
            steps!(model, grid, state, 10)
            save_checkpoint(path, state, 10, 2.0; model)
            @test !all(model.N_t .== model.N_t[1])                   # the till has moved from its start value
            has === nothing || @test any(has(model))
            for continued in (after_steps, after_ub, after_ub_steps)
                _, restarted, model2 = setup(; kwargs...)
                restarted.h .= 0; restarted.N .= 0
                @test load_checkpoint!(restarted, path; model = model2) == (10, 2.0)
                expected = continued(deepcopy(model), grid, deepcopy(state))
                @test continued(model2, grid, restarted) == expected
            end
        end

        # Cells that become grounded right after the restart start as in the run that went on
        grid, state, model = setup(); full = copy(state.mask)
        state.mask[15:17, :] .= OCEAN; steps!(model, grid, state, 3)
        save_checkpoint(path, state, 3, 0.6; model)
        _, restarted, model2 = setup()
        load_checkpoint!(restarted, path; model = model2)
        for (m, s) in ((model, state), (model2, restarted)); s.mask .= full; steps!(m, grid, s, 1); end
        @test sum(model2.newly_grounded) == 21
        @test result(model2, restarted) == result(model, state)

        # Forgetting the model on one side does not pass in silence. (On both sides it cannot be noticed.)
        grid, state, model = setup(); steps!(model, grid, state, 10)
        @test any(model.chi .> 0)
        save_checkpoint(path, state, 10, 2.0; model)
        steps!(model, grid, state, 1)
        _, restarted, model2 = setup()
        @test_logs (:warn, r"not restored: pass that model") load_checkpoint!(restarted, path)
        steps!(model2, grid, restarted, 1)
        @test maximum(abs, restarted.N .- state.N) > 0.1 * maximum(state.N)
        save_checkpoint(path, state, 11, 2.2)
        h0 = copy(restarted.h .= 1)
        @test_throws ArgumentError load_checkpoint!(restarted, path; model = model2)
        @test restarted.h == h0                                  # nothing is restored in part
        # A model without memory adds nothing, and Shakti has its own checkpoints
        @test_logs load_checkpoint!(restarted, path; model = model.routing)
        save_checkpoint(path, state, 11, 2.2; model = model.routing)
        @test NCDataset(ds -> !any(haskey(ds, n) for n in ("N_t", "chi", "q_in")), path)
        @test_throws ArgumentError save_checkpoint(path, state, 11, 2.2; model = ShaktiHydroModel(nothing))
    end
end

@testset "NetCDFOutputWriter on ArrayHydroGrid (plain-array fields)" begin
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
    model = KazmierczakHydroModel(grid, kappa, abs_v_b, A_visc, G, q_T; coupling_length_kamb86 = 0.0, dissipation_verbose = false)
    run!(SteadyStateSimulation(model, grid, state))

    mktempdir() do dir
        path = joinpath(dir, "out.nc")
        writer = NetCDFOutputWriter(path, grid, [:N, :W])
        write_output!(writer, 1, 1.0, (N = state.N, W = state.W))
        close_output!(writer)

        NCDataset(path, "r") do ds
            @test ds["N"][:, :, 1] == state.N
            @test ds["W"][:, :, 1] == state.W
        end
    end
end
