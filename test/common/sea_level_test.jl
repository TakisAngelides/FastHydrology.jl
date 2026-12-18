# Sea level z_sl: the flotation reference and the pressure of the OCEAN outlets, the same in every model.
# Raising the bed and the sea level together by d changes no physics (the potentials shift by a constant),
# so N must stay the same; raising the sea level alone must change N where the water meets the ocean.
using FastHydrology
using Test

@testset "Sea level z_sl" begin
    YR = 365.25 * 86400
    Nx, Ny = 12, 6
    grid = ArrayHydroGrid(Nx, Ny, (0.0, Nx * 5e3), (0.0, Ny * 5e3))
    L = Nx * grid.dx
    # Ice near flotation (15 m above it) on a bed rising towards an ocean row at i = Nx: the grounding-line
    # terms set N on much of the domain.
    b0 = [-300.0 + 200.0 * (i - 0.5) * grid.dx / L + 3.0 * sin(j) for i in 1:Nx, j in 1:Ny]
    h  = -b0 .* (1028.0 / 917.0) .+ 15.0
    mask = fill(GROUNDED, Nx, Ny); mask[end, :] .= OCEAN
    d = 37.5

    @testset "HydroState and classify_mask" begin
        s = HydroState(grid, HydroMask(mask), h, b0)
        @test s.z_sl == zeros(Nx, Ny)
        @test HydroState(grid, HydroMask(mask), h, b0; z_sl = d).z_sl == fill(d, Nx, Ny)
        zf = [0.1 * i * j for i in 1:Nx, j in 1:Ny]
        @test HydroState(grid, HydroMask(mask), h, b0; z_sl = zf).z_sl == zf
        @test_throws ArgumentError HydroState(grid, HydroMask(mask), h, b0; z_sl = zeros(Nx + 1, Ny))
        # 5 m of ice on a bed 10 m below 0: afloat at sea level 0, grounded at sea level -20; ice-free there: LAND
        hh, bb = [5.0 0.0], [-10.0 -10.0]
        @test classify_mask(hh, bb).codes == [OCEAN OCEAN]
        @test classify_mask(hh, bb; z_sl = -20.0).codes == [GROUNDED LAND]
        @test classify_mask(hh, bb; z_sl = [0.0 -20.0]).codes == [OCEAN LAND]
        @test classify_mask(h, b0 .+ d; z_sl = d).codes == classify_mask(h, b0).codes
    end

    kappa, u_b, A = zeros(Nx, Ny), fill(100.0 / YR, Nx, Ny), fill(2.4e-24, Nx, Ny)
    G, q_T = fill(0.1, Nx, Ny), zeros(Nx, Ny)
    builders = (
        "HAB"       => g -> HABHydroModel(g),
        "K24"       => g -> KazmierczakHydroModel(g, kappa, u_b, A, G, q_T; dissipation_verbose = false),
        "Aguamenti" => g -> AguamentiHydroModel(g, kappa, u_b, A, G, q_T),
    )
    function steady_N(build, b, z_sl)
        state = HydroState(grid, HydroMask(mask), h, b; z_sl)
        run!(SteadyStateSimulation(build(grid), grid, state))
        return copy(state.N)
    end
    for (name, build) in builders
        @testset "$name" begin
            N0 = steady_N(build, b0, 0.0)
            @test all(isfinite, N0)
            # an explicit zero field is the default, bit for bit
            @test steady_N(build, b0, zeros(Nx, Ny)) == N0
            # bed and sea level raised together: the same N
            @test isapprox(steady_N(build, b0 .+ d, d), N0; rtol = 1e-8, atol = 1e-3)
            # the sea level raised alone (ice now nearer flotation): N falls where it was set by the ocean
            Nr = steady_N(build, b0, 5.0)
            @test Nr != N0
            @test all(Nr .<= N0 .+ 1e-6 .* abs.(N0) .+ 1e-3)
        end
    end
end
