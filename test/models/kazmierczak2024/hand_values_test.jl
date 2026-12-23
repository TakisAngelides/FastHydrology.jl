# K24 and HAB against values computed here from the equations of the papers, not from the package's own functions: a
# wrong factor or exponent in the closure fails these tests.
using FastHydrology
using Test

const YR_HAND = 365.25 * 86400

@testset "K24 against its equations" begin
    Nx, Ny, dx = 30, 21, 5e3
    grid = ArrayHydroGrid(Nx, Ny, (0.0, Nx * dx), (0.0, Ny * dx))
    # a plane bed and ice that thins to 60 m above flotation at an ocean row: the erf factor matters near it
    b = [-100.0 - 15.0 * i for i in 1:Nx, j in 1:Ny]
    h = [-b[i, j] * 1028 / 917 + 60.0 * (Nx + 1 - i) for i in 1:Nx, j in 1:Ny]
    mask = fill(GROUNDED, Nx, Ny); mask[end, :] .= OCEAN
    kappa = [(j - 1) / (Ny - 1) for i in 1:Nx, j in 1:Ny]                  # hard, mixed and soft
    u_b, A, L_w = 100.0 / YR_HAND, 2.4e-24, 3.35e5
    fields = (kappa, fill(u_b, Nx, Ny), fill(A, Nx, Ny), fill(0.2, Nx, Ny), zeros(Nx, Ny))
    function solve(; kw...)
        m = KazmierczakHydroModel(grid, fields...; L_w, coupling_length_kamb86 = 0.0, dissipation_verbose = false, kw...)
        s = HydroState(grid, HydroMask(mask), h, b)
        run!(SteadyStateSimulation(m, grid, s))
        return m, s
    end
    rho_i, rho_w, rho_sw, g, n, l_c, h_b, F_till, H_0, Q_c, f = 917.0, 1000.0, 1028.0, 9.81, 3.0, 1e4, 0.1, 1.1, 0.1, 1.0, 0.1
    # K of a semicircular channel of radius r: f/8 rho_w U^2 (pi + 2) r = Psi S, S = pi r^2/2, Q = U S = K S^(5/4) Psi^(1/2)
    K = let r = 1.7, Psi = 80.0
        S = pi * r^2 / 2
        sqrt(8 * Psi * S / (f * rho_w * (pi + 2) * r)) * S / (S^(5 / 4) * Psi^(1 / 2))
    end
    inner = [CartesianIndex(i, j) for i in 2:Nx-2, j in 2:Ny-1]
    (m, s) = solve()
    @test m.K ≈ K rtol = 1e-12
    erf_terms = Float64[]
    for c in inner
        q, Psi = m.q[c], m.abs_grad_phi0[c]
        Q = q * l_c
        S = (Q / (K * Psi^(1 / 2)))^(4 / 5)                                            # Eq. (4)
        H = (1 - kappa[c]) * sqrt(S) + kappa[c] * (H_0 + (sqrt(S) / F_till - H_0) * exp(-Q / Q_c))   # Eq. (9)
        opening = u_b * h_b + Q * Psi / (rho_i * L_w)                                  # Eq. (5b)
        N_inf = (opening * (H / S)^2 / (2 * n^(-n) * A))^(1 / n)
        P_o = rho_i * g * h[c]
        phi0 = P_o + rho_sw * g * b[c]                                                 # relative to flotation
        @test 0 < N_inf < P_o                                                          # no cap hides an error
        x = sqrt(pi) / 2 * phi0 / N_inf
        push!(erf_terms, x)
        @test s.N[c] ≈ FastHydrology.erf(x) * N_inf rtol = 1e-10                       # Eq. (7)
        # the dissipated heat, and its share in the water source
        @test m.mdot_total[c] ≈ (0.2 + m.Q_diss[c]) / L_w rtol = 1e-10
    end
    @test minimum(erf_terms) < 1                                                       # erf far from saturated somewhere
    @test FastHydrology.erf(0.5) ≈ 0.5204998778130465 rtol = 1e-14
    # Water balance: everything that melts leaves through the ocean row
    out = sum(m.psi_out[end-1, :])
    @test out ≈ sum(m.mdot_total[mask .== GROUNDED]) * dx^2 / rho_w rtol = 1e-10
    # cell-centred dissipation: |q grad(phi0)|
    (mc, _) = solve(; dissipation_discretization = CellCentredDissipation())
    @test all(isapprox(mc.Q_diss[c], mc.q[c] * mc.abs_grad_phi0[c]; rtol = 1e-9) for c in inner)

    @testset "water thickness closures" begin
        G = LocalGradient()
        (ml, sl) = solve(; water_thickness_algorithm = LaminarThickness(gradient_convention = G))
        (md, sd) = solve(; water_thickness_algorithm = DarcyWeisbachThickness(gradient_convention = G))
        (ma, sa) = solve(; water_thickness_algorithm = ArealConduitThickness())
        for c in inner
            # laminar film: q = W^3 Psi / (12 eta), eta = 1.8e-3 Pa s (it used to be divided by the seconds per year)
            @test sl.W[c] ≈ (12 * 1.8e-3 * ml.q[c] / ml.abs_grad_phi0_s[c])^(1 / 3) rtol = 1e-9
            # wide slot: f/8 rho_w U^2 2 = Psi W, q = U W
            @test sd.W[c] ≈ (f * rho_w * md.q[c]^2 / (4 * md.abs_grad_phi0[c]))^(1 / 3) rtol = 1e-9
            @test sa.W[c] ≈ (ma.q[c] * l_c / (K * ma.abs_grad_phi0[c]^(1 / 2)))^(4 / 5) / l_c rtol = 1e-9
        end
        @test 1e-3 < sl.W[10, 10] < 2e-2                                               # millimetres, not microns
    end
end

@testset "HAB against its equation" begin
    Nx, Ny = 6, 4
    grid = ArrayHydroGrid(Nx, Ny, (0.0, 6e3), (0.0, 4e3))
    b = [-600.0 + 200.0 * i for i in 1:Nx, j in 1:Ny]                      # crosses sea level at i = 3
    h = fill(900.0, Nx, Ny)
    mask = fill(GROUNDED, Nx, Ny); mask[1, :] .= OCEAN; mask[2, 1] = OTHER_BASIN; mask[6, 1] = LAND
    N_of(; z_sl = 0.0, kw...) = (s = HydroState(grid, HydroMask(mask), h, b; z_sl); run!(SteadyStateSimulation(HABHydroModel(grid; kw...), grid, s)); s.N)
    expected(bc; rho_i = 917.0, rho_sw = 1027.0, P_w = 0.96, z_sl = 0.0) =
        max(rho_i * 9.81 * 900 - (bc < z_sl ? P_w * rho_sw * 9.81 * (z_sl - bc) : 0.0), 0.0)          # Eq. (3) of K22
    other = [c for c in CartesianIndices(mask) if mask[c] in (GROUNDED, OTHER_BASIN)]
    @test all(N_of()[c] ≈ expected(b[c]) for c in other)                    # grounded ice of another basin included
    @test all(N_of(; z_sl = 50.0)[c] ≈ expected(b[c]; z_sl = 50.0) for c in other)
    # floating ice: P_w of the overburden
    @test all(N_of()[1, j] ≈ (1 - 0.96) * 917 * 9.81 * 900 for j in 1:Ny)
    # the host's densities, and P_w = 1: N = 0 at flotation
    own = (; rho_i = 910.0, rho_sw = 1028.0, P_w = 1.0)
    @test all(N_of(; own...)[c] ≈ expected(b[c]; own...) for c in other)
    s = HydroState(grid, HydroMask(mask), -b .* 1028 ./ 910 .* (b .< 0), b)
    run!(SteadyStateSimulation(HABHydroModel(grid; own...), grid, s))
    @test all(abs(s.N[c]) < 1e-6 for c in other)
    @test HABHydroModel(ArrayHydroGrid(3, 3, (0f0, 3f3), (0f0, 3f3); T = Float32); rho_i = 910.0).rho_i isa Float32
end

@testset "A (q, N) loop that does not converge warns" begin
    # soft bed at a flux near Q_c, much friction: more water, lower N, less friction, less water
    Nx, Ny, dx = 20, 5, 5e3
    grid = ArrayHydroGrid(Nx, Ny, (0.0, Nx * dx), (0.0, Ny * dx))
    b = zeros(Nx, Ny); h = [2000.0 - 60.0 * i for i in 1:Nx, j in 1:Ny]
    mask = fill(GROUNDED, Nx, Ny); mask[end, :] .= LAND
    e = ones(Nx, Ny)
    model(iters) = KazmierczakHydroModel(grid, e, 500.0 / YR_HAND * e, 2.4e-24 * e, 0.05 * e, 0 * e; coupling_length_kamb86 = 0.0,
        dissipation_verbose = false, qN_verbose = false, sliding_law = RegularizedCoulombSlidingLaw(c_till = 0.4), max_qN_iters = iters)
    state() = HydroState(grid, HydroMask(mask), h, b)
    @test_logs (:warn, r"did not converge in 2 sweeps") update_steady_state!(model(2), grid, state())
    # with a law independent of N there is no such loop
    m = KazmierczakHydroModel(grid, e, 500.0 / YR_HAND * e, 2.4e-24 * e, 0.05 * e, 0 * e; coupling_length_kamb86 = 0.0, dissipation_verbose = false)
    @test_logs update_steady_state!(m, grid, state())
end

@testset "Tarboton routing beside closed cells loses no water" begin
    # A steep slope to the south-east corner into closed cells; the only open way out is a gentle one to the west.
    Nx, Ny, dx = 24, 24, 1e3
    grid = ArrayHydroGrid(Nx, Ny, (0.0, Nx * dx), (0.0, Ny * dx))
    b = [400.0 * exp(-((i - 14)^2 + (j - 12)^2) / 60) + 30 * sin(1.3i) * cos(0.9j) for i in 1:Nx, j in 1:Ny]
    h = fill(1000.0, Nx, Ny)
    mask = fill(GROUNDED, Nx, Ny); mask[1, :] .= LAND; mask[18:end, 1:9] .= OTHER_BASIN; mask[10:12, 18:end] .= OTHER_BASIN
    b[mask .== OTHER_BASIN] .-= 300                                         # attractive, but closed
    e = ones(Nx, Ny)
    for scheme in (Tarboton(), Warner(), Quinn())
        m = KazmierczakHydroModel(grid, 0 * e, 1e-6 * e, 2.4e-24 * e, 0.1 * e, 0 * e; coupling_length_kamb86 = 0.0,
                                  dissipation_melt = false, routing_scheme = scheme)
        s = HydroState(grid, HydroMask(mask), h, b)
        update_steady_state!(m, grid, s)
        W = FastHydrology.compute_routing_weights!(m, grid, s); W = m.routing_tape.w8
        g = findall(==(GROUNDED), s.mask)
        @test all(sum(W[:, c]) ≈ 1 for c in g)                              # no cell keeps its water
        leaves = sum(m.psi_out[c] * W[d, c] for c in g for d in axes(W, 1)
                     if (o = FastHydrology.ROUTE_OFFSETS[d]; n = c + CartesianIndex(o); checkbounds(Bool, mask, n) && mask[n] == LAND))
        @test leaves ≈ sum(m.mdot_total[g]) * dx^2 / m.rho_w rtol = 1e-10
    end
end
