    @testset "load_Kazmierczak bed rheology options" begin
        # Regression test: the :soft branch used to call one(T, Nx, Ny) instead of
        # ones(T, Nx, Ny), which threw a MethodError.
        mktempdir() do dir
            path = joinpath(dir, "synthetic_kazmierczak.mat")
            Nx, Ny = 5, 5
            matwrite(path, Dict(
                "H"     => fill(500.0, Nx, Ny),
                "MASKo" => ones(Nx, Ny),
                "B"     => fill(-100.0, Nx, Ny),
                "ub"    => fill(100.0, Nx, Ny),
                "A"     => fill(1e-24, Nx, Ny),
                "Bmelt" => fill(0.1, Nx, Ny),
                "G"     => fill(0.1, Nx, Ny),
                # three levels, bed at zeta = 1: q_T = 2.1 * (-2 - (-10)) / (500 * 0.5)
                "zeta"  => [0.0 0.5 1.0],
                "tmp"   => cat(fill(-20.0, Nx, Ny), fill(-10.0, Nx, Ny), fill(-2.0, Nx, Ny); dims = 3),
                "taudxy" => fill(5e4, Nx, Ny),
                "x"     => collect(0.0:1.0:(Ny - 1)),
                "y"     => collect(0.0:1.0:(Nx - 1)),
            ))

            for bed_rheology in (:hard, :soft, :mixed, :mixed_smooth)
                Nx_out, Ny_out, xlims, ylims, mask, h, b, abs_v_b, A_visc, G, q_T, tau_b, κ =
                    load_Kazmierczak(path; bed_rheology = bed_rheology)
                @test Nx_out == Nx
                @test Ny_out == Ny
                @test all(isfinite, κ)
                if bed_rheology == :hard
                    @test all(==(0.0), κ)
                elseif bed_rheology == :soft
                    @test all(==(1.0), κ)
                end

                # Regression test: `ub` is stored per-year (like `Bmelt`), so `abs_v_b` must come
                # back converted to m/s -- previously it was passed through raw.
                @test all(≈(perYear2perSecond(100.0)), abs_v_b)

                # Regression test: `A` is also stored per-year (confirmed against KORI-ULB's own
                # SchoofWaterFarField.m, which divides A by secperyear alongside ub), so A_visc must
                # come back converted to Pa^-n s^-1 -- previously it was passed through raw.
                @test all(≈(perYear2perSecond(1e-24)), A_visc)

                # Terms of the melt rate: q_T from the basal temperature gradient, tau_b = taudxy
                @test all(≈(0.1), G)
                @test all(≈(2.1 * 8.0 / 250.0), q_T)
                @test all(≈(5e4), tau_b)
            end

            # KORI-ULB's own melt rate, for comparison only: per year, in metres of ice
            @test all(≈(perYear2perSecond(0.1) * 917), load_Kazmierczak_melt(path))
        end
    end

    @testset "load_yelmox bed rheology options" begin
        mktempdir() do dir
            path = joinpath(dir, "synthetic_yelmox.nc")
            Nx, Ny = 5, 5

            NCDataset(path, "c") do ds
                defDim(ds, "xc", Nx)
                defDim(ds, "yc", Ny)
                defDim(ds, "layer", 1)

                defVar(ds, "xc", collect(0.0:1.0:(Nx - 1)), ("xc",))
                defVar(ds, "yc", collect(0.0:1.0:(Ny - 1)), ("yc",))
                defVar(ds, "f_ice", ones(Nx, Ny), ("xc", "yc"))
                defVar(ds, "f_grnd", ones(Nx, Ny), ("xc", "yc"))
                defVar(ds, "H_ice", fill(500.0, Nx, Ny), ("xc", "yc"))
                defVar(ds, "z_bed", fill(-100.0, Nx, Ny), ("xc", "yc"))
                defVar(ds, "ux_b", fill(50.0, Nx, Ny), ("xc", "yc"))
                defVar(ds, "uy_b", fill(50.0, Nx, Ny), ("xc", "yc"))
                defVar(ds, "ATT", fill(1e-24, Nx, Ny, 1), ("xc", "yc", "layer"))
                defVar(ds, "bmb", fill(0.1, Nx, Ny), ("xc", "yc"))
                defVar(ds, "Q_geo", fill(70.0, Nx, Ny), ("xc", "yc"))
                defVar(ds, "Q_rock", fill(60.0, Nx, Ny), ("xc", "yc"))    # what Yelmo's own basal melt uses
                defVar(ds, "Q_ice_b", fill(50.0, Nx, Ny), ("xc", "yc"))   # mW m^-2, as Yelmo writes it
                defVar(ds, "taub", fill(2e4, Nx, Ny), ("xc", "yc"))
            end

            for bed_rheology in (:hard, :soft, :mixed, :mixed_smooth)
                Nx_out, Ny_out, xlims, ylims, mask, h, b, abs_v_b, A_visc, G, q_T, tau_b, κ =
                    load_yelmox(path; bed_rheology = bed_rheology)
                @test Nx_out == Nx
                @test Ny_out == Ny
                @test all(isfinite, κ)
                if bed_rheology == :hard
                    @test all(==(0.0), κ)
                elseif bed_rheology == :soft
                    @test all(==(1.0), κ)
                end

                # Regression test: xc/yc carry a "units" = "km" attribute in real yelmox restart
                # files, so xlims/ylims must come back converted to meters (dx/dy here is 1.0 in the
                # synthetic file's raw units, so it must come back as 1000.0 m, not left at O(1) --
                # a scale of "tens" or less would mean the km -> m conversion was skipped).
                dx_implied = (xlims[2] - xlims[1]) / Nx
                dy_implied = (ylims[2] - ylims[1]) / Ny
                @test dx_implied ≈ 1000.0
                @test dy_implied ≈ 1000.0

                # Regression test: ux_b/uy_b carry a "units" = "m/yr" attribute in real yelmox
                # restart files, so abs_v_b = sqrt(ux_b^2 + uy_b^2) must come back converted to m/s.
                @test all(≈(perYear2perSecond(sqrt(50.0^2 + 50.0^2))), abs_v_b)

                # Regression test: ATT (Glen's law rate factor) is documented in [1/yr / Pa^3] by
                # Yelmo.jl's own rate_factor.jl constants, so A_visc must come back converted to
                # Pa^-n s^-1.
                @test all(≈(perYear2perSecond(1e-24)), A_visc)

                # Terms of the melt rate. Regression test: Q_rock and Q_ice_b are both in mW m^-2 in
                # Yelmo, so both come back in W/m^2 (Q_ice_b used to be passed through raw).
                @test all(≈(0.06), G)
                @test all(≈(0.05), q_T)
                @test all(≈(2e4), tau_b)
            end
        end
    end

    # Fields that depend on i and j on a grid with Nx != Ny, every mask case, several levels: a transposed field, a
    # swapped mask code or the wrong level fails here.
    @testset "Loaders: orientation, mask, levels, sea level" begin
        Nx, Ny = 6, 4
        F(a) = [a * (10.0i + j) for i in 1:Nx, j in 1:Ny]
        mktempdir() do dir
            path = joinpath(dir, "yelmo.nc")
            H, zb, zs = F(10.0), F(-1.0), fill(-25.0, Nx, Ny)
            H[1, :] .= 0                                              # no ice: bed -11 .. -14, above the sea level of -25
            H[2, 1] = 0; zs[2, 1] = 0.0                               # no ice, bed below the sea level
            f_ice, f_grnd = Float64.(H .> 0), ones(Nx, Ny); f_grnd[3, 2] = 0      # (3, 2) floats
            ux, uy = F(1.0), F(2.0)
            ATT = cat(F(1e-18), F(5e-18), F(9e-18); dims = 3)
            Q_geo = F(1.0); Q_geo[5, 3] = -9999.0; Q_geo[1, 1] = -9999.0          # one of the two is grounded
            # Yelmo's bedrock column turns a missing Q_geo into any large negative number; -500 is only caught through Q_geo
            Q_rock = F(2.0); Q_rock[5, 3] = -500.0; Q_rock[1, 1] = -10230.0
            function write_file(path; extra = true)
                NCDataset(path, "c") do ds
                    defDim(ds, "xc", Nx); defDim(ds, "yc", Ny); defDim(ds, "zeta", 3)
                    defVar(ds, "xc", collect(0.0:2.0:2(Nx - 1)), ("xc",)); defVar(ds, "yc", collect(5.0:3.0:(5.0 + 3(Ny - 1))), ("yc",))
                    for (name, field) in (("f_ice", f_ice), ("f_grnd", f_grnd), ("H_ice", H), ("z_bed", zb), ("ux_b", ux), ("uy_b", uy),
                                          ("Q_geo", Q_geo), ("Q_ice_b", F(3.0)), ("taub", F(100.0)))
                        defVar(ds, name, field, ("xc", "yc"))
                    end
                    defVar(ds, "ATT", ATT, ("xc", "yc", "zeta"))
                    if extra
                        defVar(ds, "Q_rock", Q_rock, ("xc", "yc"))
                        defVar(ds, "zeta", [0.0, 0.3, 1.0], ("zeta",)); defVar(ds, "uxy_b", F(7.0), ("xc", "yc")); defVar(ds, "z_sl", zs, ("xc", "yc"))
                    end
                end
            end
            write_file(path)
            nx, ny, xlims, ylims, mask, h, b, v, A, G, q_T, tau_b, κ, z_sl =
                @test_logs (:warn, r"no geothermal heat flux .* in 1 grounded") load_yelmox(path; G_missing = 0.05)
            @test (nx, ny) == (Nx, Ny) && all(xlims .≈ (-1e3, 11e3)) && all(ylims .≈ (3.5e3, 15.5e3))
            @test h == H && b == zb && z_sl == zs
            @test tau_b == F(100.0) && q_T ≈ F(0.003)
            @test v ≈ perYear2perSecond.(F(7.0))                      # the cell-centred speed of the file
            @test A ≈ perYear2perSecond.(F(1e-18))                    # the level at the bed, not a mean over the levels
            @test G[5, 3] == 0.05 && G[1, 1] == 0.05 && G[4, 2] ≈ 0.084 # the heat leaving the bedrock, Q_rock
            G_geo = (@test_logs (:warn, r"in 1 grounded") load_yelmox(path; G_source = :geo, G_missing = 0.05))[10]
            @test G_geo[5, 3] == 0.05 && G_geo[4, 2] ≈ 0.042
            @test_throws ArgumentError load_yelmox(path; G_source = :Q_rock)
            codes = fill(GROUNDED, Nx, Ny); codes[1, :] .= LAND; codes[2, 1] = OCEAN; codes[3, 2] = OCEAN
            @test mask.codes == codes
            # by default a missing heat flux is NaN, and the solve stops there
            G_nan = (@test_logs (:warn,) load_yelmox(path))[10]
            @test isnan(G_nan[5, 3]) && count(isnan, G_nan) == 2
            grid = ArrayHydroGrid(Nx, Ny, xlims, ylims)
            model = KazmierczakHydroModel(grid, κ, v, A, G_nan, q_T; coupling_length_kamb86 = 0.0, dissipation_verbose = false)
            @test_throws r"G .* is NaN in 1 grounded cell" update_steady_state!(model, grid, HydroState(grid, mask, h, b; z_sl))

            # without Q_rock, uxy_b, z_sl and zeta: Q_geo, speed from the faces, sea level 0, first level
            old = joinpath(dir, "old.nc")
            write_file(old; extra = false)
            t = @test_logs (:warn, r"has no Q_rock") (:warn, r"in 1 grounded") load_yelmox(old; G_missing = 0.05)
            @test t[10] == G_geo
            @test t[14] == zeros(Nx, Ny) && t[9] ≈ A
            @test t[8][3, 3] ≈ perYear2perSecond(hypot((ux[2, 3] + ux[3, 3]) / 2, (uy[3, 2] + uy[3, 3]) / 2))
            @test t[8][1, 1] ≈ perYear2perSecond(hypot(ux[1, 1], uy[1, 1]))

            # Kori-ULB: x and y are swapped in the file
            mat = joinpath(dir, "kori.mat")
            K = fill(1.0, Nx, Ny); K[1, 1] = -1; K[2, 2] = 0; K[3, 3] = 3; K[4, 4] = 0
            B, HK = F(-1.0), F(10.0); B[4, 4] = 5.0; HK[4, 4] = 0.0
            matwrite(mat, Dict("H" => HK, "MASKo" => K, "B" => B, "ub" => F(1.0), "A" => F(1e-17), "Bmelt" => F(0.1), "G" => F(0.01),
                "zeta" => [0.0 1.0], "tmp" => cat(F(-1.0), F(-0.5); dims = 3), "taudxy" => F(50.0), "par" => Dict("rho" => 910.0),
                "x" => collect(0.0:3.0:3(Ny - 1)), "y" => collect(0.0:2.0:2(Nx - 1))))
            nx, ny, xlims, ylims, mask, h, b, v, A, G, q_T, tau_b, κ = load_Kazmierczak(mat)
            @test (nx, ny) == (Nx, Ny) && all(xlims .≈ (-1e3, 11e3)) && all(ylims .≈ (-1.5e3, 10.5e3))
            @test h == HK && b == B && G == F(0.01) && tau_b == F(50.0)
            @test v ≈ perYear2perSecond.(F(1.0)) && A ≈ perYear2perSecond.(F(1e-17))
            codes = fill(GROUNDED, Nx, Ny); codes[1, 1] = OTHER_BASIN; codes[2, 2] = OCEAN; codes[3, 3] = OCEAN; codes[4, 4] = LAND
            @test mask.codes == codes
            @test load_Kazmierczak_melt(mat) ≈ perYear2perSecond.(F(0.1)) .* 910     # the file's own ice density
        end
        @test all(compute_lims([0.0, 1.0, 2.0], [6.0, 4.0, 2.0]) .== ((-0.5, 2.5), (1.0, 7.0)))   # descending y
    end
