"""
$(TYPEDSIGNATURES)

Compute the bed hardness field `κ` (0: hard, 1: soft) from the bed elevation `b` according to
`bed_rheology` (`:hard`, `:soft`, `:mixed`, or `:mixed_smooth`).
"""
function initialize_κ(Nx, Ny, b; bed_rheology)

    T = eltype(b)

    if bed_rheology == :hard
        κ = zeros(T, Nx, Ny)
    elseif bed_rheology == :soft
        κ = ones(T, Nx, Ny)
    elseif bed_rheology == :mixed
        κ = zeros(T, Nx, Ny)
        κ[b .< -1000] .= T(1.0)
    elseif bed_rheology == :mixed_smooth
        κ = zeros(T, Nx, Ny)
        for j in 1:Ny
            for i in 1:Nx
                if b[i, j] <= -1500
                    κ[i, j] = 1
                elseif b[i, j] <= -500
                    κ[i, j] = (b[i, j] - (-500))/(-1500 - (-500))
                end
            end
        end
    else
        error("initialize_κ: unrecognized bed_rheology = $(repr(bed_rheology)) (expected :hard, :soft, :mixed, or :mixed_smooth)")
    end

    return κ

end


"""
$(TYPEDSIGNATURES)

Load a `.mat` file from the Kazmierczak et al. (2024) Thwaites hydrology output
and return the processed fields needed for the simulation.

# Arguments
- `path::String`: path to the `.mat` file.
- `bed_rheology`: bed hardness rule used to compute `κ` (`:hard`, `:soft`, `:mixed`, or `:mixed_smooth`; default `:hard`).

# Returns
- `Nx, Ny`: grid dimensions.
- `xlims, ylims`: grid extent in meters (cell-centered, with half-cell padding to extend to grid edge faces).
- `mask`: the [`HydroMask`](@ref) from KORI-ULB's `MASKo`: the basin's grounded ice (1) is `GROUNDED`, the ice
  outside the basin (-1) `OTHER_BASIN`, and its other codes (0 and 3, floating ice and ocean, including a
  few grounding-line cells above flotation) `OCEAN`, or `LAND` where there is no ice on a bed at or above
  sea level.
- `h`: ice thickness (m).
- `b`: bed elevation (m).
- `abs_v_b`: basal velocity magnitude (m/s).
- `A_visc`: viscocity parameter in Glen's flow law.
- `G`: geothermal heat flux into the bed (W m⁻²).
- `q_T`: conductive heat flux from the bed into the ice (W m⁻²), from the source model's basal ice
  temperature gradient, `k_ice*(T_base - T_above)/dz` between its two lowest vertical levels.
- `tau_b`: basal shear stress magnitude for the frictional heat (Pa), KORI-ULB's own `taudxy`: its
  basal heat balance uses `G + taudxy*ub` (Enthalpy3d.m), so `PrescribedFieldSlidingLaw(tau_b)` with the
  default `CellCentredFriction` reproduces its frictional heat `tau_b*abs_v_b`.
- `κ`: bed hardness (0: hard, 1: soft).

The melt rate is built from these terms by `KazmierczakHydroModel`; the source model's own melt rate is
available separately from [`load_Kazmierczak_melt`](@ref) for comparison only.

`k_ice` is the thermal conductivity of ice used for `q_T` [W m⁻¹ K⁻¹] (default 2.1).
"""
function load_Kazmierczak(path::String; bed_rheology = :hard, k_ice = 2.1)
    
    data = matread(path)
    Nx, Ny = size(data["H"])
    h = data["H"]
    b = data["B"]
    mask = HydroMask(map((m, hc, bc) -> m == 1 ? GROUNDED : m == -1 ? OTHER_BASIN : (hc <= 0 && bc >= 0) ? LAND : OCEAN,
                         data["MASKo"], h, b))
    # `ub` is stored in per-year units, like `Bmelt` below -- the file's own `par["secperyear"]`
    # (3.1556926e7, matching FastHydrology's own SECONDS_PER_YEAR to 5 significant figures) is the
    # constant this source model uses to convert its per-year fields to SI, and raw `ub` values here
    # reach ~2634, which is only plausible as m/yr (a fast Thwaites trunk speed) -- taken as literal
    # m/s that would be supersonic ice flow.
    abs_v_b = perYear2perSecond.(data["ub"])
    # `A` (Glen's law rate factor) is also stored per-year: KORI-ULB's own reference implementation
    # of this effective-pressure formula (SchoofWaterFarField.m in
    # https://github.com/FrankPat/Kori-ULB/blob/main/subroutines/SchoofWaterFarField.m) explicitly
    # does `A = A/par.secperyear` alongside the same conversion for `ub`, confirming the source data
    # convention -- left unconverted, A_visc was ~3e7x too large, pinning N_inf at its sigmat*Po
    # floor almost everywhere (a degenerate, uniformly-low N field, not the sensible ~5 MPa
    # background with narrow low-N channels this model actually produces once fixed).
    A_visc = perYear2perSecond.(data["A"])
    # `G` (geothermal heat flux) is stored directly in W/m^2 -- values run 0.086-0.14 here, squarely in the
    # plausible range for Antarctica, so unlike ub/A above it needs no unit conversion.
    G = data["G"]
    # Conductive heat flux into the ice at the bed from the ice temperature `tmp` on the levels `zeta`
    # (fractions of the ice thickness): the bed is the level with the largest zeta, and the flux is
    # k_ice*(T_base - T_above)/dz between it and the next level (positive when the base is warmer).
    zeta = vec(data["zeta"])
    tmp  = data["tmp"]
    kb   = argmax(zeta)
    ka   = kb == firstindex(zeta) ? kb + 1 : kb - 1
    dz   = h .* abs(zeta[kb] - zeta[ka])
    q_T  = map((Tb, Ta, d) -> d > 0 ? k_ice * (Tb - Ta) / d : zero(d), tmp[:, :, kb], tmp[:, :, ka], dz)
    # Frictional heat: KORI-ULB uses the driving stress magnitude `taudxy` times the basal speed (Pa)
    tau_b = data["taudxy"]

    # Note: x and y are swapped in the file, and converted from km to m
    xc = Km2m.(data["y"])
    yc = Km2m.(data["x"])
    xlims, ylims = compute_lims(xc, yc)

    κ = initialize_κ(Nx, Ny, b; bed_rheology)

    return Nx, Ny, xlims, ylims, mask, h, b, abs_v_b, A_visc, G, q_T, tau_b, κ

end


"""
$(TYPEDSIGNATURES)

KORI-ULB's own basal melt rate from a Kazmierczak et al. (2024) `.mat` file (stored in metres of ice per year), as a
mass rate per unit area [kg m⁻² s⁻¹], for comparison with the melt rate `KazmierczakHydroModel` builds from the terms returned by
[`load_Kazmierczak`](@ref). Not an input to the model.
"""
function load_Kazmierczak_melt(path::String)
    data = matread(path)
    # Stored per year and in metres of ice: Kori-ULB divides the heat by L_w and its ice density `par.rho` (917)
    par = get(data, "par", nothing)
    rho_i = par isa AbstractDict && haskey(par, "rho") ? Float64(only(par["rho"])) : 917.0
    return perYear2perSecond.(data["Bmelt"]) .* rho_i
end


"""
$(TYPEDSIGNATURES)

Load a restart file (NetCDF) of Yelmo or yelmox and return the processed fields needed for the simulation of the Kazmierczak et al 2024 hydrology model.

# Arguments
- `path::String`: path to the `.nc` file.
- `bed_rheology`: bed hardness rule used to compute `κ` (`:hard`, `:soft`, `:mixed`, or `:mixed_smooth`; default `:mixed_smooth`).
- `G_source`: the heat flux used for `G`. `:rock` (default) is the heat that reaches the bed from Yelmo's bedrock column,
  `Q_rock`, as in Yelmo's own basal melt. `:geo` is the geothermal heat flux at depth, `Q_geo`; the two differ while the
  bedrock is still warming or cooling. A file without `Q_rock` gives `Q_geo`, with a warning.
- `G_missing`: heat flux [W m⁻²] for the cells where the file has none (`Q_geo = -9999`). The default `NaN`
  makes the solve stop with an error if such a cell is grounded.

# Returns
- `Nx, Ny`: grid dimensions.
- `xlims, ylims`: grid extent in meters (cell-centered, with half-cell padding to extend to grid edge faces).
- `mask`: the [`HydroMask`](@ref): Yelmo's grounded ice (`f_ice*f_grnd > 0`) is `GROUNDED`, every other cell an
  outlet, `LAND` where there is no ice on a bed at or above sea level (`z_sl`) and `OCEAN` otherwise (floating ice,
  open water).
- `h`: ice thickness (m).
- `b`: bed elevation (m).
- `abs_v_b`: basal velocity magnitude (m/s) at the cell centres, Yelmo's `uxy_b` (the mean of the face velocities
  `ux_b`/`uy_b` if the file has no `uxy_b`).
- `A_visc`: rate factor in Glen's flow law at the ice base (Pa⁻³ s⁻¹), the lowest level of Yelmo's `ATT`.
- `G`: heat flux from the bedrock into the bed (W m⁻²), Yelmo's `Q_rock` (see `G_source`).
- `q_T`: conductive heat flux from the bed into the ice (W m⁻²), Yelmo's `Q_ice_b`.
- `tau_b`: basal shear stress magnitude (Pa), Yelmo's cell-centred `taub`, for
  `PrescribedFieldSlidingLaw(tau_b)`. Its frictional heat `tau_b*abs_v_b` approximates Yelmo's own `Q_b`,
  which Yelmo forms from the C-grid `taub_acx/acy` and `ux_b/uy_b`.
- `κ`: bed hardness (0: hard, 1: soft).
- `z_sl`: sea level (m), Yelmo's `z_sl` (0 if the file has none), for `HydroState(grid, mask, h, b; z_sl)`.
"""
function load_yelmox(path::String; bed_rheology = :mixed_smooth, G_source::Symbol = :rock, G_missing = NaN)
    G_source in (:rock, :geo) || throw(ArgumentError("load_yelmox: G_source must be :rock or :geo, got :$G_source"))
    # The file is closed once the fields are read, also if a variable is missing.
    return NCDataset(path) do ds

        Nx = length(ds["xc"])
        Ny = length(ds["yc"])

        # xc/yc carry a "units" = "km" attribute in yelmox restart files (confirmed against
        # test/Kazmierczak et al 2024/input/yelmox/{32km,16km} restarts, where xc spacing is exactly
        # 32.0/16.0), so they need the same km -> m conversion as load_Kazmierczak's xc/yc above.
        xc = Km2m.(ds["xc"][:])
        yc = Km2m.(ds["yc"][:])
        xlims, ylims = compute_lims(xc, yc)

        h = reshape(ds["H_ice"][:], Nx, Ny)
        b = reshape(ds["z_bed"][:], Nx, Ny)
        grounded = reshape(ds["f_ice"][:] .* ds["f_grnd"][:] .> 0.0, Nx, Ny)
        z_sl = haskey(ds, "z_sl") ? reshape(ds["z_sl"][:], Nx, Ny) : zero(b)
        mask = HydroMask(map((g, hc, bc, zc) -> g ? GROUNDED : (hc <= 0 && bc >= zc) ? LAND : OCEAN, grounded, h, b, z_sl))
        # The velocities carry a "units" = "m/yr" attribute in yelmox restart files (confirmed against
        # test/Kaz24_antarctica/data/16km/yelmo_restart.nc), so the speed
        # needs the same per-year -> per-second conversion applied to Bmelt in load_Kazmierczak above.
        abs_v_b = perYear2perSecond.(haskey(ds, "uxy_b") ? reshape(ds["uxy_b"][:], Nx, Ny) :
                                     centred_speed(reshape(ds["ux_b"][:], Nx, Ny), reshape(ds["uy_b"][:], Nx, Ny)))
        # ATT (Glen's law rate factor) is also per-year: Yelmo.jl's own rate-factor constants are
        # explicitly documented in units of [1/yr / Pa^3] (src/mat/rate_factor.jl, e.g.
        # `_RF_GB_A0_1 = 1.25671e-5 [1/yr / Pa^3]`), confirming ATT itself comes out per-year -- the
        # same convention as ux_b/uy_b/bmb above, not the Pa^-n s^-1 SI this model expects.
        # The conduits close by the creep of the ice at the bed, so the rate factor is that of the lowest level (zeta = 0),
        # as in Kori-ULB and in Yelmo's own hydrology.
        k_base = haskey(ds, "zeta") ? argmin(ds["zeta"][:]) : 1
        A_visc = perYear2perSecond.(reshape(ds["ATT"][:], Nx, Ny, :)[:, :, k_base])
        # Q_rock/Q_geo/Q_ice_b are instantaneous heat fluxes, so unlike ux_b/ATT they need no per-year
        # conversion. All are in mW m^-2 in Yelmo (Q_ice_b = Q_ice_b_now*1e3/sec_year in ice_enthalpy.f90),
        # so all are scaled to W/m^2. (Restarts label Q_rock, and older ones Q_ice_b, "W m^-2"; the values, ~10^2 over
        # Antarctica, are mW m^-2.)
        has_rock = haskey(ds, "Q_rock")
        G_source == :rock && !has_rock && @warn "load_yelmox: $path has no Q_rock (heat flux from the bedrock); G is the geothermal heat flux at depth, Q_geo."
        Q = reshape(ds[G_source == :rock && has_rock ? "Q_rock" : "Q_geo"][:], Nx, Ny)
        # Where Q_geo is missing (-9999), Yelmo's bedrock column gives a Q_rock of about the same size: missing too.
        missing_G = Q .<= -999
        haskey(ds, "Q_geo") && (missing_G .|= reshape(ds["Q_geo"][:], Nx, Ny) .<= -999)
        G = map((m, q) -> m ? oftype(q / 1000.0, G_missing) : q / 1000.0, missing_G, Q)
        n_missing = count(grounded .& missing_G)
        n_missing > 0 && @warn "load_yelmox: $path has no geothermal heat flux (Q_geo = -9999) in $n_missing grounded cell(s); G is $G_missing W/m^2 there. Choose a value with the keyword `G_missing`."
        q_T = reshape(ds["Q_ice_b"][:], Nx, Ny) ./ 1000.0
        tau_b = reshape(ds["taub"][:], Nx, Ny)

        κ = initialize_κ(Nx, Ny, b; bed_rheology)

        # z_sl last, so that code taking the first 13 values still works
        return Nx, Ny, xlims, ylims, mask, h, b, abs_v_b, A_visc, G, q_T, tau_b, κ, z_sl
    end

end


# Speed at the cell centres from C-grid velocities: ux[i, j] is on the face between i and i + 1, uy[i, j] on that between
# j and j + 1. The first row and column have no outer face; they take the one they have.
function centred_speed(ux, uy)
    return [hypot((ux[max(i - 1, 1), j] + ux[i, j]) / 2, (uy[i, max(j - 1, 1)] + uy[i, j]) / 2) for i in axes(ux, 1), j in axes(ux, 2)]
end
