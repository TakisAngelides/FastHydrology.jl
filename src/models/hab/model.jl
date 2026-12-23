####################################
# Model: Height above buoyancy (HAB) #
####################################


"""
$(TYPEDSIGNATURES)

The height above buoyancy (HAB) hydrology model described in Sec. 2.1.1 of Kazmierczak et al 2022 (https://doi.org/10.5194/tc-16-4537-2022).

Not `mutable`: nothing ever reassigns a field of this struct, only the contents of the `Po`/`p_w`
arrays it holds (`model.p_w .= ...`, never `model.p_w = ...`) -- same reasoning as
`KazmierczakWorkspace` in `models/kazmierczak2024/model.jl` and `HydroState` in `common/state.jl`.
"""
struct HABHydroModel{T <: AbstractFloat, A} <: AbstractHydroModel

    # Model constants
    rho_sw ::T  # Density of sea water [kg/m3]
    rho_i  ::T  # Density of ice [kg/m3]
    g      ::T  # Gravitational acceleration [m/s2]
    P_w    ::T  # Water pressure coefficient; see below Eq. (3) of Kazmierczak et al 2022
    N_min  ::T  # Effective pressure lower bound [Pa]; 0.0 means no floor

    # Effective pressure
    Po  ::A  # Ice overburden pressure (rho_i * g * ice_thickness) [Pa]
    p_w ::A  # Water pressure [Pa]

end


"""
$(TYPEDSIGNATURES)

The constructor to the HAB hydrology model.

Works with any concrete subtype of AbstractHydroGrid -- changing the grid does not require changing this constructor.

# Arguments

- `grid::AbstractHydroGrid`: grid of the simulation

# Keywords

The defaults are the values of Kazmierczak et al (2022). A host model passes its own densities, so that `N` refers to
the same flotation as its ice.

- `rho_sw = 1027`, `rho_i = 917`: density of sea water and ice [kg/m3]
- `g = 9.81`: gravitational acceleration [m/s2]
- `P_w = 0.96`: water pressure coefficient (below their Eq. 3); 1 is the height above buoyancy of Kazmierczak et al (2024)
- `N_min = 0`: lower bound of `N` [Pa]
"""
function HABHydroModel(grid::AbstractHydroGrid; rho_sw = 1027.0, rho_i = 917.0, g = 9.81, P_w = 0.96, N_min = 0.0)

    T = typeof(grid.dx)

    # Physical constants
    rho_sw = T(rho_sw)
    rho_i  = T(rho_i)
    g      = T(g)
    P_w    = T(P_w)
    N_min  = T(N_min)

    # Effective pressure fields
    Po  = alloc_field(grid)
    p_w = alloc_field(grid)

    return HABHydroModel(rho_sw, rho_i, g, P_w, N_min, Po, p_w)

end
