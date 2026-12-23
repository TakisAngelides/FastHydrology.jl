#################################
# Model: Kazmierczak et al 2024 #
#################################

# Conduit conductivity: how K follows from the Darcy-Weisbach friction factor f.


"""
$(TYPEDSIGNATURES)

Trait selecting the conductivity `K` [kg^(-1/2) m^(3/2)] of the conduits in `Q = K S^alpha |grad(phi)|^(beta - 1)`
(alpha = 5/4, beta = 3/2), from the Darcy-Weisbach friction factor `f`. Set with the `conduit_conductivity` keyword of
`KazmierczakHydroModel`.

- `Werder2013Conductivity()` (default): force balance of a semicircular channel of radius `r`, as in Werder et al.
  (2013). The wall stress `f rho_w u^2 / 8` acts on the wetted perimeter `(pi + 2) r` and balances the potential
  gradient over the section `S = pi r^2 / 2`:
  `K = sqrt(8 sqrt(pi/2) / ((pi + 2) rho_w f))`, i.e. 0.140 for `f = 0.1`. `AguamentiHydroModel` always uses it.
- `Schoof2010Conductivity()`: the published formula of Kazmierczak et al. (2024) and Kori-ULB, from the Supplement of
  Schoof (2010): `K = (2/pi)^(1/4) sqrt((pi + 2) / (rho_w f))`, i.e. 0.203 for `f = 0.1`. The perimeter `pi + 2`
  multiplies here although it should divide, which makes `K` 1.45 times larger for the same `f`. Use it to reproduce
  published K24 or Kori-ULB results, see below.

At the same `f`, the default gives an `N_inf` that is 9 % lower wherever the conduit thickness scales with
`sqrt(S_inf)` (hard beds and films), and up to 18 % lower for canals of fixed thickness `H_0`.

# Reproducing published K24 or Kori-ULB results

`K` makes almost all of the difference. The other options that differ from the published set-up are
`rho_sw = 1000.0` (Eq. 7 as printed), `dissipation_melt = false`, `routing_scheme = GDSWarner()` and the
`coupling_length_kamb86` of the run. An exact match with Kori-ULB is not possible: it keeps `N_inf` above 2 % of
the overburden in every cell, sets a minimum water source, routes the melt in metres of ice (9 % more than
Eq. 2a) and takes the friction from the driving stress.
"""
abstract type AbstractConduitConductivity end

"""
Conductivity from the force balance of a semicircular channel (default). See [`AbstractConduitConductivity`](@ref).
"""
struct Werder2013Conductivity <: AbstractConduitConductivity end

"""
The conductivity published in K24 and used by Kori-ULB, 1.45 times larger. See [`AbstractConduitConductivity`](@ref).
"""
struct Schoof2010Conductivity <: AbstractConduitConductivity end


"""
$(TYPEDSIGNATURES)

The conductivity `K` for water density `rho_w` and friction factor `f` -- see `AbstractConduitConductivity`.
"""
conduit_K(::Werder2013Conductivity, rho_w::T, f::T) where {T} = sqrt(T(8) * sqrt(T(pi) / T(2)) / ((T(pi) + T(2)) * rho_w * f))
conduit_K(::Schoof2010Conductivity, rho_w::T, f::T) where {T} = (T(2)/T(pi))^(T(0.25)) * sqrt((T(pi) + T(2)) / (rho_w * f))
