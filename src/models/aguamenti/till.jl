###########################################
# Model: Aguamenti v1.0 (Gregov et al.)   #
###########################################

# Till reservoir (Sect. 3.5): a local reservoir described by its effective stress N_t, a storage law
# e(N_t) (Eq. 18) and an exchange rate with the interface (Eq. 19). Scalar functions, used per cell by
# the time step (solve.jl). N_t is the prognostic variable, advanced over the step towards N_t^dagger
# (Eqs. 28a-b of the v2_fix manuscript). The exchange is the water the till takes up between the stresses at the
# start and the end of the step, by the storage law that Eqs. (19a)-(19c) imply (till_water_uptake), and a bounded
# exchange advances N_t through the inverse of that law, so the water exchanged is conserved for any step.


"""
$(TYPEDSIGNATURES)

Void ratio of the till at effective stress `N_t`, the consolidation law of Eq. (18a):
`e = e_r - C_t ln(N_t / N_r)` (`C_t = 0.12/ln 10` by default, the compression index of 0.12 per decade).
"""
till_void_ratio(p::AguamentiParams, N_t) = p.e_r - p.C_t * log(N_t / p.N_r)


"""
$(TYPEDSIGNATURES)

Inverse of [`till_void_ratio`](@ref): the effective stress at void ratio `e`, `N_r exp((e_r - e)/C_t)`.
"""
till_stress(p::AguamentiParams, e) = p.N_r * exp((p.e_r - e) / p.C_t)


"""
$(TYPEDSIGNATURES)

Volumetric water content of the till at effective stress `N_t`, `theta = e/(1+e)` (Eq. 18a).
"""
function till_water_content(p::AguamentiParams, N_t)
    e = till_void_ratio(p, N_t)
    return e / (1 + e)
end


"""
$(TYPEDSIGNATURES)

Bounds `(N_min, N_max)` of the till effective stress, Eqs. (18b)-(18c): the loosest state `e_max` and
the densest `e_min`, the latter also bounded by the overburden `p_i`. `N_max >= N_min` always (an
overburden below `N_min`, e.g. a very thin ice cover, pins the till at its loosest state).
"""
function till_bounds(p::AguamentiParams, p_i)
    N_min = till_stress(p, p.e_max)
    N_max = max(N_min, min(p_i, till_stress(p, p.e_min)))
    return N_min, N_max
end


"""
$(TYPEDSIGNATURES)

Consolidation time of the till, Eq. (19c): `T_t = C_t (1 - theta) h_t^2 eta_w / (2 B k_t N_t)`,
with `theta = e/(1+e)` the volumetric water content at `N_t` and `B` the Skempton coefficient.
"""
function till_consolidation_time(p::AguamentiParams, N_t, h_t, k_t)
    theta = till_water_content(p, N_t)
    return p.C_t * (1 - theta) * h_t * h_t * p.eta_w / (2 * p.B * k_t * N_t)
end


"""
$(TYPEDSIGNATURES)

Exchange rate of Eq. (19a), positive into the till [m/s]: `2 k_t (N_t - N) / (eta_w h_t)`. Before the
bounds of Eq. (9); used as a diagnostic and in tests (the time step uses its step average, Eq. 28c).
"""
till_exchange_rate(p::AguamentiParams, N_t, N, h_t, k_t) = 2 * k_t * (N_t - N) / (p.eta_w * h_t)


"""
$(TYPEDSIGNATURES)

Water taken up by the till [m] when the exchange with the interface changes its effective stress from `N_a` to
`N_a + dN`: `(h_t/B) ln[(1 + e(N_a + dN))/(1 + e(N_a))]`, with `e` the void ratio of Eq. (18a). The time integral of the
exchange rate Eq. (19a) along Eq. (19b), whatever the path of `N` and the duration, since `T_t` (Eq. 19c) depends on
`N_t` only. (A function of the change `dN`, so that no digits are lost in a step much shorter than `T_t`.)
"""
till_water_uptake(p::AguamentiParams, N_a, dN, h_t) =
    h_t / p.B * log1p(-p.C_t * log1p(dN / N_a) / (1 + till_void_ratio(p, N_a)))

"""
$(TYPEDSIGNATURES)

Effective stress of a till at `N_a` after it has taken up the water `w` [m]: the inverse of
[`till_water_uptake`](@ref), `1 + e = (1 + e(N_a)) exp(B w/h_t)`.
"""
till_stress_after_uptake(p::AguamentiParams, N_a, w, h_t) =
    N_a * exp(-(1 + till_void_ratio(p, N_a)) / p.C_t * expm1(p.B * w / h_t))


"""
$(TYPEDSIGNATURES)

Advance the till effective stress over `dt` towards the interfacial `N`, Eqs. (28a)-(28c), and return
`(N_t_new, demand, dN_u, stiffness)`:

1. `N_t^dagger = N + (1 - B) rho_i g T_t dH_dt` (Eq. 28a), the value `N_t` relaxes towards under a
   changing ice load, with `T_t` (Eq. 19c) at the stress `N_t` the step starts from;
2. `N_t_new = N_t^dagger + (N_t - N_t^dagger) exp(-dt/T_t)` (Eq. 28b), the exact solution of Eq. (19b)
   for `N`, `T_t` and `dH_dt` held over the step, so stable for any `dt`;
3. `N_t_new` clipped to the bounds of Eq. (18);
4. `demand`, the exchange averaged over the step, positive into the till [m/s]: the water taken up from the stress
   after the undrained increment, `N_t + dN_u`, to `N_t_new` ([`till_water_uptake`](@ref)) over `dt`.

`dN_u = (1 - B) rho_i g dH_dt dt` is the undrained increment, which exchanges no water; it is taken before the
exchange, an error of first order in `dt` that vanishes for `dH_dt = 0`. An exchange limited by the bounds of
Eqs. (9), (27) advances the till with [`till_stress_after_exchange`](@ref). `stiffness = eta_w h_t / (2 k_t T_t)`
[Pa/m] is the change of `N_t` per metre of water at the start of the step. The interfacial `N` is
clipped to the till bounds before Eq. (28a), so that the till never asks for water it cannot hold.
"""
function till_relax(p::AguamentiParams, N_t, N, dt, h_t, k_t, p_i, dH_dt)
    c = till_relax_coefficients(p, N_t, dt, h_t, k_t, p_i, dH_dt)
    N_new, demand = till_relax_to(p, c, N)
    return N_new, demand, c.dN_u, c.stiffness
end

# The parts of `till_relax` that do not depend on the interfacial N: bounds, the stress the step starts
# from (in its bounds: the overburden, and so N_max, may have changed), the consolidation time and the
# relaxation factor over the step, the step-average factor T_t/dt (1 - exp(-dt/T_t)), the undrained increment
# (Eq. 28a) and the stress N_u after it, the stiffness at N_0, and the most water the till can release, the one
# that brings it from N_u to its densest state N_max.
@inline function till_relax_coefficients(p::AguamentiParams, N_t, dt, h_t, k_t, p_i, dH_dt)
    N_min, N_max = till_bounds(p, p_i)
    N_0 = clamp(N_t, N_min, N_max)
    T_t = till_consolidation_time(p, N_0, h_t, k_t)
    x = dt / T_t
    relax = -expm1(-x)                            # 1 - exp(-dt/T_t)
    avg = relax / x                               # -> 1 for dt << T_t
    drive = (1 - p.B) * p.rho_i * p.g * dH_dt     # rate of the undrained response [Pa/s]
    dN_u = drive * dt
    N_u = clamp(N_0 + dN_u / 2, N_min, N_max)     # half of it before the exchange, half after
    stiffness = p.eta_w * h_t / (2 * k_t * T_t)
    release_max = -till_water_uptake(p, N_u, N_max - N_u, h_t) / dt
    return (; N_min, N_max, N_0, N_u, T_t, relax, avg, dN_u, stiffness, release_max, h_t, dt)
end

"""
$(TYPEDSIGNATURES)

One step of Eq. (28b) without bounds: `N_t^dagger + (N_t - N_t^dagger) decay`, with `decay = exp(-dt/T_t)`
and `N_t^dagger = N + dN_dag` (Eq. 28a). The exact solution of Eq. (19b) for `N`, `T_t` and `dH_dt` held
over the step, so stable for any `dt`. [`till_relax`](@ref) takes the same step, written as a change of `N_t`;
this form is kept for tests of the reservoir alone (Appendix A4).
"""
@inline function till_exponential_step(N_t, N, decay, dN_dag = zero(N_t))
    N_dag = N + dN_dag
    return N_dag + (N_t - N_dag) * decay
end

# `(N_new, demand)` of `till_relax` towards the interfacial `N`, from its coefficients: Eq. (28b) as the change dN
# from N_u (N_t^dagger itself is huge for dt << T_t), and the water that makes it.
@inline function till_relax_to(p::AguamentiParams, c, N)
    N_target = clamp(N, c.N_min, c.N_max)
    dN = (N_target - c.N_0) * c.relax + c.dN_u * (c.avg - 1) + (c.N_0 + c.dN_u / 2 - c.N_u)
    dN = clamp(dN, c.N_min - c.N_u, c.N_max - c.N_u)
    return clamp(c.N_u + dN + c.dN_u / 2, c.N_min, c.N_max), till_water_uptake(p, c.N_u, dN, c.h_t) / c.dt
end

# The step-averaged exchange towards the interfacial `N` (that of the previous step for
# `LaggedTillExchange`), from the coefficients of `till_relax`.
@inline till_lagged_exchange(p::AguamentiParams, c, N) = till_relax_to(p, c, N)[2]


"""
$(TYPEDSIGNATURES)

The till effective stress after exchanging `exchange` [m/s, positive into the till] over `dt`, starting
from `N_t`: the undrained increment `dN_u = (1 - B) rho_i g dH`, then the water `exchange dt` by the storage law
([`till_stress_after_uptake`](@ref)), clipped to the bounds of Eq. (18). With the unbounded exchange of
[`till_relax`](@ref) it is the Eq. (28b) value.
"""
function till_stress_after_exchange(p::AguamentiParams, N_t, exchange, dt, h_t, p_i, dN_u = zero(N_t))
    N_min, N_max = till_bounds(p, p_i)
    N_u = clamp(clamp(N_t, N_min, N_max) + dN_u / 2, N_min, N_max)
    N_u = clamp(till_stress_after_uptake(p, N_u, exchange * dt, h_t), N_min, N_max)
    return clamp(N_u + dN_u / 2, N_min, N_max)
end
