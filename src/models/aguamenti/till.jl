###########################################
# Model: Aguamenti v1.0 (Gregov et al.)   #
###########################################

# Till reservoir (Sect. 3.5): a local reservoir described by its effective stress N_t, a storage law
# e(N_t) (Eq. 18) and an exchange rate with the interface (Eq. 19). Scalar functions, used per cell by
# the time step (solve.jl). The time integration follows Eqs. (27)-(29) of the v2_fix manuscript: N_t
# is the prognostic variable, advanced exactly over the step towards N_t^dagger (Eqs. 28a-b), the
# exchange is its step average (Eq. 28c), and a bounded exchange advances N_t through Eq. (29).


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

Advance the till effective stress over `dt` towards the interfacial `N`, Eqs. (28a)-(28c), and return
`(N_t_new, demand, dN_u, stiffness)`:

1. `N_t^dagger = N + (1 - B) rho_i g T_t dH_dt` (Eq. 28a), the value `N_t` relaxes towards under a
   changing ice load, with `T_t` (Eq. 19c) at the stress `N_t` the step starts from;
2. `N_t_new = N_t^dagger + (N_t - N_t^dagger) exp(-dt/T_t)` (Eq. 28b), the exact solution of Eq. (19b)
   for `N`, `T_t` and `dH_dt` held over the step, so stable for any `dt`;
3. `demand = 2 k_t/(eta_w h_t) [(N_t^dagger - N) + (N_t - N_t^dagger) T_t/dt (1 - exp(-dt/T_t))]`, the
   exchange of Eq. (19a) averaged over the step (Eq. 28c), positive into the till [m/s];
4. `N_t_new` clipped to the bounds of Eq. (18).

`dN_u = (1 - B) rho_i g dH_dt dt` is the undrained increment and `stiffness = eta_w h_t / (2 k_t T_t)`
[Pa/m] the change of `N_t` per metre of water exchanged, so that an exchange limited by the bounds of
Eqs. (9), (27) advances the till with [`till_from_exchange`](@ref), Eq. (29). The interfacial `N` is
clipped to the till bounds before Eq. (28a), so that the till never asks for water it cannot hold.
"""
function till_relax(p::AguamentiParams, N_t, N, dt, h_t, k_t, p_i, dH_dt)
    c = till_relax_coefficients(p, N_t, dt, h_t, k_t, p_i, dH_dt)
    N_new, demand = till_relax_to(p, c, N)
    return N_new, demand, c.dN_u, c.stiffness
end

# The parts of `till_relax` that do not depend on the interfacial N: bounds, the stress the step starts
# from (in its bounds: the overburden, and so N_max, may have changed), the consolidation time and the
# relaxation factor over the step, the shift of N_t^dagger and the undrained increment (Eq. 28a), the
# step-average factor T_t/dt (1 - exp(-dt/T_t)) and the rate 2 k_t/(eta_w h_t) of Eq. (28c), the
# stiffness of Eq. (29), and the most water the till can release, (theta - theta_min) h_t/dt (Eq. 27),
# with theta_min the water content at N_max.
@inline function till_relax_coefficients(p::AguamentiParams, N_t, dt, h_t, k_t, p_i, dH_dt)
    N_min, N_max = till_bounds(p, p_i)
    N_0 = clamp(N_t, N_min, N_max)
    T_t = till_consolidation_time(p, N_0, h_t, k_t)
    x = dt / T_t
    decay = exp(-x)
    avg = -expm1(-x) / x                         # T_t/dt (1 - exp(-dt/T_t)), -> 1 for dt << T_t
    drive = (1 - p.B) * p.rho_i * p.g * dH_dt     # rate of the undrained response [Pa/s]
    dN_dag = drive * T_t                          # N_t^dagger - N, Eq. (28a)
    dN_u = drive * dt
    rate = 2 * k_t / (p.eta_w * h_t)
    stiffness = 1 / (rate * T_t)                  # eta_w h_t / (2 k_t T_t), Eq. (29)
    theta_0 = till_water_content(p, N_0)
    release_max = max(theta_0 - till_water_content(p, N_max), zero(theta_0)) * h_t / dt
    return (; N_min, N_max, N_0, T_t, decay, avg, dN_dag, dN_u, rate, stiffness, release_max, dt)
end

"""
$(TYPEDSIGNATURES)

One step of Eq. (28b) without bounds: `N_t^dagger + (N_t - N_t^dagger) decay`, with `decay = exp(-dt/T_t)`
and `N_t^dagger = N + dN_dag` (Eq. 28a). The exact solution of Eq. (19b) for `N`, `T_t` and `dH_dt` held
over the step, so stable for any `dt`. The building block of [`till_relax`](@ref); exposed for tests of
the reservoir alone (Appendix A4).
"""
@inline function till_exponential_step(N_t, N, decay, dN_dag = zero(N_t))
    N_dag = N + dN_dag
    return N_dag + (N_t - N_dag) * decay
end

# `(N_new, demand)` of `till_relax` towards the interfacial `N`, from its coefficients: Eqs. (28b), (28c).
@inline function till_relax_to(p::AguamentiParams, c, N)
    N_target = clamp(N, c.N_min, c.N_max)
    N_new = till_exponential_step(c.N_0, N_target, c.decay, c.dN_dag)
    N_dag = N_target + c.dN_dag
    demand = c.rate * (c.dN_dag + (c.N_0 - N_dag) * c.avg)
    return clamp(N_new, c.N_min, c.N_max), demand
end

# The exchange of Eq. (28c) towards the interfacial `N` (that of the previous step for
# `LaggedTillExchange`), from the coefficients of `till_relax`.
@inline till_lagged_exchange(p::AguamentiParams, c, N) = till_relax_to(p, c, N)[2]


"""
$(TYPEDSIGNATURES)

The till effective stress after exchanging `exchange` [m/s, positive into the till] over `dt`, starting
from `N_t`, Eq. (29): `N_t - stiffness exchange dt + dN_u`, with `stiffness = eta_w h_t/(2 k_t T_t)`
(see [`till_relax`](@ref)) and `dN_u = (1 - B) rho_i g dH` the undrained increment, clipped to the
bounds of Eq. (18). With the unbounded exchange of Eq. (28c) it is the Eq. (28b) value.
"""
function till_from_exchange(p::AguamentiParams, N_t, exchange, dt, stiffness, p_i, dN_u = zero(N_t))
    N_min, N_max = till_bounds(p, p_i)
    return clamp(clamp(N_t, N_min, N_max) - stiffness * exchange * dt + dN_u, N_min, N_max)
end
