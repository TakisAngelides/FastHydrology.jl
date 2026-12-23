###########################################
# Model: Aguamenti v1.0 (Gregov et al.)   #
###########################################

# Flux balance (Sect. 3.6): in every wet cell the effective pressure is the root N* of
# q_tot(N) = q (Eq. 20) on the active branch, bounded by the regimes of Eq. (22) and corrected near the
# grounding line (Eq. 23). Scalar per-cell functions; the field-level driver is in solve.jl.


# Regime of a grounded cell, reported in `model.regime` (a float field, like every other field).
const AGUAMENTI_NOT_GROUNDED = -1   # outside the grounded mask
const AGUAMENTI_COLD         = 0    # cold base: no routed water, N = dry value (Eq. 25f)
const AGUAMENTI_DRY          = 1    # temperate, the till absorbs all the available water: N = dry value
const AGUAMENTI_UPLIFT       = 2    # no root, or N* <= N_f: N = min(N_f, p_i) (Eq. 19)
const AGUAMENTI_PRESSURIZED  = 3    # N_f < N* < p_i
const AGUAMENTI_FREE_SURFACE = 4    # N* >= p_i: partly filled cavities, N = p_i
# Code 5 (till-strength cap N = F_b c_0) was retired with the v3 bounds (Eq. 19) and is no longer produced.
const AGUAMENTI_PARTLY_WET   = 6    # neither a wet nor a dry bed balances the frictional heat: N where the balance closes (CellFriction)


# Bisection for the root of a monotone f on [lo, hi] in log space; `f(lo)` and `f(hi)` have opposite signs.
@inline function log_bisect(f, lo, hi, iters)
    a, b = log(lo), log(hi)
    fa = f(lo)
    for _ in 1:iters
        m = (a + b) / 2
        fm = f(exp(m))
        if (fm > 0) == (fa > 0)
            a, fa = m, fm
        else
            b = m
        end
    end
    return exp((a + b) / 2)
end


# Brent's method (Brent 1973: inverse quadratic interpolation and secant steps, safeguarded by
# bisection) for a root of g on [a, b], with ga = g(a) and gb = g(b) of opposite signs or zero. Stops
# when the bracket is narrower than `xtol` (absolute, in x), or after `maxiter` evaluations. Returns
# the best estimate; with `nonnegative = true` the end of the final bracket where g >= 0 instead, which
# makes the answer well defined where g jumps across zero without a root.
@inline function brent_root(g, a, b, ga, gb, xtol, maxiter; nonnegative::Bool = false)
    ga == 0 && return a
    gb == 0 && return b
    if abs(ga) < abs(gb)
        a, b, ga, gb = b, a, gb, ga
    end
    c, gc = a, ga
    d = e = b - a
    for _ in 1:maxiter
        if (gb > 0) == (gc > 0)
            c, gc = a, ga
            d = e = b - a
        end
        if abs(gc) < abs(gb)
            a, b, c = b, c, b
            ga, gb, gc = gb, gc, gb
        end
        tol = 2 * eps(b) * abs(b) + xtol / 2
        m = (c - b) / 2
        (abs(m) <= tol || gb == 0) && return (nonnegative && gb < 0) ? c : b
        if abs(e) >= tol && abs(ga) > abs(gb)
            s = gb / ga
            if a == c                                    # secant
                P = 2 * m * s
                Q = 1 - s
            else                                         # inverse quadratic interpolation
                qq = ga / gc
                r = gb / gc
                P = s * (2 * m * qq * (qq - r) - (b - a) * (r - 1))
                Q = (qq - 1) * (r - 1) * (s - 1)
            end
            P > 0 ? (Q = -Q) : (P = -P)
            if 2P < min(3 * m * Q - abs(tol * Q), abs(e * Q))
                e, d = d, P / Q
            else
                d = e = m
            end
        else
            d = e = m
        end
        a, ga = b, gb
        b += abs(d) > tol ? d : (m > 0 ? tol : -tol)
        gb = g(b)
    end
    if nonnegative && gb < 0
        # the bracket end opposite b (c) after the last step
        (gb > 0) == (gc > 0) ? (c, gc = a, ga) : nothing
        return gc >= 0 ? c : a
    end
    return b
end

# Root N in [lo, hi] of f(N) = q for a monotone, positive f on that interval with q strictly between
# f(lo) and f(hi): Brent's method on log f(log N) = log q, where the element laws are close to power
# laws (a few evaluations); to a relative precision of ~1e-12 in N.
@inline function log_flux_root(f, q, lo, hi, maxiter)
    fmin = floatmin(q)
    lq = log(q)
    g = x -> log(max(f(exp(x)), fmin)) - lq
    a, b = log(lo), log(hi)
    return exp(brent_root(g, a, b, g(a), g(b), sqrt(eps(one(q))) * eps(one(q))^(1 // 4), maxiter))
end

# Brent's minimiser (Brent 1973, golden section with parabolic interpolation) of a unimodal f on
# [lo, hi] in log space, to a relative precision ~sqrt(eps) in N (the best a minimum can be located);
# returns (N_min, f(N_min)). Used for the saddle node, once per cell and solve.
function log_brent_min(f, lo, hi, maxiter)
    T = typeof(lo)
    cgold = (3 - sqrt(T(5))) / 2
    a, b = log(lo), log(hi)
    x = w = v = a + cgold * (b - a)
    fx = fw = fv = f(exp(x))
    d = e = zero(T)
    tol0 = sqrt(eps(T))
    for _ in 1:maxiter
        xm = (a + b) / 2
        tol1 = tol0 * abs(x) + tol0
        tol2 = 2 * tol1
        abs(x - xm) <= tol2 - (b - a) / 2 && break
        if abs(e) > tol1
            r = (x - w) * (fx - fv)
            q = (x - v) * (fx - fw)
            pp = (x - v) * q - (x - w) * r
            q = 2 * (q - r)
            q > 0 ? (pp = -pp) : (q = -q)
            etemp = e
            e = d
            if abs(pp) >= abs(q * etemp / 2) || pp <= q * (a - x) || pp >= q * (b - x)
                e = x >= xm ? a - x : b - x
                d = cgold * e
            else
                d = pp / q
                u = x + d
                (u - a < tol2 || b - u < tol2) && (d = xm >= x ? tol1 : -tol1)
            end
        else
            e = x >= xm ? a - x : b - x
            d = cgold * e
        end
        u = abs(d) >= tol1 ? x + d : x + (d > 0 ? tol1 : -tol1)
        fu = f(exp(u))
        if fu <= fx
            u >= x ? (a = x) : (b = x)
            v, fv = w, fw
            w, fw = x, fx
            x, fx = u, fu
        else
            u < x ? (a = u) : (b = u)
            if fu <= fw || w == x
                v, fv = w, fw
                w, fw = u, fu
            elseif fu <= fv || v == x || v == w
                v, fv = u, fu
            end
        end
    end
    return exp(x), fx
end

# Golden-section minimum of a unimodal f on [lo, hi] in log space; returns (x_min, f(x_min)).
@inline function log_golden_min(f, lo, hi, iters)
    invphi = (sqrt(oftype(lo, 5)) - 1) / 2
    a, b = log(lo), log(hi)
    c = b - invphi * (b - a)
    d = a + invphi * (b - a)
    fc, fd = f(exp(c)), f(exp(d))
    for _ in 1:iters
        if fc < fd
            b, d, fd = d, c, fc
            c = b - invphi * (b - a)
            fc = f(exp(c))
        else
            a, c, fc = c, d, fd
            d = a + invphi * (b - a)
            fd = f(exp(d))
        end
    end
    x = exp((a + b) / 2)
    return x, f(x)
end


"""
$(TYPEDSIGNATURES)

Saddle-node flux `q_sn` (Sect. 3.6, Appendix D4): the minimum over `N` of the total flux with a fully
developed channel (`chi = 1`), and the pressure `N_m` where it is reached. Below `q_sn` no steady
channel exists. Returns `(q_sn, N_m)`; on a bed without channels (`kappa = 1`) there is no channel
branch and `q_sn = 0`, as with `channels = false`.
"""
function saddle_node_flux(p::AguamentiParams, kappa, Psi, u_b, A, D_s)
    (kappa >= 1 || !p.channels) && return zero(Psi), zero(Psi)
    N_m, q_m = total_flux_minimum(p, one(Psi), kappa, Psi, u_b, A, D_s)
    return q_m, N_m
end

# Minimum of q_tot(N; chi) over N: (N_m, q_m). In Float64 for every grid type: at low N the total flux of a hard bed is
# flat (the sheet is saturated), and in Float32 the search could take the round-off there for a slope and lose the minimum.
function total_flux_minimum(p::AguamentiParams{Float64}, chi, kappa, Psi, u_b, A, D_s)
    return log_brent_min(N -> total_flux(p, N, chi, kappa, Psi, u_b, A, D_s), p.N_lo, p.N_hi, 2 * p.root_iters)
end
function total_flux_minimum(p::AguamentiParams{T}, args...) where {T}
    N_m, q_m = total_flux_minimum(in_float64(p), map(Float64, args)...)
    return T(N_m), T(q_m)
end


"""
$(TYPEDSIGNATURES)

Root `N*` of the flux balance `q_tot(N) = q` (Eq. 20) on the active branch, for one cell, together
with whether a channel term is in the balance (`chi Q_h/l_h` is then the channel flux). Returns
`N* = 0` when the active branch has no root (the uplift regime), and `N* = p_i` when the root lies at
or above the overburden (only `min(p_i, N*)` enters Eq. 22a).

The active branch (Sect. 3.6, Fig. 7), with `q_tot(N; chi) = (1 - kappa)(q_h + chi Q_h/l_h) +
kappa (q_s + Q_s/l_s)`:

- **channelized** (`chi = 1` and `q >= q_sn`, a developed channel): the larger root `N_1` of
  `q_tot(N; 1) = q`, on which `q_tot` increases;
- **developing** (`0 < chi < 1` and `q >= q_sn`): the channel carries the fraction `chi` of the flux of the
  developed channel, `chi Q_h(N_1)/l_h` ([`developing_channel_flux`](@ref FastHydrology.developing_channel_flux)), and
  the other elements the rest: `q_tot(N; 0) = q - (1 - kappa) chi Q_h(N_1)/l_h`. The channel flux does not depend on
  `N`, so there is at most one root, which rises continuously from the sheet root (`chi = 0`) to `N_1` (`chi = 1`) for
  any `kappa`. Over a hard bed the cell stays in the uplift regime (`N* = 0`) until the channel carries the water that
  the sheet cannot carry. (With `chi Q_h(N)`, the upper root would be the highest for the smallest channel.)
- **closing** (`0 < chi` and `q < q_sn`, so that `chi` decays by creep, Eq. 21): v2
  Sect. 3.6, "for intermediate values of chi, the channels are developing or closing, and they
  contribute a fraction of their steady flux to Eq. (20)". `q_tot(N; chi)` with the current `chi`;
  its minimum `q_m(chi)` (at `N_m(chi)`) falls with `chi`, from `q_sn` at `chi = 1`. While
  `q < q_m(chi)` (no root) `N` is held at the minimiser `N_m(chi)`, where the channelized branch ended
  (`N_sn` at `q = q_sn`); once a root exists, `N` follows the lower (sheet-side) root on `[N_lo,
  N_m(chi)]`, equal to `N_m` when it appears and tending to the sheet root as `chi -> 0`. So `N` moves
  continuously from the channelized to the sheet branch over the closure time instead of jumping
  (see [`closing_root`](@ref FastHydrology.closing_root));
- **sheet** (no channel, `channels = false`, or a bed without channels): the root of the distributed
  and canal terms alone (`q_tot(N; chi = 0)`), which is strictly decreasing (Appendix D4).

A steady state (`chi` in `{0, 1}` outside the bistable band,
see [`steady_channel_indicator`](@ref)) has no closing cells.
"""
function flux_balance_root(p::AguamentiParams, q, chi, kappa, Psi, u_b, A, D_s, p_i, q_sn; N_sn = nothing)
    z = zero(q)
    p_i > p.N_lo || return z, false
    # the developed channel's minimum (q_sn, N_sn) is the same for every flux: reused when the caller has it
    sn = N_sn === nothing ? nothing : (N_sn, q_sn)
    if p.channels && chi > 0 && kappa < 1 && q >= q_sn
        chi == 1 && return channelized_root(p, q, chi, kappa, Psi, u_b, A, D_s, p_i; minimum = sn), true
        # A developing channel: the other elements carry the water that it does not carry yet
        q_ch = developing_channel_flux(p, q, chi, kappa, Psi, u_b, A, D_s, q_sn; N_sn)
        return distributed_root(p, q - (1 - kappa) * q_ch, kappa, Psi, u_b, A, D_s, p_i), true
    elseif p.channels && chi > 0 && kappa < 1
        # A closing channel: the fraction chi of its flux, on the sheet side of the minimum of q_tot(N; chi)
        return closing_root(p, q, chi, kappa, Psi, u_b, A, D_s, p_i; minimum = chi == 1 ? sn : nothing), true
    else
        return distributed_root(p, q, kappa, Psi, u_b, A, D_s, p_i), false
    end
end


# Root of the distributed and canal terms alone, q_tot(N; chi = 0) = q, which decreases with N: 0 if q is above
# saturation (no pressurized state, uplift), p_i if the root is at or above p_i (free surface).
function distributed_root(p::AguamentiParams, q, kappa, Psi, u_b, A, D_s, p_i)
    z = zero(q)
    q > 0 || return p_i
    f = N -> total_flux(p, N, z, kappa, Psi, u_b, A, D_s)
    f(p.N_lo) <= q && return z
    f(p_i) >= q && return p_i
    return log_flux_root(f, q, p.N_lo, p_i, p.root_iters)
end


"""
$(TYPEDSIGNATURES)

Flux `chi Q_h(N_1) / l_h` (per unit width of the hard bed) of a developing channel, `0 < chi < 1` and `q >= q_sn`: the
fraction `chi` of the flux that the channel carries once developed, at the root `N_1` of `q_tot(N; chi = 1) = q`.

`N_1` is not capped at the overburden `p_i`: under thin ice a developed channel carries its water at `N = p_i < N_1`, and
the flux it carries is still `Q_h(N_1)/l_h`. With `Q_h(p_i)`, far smaller because `Q_h ~ N^15`, the channel would be left
almost no water for any `chi < 1`, and the cell would stay uplifted until `chi` is exactly 1. The cap applies to the
resulting `N` only ([`regime_pressure`](@ref)).
"""
function developing_channel_flux(p::AguamentiParams, q, chi, kappa, Psi, u_b, A, D_s, q_sn; N_sn = nothing)
    # N_1 lies below the pressure of a channel that carries all the water, which closes the bracket
    N_max = channel_N_for_flux(p, q / (1 - kappa), Psi, A)
    N_1 = channelized_root(p, q, one(chi), kappa, Psi, u_b, A, D_s, N_max; minimum = N_sn === nothing ? nothing : (N_sn, q_sn))
    return chi * channel_discharge(p, N_1, Psi, A) / p.l_h
end


"""
$(TYPEDSIGNATURES)

`N*` of a closing channel (see [`flux_balance_root`](@ref)): the lower root of `q_tot(N; chi) = q`, on
`[N_lo, N_m]` where `q_tot` decreases, with `(N_m, q_m)` the minimum of `q_tot(N; chi)` (`minimum`, when
already known: the saddle node for `chi = 1`). Below the minimum (`q <= q_m`, no root) the minimiser
`N_m`; 0 if the root lies below `N_lo` (uplift); everything capped at `p_i`. Continuous in `q` and
`chi`, and the sheet root at `chi = 0`.
"""
function closing_root(p::AguamentiParams, q, chi, kappa, Psi, u_b, A, D_s, p_i; minimum = nothing)
    z = zero(q)
    f = N -> total_flux(p, N, chi, kappa, Psi, u_b, A, D_s)
    N_m, q_m = minimum === nothing ? total_flux_minimum(p, chi, kappa, Psi, u_b, A, D_s) : minimum
    hi = min(N_m, p_i)
    q_m >= q && return hi                     # no root: held at the minimiser (where the channelized branch ended)
    f(p.N_lo) <= q && return z                # root below N_lo (uplift)
    f(hi) >= q && return hi                   # root at or above p_i (only when N_m > p_i)
    return log_flux_root(f, q, p.N_lo, hi, p.root_iters)
end


# Larger root of q_tot(N; chi) = q, on the side where q_tot increases; 0 if there is none, p_i if it is at or
# above p_i. `minimum = (N_m, q_m)` is the minimum of q_tot(N; chi) when already known (the saddle node for chi = 1).
function channelized_root(p::AguamentiParams, q, chi, kappa, Psi, u_b, A, D_s, p_i; minimum = nothing)
    z = zero(q)
    f = N -> total_flux(p, N, chi, kappa, Psi, u_b, A, D_s)
    N_m, q_m = minimum === nothing ? total_flux_minimum(p, chi, kappa, Psi, u_b, A, D_s) : minimum
    q_m > q && return z                       # no root: a channel too small for this flux (uplift)
    N_m >= p_i && return p_i                  # the increasing side starts above the overburden
    f(p_i) <= q && return p_i                 # root at or above p_i
    f(N_m) >= q && return N_m                 # at the minimum itself (q = q_m, to round-off)
    return log_flux_root(f, q, N_m, p_i, p.root_iters)
end


"""
$(TYPEDSIGNATURES)

Far-field effective pressure and regime from the root `N*` of the flux balance, Eq. (19) of Part 1:
`N_inf = min(p_i, max(N*, N_f))`, with `N* = 0` where the balance has no root. Three regimes: free
surface (`N* >= p_i`, `N = p_i`), uplift (`N* <= N_f`, the floor `N_f` holds, capped at `p_i`) and
pressurized (`N_f < N* < p_i`). Matches `far_field_pressure` in Thomas Gregov's `aguamenti.py`.
Returns `(N_inf, regime)`.
"""
function regime_pressure(p::AguamentiParams, N_star, p_i)
    N_inf = min(p_i, max(N_star, p.N_f))
    regime = if N_star >= p_i
        AGUAMENTI_FREE_SURFACE
    elseif N_star <= p.N_f
        AGUAMENTI_UPLIFT
    else
        AGUAMENTI_PRESSURIZED
    end
    return N_inf, regime
end


"""
$(TYPEDSIGNATURES)

Grounding-line boundary layer, Eq. (20): `N = erf(sqrt(pi)/2 phi0 / N_inf) N_inf`, with `phi0` taken
relative to sea level (`rho_i g H + rho_sw g (B - z_sl)`, which vanishes at flotation; `z_sl` the sea level, default 0), as in
[`KazmierczakHydroModel`](@ref). It brings `N` to 0 where the water meets the ocean at flotation. The
solve applies it only to the water that drains to an `OCEAN` outlet ([`outlet_corrected_pressure`](@ref)):
at a `LAND` outlet the water leaves at atmospheric pressure, and `N` is only limited by the potential
of that outlet (`land_outlet`).
"""
function grounding_line_correction(p::AguamentiParams, N_inf, h, b, z_sl = zero(b))
    N_inf > 0 || return zero(N_inf)
    phi0_sl = p.rho_i * p.g * h + p.rho_sw * p.g * (b - z_sl)
    return max(zero(N_inf), erf(sqrt(oftype(N_inf, pi)) * phi0_sl / (2 * N_inf)) * N_inf)
end

"""
$(TYPEDSIGNATURES)

`N` of a cell whose routed water reaches the ocean in fraction `marine` (the rest leaves on land):
`marine * grounding_line_correction(N_inf) + (1 - marine) * N_land`. A cell that drains all to the ocean
gets Eq. (20). The water that leaves on land gets, with `land_outlet = true` (default),
`N_land = min(N_inf, max(phi0 - phi_land, N_f))`, or `N_land = N_inf` with `false` (earlier versions of the manuscript),
with `phi0 = rho_i g H + rho_w g B`: the water cannot drain to an outlet whose potential `phi_land` is
higher than its own. Where the bed downstream is no higher than the cell's, `phi0 - phi_land >= p_i >= N_inf`
and the limit is inactive, so both give `N_inf`. The blend keeps `N` continuous where the drainage divide between the outlets moves.
"""
function outlet_corrected_pressure(p::AguamentiParams, N_inf, h, b, marine, phi_land, z_sl = zero(b))
    N_land = p.land_outlet ? land_outlet_pressure(p, N_inf, h, b, phi_land) : N_inf
    marine > 0 || return N_land
    return marine * grounding_line_correction(p, N_inf, h, b, z_sl) + (1 - marine) * N_land
end

"""
$(TYPEDSIGNATURES)

`min(N_inf, max(phi0 - phi_land, N_f))`, `phi0 = rho_i g H + rho_w g B`: the effective pressure of water
that must reach a land outlet of potential `phi_land` (`-Inf`: none, `N_inf` is kept).
"""
@inline function land_outlet_pressure(p::AguamentiParams, N_inf, h, b, phi_land)
    dphi = p.rho_i * p.g * h + p.rho_w * p.g * b - phi_land
    return min(N_inf, max(dphi, oftype(N_inf, p.N_f)))
end


"""
$(TYPEDSIGNATURES)

Advance the channel indicator over `dt`, Eq. (21): `dchi/dt = a (1 - chi) - b chi` with
`a = Lambda_0 Theta(q - q_on)` and `b = c_e A N^n Theta(q_sn - q)`, integrated exactly for rates held
over the step (stable for any `dt`). A decaying indicator below `chi_min` is set to 0.
"""
function advance_channel_indicator(p::AguamentiParams, chi, q, q_on, q_sn, Lambda0, N, A, dt)
    a = q >= q_on ? Lambda0 : zero(chi)
    b = q < q_sn ? p.c_e * A * N^p.n : zero(chi)
    s = a + b
    s > 0 || return chi
    chi_eq = a / s
    chi_new = chi_eq + (chi - chi_eq) * exp(-s * dt)
    (b > 0 && chi_new < p.chi_min) && return zero(chi)
    return clamp(chi_new, zero(chi), one(chi))
end


"""
$(TYPEDSIGNATURES)

Steady state of Eq. (21) for a cell, keeping the hysteresis: a channel forms where the flux reaches
the onset flux (`chi = 1` for `q >= q_on`), disappears where it cannot be sustained (`chi = 0` for
`q < q_sn`), and the current `chi` is kept in the bistable band between. The saddle node is tested first: a
channel that opened below `q_sn` would close again. Without water (`q = 0`, also where `q_on = q_sn = 0`)
there is no channel.
"""
steady_channel_indicator(chi, q, q_on, q_sn) = (q < q_sn || iszero(q)) ? zero(chi) : q >= q_on ? one(chi) : chi
