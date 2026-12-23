#################################
# Model: Kazmierczak et al 2024 #
#################################


"""
$(TYPEDSIGNATURES)

Update the model and state variables for the Kazmierczak et al 2024 model steady-state calculation.
We specifically update first the distributed water flux q, then the effective pressure N, and then the
water layer thickness W -- W must come after N because its `ArealConduitThickness` closure (see
`AbstractWaterThicknessAlgorithm` in water_thickness.jl) reads `model.S_inf`, which `update_N!` (via its own
`update_S_inf!` call) is what keeps current. `state.W` itself feeds back into nothing else in the
model, so computing it last is safe.

When `update_q!` solves q and N together (an N-dependent `model.sliding_law` or sensible heat, see
`uses_qN_loop` and water_flux.jl's `resolve_q!`), its last sweep already ran `update_N!` on the final
q, so the `update_N!` here is skipped: it would recompute the same values (~40% of a solve).
"""
function update_steady_state!(model::KazmierczakHydroModel, grid::AbstractHydroGrid, state::HydroState)
    # update_q! first checks the inputs (check_inputs)
    update_q!(model, grid, state)
    (uses_qN_loop(model) && model.max_qN_iters > 0) || update_N!(model, grid, state)
    update_W!(model, grid, state)
end


"""
$(TYPEDSIGNATURES)

Check the fields a solve reads for gaps (NaN or Inf), and throw an `ArgumentError` with the name of the field and the
first cell if there are any. Every solve does this before it changes anything in the model, so the same model can go
on once the input is filled.

- `h`, `b` and `z_sl` are needed in every cell of the grid, also outside the grounded ice.
- The other inputs are needed in the `GROUNDED` cells only, but what the friction is computed from in every cell with
  [`StaggeredFriction`](@ref), which averages over neighbours: `abs_v_b`, `ux`, `uy`, the field of the sliding law and,
  if the law depends on `N`, `state.N`.
- The till data of [`AguamentiHydroModel`](@ref) are needed where `kappa > 0`. A step needs `h_t > 0` and `k_t > 0` there,
  except in cold cells.
- [`HABHydroModel`](@ref) computes each cell on its own and needs `h`, `b` and `z_sl` in the `GROUNDED` cells.
"""
function check_inputs(model::AbstractKazmierczakHydroModel, grid::AbstractHydroGrid, state::HydroState)
    mask = state.mask
    everywhere = model.friction_discretization isa StaggeredFriction
    check_geometry(state; everywhere = true)
    check_finite("kappa (till fraction)", model.kappa, mask)
    check_finite("abs_v_b (sliding speed)", model.abs_v_b, mask; everywhere)
    check_finite("A_visc (rate factor)", model.A_visc, mask)
    check_finite("G (geothermal heat flux)", model.G, mask)
    check_finite("q_T (heat flux into the ice)", model.q_T, mask)
    check_finite("i_eb (water from above)", model.i_eb, mask)
    check_finite("mdot_fixed (melt from G and q_T)", model.mdot_fixed, mask)
    check_friction_inputs(model.sliding_law, mask, everywhere)
    check_friction_inputs(model.friction_discretization, mask, everywhere)
    uses_qN_loop(model) && check_start_N(model, state)
    return nothing
end

# The fields of a sliding law or a friction discretization. None by default.
check_friction_inputs(option, mask, everywhere) = nothing
check_friction_inputs(law::PrescribedFieldSlidingLaw, mask, everywhere) =
    check_finite("tau_b of the PrescribedFieldSlidingLaw", law.tau_b, mask; everywhere)
check_friction_inputs(law::RegularizedCoulombFieldSlidingLaw, mask, everywhere) =
    check_finite("c_till of the RegularizedCoulombFieldSlidingLaw", law.c_till, mask; everywhere)
check_friction_inputs(law::ShaktiRegularizedCoulombSlidingLaw, mask, everywhere) =
    check_finite("lambda of the ShaktiRegularizedCoulombSlidingLaw", law.lambda, mask; everywhere)
function check_friction_inputs(fd::StaggeredFriction, mask, everywhere)
    check_finite("ux of the StaggeredFriction", fd.ux, mask; everywhere)
    check_finite("uy of the StaggeredFriction", fd.uy, mask; everywhere)
    return nothing
end

check_start_N(model::AbstractKazmierczakHydroModel, state::HydroState) =
    check_finite("state.N, which the solve starts from,", state.N, state.mask;
                 everywhere = model.friction_discretization isa StaggeredFriction && model.sliding_law isa AbstractPressureDependentSlidingLaw)

# What N_from_ub! reads anew: the new sliding speed `abs_v_b` (not yet in the model), the geometry of the cell, the rate
# factor and the till fraction.
function check_ub_inputs(model::AbstractKazmierczakHydroModel, state::HydroState, abs_v_b)
    check_geometry(state; everywhere = false)
    check_finite("abs_v_b (sliding speed)", abs_v_b, state.mask; everywhere = model.friction_discretization isa StaggeredFriction)
    check_finite("A_visc (rate factor)", model.A_visc, state.mask)
    check_finite("kappa (till fraction)", model.kappa, state.mask)
    return nothing
end
