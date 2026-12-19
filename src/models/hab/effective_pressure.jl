####################################
# Model: Height above buoyancy (HAB)
####################################


"""
$(TYPEDSIGNATURES)

Update the effective pressure N across the grid using a complementary error function
transition between geometric potential and far-field effective pressure.
"""
function update_N!(model::HABHydroModel, grid::AbstractHydroGrid, state::HydroState)

    update_Po!(model, grid, state)
    update_p_w!(model, grid, state)

    @. state.N = max(model.Po - model.p_w, model.N_min)

    return nothing

end


"""
$(TYPEDSIGNATURES)

Update the water pressure p_w: the ocean's hydrostatic pressure `P_w rho_sw g (z_sl - b)` where the bed is below
sea level `z_sl` (`state.z_sl`), 0 where it is above.
"""
function update_p_w!(model::HABHydroModel, grid::AbstractHydroGrid, state::HydroState)

    # Scalar coefficient precomputed once rather than re-evaluated per cell inside the broadcast.
    neg_coeff = -model.P_w * model.rho_sw * model.g
    @. model.p_w = neg_coeff * (state.b - state.z_sl)
    overwrite_where!(grid, model.p_w, state.mask, !=(GROUNDED), state.h; scale = model.P_w * model.rho_i * model.g)
    @. model.p_w = ifelse(state.b >= state.z_sl, zero(eltype(model.p_w)), model.p_w)

    return nothing

end
