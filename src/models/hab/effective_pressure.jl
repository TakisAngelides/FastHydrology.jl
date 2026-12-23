####################################
# Model: Height above buoyancy (HAB)
####################################


"""
$(TYPEDSIGNATURES)

Update the effective pressure N of the height above buoyancy: the overburden minus the ocean's pressure at the bed,
`N = max(Po - p_w, N_min)` (Eq. 3 of Kazmierczak et al 2022, see [`update_p_w!`](@ref)).

Only `N` of the `GROUNDED` cells is a result. Unlike in the other models `N` is not 0 elsewhere: on an outlet cell it is
`(1 - P_w) Po` where the bed is below sea level and `Po` where it is not.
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
sea level `z_sl` (`state.z_sl`), 0 where it is above. On `OCEAN` and `LAND` cells with the bed below sea level it is
`P_w Po`, the pressure below floating ice; `OTHER_BASIN` cells hold grounded ice and follow the first rule.
"""
function update_p_w!(model::HABHydroModel, grid::AbstractHydroGrid, state::HydroState)

    # Scalar coefficient precomputed once rather than re-evaluated per cell inside the broadcast.
    neg_coeff = -model.P_w * model.rho_sw * model.g
    @. model.p_w = neg_coeff * (state.b - state.z_sl)
    overwrite_where!(grid, model.p_w, state.mask, is_outlet, state.h; scale = model.P_w * model.rho_i * model.g)
    @. model.p_w = ifelse(state.b >= state.z_sl, zero(eltype(model.p_w)), model.p_w)

    return nothing

end
