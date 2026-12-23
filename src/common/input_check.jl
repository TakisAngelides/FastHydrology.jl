#############################################
# Input check: no gaps in what a solve reads #
#############################################

# One NaN does not stay in its cell: the routing passes it on to the cells downstream, and the smoothing of the
# potential (an FFT convolution) to the whole grid. There it can end up as a finite, wrong N. So every solve first
# checks the fields it reads (`check_inputs`), before it changes anything in the model.


"""
$(TYPEDSIGNATURES)

Throw an `ArgumentError` that names `name`, the number of gaps and the first cell if `field` is NaN or infinite in a
`GROUNDED` cell. With `everywhere` all cells count; with `kappa` only grounded cells that have till (`kappa > 0`), and
with `cold` as well only those of them that are not cold.
"""
function check_finite(name, field, mask; everywhere::Bool = false, kappa = nothing, cold = nothing)
    (size(field, 1), size(field, 2)) == size(mask) || throw(DimensionMismatch("$name has size $(size(field)), the grid $(size(mask))"))
    gap = false
    @inbounds for j in axes(mask, 2)
        @simd for i in axes(mask, 1)
            gap |= !isfinite(field[i, j]) & needs_value(mask, everywhere, kappa, cold, i, j)
        end
    end
    gap && throw_gaps(name, field, mask, everywhere, kappa, cold)
    return nothing
end
check_finite(name, x::Number, mask; kwargs...) = isfinite(x) ? nothing : throw(ArgumentError("$name is $x"))

@inline needs_value(mask, everywhere, ::Nothing, ::Nothing, i, j) = @inbounds everywhere | (mask[i, j] == GROUNDED)
@inline needs_value(mask, everywhere, kappa, ::Nothing, i, j) = @inbounds (mask[i, j] == GROUNDED) & (kappa[i, j] > 0)
@inline needs_value(mask, everywhere, kappa, cold, i, j) = @inbounds (mask[i, j] == GROUNDED) & (kappa[i, j] > 0) & (cold[i, j] == 0)

@noinline function throw_gaps(name, field, mask, everywhere, kappa, cold)
    cells = [(i, j) for j in axes(mask, 2) for i in axes(mask, 1) if !isfinite(field[i, j]) && needs_value(mask, everywhere, kappa, cold, i, j)]
    i, j = first(cells)
    kind = everywhere ? "" : kappa === nothing ? "grounded " : "grounded till "
    advice = everywhere ? "It must be finite in every cell of the grid, also outside the grounded ice, because neighbouring cells and the " *
                          "smoothing of the potential read it: fill the gaps (far from the ice any finite value will do, e.g. 0)." :
                          "Fill the gaps before the solve."
    throw(ArgumentError("$name is $(field[i, j]) in $(length(cells)) $(kind)cell$(length(cells) == 1 ? "" : "s"), the first at [$i, $j]. $advice"))
end


# h, b and z_sl. `everywhere` for a model that smooths or routes on the potential.
function check_geometry(state::HydroState; everywhere::Bool)
    check_finite("h (ice thickness)", state.h, state.mask; everywhere)
    check_finite("b (bed elevation)", state.b, state.mask; everywhere)
    check_finite("z_sl (sea level)", state.z_sl, state.mask; everywhere)
    return nothing
end


# Set what is not finite to 0. For fields a model keeps from its last solve as the first guess of the next one: with
# finite inputs they are finite, but a NaN that got in otherwise (an old checkpoint, say) would stay for good.
drop_nonfinite!(field) = (@. field = ifelse(isfinite(field), field, zero(field)); nothing)
