############################################################################
# Checkpoint/resume: save/restore an AbstractHydroState's fields (generic over
# any subtype via fieldnames) and the fields a model carries from step to step
# (checkpoint_fields), plus a step/time tag, so a coupled driver's own loop
# can resume from where a killed run left off. Mirrors Shakti.jl's
# checkpoint.jl (Shakti/src/checkpoint.jl), adapted to NCDatasets (already a
# hard dependency here, unlike Shakti's JLD2) and to AbstractHydroState
# instead of a Shakti Simulation's full physics state. See output.jl for the
# separate (but related) periodic-output-writer concern: checkpointing is
# about resuming a killed run, periodic output is about not losing partial
# results even if it's never resumed.
############################################################################

"""
$(TYPEDSIGNATURES)

Reads a state/model field back as a plain `Array`, ready to write to disk. A grid backend whose
fields are not plain arrays adds a method here. Shared by [`save_checkpoint`](@ref) and [`write_output!`](@ref).
"""
_output_array(field::AbstractArray) = Array(field)

"""
$(TYPEDSIGNATURES)

Copies plain array `data` into `field` in place. A grid backend whose fields are not plain arrays
adds a method here. Inverse of [`_output_array`](@ref); used by [`load_checkpoint!`](@ref).
"""
_copy_into!(field::AbstractArray, data) = (field .= data; nothing)

"""
$(TYPEDSIGNATURES)

The fields of `model` that its next solve starts from and that are not in the `HydroState`, as a `NamedTuple` (the names
are those of the variables in the checkpoint file). Empty for a model without memory
([`KazmierczakHydroModel`](@ref), [`HABHydroModel`](@ref)). A model that carries fields in time adds a method. Used by
[`save_checkpoint`](@ref) and [`load_checkpoint!`](@ref).
"""
checkpoint_fields(::Union{Nothing, AbstractHydroModel}) = (;)

"""
$(TYPEDSIGNATURES)

Saves every field of `state` (generic over any `AbstractHydroState` subtype via `fieldnames`, so
this works for `HydroState`'s `mask`/`h`/`b`/`z_sl`/`N`/`W` without hardcoding them) and, with `model`, the
fields the model carries from one step to the next, to `path`, tagged with `step`/`time`.

**[`AguamentiHydroModel`](@ref) needs `model`**: its till effective stress `N_t` and channel indicator `chi`
evolve in time and are not in `state`. Without them a restarted run starts from the till and channels of a new
model. With `model`, a run restarted from the file continues exactly (bit for bit) as if it had not stopped,
given the same options and inputs. The inputs of the model (`abs_v_b`, `A_visc`, `G`, `q_T`, the bed data, ...)
are not saved: the caller sets them to what they were when the file was written. A coupled driver that
sets them before every step does this anyway.

Written to a temp file and renamed into place (same filesystem, so the rename is atomic)
rather than written directly to `path`, so a crash mid checkpoint-write can't leave a
truncated/corrupt checkpoint behind -- the previous good checkpoint at `path` stays intact until
the new one has fully landed. Mirrors Shakti.jl's own `save_checkpoint` (`Shakti/src/checkpoint.jl`),
using NetCDF (via `NCDatasets`, already a hard dependency here) instead of JLD2.

# Notes

[`KazmierczakHydroModel`](@ref) and [`HABHydroModel`](@ref) are steady-state: `state.N`/`state.W` are
recomputed from `state.mask`/`h`/`b` and the model's own input fields on every [`run!`](@ref) call, so
they have nothing to resume and `model` changes nothing. For them the checkpoint serves the coupled-driver
pattern (e.g. an ice-flow model calling `run!` once per iteration of its own
loop -- see Kryonomos.jl's MISMIP scripts): resuming a killed job needs the ice model's own state
(geometry, velocity, ...) restored too, which is outside FastHydrology's scope -- this only
restores the hydrology side (the exact `mask`/`h`/`b` inputs the checkpointed step used, plus the
`N`/`W` outputs, in case a caller wants them), so the driver's own loop can pick back up at
`step`/`time` knowing exactly which iteration was last saved.
"""
function save_checkpoint(path::String, state::AbstractHydroState, step::Integer, time::Real; model = nothing)
    names = fieldnames(typeof(state))
    isempty(names) && error("save_checkpoint: $(typeof(state)) has no fields to save")
    carried = checkpoint_fields(model)
    isdisjoint(names, keys(carried)) ||
        error("save_checkpoint: state and model both have a field $(join(intersect(names, keys(carried)), ", "))")
    Nx, Ny = size(_output_array(getfield(state, first(names))))
    tmp_path = path * ".tmp"
    isfile(tmp_path) && rm(tmp_path)
    NCDataset(tmp_path, "c") do ds
        ds.attrib["step"] = Int(step)
        ds.attrib["time"] = Float64(time)
        ds.attrib["model_fields"] = join(keys(carried), " ")
        defDim(ds, "xc", Nx)
        defDim(ds, "yc", Ny)
        for (name, field) in Iterators.flatten((((n, getfield(state, n)) for n in names), pairs(carried)))
            v = defVar(ds, String(name), Float64, ("xc", "yc"))
            v[:, :] = _output_array(field)
        end
    end
    # a plain rename: `mv(...; force = true)` of Julia 1.10 deletes the old file first
    Base.rename(tmp_path, path)
    return nothing
end

"""
$(TYPEDSIGNATURES)

Restores `state`'s fields in place from a checkpoint written by [`save_checkpoint`](@ref) and, with `model`, the
fields that model carries from one step to the next. Returns `(step, time)` so the caller's own loop knows where to
resume. Generic over any `AbstractHydroState` subtype via `fieldnames`, matching [`save_checkpoint`](@ref).

For [`AguamentiHydroModel`](@ref) pass `model`, built with the same options as in the saved run. It is an error if
the file was written without it, and there is a warning if the file holds model fields and `model` is not passed.
[`step!`](@ref), [`update_steady_state!`](@ref) and [`N_from_ub!`](@ref) can then be called in any order. What a
solve only computes (`q`, `regime`, ...) is there again after the next [`step!`](@ref).
"""
function load_checkpoint!(state::AbstractHydroState, path::String; model = nothing)
    carried = checkpoint_fields(model)
    step, time = NCDataset(path, "r") do ds
        absent = filter(name -> !haskey(ds, String(name)), collect(keys(carried)))
        isempty(absent) || throw(ArgumentError("$path does not hold $(join(absent, ", ")), so the $(nameof(typeof(model))) cannot continue from it: " *
            "it was not saved with such a model (and the same options) as `model`"))
        saved = get(ds.attrib, "model_fields", "")
        isempty(saved) || !isempty(carried) ||
            @warn "load_checkpoint!: $path also holds fields of the model it was saved with ($saved), which are not restored: pass that model as `model`"
        for (name, field) in Iterators.flatten((((n, getfield(state, n)) for n in fieldnames(typeof(state))), pairs(carried)))
            haskey(ds, String(name)) || continue
            size(ds[String(name)]) == (size(field, 1), size(field, 2)) ||
                throw(DimensionMismatch("$name has size $(size(ds[String(name)])) in $path, here $(size(field))"))
        end
        for name in fieldnames(typeof(state))
            if name === :z_sl && !haskey(ds, "z_sl")  # a checkpoint from before the sea-level field keeps the state's
                @warn "load_checkpoint!: $path is from before December 2026 (it has no sea level), so the state keeps its own z_sl. If it was " *
                      "written by a version before 3.0, its mask codes are the old ones (1 = grounded, now OCEAN): set state.mask again"
                continue
            end
            _copy_into!(getfield(state, name), Array{Float64}(ds[String(name)][:, :]))
        end
        for (name, field) in pairs(carried)
            _copy_into!(field, Array{Float64}(ds[String(name)][:, :]))
        end
        return ds.attrib["step"], ds.attrib["time"]
    end
    return (Int(step), Float64(time))
end
