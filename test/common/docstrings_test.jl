using FastHydrology
using Test

@testset "Every exported name has a docstring" begin
    documented = Base.Docs.meta(FastHydrology)
    missing_docs = [n for n in names(FastHydrology) if n !== :FastHydrology && !haskey(documented, Base.Docs.Binding(FastHydrology, n))]
    @test isempty(missing_docs)
end
