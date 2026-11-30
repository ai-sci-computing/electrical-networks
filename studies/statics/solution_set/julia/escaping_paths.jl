# Where do the six paths of the fourteen-bus polyhedral solve that do not end in the torus go?
# One polyhedral solve at the generic injection p0 with the case's real susceptances (seed 5,
# default tracker, which lost no path); for every path result that is not a finite torus
# solution, the coordinates that run to zero or to infinity (2026-09-30). The face of the
# Newton polytopes with a torus root (Bernstein 1975, Theorem B) is read off these directions.
using HomotopyContinuation, JSON, LinearAlgebra, Random
include("lossless_system.jl")
d = JSON.parsefile(ARGS[1]); stem = ARGS[2]
n, ref = d["n"], d["ref"] + 1
edges = [(e[1] + 1, e[2] + 1) for e in d["edges"]]; b = Float64.(d["b"])
free = [i for i in 1:n if i != ref]; idx = Dict(i => k for (k, i) in enumerate(free))
g = JSON.parsefile(stem * "_generic_p0.json")
p0 = ComplexF64.(g["re"]) .+ im .* ComplexF64.(g["im"])
P0 = [i == ref ? 0 : p0[idx[i]] for i in 1:n]
F0 = lossless_system(n, ref, edges, b, P0)
r = solve(F0; start_system = :polyhedral, only_torus = true, seed = UInt32(5), show_progress = false, threading = true)
println("nonsingular ", nsolutions(r), " singular ", nsingular(r), " failed ", length(failed(r)), " at infinity ", nat_infinity(r)); flush(stdout)
esc = [res for res in path_results(r) if !is_success(res) || !is_finite(res)]
println(length(esc), " paths without a finite torus endpoint"); flush(stdout)
for (k, res) in enumerate(esc)
    x = solution(res)
    mags = abs.(x)
    big = [free[j] for j in 1:n-1 if mags[j] > 1e3]; small = [free[j] for j in 1:n-1 if mags[j] < 1e-3]
    println("path ", k, ": return code ", res.return_code, ", t = ", res.t, ", coordinates large at buses ", big, ", small at buses ", small,
            ", |x| = ", round.(mags, sigdigits = 2)); flush(stdout)
end
