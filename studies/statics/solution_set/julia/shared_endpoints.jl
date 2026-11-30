# All 149,568 paths of the fourteen-bus polyhedral solve at the generic injection p0 end at finite
# points, none fails, none goes to infinity, and yet only 149,562 endpoints are distinct
# (escaping_paths.jl, 2026-09-30). Which endpoints are shared by several paths, are they singular
# (multiplicity > 1) or did paths jump, and what do they look like?
using HomotopyContinuation, JSON, LinearAlgebra, Random
include("lossless_system.jl")
d = JSON.parsefile(ARGS[1]); stem = ARGS[2]
n, ref = d["n"], d["ref"] + 1
edges = [(e[1] + 1, e[2] + 1) for e in d["edges"]]; b = Float64.(d["b"])
free = [i for i in 1:n if i != ref]; idx = Dict(i => k for (k, i) in enumerate(free))
g = JSON.parsefile(stem * "_generic_p0.json")
p0 = ComplexF64.(g["re"]) .+ im .* ComplexF64.(g["im"])
P0 = [i == ref ? 0 : p0[idx[i]] for i in 1:n]
F0 = lossless_system(n, ref, edges, b, P0); F0c = fixed(F0)
r = solve(F0; start_system = :polyhedral, only_torus = true, seed = UInt32(5), show_progress = false, threading = true)
res = path_results(r)
println("paths ", length(res), " nonsingular ", nsolutions(r), " singular ", nsingular(r), " failed ", length(failed(r)), " at infinity ", nat_infinity(r)); flush(stdout)
pts = [solution(x) for x in res]
u = unique_points(pts; atol = 1e-8)
println("distinct endpoints ", length(u)); flush(stdout)
# group paths by endpoint
groups = Dict{Int, Vector{Int}}()
for (k, x) in enumerate(pts)
    j = findfirst(y -> norm(x - y) < 1e-6, u)
    push!(get!(groups, j, Int[]), k)
end
shared = [(j, ks) for (j, ks) in groups if length(ks) > 1]
println(length(shared), " endpoints shared by more than one path"); flush(stdout)
J = jacobian(F0c, u[1])
for (j, ks) in shared
    x = u[j]
    Jx = jacobian(F0c, x)
    sv = svdvals(Jx)
    wr = [winding_number(res[k]) for k in ks]
    println("endpoint ", j, ": paths ", ks, " (", length(ks), "), smallest singular value of the Jacobian ", round(sv[end], sigdigits = 3),
            ", winding numbers ", wr, ", accuracies ", [round(accuracy(res[k]), sigdigits = 2) for k in ks],
            ", |V| = ", round.(abs.(x), sigdigits = 3)); flush(stdout)
end
