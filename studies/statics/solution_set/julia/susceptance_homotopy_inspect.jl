# The homotopy in the susceptances from random complex values (149,568 solutions) to the case's
# real ones at the generic injection p0 ended at 149,561 Newton-verified distinct points with one
# failed path (susceptance_homotopy.jl). What became of the other paths? Rerun with extended
# precision, keep every path result, and inspect the endpoints that fail Newton verification or
# coincide with another endpoint: magnitudes, return codes, accuracy, condition, and whether a
# tighter tolerance separates them (2026-09-30).
using HomotopyContinuation, JSON, CSV, DataFrames, LinearAlgebra, Random
include("lossless_system.jl")
d = JSON.parsefile(ARGS[1]); stem = ARGS[2]
n, ref = d["n"], d["ref"] + 1
edges = [(e[1] + 1, e[2] + 1) for e in d["edges"]]; b = Float64.(d["b"])
free = [i for i in 1:n if i != ref]; idx = Dict(i => k for (k, i) in enumerate(free))
g = JSON.parsefile(stem * "_generic_p0.json")
p0 = ComplexF64.(g["re"]) .+ im .* ComplexF64.(g["im"]); bkk = g["bkk"]
P0 = [i == ref ? 0 : p0[idx[i]] for i in 1:n]
Random.seed!(3); brand = randn(ComplexF64, length(edges))
@var bb[1:length(edges)]
F = lossless_system(n, ref, edges, bb, P0; parameters = bb)
Frand = lossless_system(n, ref, edges, brand, P0); Frandc = fixed(Frand)
Fcase = lossless_system(n, ref, edges, b, P0); Fcasec = fixed(Fcase)
newton_ok(Fc, x) = (res = newton(Fc, x; atol = 1e-10, max_iters = 100); is_success(res) ? res.x : nothing)
pool = Vector{Vector{ComplexF64}}()
for (seed, preset) in [(1, :default), (2, :conservative), (3, :default)]
    r = solve(Frand; start_system = :polyhedral, only_torus = true, seed = UInt32(seed), show_progress = false, threading = true,
              tracker_options = TrackerOptions(parameters = preset))
    ver = filter(!isnothing, map(x -> newton_ok(Frandc, x), solutions(r; only_nonsingular = false)))
    global pool = unique_points(vcat(pool, convert(Vector{Vector{ComplexF64}}, ver)); atol = 1e-8)
    println("random b, seed ", seed, ": ", length(pool), " of ", bkk); flush(stdout)
    length(pool) == bkk && break
end
df = DataFrame(); for k in 1:n-1; df[!, "re_$k"] = [real(x[k]) for x in pool]; df[!, "im_$k"] = [imag(x[k]) for x in pool]; end
CSV.write(stem * "_random_b_solutions.csv", df)
r = solve(F, pool; start_parameters = brand, target_parameters = ComplexF64.(b), show_progress = false, threading = true,
          tracker_options = TrackerOptions(parameters = :conservative, extended_precision = true))
res = path_results(r)
println("homotopy in b (extended precision): paths ", length(res), " nonsingular ", nsolutions(r), " singular ", nsingular(r),
        " failed ", length(failed(r)), " at infinity ", nat_infinity(r)); flush(stdout)
ends = [solution(x) for x in res]
ok = [is_success(x) && is_finite(x) for x in res]
ver = [ok[k] ? newton_ok(Fcasec, ends[k]) : nothing for k in eachindex(res)]
verified = [v for v in ver if !isnothing(v)]
u8 = unique_points(convert(Vector{Vector{ComplexF64}}, verified); atol = 1e-8)
u12 = unique_points(convert(Vector{Vector{ComplexF64}}, verified); atol = 1e-12)
println("Newton-verified endpoints ", length(verified), "; distinct at 1e-8: ", length(u8), "; at 1e-12: ", length(u12)); flush(stdout)
# paths whose endpoint failed verification
for k in eachindex(res)
    if isnothing(ver[k])
        x = ends[k]
        println("path ", k, ": return code ", res[k].return_code, ", accuracy ", accuracy(res[k]), ", |V| = ", round.(abs.(x), sigdigits = 3),
                ", residual ", norm(Fcasec(x)), ", smallest singular value of dF ", round(svdvals(jacobian(Fcasec, x))[end], sigdigits = 3)); flush(stdout)
    end
end
# duplicate groups among the verified endpoints at 1e-8
groups = Dict{Int, Vector{Int}}()
vidx = [k for k in eachindex(res) if !isnothing(ver[k])]
for k in vidx
    j = findfirst(y -> norm(ver[k] - y) < 1e-6, u8)
    push!(get!(groups, j, Int[]), k)
end
for (j, ks) in groups
    if length(ks) > 1
        x = u8[j]
        println("shared endpoint: paths ", ks, ", |V| = ", round.(abs.(x), sigdigits = 3), ", smallest singular value of dF ", round(svdvals(jacobian(Fcasec, x))[end], sigdigits = 3),
                ", pairwise distances of the raw endpoints ", [round(norm(ends[a] - ends[c]), sigdigits = 2) for a in ks for c in ks if a < c]); flush(stdout)
    end
end
