# Are the six solutions of the fourteen-bus system that the polyhedral solves never find at the
# generic injection p0 (149,562 of the mixed volume 149,568) real losses or path jumps? With random
# complex susceptances every polyhedral solve reaches 149,568 (generic_random_susceptances.jl).
# So: solve completely at random complex susceptances b_rand and the SAME injection p0, then carry
# every solution by a parameter homotopy in the susceptances from b_rand to the case's real b at
# fixed p0, verify the endpoints by Newton's method and compare with the saved 149,562 (2026-09-30).
# Run:  julia --project=. susceptance_homotopy.jl ../data/ieee14_lossless.json ../results/ieee14_lossless_solutions
using HomotopyContinuation, JSON, CSV, DataFrames, LinearAlgebra, Random
include("lossless_system.jl")
d = JSON.parsefile(ARGS[1]); stem = ARGS[2]
n, ref = d["n"], d["ref"] + 1
edges = [(e[1] + 1, e[2] + 1) for e in d["edges"]]; b = Float64.(d["b"])
free = [i for i in 1:n if i != ref]; idx = Dict(i => k for (k, i) in enumerate(free))
g = JSON.parsefile(stem * "_generic_p0.json")
p0 = ComplexF64.(g["re"]) .+ im .* ComplexF64.(g["im"]); bkk = g["bkk"]
P0 = [i == ref ? 0 : p0[idx[i]] for i in 1:n]
Random.seed!(3)
brand = randn(ComplexF64, length(edges))
# family in the susceptances
@var bb[1:length(edges)]
F = lossless_system(n, ref, edges, bb, P0; parameters = bb)
Frand = lossless_system(n, ref, edges, brand, P0); Frandc = fixed(Frand)
Fcase = lossless_system(n, ref, edges, b, P0); Fcasec = fixed(Fcase)
newton_ok(Fc, x) = (res = newton(Fc, x; atol = 1e-10, max_iters = 50); is_success(res) ? res.x : nothing)
pool = Vector{Vector{ComplexF64}}()
for (seed, preset) in [(1, :default), (2, :conservative), (3, :default)]
    t0 = time()
    r = solve(Frand; start_system = :polyhedral, only_torus = true, seed = UInt32(seed), show_progress = false,
              threading = true, tracker_options = TrackerOptions(parameters = preset))
    ver = filter(!isnothing, map(x -> newton_ok(Frandc, x), solutions(r; only_nonsingular = false)))
    global pool = unique_points(vcat(pool, convert(Vector{Vector{ComplexF64}}, ver)); atol = 1e-8)
    println("random b, seed ", seed, ": pooled Newton-verified distinct ", length(pool), " of ", bkk, "  [", round(time() - t0, digits = 1), " s]"); flush(stdout)
    length(pool) == bkk && break
end
t0 = time()
r = solve(F, pool; start_parameters = brand, target_parameters = ComplexF64.(b), show_progress = false, threading = true,
          tracker_options = TrackerOptions(parameters = :conservative))
res = path_results(r)
println("homotopy in b: paths ", length(res), " nonsingular ", nsolutions(r), " singular ", nsingular(r), " failed ", length(failed(r)),
        " at infinity ", nat_infinity(r), "  [", round(time() - t0, digits = 1), " s]"); flush(stdout)
ends = filter(!isnothing, map(x -> newton_ok(Fcasec, solution(x)), filter(x -> is_success(x) && is_finite(x), res)))
ends = unique_points(convert(Vector{Vector{ComplexF64}}, ends); atol = 1e-8)
println("Newton-verified distinct endpoints at the case's susceptances: ", length(ends), " of ", bkk); flush(stdout)
gen = CSV.read(stem * "_generic.csv", DataFrame)
saved = [ComplexF64[gen[r, "re_$k"] + im * gen[r, "im_$k"] for k in 1:n-1] for r in 1:nrow(gen)]
new = [x for x in ends if all(norm(x - y) > 1e-6 for y in saved[max(1, 1):end] if abs(norm(y) - norm(x)) < 1e-3)]
println("endpoints not among the saved 149,562 (norm-prefiltered): ", length(new)); flush(stdout)
for x in new
    println("  |V| = ", round.(abs.(x), sigdigits = 3), "  smallest singular value of the Jacobian ", round(svdvals(jacobian(Fcasec, x))[end], sigdigits = 3))
end
union = unique_points(vcat(saved, ends); atol = 1e-8)
println("union of saved and homotopy endpoints: ", length(union), " of ", bkk); flush(stdout)
if length(union) > length(saved)
    df = DataFrame()
    for k in 1:n-1
        df[!, "re_$k"] = [real(x[k]) for x in union]; df[!, "im_$k"] = [imag(x[k]) for x in union]
    end
    CSV.write(stem * "_generic_completed.csv", df)
    println("wrote ", stem, "_generic_completed.csv with ", length(union), " solutions")
end
