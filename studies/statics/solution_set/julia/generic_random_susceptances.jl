# Is the mixed volume 149,568 attained when the susceptances are generic complex numbers too
# (every coefficient of the structured family random), or does the family stop short because
# each susceptance sits in two equations? Polyhedral solves at random complex b and p, pooled
# over seeds, Newton-verified, then monodromy (2026-09-30).
# Run:  julia --project=. generic_random_susceptances.jl ../data/ieee14_lossless.json
using HomotopyContinuation, JSON, LinearAlgebra, Random
include("lossless_system.jl")
d = JSON.parsefile(ARGS[1])
n, ref = d["n"], d["ref"] + 1
edges = [(e[1] + 1, e[2] + 1) for e in d["edges"]]
free = [i for i in 1:n if i != ref]; idx = Dict(i => k for (k, i) in enumerate(free))
Random.seed!(7)
bc = randn(ComplexF64, length(edges)); p0 = randn(ComplexF64, n - 1)
P0 = [i == ref ? 0 : p0[idx[i]] for i in 1:n]
F0 = lossless_system(n, ref, edges, bc, P0); F0c = fixed(F0)
bkk = paths_to_track(F0; start_system = :polyhedral, only_torus = true)
println("random complex susceptances and injections; mixed volume ", bkk); flush(stdout)
newton_ok(x) = (res = newton(F0c, x; atol = 1e-10, max_iters = 50); is_success(res) ? res.x : nothing)
pool = Vector{Vector{ComplexF64}}()
for (seed, preset) in [(1, :default), (2, :conservative), (3, :default), (4, :conservative)]
    t0 = time()
    r = solve(F0; start_system = :polyhedral, only_torus = true, seed = UInt32(seed), show_progress = false,
              threading = true, tracker_options = TrackerOptions(parameters = preset))
    ver = filter(!isnothing, map(newton_ok, solutions(r; only_nonsingular = false)))
    global pool = unique_points(vcat(pool, convert(Vector{Vector{ComplexF64}}, ver)); atol = 1e-8)
    println("seed ", seed, " (", preset, "): nonsingular ", nsolutions(r), ", singular ", nsingular(r), ", failed ", length(failed(r)),
            "; pooled Newton-verified distinct ", length(pool), " of ", bkk, "  [", round(time() - t0, digits = 1), " s]"); flush(stdout)
    length(pool) == bkk && break
end
if length(pool) < bkk
    @var p[1:n-1]
    Pvar = [i == ref ? 0 : p[idx[i]] for i in 1:n]
    F = lossless_system(n, ref, edges, bc, Pvar; parameters = p)
    t0 = time()
    mres = monodromy_solve(F, pool, p0; target_solutions_count = bkk, max_loops_no_progress = 10, show_progress = false, threading = true)
    println("monodromy: ", nsolutions(mres), " of ", bkk, "  [", round(time() - t0, digits = 1), " s]"); flush(stdout)
end
println("final count with random complex susceptances: ", max(length(pool), bkk == length(pool) ? bkk : length(pool)), " of ", bkk); flush(stdout)
