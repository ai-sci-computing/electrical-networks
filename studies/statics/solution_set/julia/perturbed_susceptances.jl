# Is the fourteen-bus shortfall of six an exact relation among the case's susceptances? The
# same generic injection p0, the susceptances multiplied by (1 + 0.01 * u) with u uniform on
# [-1, 1] (real, seeded), two polyhedral solves pooled and Newton-verified (2026-09-30).
using HomotopyContinuation, JSON, LinearAlgebra, Random
include("lossless_system.jl")
d = JSON.parsefile(ARGS[1]); stem = ARGS[2]
n, ref = d["n"], d["ref"] + 1
edges = [(e[1] + 1, e[2] + 1) for e in d["edges"]]; b = Float64.(d["b"])
free = [i for i in 1:n if i != ref]; idx = Dict(i => k for (k, i) in enumerate(free))
g = JSON.parsefile(stem * "_generic_p0.json")
p0 = ComplexF64.(g["re"]) .+ im .* ComplexF64.(g["im"]); bkk = g["bkk"]
P0 = [i == ref ? 0 : p0[idx[i]] for i in 1:n]
Random.seed!(11)
bp = b .* (1 .+ 0.01 .* (2 .* rand(length(b)) .- 1))
F0 = lossless_system(n, ref, edges, bp, P0); F0c = fixed(F0)
newton_ok(x) = (res = newton(F0c, x; atol = 1e-10, max_iters = 50); is_success(res) ? res.x : nothing)
pool = Vector{Vector{ComplexF64}}()
for (seed, preset) in [(1, :default), (2, :conservative)]
    t0 = time()
    r = solve(F0; start_system = :polyhedral, only_torus = true, seed = UInt32(seed), show_progress = false,
              threading = true, tracker_options = TrackerOptions(parameters = preset))
    ver = filter(!isnothing, map(newton_ok, solutions(r; only_nonsingular = false)))
    global pool = unique_points(vcat(pool, convert(Vector{Vector{ComplexF64}}, ver)); atol = 1e-8)
    println("perturbed real susceptances, seed ", seed, " (", preset, "): nonsingular ", nsolutions(r), ", singular ", nsingular(r),
            ", failed ", length(failed(r)), "; pooled Newton-verified distinct ", length(pool), " of ", bkk, "  [", round(time() - t0, digits = 1), " s]"); flush(stdout)
    length(pool) == bkk && break
end
println("final count with the susceptances perturbed by one percent: ", length(pool), " of ", bkk); flush(stdout)
