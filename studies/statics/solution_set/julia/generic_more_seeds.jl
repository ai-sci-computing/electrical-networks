# Does the fourteen-bus generic count stop at 149,562, six below the mixed volume, or were six
# paths lost by the tracker? More polyhedral solves at the SAME generic injection p0 of
# solve_lossless.jl (seeds 5 to 10, default and conservative tracker presets), pooled with the
# saved 149,562 Newton-verified solutions and re-verified (2026-09-30).
# Run:  julia --project=. generic_more_seeds.jl ../data/ieee14_lossless.json ../results/ieee14_lossless_solutions
using HomotopyContinuation, JSON, CSV, DataFrames, LinearAlgebra, Random
include("lossless_system.jl")
infile, stem = ARGS[1], ARGS[2]
d = JSON.parsefile(infile)
n, ref = d["n"], d["ref"] + 1
edges = [(e[1] + 1, e[2] + 1) for e in d["edges"]]
b = Float64.(d["b"])
free = [i for i in 1:n if i != ref]; idx = Dict(i => k for (k, i) in enumerate(free))
g = JSON.parsefile(stem * "_generic_p0.json")
p0 = ComplexF64.(g["re"]) .+ im .* ComplexF64.(g["im"]); bkk = g["bkk"]
P0 = [i == ref ? 0 : p0[idx[i]] for i in 1:n]
F0 = lossless_system(n, ref, edges, b, P0); F0c = fixed(F0)
gen = CSV.read(stem * "_generic.csv", DataFrame)
pool = [ComplexF64[gen[r, "re_$k"] + im * gen[r, "im_$k"] for k in 1:n-1] for r in 1:nrow(gen)]
println("saved generic solutions: ", length(pool), " of ", bkk); flush(stdout)
newton_ok(x) = (res = newton(F0c, x; atol = 1e-10, max_iters = 50); is_success(res) ? res.x : nothing)
for (seed, preset) in [(5, :default), (6, :conservative), (7, :default), (8, :conservative), (9, :default), (10, :conservative)]
    t0 = time()
    r = solve(F0; start_system = :polyhedral, only_torus = true, seed = UInt32(seed), show_progress = false,
              threading = true, tracker_options = TrackerOptions(parameters = preset))
    cand = solutions(r; only_nonsingular = false)
    ver = filter(!isnothing, map(newton_ok, cand))
    before = length(pool)
    global pool = unique_points(vcat(pool, convert(Vector{Vector{ComplexF64}}, ver)); atol = 1e-8)
    println("seed ", seed, " (", preset, "): nonsingular ", nsolutions(r), ", singular ", nsingular(r), ", failed ", length(failed(r)),
            "; Newton-verified ", length(ver), "; pooled distinct ", before, " -> ", length(pool), " of ", bkk,
            "  [", round(time() - t0, digits = 1), " s]"); flush(stdout)
    length(pool) == bkk && break
end
println("final pooled distinct at p0: ", length(pool), " of ", bkk); flush(stdout)
