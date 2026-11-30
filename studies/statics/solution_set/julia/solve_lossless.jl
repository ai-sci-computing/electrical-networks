# All equilibria of the lossless power flow on a graph by polyhedral homotopy continuation.
#
# Model: P_i = sum_j b_ij sin(theta_i - theta_j), voltage magnitudes
# fixed at 1, reference angle theta_ref = 0, written as a polynomial system in z_i = exp(j theta_i)
# (see lossless_system.jl). Real equilibria are the torus solutions with |z_i| = 1 for all i
# (then 1/z_i is the conjugate of z_i and the equations are the real ones).
#
# Method, in the two phases of Mehta et al. 2015, Sec. II ("ab initio" solve at a random complex
# parameter, then "parameter homotopy" to every parameter value of interest), with the software
# HomotopyContinuation.jl (Breiding & Timme 2018):
#   1. At a generic complex injection vector p0, solve by the polyhedral homotopy of Huber &
#      Sturmfels 1995 (Sec. 3, the deformation (3.2) built from a mixed subdivision; Algorithm 4.1),
#      restricted to the torus (`start_system = :polyhedral, only_torus = true` in
#      HomotopyContinuation.jl, Breiding & Timme 2018). The number of paths tracked is the BKK
#      bound, the mixed volume of the Newton polytopes: by Bernstein's theorem (Bernstein 1975,
#      Thm. A; Huber & Sturmfels 1995, Thm. 1.1) it is the exact number of isolated torus solutions
#      for coefficients in general position. Our coefficients are not in general position in
#      Bernstein's sense (each susceptance b_ij appears in the equations of both i and j), so the
#      count may fall short of the bound; by Bernstein 1975, Thm. B, it does so exactly when some
#      facial system has a torus root. A monodromy completion (step 1b; the method of Duff et al.
#      2019, `monodromy_solve` in HomotopyContinuation.jl) from the solutions found either reaches
#      the bound, which certifies completeness, or stalls at the count for these couplings.
#   2. A parameter homotopy carries every solution from p0 to the target injections P. There the
#      parameters are not generic: endpoints may coincide (singular) or leave the torus; the
#      statistics are reported and the real endpoints are deduplicated.
# Chen, Davis & Mehta 2018 prove the bound is attained for generic couplings on trees and cycles
# (Thms. 6 and 16); validate_polyhedral.jl checks that it is attained on the small test graphs.
#
# Usage:  julia --project=. solve_lossless.jl ../data/ieee14_lossless.json ../results/ieee14_lossless_solutions.csv

using HomotopyContinuation, JSON, CSV, DataFrames, LinearAlgebra, Random

include("lossless_system.jl")

infile, outfile = ARGS[1], ARGS[2]
d = JSON.parsefile(infile)
n, ref = d["n"], d["ref"] + 1                         # Julia is 1-based
edges = [(e[1] + 1, e[2] + 1) for e in d["edges"]]
b = Float64.(d["b"]); Ptarget = Float64.(d["P"])
free = [i for i in 1:n if i != ref]
idx = Dict(i => k for (k, i) in enumerate(free))

@var p[1:n-1]
Pvar = [i == ref ? 0 : p[idx[i]] for i in 1:n]
F = lossless_system(n, ref, edges, b, Pvar; parameters = p)
println("variables ", n - 1, ", equations ", length(F.expressions)); flush(stdout)

t0 = time()
bkk = paths_to_track(lossless_system(n, ref, edges, b, Ptarget); start_system = :polyhedral, only_torus = true)
println("torus BKK bound (paths to track): ", bkk, "  [", round(time() - t0, digits = 1), " s]"); flush(stdout)

# step 1: complete solve at a generic complex parameter point, with the conservative
# tracker preset (smaller steps, tighter accuracy) because the susceptances span a factor 13.
# A path can fail (step size underflow or corrector divergence where two solution curves
# nearly collide or a coordinate runs toward the torus boundary), and an endpoint can be
# flagged singular when its condition number is large. Both depend on the random complex
# direction gamma of the deformation and on the random lifting of the mixed subdivision
# (Huber & Sturmfels 1995, Sec. 3), so the solve is repeated with different seeds and all
# finite endpoints are pooled; every pooled point is then verified by Newton's method on the
# fixed system (converged, absolute accuracy below 1e-10) and deduplicated.
Random.seed!(1)
p0 = randn(ComplexF64, n - 1)
P0 = [i == ref ? 0 : p0[idx[i]] for i in 1:n]
F0 = lossless_system(n, ref, edges, b, P0)
topts = TrackerOptions(parameters = :conservative)
pool = Vector{Vector{ComplexF64}}()
for seed in 1:4
    t0 = time()
    r = solve(F0; start_system = :polyhedral, only_torus = true, seed = UInt32(seed), show_progress = false,
              threading = true, tracker_options = topts)
    append!(pool, solutions(r; only_nonsingular = false))
    global pool = unique_points(pool; atol = 1e-8)
    println("polyhedral solve at p0, seed ", seed, ": nonsingular ", nsolutions(r), ", singular ", nsingular(r), ", failed ",
            length(failed(r)), ", at infinity ", nat_infinity(r), "; pooled distinct ", length(pool), " of ", bkk,
            "  [", round(time() - t0, digits = 1), " s]"); flush(stdout)
    length(pool) == bkk && break
end
F0c = fixed(F0)                                        # compile once; newton(F0, x) would recompile per call
t0 = time()
newton_ok(x) = (res = newton(F0c, x; atol = 1e-10, max_iters = 50); is_success(res) ? res.x : nothing)
verified = filter(!isnothing, map(newton_ok, pool))
println("Newton verification of ", length(pool), " pooled points: ", length(verified), " converged  [", round(time() - t0, digits = 1), " s]"); flush(stdout)
verified = unique_points(convert(Vector{Vector{ComplexF64}}, verified); atol = 1e-8)
magnitudes = [maximum(abs.(x)) for x in verified]
println("Newton-verified distinct solutions at p0: ", length(verified), " of bound ", bkk,
        "; largest coordinate magnitude ", round(maximum(magnitudes), sigdigits = 3),
        ", points with a coordinate above 1e4: ", count(m -> m > 1e4, magnitudes))
println("bound attained at p0: ", length(verified) == bkk); flush(stdout)

# step 1b: monodromy completion at p0, only if the pooled solves fall short (Duff et al. 2019,
# Sec. 2.1 for the principle, Sec. 3.3 for the incremental strategy HomotopyContinuation.jl
# implements, Sec. 5.2 for stopping at a known solution count).
starts = verified
if length(verified) < bkk
    t0 = time()
    mres = monodromy_solve(F, verified, p0; target_solutions_count = bkk, max_loops_no_progress = 10,
                           show_progress = false, threading = true, tracker_options = topts)
    println("monodromy at p0: ", nsolutions(mres), " solutions (bound ", bkk, ", reached: ", nsolutions(mres) == bkk,
            ")  [", round(time() - t0, digits = 1), " s]"); flush(stdout)
    nsolutions(mres) > length(verified) && (global starts = solutions(mres))
end

# save the generic parameter point and its complete solution set for the sweeps (sweep_loading.jl)
gen = DataFrame()
for k in 1:n-1
    gen[!, "re_$k"] = [real(x[k]) for x in starts]; gen[!, "im_$k"] = [imag(x[k]) for x in starts]
end
CSV.write(replace(outfile, ".csv" => "_generic.csv"), gen)
open(replace(outfile, ".csv" => "_generic_p0.json"), "w") do io
    JSON.print(io, Dict("re" => real.(p0), "im" => imag.(p0), "bkk" => bkk, "count" => length(starts)))
end
println("saved ", length(starts), " generic solutions"); flush(stdout)

# step 2: parameter homotopy to the target injections
t0 = time()
r1 = solve(F, starts; start_parameters = p0, target_parameters = Ptarget[free], show_progress = false, threading = true,
           tracker_options = topts)
all1 = unique_points(solutions(r1; only_nonsingular = false); atol = 1e-8)
println("target P: nonsingular ", nsolutions(r1), ", singular ", nsingular(r1), ", failed ", length(failed(r1)),
        ", at infinity ", nat_infinity(r1), "; distinct finite endpoints ", length(all1), "  [", round(time() - t0, digits = 1), " s]"); flush(stdout)

# real equilibria: every |z_i| = 1; deduplicate, keep the singular flag
onunit(z) = maximum(abs.(abs.(z) .- 1)) < 1e-6
finite = results(r1; only_finite = true)
reals = [(solution(r), is_singular(r)) for r in finite if onunit(solution(r))]
zs = unique_points([z for (z, _) in reals]; atol = 1e-8)
sing = Dict(z => s for (z, s) in reals)
println("endpoints on the unit torus ", length(reals), " (singular ", count(s for (_, s) in reals), "), distinct ", length(zs)); flush(stdout)

rows = DataFrame()
for (k, z) in enumerate(zs)
    θ = zeros(n)
    for i in free
        θ[i] = angle(z[idx[i]])
    end
    push!(rows, (; solution = k, singular = sing[z], [Symbol("theta_$(i-1)") => θ[i] for i in 1:n]...))
end
CSV.write(outfile, rows)
println("wrote ", outfile, " (", nrow(rows), " real equilibria)"); flush(stdout)
