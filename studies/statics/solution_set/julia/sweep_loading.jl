# Loading sweep for the lossless IEEE 14 model: real equilibria as a function of the injection
# scale lambda, P(lambda) = lambda * P_base.
#
# Only the ratio of injections to couplings matters up to a global scale (dividing the flow
# equations by kappa turns b -> b/kappa into P -> P/kappa), so lambda covers uniform loading and
# uniform coupling changes at once: lambda = 0 is the identical-oscillator (zero-injection) case
# studied by Delabays et al. 2016 and Manik et al. 2017, lambda = 1 the base case of solve_lossless.jl,
# and large lambda approaches the loadability limit where the last real equilibrium vanishes.
# Mehta et al. 2015, Sec. III and Fig. 5, run the same kind of sweep over the coupling K.
#
# Method: parameter homotopy (Mehta et al. 2015, Sec. II) from the generic complex parameter p0
# with its complete solution set, saved by solve_lossless.jl, to lambda * P_base for every lambda of
# the grid; the unit-torus endpoints are the real equilibria and are written per lambda.
#
# Usage: julia --project=. sweep_loading.jl ../data/ieee14_lossless.json ../results/ieee14_lossless_solutions ../results/sweep

using HomotopyContinuation, JSON, CSV, DataFrames, LinearAlgebra

include("lossless_system.jl")

infile, base, outdir = ARGS[1], ARGS[2], ARGS[3]
mkpath(outdir)
d = JSON.parsefile(infile)
n, ref = d["n"], d["ref"] + 1
edges = [(e[1] + 1, e[2] + 1) for e in d["edges"]]
b = Float64.(d["b"]); Pbase = Float64.(d["P"])
free = [i for i in 1:n if i != ref]
idx = Dict(i => k for (k, i) in enumerate(free))

@var p[1:n-1]
Pvar = [i == ref ? 0 : p[idx[i]] for i in 1:n]
F = lossless_system(n, ref, edges, b, Pvar; parameters = p)

g = JSON.parsefile(base * "_generic_p0.json")
p0 = ComplexF64.(g["re"]) .+ im .* ComplexF64.(g["im"])
gen = CSV.read(base * "_generic.csv", DataFrame)
starts = [ComplexF64[gen[r, "re_$k"] + im * gen[r, "im_$k"] for k in 1:n-1] for r in 1:nrow(gen)]
println("loaded ", length(starts), " generic solutions (bound ", g["bkk"], ")"); flush(stdout)

topts = TrackerOptions(parameters = :conservative)
onunit(z) = maximum(abs.(abs.(z) .- 1)) < 1e-6
lambdas = vcat(0.0:0.1:0.9, 1.0:0.25:3.0, 3.5:0.5:8.0, 8.1:0.1:9.5)
# resume: keep the rows of an earlier summary and skip the lambdas already written
sumfile = joinpath(outdir, "summary.csv")
summary = isfile(sumfile) ? CSV.read(sumfile, DataFrame) : DataFrame(lambda = Float64[], nonsingular = Int[], singular = Int[], failed = Int[], real = Int[])
for λ in lambdas
    λ in summary.lambda && continue
    t0 = time()
    r = solve(F, starts; start_parameters = p0, target_parameters = λ .* Pbase[free], show_progress = false,
              threading = true, tracker_options = topts)
    finite = results(r; only_finite = true)
    zreal = [solution(x) for x in finite if onunit(solution(x))]
    zs = isempty(zreal) ? zreal : unique_points(zreal; atol = 1e-8)
    push!(summary, (λ, nsolutions(r), nsingular(r), length(failed(r)), length(zs)))
    rows = DataFrame()
    for (k, z) in enumerate(zs)
        θ = zeros(n)
        for i in free
            θ[i] = angle(z[idx[i]])
        end
        push!(rows, (; solution = k, [Symbol("theta_$(i-1)") => θ[i] for i in 1:n]...))
    end
    CSV.write(joinpath(outdir, "lambda_$(λ).csv"), rows)
    println("lambda ", λ, ": nonsingular ", nsolutions(r), ", singular ", nsingular(r), ", failed ", length(failed(r)),
            ", real ", length(zs), "  [", round(time() - t0, digits = 1), " s]"); flush(stdout)
    sort!(summary, :lambda); CSV.write(sumfile, summary)
    length(zs) == 0 && λ > 1 && break
end
println("done"); flush(stdout)
