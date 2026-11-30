# A complete solve of the AC power flow of the IEEE 14-bus system with its actual bus types, by the
# polyhedral homotopy in the complex form of Chen & Mehta 2018, system (5): the voltages v_i and their
# conjugates u_i are taken as independent unknowns. With S_i(v, u) = sum_k conj(Y_ik) v_i u_k the
# equations are
#   S_i = p_i + j q_i and its conjugate form sum_k Y_ik u_i v_k = p_i - j q_i   at a load bus,
#   (S_i + conjugate form) / 2 = p_i and v_i u_i = |V_i|^2                        at a generator bus,
# 26 equations in 26 unknowns. The mixed volume of this form is 211,320 for these bus types, against
# the 49,283,072 of the rectangular form with every bus a load bus (Mehta, Nguyen & Turitsyn 2016,
# Table I), which is why solve_ac.jl resorted to monodromy; here every path of the polyhedral homotopy
# (Huber & Sturmfels 1995; `solve` with start_system = :polyhedral of HomotopyContinuation.jl,
# Breiding & Timme 2018) is tracked, so the solutions found are all of them up to failed paths.
#
# The linear change of unknowns e_i = (v_i + u_i) / 2, f_i = (v_i - u_i) / (2j) carries a solution
# to one of the rectangular system of ac_system.jl and back, so both forms have the same solutions,
# and a solution is real (a state of the grid) exactly when u_i = conj(v_i) at every bus. The
# endpoints are stored in the rectangular unknowns, in the format of solve_ac.jl, so that
# certify_ac.jl certifies them as it does the monodromy set.
#
# One call tracks the paths for one random seed and pools the endpoints with those already stored:
#   julia -t 8 --project=. solve_ac_polyhedral.jl ../data/ieee14_ac.json ../results/ieee14_ac_solutions_polyhedral.jls <seed> [monodromy set]
# A path that fails for one seed is usually tracked for another, so the call is repeated with a
# second seed. With the optional fourth argument the pooled set is compared with the set of
# solve_ac.jl.
using Serialization

data_file, out_file, seed = ARGS[1], ARGS[2], parse(Int, ARGS[3])
include("ac_system.jl")                       # the rectangular system F, its parameters p_real, the bus sets

Y = G .+ im .* B
@var v[1:n] u[1:n]
Vc(i) = i == ref ? vset[ref] : v[i]
Uc(i) = i == ref ? vset[ref] : u[i]
S(i) = sum(conj(Y[i, k]) * Vc(i) * Uc(k) for k in 1:n if Y[i, k] != 0)
Sbar(i) = sum(Y[i, k] * Uc(i) * Vc(k) for k in 1:n if Y[i, k] != 0)
ceqs = []
for i in pq
    push!(ceqs, S(i) - (p_spec[i] + im * q_spec[i]))
    push!(ceqs, Sbar(i) - (p_spec[i] - im * q_spec[i]))
end
for i in pv
    push!(ceqs, (S(i) + Sbar(i)) / 2 - p_spec[i])
    push!(ceqs, Vc(i) * Uc(i) - vset[i]^2)
end
Fc = System(ceqs; variables = vcat([v[i] for i in free], [u[i] for i in free]))
m = length(free)
mv = redirect_stderr(devnull) do               # the progress display of the mixed volume goes to stderr
    mixed_volume(Fc)
end
println("complex form, $(length(pv)) generator and $(length(pq)) load buses: mixed volume $mv"); flush(stdout)

t = @elapsed r = solve(Fc; start_system = :polyhedral, only_torus = true, seed = UInt32(seed), show_progress = false)
println("seed $seed: paths $(length(path_results(r))), nonsingular $(nnonsingular(r)), singular $(nsingular(r)), ",
        "failed $(nfailed(r)), at infinity $(nat_infinity(r))  [$(round(t, digits = 1)) s]"); flush(stdout)

to_rect(s) = vcat((s[1:m] .+ s[m+1:2m]) ./ 2, (s[1:m] .- s[m+1:2m]) ./ (2im))
new = [to_rect(s) for s in solutions(r; only_nonsingular = false)]
res = maximum(maximum(abs.(F(x, p_real))) for x in new)
println("largest residual of the endpoints in the rectangular system: $(round(res, sigdigits = 2))")
old = isfile(out_file) ? deserialize(out_file) : Vector{ComplexF64}[]
pooled = unique_points(vcat(old, new))
nreal = count(x -> maximum(abs.(imag.(x))) < 1e-8, pooled)
println("pooled with $(length(old)) stored: $(length(pooled)) distinct of the bound $mv, $nreal of them real"); flush(stdout)
tmp = out_file * ".tmp"; serialize(tmp, pooled); Base.Filesystem.rename(tmp, out_file)

if length(ARGS) >= 4
    mono = deserialize(ARGS[4])
    both = unique_points(vcat(pooled, mono))
    println("monodromy set of solve_ac.jl: $(length(mono)) solutions, $(length(both) - length(pooled)) of them not among the pooled ones")
end
