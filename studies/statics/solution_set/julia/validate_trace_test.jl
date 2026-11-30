# Validation of the trace test (Leykin, Rodriguez & Sottile 2018; `verify_solution_completeness` of
# HomotopyContinuation.jl) on a power flow system small enough to be solved completely: four buses
# (slack, one PV, two PQ) with random line admittances, in the rectangular form of solve_ac.jl, six
# quadratic equations in six unknowns. The total-degree homotopy tracks all 2^6 = 64 paths, and its
# finite endpoints are all isolated solutions with probability one. The trace test must accept the
# complete set and reject it with one solution removed.
#
# Usage:  julia --project=. validate_trace_test.jl
using HomotopyContinuation, LinearAlgebra, Random

Random.seed!(7)
n = 4; ref = 1; pv = [2]; pq = [3, 4]; free = [2, 3, 4]
lines = [(1, 2), (2, 3), (3, 4), (4, 1), (1, 3)]
Y = zeros(ComplexF64, n, n)
for (i, j) in lines
    y = 1 / (0.01 + 0.05 * rand() + im * (0.05 + 0.2 * rand()))
    Y[i, j] -= y; Y[j, i] -= y; Y[i, i] += y; Y[j, j] += y
end
G, B = real(Y), imag(Y)
@var e[1:n] f[1:n] pp[1:n] qq[1:n] vv[1:n]
E(i) = i == ref ? 1.0 : e[i]
Fv(i) = i == ref ? 0.0 : f[i]
Ire(i) = sum(G[i, j] * E(j) - B[i, j] * Fv(j) for j in 1:n)
Iim(i) = sum(G[i, j] * Fv(j) + B[i, j] * E(j) for j in 1:n)
eqs = vcat([E(i) * Ire(i) + Fv(i) * Iim(i) - pp[i] for i in free],
           [Fv(i) * Ire(i) - E(i) * Iim(i) - qq[i] for i in pq],
           [E(i)^2 + Fv(i)^2 - vv[i] for i in pv])
F = System(eqs; variables = vcat(e[free], f[free]), parameters = vcat(pp[free], qq[pq], vv[pv]))
p0 = [0.4, -0.6, -0.5, -0.2, -0.15, 1.02^2]                # generation at bus 2, loads at 3 and 4
res = solve(F; target_parameters = p0, start_system = :total_degree, show_progress = false)
sols = solutions(res)
println("total degree: $(length(sols)) finite solutions of 64 paths, $(nreal(res)) real")
C = certify(F, sols, p0; show_progress = false)
println("certified distinct: $(ndistinct_certified(C))")
full = verify_solution_completeness(F, sols, p0; show_progress = false)
short = verify_solution_completeness(F, sols[1:end-1], p0; show_progress = false)
println("trace test on the complete set: $full; with one solution removed: $short")
@assert full === true && short === false
println("validation passed")
