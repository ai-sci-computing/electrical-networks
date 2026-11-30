# The AC power flow of the IEEE 14-bus system with its actual bus types as a parametrized polynomial
# system, shared by solve_ac.jl (monodromy) and certify_ac.jl (interval certification); the model is
# described at the top of solve_ac.jl. Expects `data_file` to be set; defines F (variables e, f at the
# buses other than the slack; parameters p at those buses, q at the PQ buses, v^2 at the PV buses),
# the case's parameters p_real, the operating point x_op, and the bus sets ref, pv, pq, free.
using HomotopyContinuation, JSON, LinearAlgebra

d = JSON.parsefile(data_file)
n = d["n"]; types = Int.(d["bus_type"])
G = hcat(Vector{Float64}.(d["G"])...)'; B = hcat(Vector{Float64}.(d["B"])...)'
G = Matrix{Float64}(G); B = Matrix{Float64}(B)
p_spec = Float64.(d["p_spec"]); q_spec = Float64.(d["q_spec"]); vset = Float64.(d["vset"])
e_op = Float64.(d["e_op"]); f_op = Float64.(d["f_op"])
ref = findfirst(==(3), types); pv = findall(==(2), types); pq = findall(==(1), types)
free = [i for i in 1:n if i != ref]
println("buses $n, slack $ref, PV $(length(pv)), PQ $(length(pq)), unknowns $(2 * length(free))")

@var e[1:n] f[1:n]
@var pp[1:n] qq[1:n] vv[1:n]           # parameters: p at free buses, q at PQ, v^2 at PV (others unused)
E(i) = i == ref ? vset[ref] : e[i]
Fv(i) = i == ref ? 0.0 : f[i]
Ire(i) = sum(G[i, j] * E(j) - B[i, j] * Fv(j) for j in 1:n)
Iim(i) = sum(G[i, j] * Fv(j) + B[i, j] * E(j) for j in 1:n)
P(i) = E(i) * Ire(i) + Fv(i) * Iim(i)
Q(i) = Fv(i) * Ire(i) - E(i) * Iim(i)
eqs = []
for i in free
    push!(eqs, P(i) - pp[i])
end
for i in pq
    push!(eqs, Q(i) - qq[i])
end
for i in pv
    push!(eqs, E(i)^2 + Fv(i)^2 - vv[i])
end
vars = vcat([e[i] for i in free], [f[i] for i in free])
pars = vcat([pp[i] for i in free], [qq[i] for i in pq], [vv[i] for i in pv])
F = System(eqs; variables = vars, parameters = pars)
p_real = vcat(p_spec[free], q_spec[pq], vset[pv] .^ 2)
x_op = vcat(e_op[free], f_op[free])
println("residual of the operating point: ", maximum(abs.(F(x_op, p_real))))
