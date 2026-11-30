# The BKK bound of the AC power flow of the IEEE 14-bus network in rectangular coordinates with every bus but
# the slack a load bus (13 PQ buses, 26 unknowns e_i, f_i), the case Mehta, Nguyen & Turitsyn 2016, Table I,
# bound by 49,283,072 and Chen & Mehta 2018, Table IX, count 427,680 solutions for. The mixed
# volume depends on the supports only, so the coefficients are the case's admittances with every nonzero kept.
# Run:  julia --project=. mixed_volume_rectangular.jl ../data/ieee14_ac.json
using HomotopyContinuation, JSON
d = JSON.parsefile(ARGS[1])
n = d["n"]; types = Int.(d["bus_type"])
G = Matrix{Float64}(hcat(Vector{Float64}.(d["G"])...)'); B = Matrix{Float64}(hcat(Vector{Float64}.(d["B"])...)')
ref = findfirst(==(3), types); free = [i for i in 1:n if i != ref]
@var e[1:n] f[1:n]
E(i) = i == ref ? 1.06 : e[i]
Fv(i) = i == ref ? 0.0 : f[i]
Ire(i) = sum(G[i, j] * E(j) - B[i, j] * Fv(j) for j in 1:n)
Iim(i) = sum(G[i, j] * Fv(j) + B[i, j] * E(j) for j in 1:n)
eqs = vcat([E(i) * Ire(i) + Fv(i) * Iim(i) - 0.3 for i in free], [Fv(i) * Ire(i) - E(i) * Iim(i) - 0.1 for i in free])
vars = vcat([e[i] for i in free], [f[i] for i in free])
F = System(eqs; variables = vars)
t = @elapsed mv = mixed_volume(F)
println("rectangular form, 13 PQ buses, 26 unknowns: mixed volume (BKK bound) $mv in $(round(t, digits = 1)) s; Mehta, Nguyen & Turitsyn 2016, Table I: 49283072")
