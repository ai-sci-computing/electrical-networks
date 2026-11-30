# The mixed volume of the AC power flow of the IEEE 14-bus network in the complex form of Chen & Mehta 2018,
# system (5): the voltages v_i and their conjugates u_i taken as independent variables, the equations
# sum_k conj(Y_ik) v_i u_k = S_i and sum_k Y_ik u_i v_k = conj(S_i) at every bus but the reference, with every
# bus but the reference a load bus (13 PQ buses, 26 unknowns). Their Table IX gives this bound (CCBKK) and the
# solution count as 427,680. The mixed volume depends on the supports only, so the
# coefficients are the case's admittances with every nonzero kept.
# Run:  julia --project=. mixed_volume_complex.jl ../data/ieee14_ac.json
using HomotopyContinuation, JSON
d = JSON.parsefile(ARGS[1])
n = d["n"]; types = Int.(d["bus_type"])
G = Matrix{Float64}(hcat(Vector{Float64}.(d["G"])...)'); B = Matrix{Float64}(hcat(Vector{Float64}.(d["B"])...)')
Y = G .+ im .* B
ref = findfirst(==(3), types); free = [i for i in 1:n if i != ref]
@var v[1:n] u[1:n]
V(i) = i == ref ? 1.06 : v[i]
U(i) = i == ref ? 1.06 : u[i]
S = 0.3 + 0.1im
eqs = vcat([sum(conj(Y[i, k]) * V(i) * U(k) for k in 1:n if Y[i, k] != 0) - S for i in free],
           [sum(Y[i, k] * U(i) * V(k) for k in 1:n if Y[i, k] != 0) - conj(S) for i in free])
vars = vcat([v[i] for i in free], [u[i] for i in free])
F = System(eqs; variables = vars)
t = @elapsed mv = mixed_volume(F)
println("complex form of Chen & Mehta (5), 13 PQ buses, 26 unknowns: mixed volume $mv in $(round(t, digits = 1)) s; Chen & Mehta 2018, Table IX: 427680")
