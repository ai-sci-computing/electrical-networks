# The solutions of the AC power flow of the IEEE 14-bus system that solve_ac_polyhedral.jl cannot see:
# those with a voltage equal to zero. In the complex form of Chen & Mehta 2018 (voltages v_i, their
# conjugates u_i as independent unknowns) the polyhedral homotopy counts the solutions with every
# unknown nonzero. A voltage can vanish only at a load bus without injection, here bus 7, the star
# point of the three-winding transformer: its two equations are
#   v_z a(u) = 0,   u_z b(v) = 0,    a(u) = sum_k conj(Y_zk) u_k,   b(v) = sum_k Y_zk v_k,
# the voltage times the conjugate current into the bus and the conjugate of that. Besides b = a = 0
# (no current, the solutions with v_z, u_z nonzero) they are solved by
#   mode "both":  v_z = u_z = 0,
#   mode "v":     v_z = 0 and b(v) = 0 with u_z free,
#   mode "u":     u_z = 0 and a(u) = 0 with v_z free.
# Only "both" can hold real solutions (u_i = conj(v_i) at every bus). At a load bus with injection
# the product v_i (...) equals the nonzero injection, and at a generator bus v_i u_i is the squared
# setpoint, so no other voltage can vanish.
#
# With bus z at zero a generator bus whose only neighbor is z is cut off from the rest of the grid.
# If it injects no active power and its branch has no resistance, as bus 8 of the case, its active
# balance holds identically and its angle is free: every solution of the rest then stands for a
# one-parameter family of solutions of the whole system. In mode "both" such a bus is left out and
# the rest is solved alone, by the polyhedral homotopy (Huber & Sturmfels 1995; `solve` of
# HomotopyContinuation.jl, Breiding & Timme 2018). The real solutions found are checked in the
# rectangular system of ac_system.jl with the cut-off bus at several angles, and all endpoints are
# certified as distinct solutions of the reduced system (`certify`, Breiding, Rose & Timme 2023).
#
# One call tracks the paths for one seed and pools the endpoints with those already stored:
#   julia -t 8 --project=. solve_ac_zero_bus.jl ../data/ieee14_ac.json <both|v|u> <seed> ../results/ieee14_ac_zero_bus_<mode>.jls
using HomotopyContinuation, JSON, LinearAlgebra, Serialization

d = JSON.parsefile(ARGS[1]); mode = ARGS[2]; seed = parse(Int, ARGS[3]); out_file = ARGS[4]
n = d["n"]; types = Int.(d["bus_type"])
G = Matrix{Float64}(hcat(Vector{Float64}.(d["G"])...)'); B = Matrix{Float64}(hcat(Vector{Float64}.(d["B"])...)')
Y = G .+ im .* B
p = Float64.(d["p_spec"]); q = Float64.(d["q_spec"]); vset = Float64.(d["vset"])
ref = findfirst(==(3), types); pvb = findall(==(2), types); pqb = findall(==(1), types)
z = only([i for i in pqb if p[i] == 0 && q[i] == 0])
cut = mode == "both" ? [i for i in pvb if all(k == i || k == z || Y[i, k] == 0 for k in 1:n)] : Int[]
for i in cut
    (p[i] == 0 && G[i, i] == 0) || error("bus $i is cut off but its active balance does not hold identically")
end
println("load bus without injection: $z; mode $mode; cut off with it at zero: $cut")
gens = setdiff(pvb, cut)

@var v[1:n] u[1:n]
V(i) = i == ref ? vset[ref] : (i == z && mode in ("both", "v") ? 0.0 : v[i])
U(i) = i == ref ? vset[ref] : (i == z && mode in ("both", "u") ? 0.0 : u[i])
S(i) = sum(conj(Y[i, k]) * V(i) * U(k) for k in 1:n if Y[i, k] != 0)
Sbar(i) = sum(Y[i, k] * U(i) * V(k) for k in 1:n if Y[i, k] != 0)
eqs = []
for i in pqb
    i == z && continue
    push!(eqs, S(i) - (p[i] + im * q[i])); push!(eqs, Sbar(i) - (p[i] - im * q[i]))
end
for i in gens
    push!(eqs, (S(i) + Sbar(i)) / 2 - p[i]); push!(eqs, V(i) * U(i) - vset[i]^2)
end
mode == "v" && push!(eqs, sum(Y[z, k] * V(k) for k in 1:n if Y[z, k] != 0))
mode == "u" && push!(eqs, sum(conj(Y[z, k]) * U(k) for k in 1:n if Y[z, k] != 0))
vbus = [i for i in 1:n if i != ref && !(i in cut) && !(i == z && mode in ("both", "v"))]
ubus = [i for i in 1:n if i != ref && !(i in cut) && !(i == z && mode in ("both", "u"))]
Fz = System(eqs; variables = vcat([v[i] for i in vbus], [u[i] for i in ubus]))
mvol = redirect_stderr(devnull) do
    mixed_volume(Fz)
end
println("equations $(length(eqs)), unknowns $(length(vbus) + length(ubus)), mixed volume $mvol"); flush(stdout)
if mvol == 0
    println("no solution with the remaining unknowns nonzero"); exit()
end

t = @elapsed r = solve(Fz; start_system = :polyhedral, only_torus = true, seed = UInt32(seed), show_progress = false)
println("seed $seed: paths $(length(path_results(r))), nonsingular $(nnonsingular(r)), singular $(nsingular(r)), ",
        "failed $(nfailed(r)), at infinity $(nat_infinity(r))  [$(round(t, digits = 1)) s]"); flush(stdout)
old = isfile(out_file) ? deserialize(out_file) : Vector{ComplexF64}[]
pooled = unique_points(vcat(old, solutions(r; only_nonsingular = false)))
tmp = out_file * ".tmp"; serialize(tmp, pooled); Base.Filesystem.rename(tmp, out_file)
C = certify(Fz, pooled; show_progress = false)
println("pooled with $(length(old)) stored: $(length(pooled)) distinct of the bound $mvol; certified $(ncertified(C)), distinct certified $(ndistinct_certified(C))")
flush(stdout)

if mode == "both"
    m = length(vbus)
    reals = filter(s -> maximum(abs.(s[m+1:2m] .- conj.(s[1:m]))) < 1e-8, pooled)
    println("real among them (u = conj(v) at every bus): $(length(reals))")
    order, zbus, cbus, found = vbus, z, cut, reals
    data_file = ARGS[1]
    include(joinpath(@__DIR__, "ac_system.jl"))            # the rectangular system F, p_real, free, vset
    for (k, s) in enumerate(found)
        println("  solution $k: magnitudes at the buses $order ", round.(abs.(s[1:m]), digits = 3),
                ", angles (degrees) ", round.(rad2deg.(angle.(s[1:m])), digits = 1))
        worst = 0.0
        for phi in range(-pi, pi; length = 13)
            volt = Dict{Int,ComplexF64}(order[j] => s[j] for j in eachindex(order))
            volt[zbus] = 0.0
            for c in cbus
                volt[c] = vset[c] * cis(phi)
            end
            x = vcat([real(volt[i]) for i in free], [imag(volt[i]) for i in free])
            worst = max(worst, maximum(abs.(F(x, p_real))))
        end
        println("    largest residual in the rectangular system over 13 angles of the cut-off bus: $(round(worst, sigdigits = 2))")
    end
end
