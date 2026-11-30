# The lossless active-power flow P_i = sum_{j ~ i} b_ij sin(theta_i - theta_j) as a polynomial
# system in the unit-complex variables z_i = exp(j theta_i), z_ref = 1 (Mehta, Daleo, Doerfler &
# Hauenstein 2015, eq. (3); Chen, Davis & Mehta 2018, Sec. 2, eq. (3)): sin(theta_i - theta_j) =
# (z_i / z_j - z_j / z_i) / 2j. Node i's equation is multiplied by z_i prod_{j ~ i} z_j so that it
# is a polynomial rather than a Laurent polynomial; this translates its Newton polytope, which
# changes neither the mixed volume (Bernstein 1975, remarks preceding Theorem A: a shift of a
# support corresponds to multiplication by an invertible monomial and leaves the root count
# unchanged) nor the solutions in the torus (C \ 0)^(N-1).
#
# `edges` are 1-based pairs, `b` the susceptances per edge, `P` the injections per node: numbers
# for a fixed system, or a vector of HomotopyContinuation variables (one per free node, the
# reference entry unused) to make the injections the parameters of the family.
using HomotopyContinuation

function lossless_system(n, ref, edges, b, P; parameters = nothing)
    free = [i for i in 1:n if i != ref]
    idx = Dict(i => k for (k, i) in enumerate(free))
    @var z[1:n-1]
    Z(i) = i == ref ? 1 : z[idx[i]]
    nb = Dict(i => Int[] for i in 1:n)
    for (i, j) in edges
        push!(nb[i], j); push!(nb[j], i)
    end
    eqs = []
    for i in free
        mono = Z(i) * prod(Z(j) for j in nb[i])
        e = P[i] * mono
        for (l, (a, c)) in enumerate(edges)
            if a == i || c == i
                j = a == i ? c : a                        # b_ij sin(theta_i - theta_j) = b_ij (z_i/z_j - z_j/z_i) / 2j
                e -= b[l] / (2im) * (Z(i) / Z(j) - Z(j) / Z(i)) * mono
            end
        end
        push!(eqs, expand(e))
    end
    parameters === nothing ? System(eqs; variables = z) : System(eqs; variables = z, parameters = parameters)
end
