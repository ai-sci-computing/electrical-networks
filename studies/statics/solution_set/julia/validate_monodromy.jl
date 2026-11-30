# Validation of the monodromy approach on small graphs: the complete polyhedral solve
# (every BKK path tracked) and monodromy must agree on the number of finite solutions.
using HomotopyContinuation, LinearAlgebra, Random

function lossless_system(n, edges, b)
    ref = 1; free = 2:n; idx = Dict(i => i - 1 for i in free)
    @var s[1:n-1] c[1:n-1] p[1:n-1]
    S(i) = i == ref ? 0.0 : s[idx[i]]; C(i) = i == ref ? 1.0 : c[idx[i]]
    flow = Dict(i => 0 * s[1] for i in free)
    for (l, (i, j)) in enumerate(edges)
        term = b[l] * (S(i) * C(j) - C(i) * S(j))
        i != ref && (flow[i] += term); j != ref && (flow[j] -= term)
    end
    eqs = vcat([p[idx[i]] - flow[i] for i in free], [s[k]^2 + c[k]^2 - 1 for k in 1:n-1])
    System(eqs; variables = vcat(s, c), parameters = p), vcat(s, c), p
end

function compare(name, n, edges, b; seed = 1)
    F, x, p = lossless_system(n, edges, b)
    Random.seed!(seed)
    ptarget = randn(n - 1); ptarget = ptarget .- 0.0        # generic real injections
    # complete solve at the target by polyhedral homotopy
    Ft = fix_parameters(F, ptarget)
    bkk = paths_to_track(Ft; start_system = :polyhedral)
    r1 = solve(Ft; start_system = :polyhedral, show_progress = false)
    # monodromy at a generic complex parameter, then parameter homotopy to the target
    s0 = randn(ComplexF64, n - 1); x0 = vcat(s0, sqrt.(1 .- s0 .^ 2))
    p0 = -evaluate(System(F.expressions[1:n-1]; variables = x, parameters = p), x0, zeros(ComplexF64, n - 1))
    m = monodromy_solve(F, x0, p0; show_progress = false, max_loops_no_progress = 20)
    r2 = solve(F, solutions(m); start_parameters = p0, target_parameters = ptarget, show_progress = false)
    println(rpad(name, 12), " BKK ", lpad(bkk, 7), "  polyhedral: ", nsolutions(r1), " (", nreal(r1), " real)",
            "  monodromy: ", nsolutions(m), " -> ", nsolutions(r2), " (", nreal(r2), " real)")
end

compare("triangle", 3, [(1, 2), (2, 3), (1, 3)], [1.0, 2.0, 1.5])
compare("ring5", 5, [(1, 2), (2, 3), (3, 4), (4, 5), (1, 5)], [1.0, 1.2, 0.8, 1.1, 0.9])
compare("ring6+chord", 6, [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (1, 6), (1, 4)], [1.0, 1.2, 0.8, 1.1, 0.9, 1.3, 0.7])
compare("K4", 4, [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)], [1.0, 1.1, 0.9, 1.2, 0.8, 1.05])
