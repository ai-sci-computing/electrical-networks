# Baillieul & Byrnes 1982, Table IV (p. 734): the lossless flow equations on the complete graph K_n have
# C(2(n-1), n-1) complex solutions for generic couplings, 2, 6, 20, 70, 252, 924, 3432 for n = 2..8.
# validate_polyhedral.jl checks K_3 and K_4; this script checks n = 2..8 with random couplings in [0.5, 1.5]
# and injections 0.3 (sum taken by node 1): the torus BKK bound and the number of torus solutions of the
# polyhedral solve must both equal the printed count.
# Run:  julia --project=. validate_complete_graphs.jl
using HomotopyContinuation, Random
include("lossless_system.jl")
Random.seed!(1)
for n in 2:8
    edges = [(i, j) for i in 1:n for j in i+1:n]
    b = 0.5 .+ rand(length(edges))
    F = lossless_system(n, 1, edges, b, fill(0.3, n))
    bk = paths_to_track(F; start_system = :polyhedral, only_torus = true)
    r = solve(F; start_system = :polyhedral, only_torus = true, show_progress = false)
    expected = binomial(2 * (n - 1), n - 1)
    ok = nsolutions(r) == expected && bk == expected ? "ok" : "MISMATCH"
    println("K_$n: torus BKK $bk, solutions $(nsolutions(r)), Baillieul & Byrnes Table IV $expected  $ok")
end
