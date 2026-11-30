# Validation of the polyhedral torus solve on small graphs against known counts:
#   * tree on N nodes: 2^(N-1) equilibria (each branch flow b sin(eta) = f has two solutions
#     eta when |f| < b; with complex solutions counted, always two) - the count for a path;
#   * triangle (= K_3): C(4,2) = 6, the complete-graph count C(2(N-1), N-1) of Baillieul & Byrnes 1982;
#   * K_4: C(6,3) = 20 (the same count);
#   * cycles and cycle-plus-chord: agreement with the (s, c)-formulation solve of
#     validate_monodromy.jl (30 for the 5-cycle, 72 for the 6-cycle with one chord).
# Prints torus BKK bound and torus solution count; the two must agree (bound attained).
using HomotopyContinuation
include("lossless_system.jl")

function check(name, n, edges, b, expected)
    F = lossless_system(n, 1, edges, b, fill(0.3, n))
    bk = paths_to_track(F; start_system = :polyhedral, only_torus = true)
    r = solve(F; start_system = :polyhedral, only_torus = true, show_progress = false)
    ok = nsolutions(r) == expected && bk == expected ? "ok" : "MISMATCH"
    println(rpad(name, 10), " torus BKK ", lpad(bk, 4), "  solutions ", lpad(nsolutions(r), 4), "  expected ", lpad(expected, 4), "  ", ok)
end
check("path4", 4, [(1, 2), (2, 3), (3, 4)], [1.0, 1.1, 0.9], 8)
check("star5", 5, [(1, 2), (1, 3), (1, 4), (1, 5)], [1.0, 1.1, 0.9, 1.2], 16)
check("triangle", 3, [(1, 2), (2, 3), (1, 3)], [1.0, 2.0, 1.5], 6)
check("K4", 4, [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)], [1.0, 1.1, 0.9, 1.2, 0.8, 1.05], 20)
check("ring5", 5, [(1, 2), (2, 3), (3, 4), (4, 5), (1, 5)], [1.0, 1.2, 0.8, 1.1, 0.9], 30)
check("ring6+ch", 6, [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (1, 6), (1, 4)], [1.0, 1.2, 0.8, 1.1, 0.9, 1.3, 0.7], 72)
