# Mixed volume of the Newton polytopes of the lossless flow equations (HomotopyContinuation.jl,
# mixed_volume) on seventeen graphs, to compare with the adjacency-polytope bound of Chen, Davis
# & Mehta 2018 computed by ../adjacency_polytope.py (qhull). Equation i is multiplied by
# x_i prod_{j ~ i} x_j, a monomial, which translates its Newton polytope and leaves the mixed
# volume unchanged. Result 2026-09-30: equal on every graph (with the eleven small graphs of the
# Python script and the fourteen-bus graph, 29 graphs in all). The equality follows from
# T. Chen, "Unmixing the mixed volume computation" (2019), Theorem 3, condition (C), by the
# argument of his Proposition 15 transplanted to these supports.
# Run:  julia --project=. mixed_volume_vs_adjacency.jl
using HomotopyContinuation, Random
function lossless_support_system(n, edges)
    @var x[1:n-1]
    X(i) = i == 1 ? 1 : x[i-1]
    nb = Dict(i => Int[] for i in 1:n)
    for (a, b) in edges; push!(nb[a], b); push!(nb[b], a); end
    eqs = []
    for i in 2:n
        mono = X(i) * prod(X(j) for j in nb[i]); f = mono
        for j in nb[i]; f += (X(i)/X(j) - X(j)/X(i)) * mono; end
        push!(eqs, expand(f))
    end
    System(eqs; variables = x)
end
function random_connected_graph(rng, n, m)
    edges = Set{Tuple{Int,Int}}(); perm = randperm(rng, n)
    for k in 2:n
        a, b = perm[k], perm[rand(rng, 1:k-1)]; push!(edges, (min(a,b), max(a,b)))
    end
    while length(edges) < m
        a, b = rand(rng, 1:n), rand(rng, 1:n); a != b && push!(edges, (min(a,b), max(a,b)))
    end
    sort(collect(edges))
end
complete(n) = [(i, j) for i in 1:n for j in i+1:n]
bipartite(a, b) = [(i, a + j) for i in 1:a for j in 1:b]
petersen = [(1,2),(2,3),(3,4),(4,5),(5,1),(1,6),(2,7),(3,8),(4,9),(5,10),(6,8),(8,10),(10,7),(7,9),(9,6)]
cube = [(1,2),(2,3),(3,4),(4,1),(5,6),(6,7),(7,8),(8,5),(1,5),(2,6),(3,7),(4,8)]
wheel6 = [(1,j) for j in 2:6] ∪ [(j, j == 6 ? 2 : j+1) for j in 2:6]
# the adjacency-polytope bounds below were computed by ../adjacency_polytope.py on the same edge lists
expected = Dict("K5" => 70, "K6" => 252, "K_{3,3}" => 108, "K_{2,4}" => 80, "cube" => 744, "wheel of 5 spokes" => 152, "Petersen" => 7560)
for (name, n, e) in [("K5", 5, complete(5)), ("K6", 6, complete(6)), ("K_{3,3}", 6, bipartite(3,3)), ("K_{2,4}", 6, bipartite(2,4)),
                     ("cube", 8, cube), ("wheel of 5 spokes", 6, wheel6), ("Petersen", 10, petersen)]
    mv = mixed_volume(lossless_support_system(n, e))
    println(rpad(name, 20), " n=", n, " m=", length(e), " mixed volume ", mv, " adjacency polytope bound ", expected[name])
    @assert mv == expected[name]
end
rng = MersenneTwister(1)
ap_random = [88, 136, 192, 412, 352, 1168, 1248, 2240, 7272, 47448]   # ../adjacency_polytope.py on the graphs below (seed 1)
for (k, (n, m)) in enumerate([(6, 8), (6, 10), (7, 9), (7, 12), (8, 10), (8, 14), (9, 12), (10, 13), (10, 18), (12, 20)])
    edges = random_connected_graph(rng, n, m)
    mv = mixed_volume(lossless_support_system(n, edges))
    println("random graph n=", n, " m=", m, " mixed volume ", mv, " adjacency polytope bound ", ap_random[k], " edges ", edges)
    @assert mv == ap_random[k]
end
println("mixed volume equals the adjacency polytope bound on all 17 graphs")
