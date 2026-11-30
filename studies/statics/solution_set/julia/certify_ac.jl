# Interval certification of the solutions found by solve_ac.jl (Breiding, Rose & Timme 2023,
# `certify` of HomotopyContinuation.jl, Krawczyk's method in interval arithmetic). A certified
# solution comes with a box in C^26 that contains exactly one true solution of the system; the
# boxes of the distinct certificates are disjoint, so their number is a proven lower bound on the
# number of isolated complex solutions, and the certificates that are proven real give a proven
# lower bound on the real ones (Sec. 1.1 of the paper). "Not certified" proves nothing either way.
#
# The system certified is the one with the case's data in double precision: the coefficients G, B
# and the parameters p, q, v^2 are taken as the exact values of their Float64 representations.
#
# Usage:  julia --project=. certify_ac.jl ../data/ieee14_ac.json ../results/ieee14_ac_solutions_partial.jls \
#             ../results/ieee14_ac_certified.csv [limit]
# `limit` certifies only the first `limit` solutions (for timing).
using Serialization, CSV, DataFrames

data_file, sols_file, out_file = ARGS[1], ARGS[2], ARGS[3]
include("ac_system.jl")
sols = deserialize(sols_file)
if length(ARGS) >= 4
    sols = sols[1:min(parse(Int, ARGS[4]), length(sols))]
end
println("certifying $(length(sols)) solutions with $(Threads.nthreads()) threads"); flush(stdout)

t0 = time()
R = certify(F, sols, p_real; show_progress = false)
dt = round(time() - t0; digits = 1)
println("certified $(ncertified(R)) of $(length(sols)), $(nreal_certified(R)) of them real; ",
        "distinct certified $(ndistinct_certified(R)), distinct real $(ndistinct_real_certified(R)); $(dt) s")
flush(stdout)

residual(s) = maximum(abs.(F(s, p_real)))
certs = certificates(R)
dup = zeros(Int, length(certs))                 # for every duplicate, the index of the first certificate of its group
for group in R.duplicates
    for k in group[2:end]
        dup[k] = group[1]
    end
end
rows = DataFrame(k = 1:length(certs), certified = is_certified.(certs), is_real = is_real.(certs),
                 duplicate_of = dup, residual = [residual(s) for s in sols],
                 norm = [norm(s) for s in sols])
CSV.write(out_file, rows)
bad = rows[rows.residual .> 1e-6, :]
println("of the $(nrow(bad)) solutions with residual above 1e-6: $(count(bad.certified)) certified, ",
        "$(count(bad.duplicate_of .> 0)) duplicates; largest norm among them $(round(maximum(bad.norm; init = 0.0); sigdigits = 3))")
println("done in $(round(time() - t0)) s")
