# All solutions of the full AC power flow of the IEEE 14-bus system with its actual bus types
# (one slack, four PV, nine PQ buses), by monodromy from the known operating point.
#
# Model: the power flow equations in rectangular coordinates V_i = e_i + j f_i
# (Mehta, Nguyen & Turitsyn 2016, Sec. II, the rectangular form), with Y = G + jB:
#   P_i = e_i (sum_j G_ij e_j - B_ij f_j) + f_i (sum_j G_ij f_j + B_ij e_j),
#   Q_i = f_i (sum_j G_ij e_j - B_ij f_j) - e_i (sum_j G_ij f_j + B_ij e_j).
# Equations: P_i = p_i at every bus but the slack; Q_i = q_i at PQ buses; e_i^2 + f_i^2 = v_i^2 at
# PV buses; the slack has e = v_set, f = 0. All quadratic, 2(n-1) equations in 2(n-1) unknowns.
#
# Method: the specified (p, q, v^2) are the parameters of the family. Monodromy (Duff et al. 2019;
# `monodromy_solve` of HomotopyContinuation.jl, Breiding & Timme 2018) starts from the one known
# solution at the real parameters, the operating point from Newton's method, and collects further
# solutions by tracking around loops through random complex parameter values, until a number of
# loops adds nothing. The count found is a lower bound on the number of isolated complex solutions;
# for comparison, with every non-slack bus a PQ bus the count is 427,680 (Chen & Mehta 2018, Table
# IX) and the BKK bound of the rectangular form is 49,283,072 (Mehta, Nguyen & Turitsyn 2016,
# Table I), which is why the polyhedral homotopy is not attempted here. Real solutions are the
# endpoints with all imaginary parts below a tolerance, deduplicated.
#
# Usage:  julia --project=. solve_ac.jl ../data/ieee14_ac.json ../results/ieee14_ac_solutions.csv
using HomotopyContinuation, JSON, CSV, DataFrames, LinearAlgebra, Random

data_file, out_file = ARGS[1], ARGS[2]
include("ac_system.jl")

# Second attempt (2026-09-29): the first run, one monodromy_solve with a four-hour cap, produced no
# output before the timeout. This one runs monodromy in batches with a timeout each, restarts the
# next batch from every solution found so far (monodromy_solve accepts a set of start solutions),
# prints after every batch with the output flushed, and serializes the running solution set so
# that a further restart can pick it up. The running set is the union of all solutions found: a
# batch can return fewer than it was given (start points that fail to validate, merged
# duplicates), and a smaller set never overwrites a larger one. Each batch is seeded by its
# number and the size of the set it starts from, so a restart does not replay the loops of the
# first run. It stops when a batch converges (:heuristic_stop, the loops without progress
# reached), when two batches in a row add nothing, or at the total cap; with some 10^5 start
# solutions a batch rarely completes eight loops, so at this size the cap usually ends the run
# and the count is a lower bound, which the log states.
#   SOLVE_AC_CAP_S    total cap in seconds (default 43200, twelve hours)
#   SOLVE_AC_BATCH_S  timeout of one batch in seconds (default 1800)
using Serialization
t0 = time()
cap_s = parse(Float64, get(ENV, "SOLVE_AC_CAP_S", "43200"))
batch_s = parse(Float64, get(ENV, "SOLVE_AC_BATCH_S", "1800"))
partial_file = replace(out_file, ".csv" => "_partial.jls")
sols = isfile(partial_file) ? deserialize(partial_file) : [x_op]
println("start from $(length(sols)) solution(s), threads $(Threads.nthreads()), cap $(cap_s) s, batch $(batch_s) s"); flush(stdout)
batch = 0; idle = 0; total_loops = 0
while time() - t0 < cap_s
    global batch, idle, sols, total_loops
    batch += 1
    Random.seed!(hash((batch, length(sols))))
    res = monodromy_solve(F, sols, p_real; max_loops_no_progress = 8, show_progress = false,
                          timeout = batch_s, tracker_options = TrackerOptions(automatic_differentiation = 3))
    merged = unique_points(vcat(sols, solutions(res)))
    added = length(merged) - length(sols)
    total_loops += length(res.loops)
    if added > 0
        sols = merged
        # written to a temporary file and renamed, so an interruption during the write leaves the
        # previous set intact (the rename replaces the file in one step)
        serialize(partial_file * ".tmp", sols)
        mv(partial_file * ".tmp", partial_file; force = true)
    end
    println("batch $batch: $(length(sols)) solutions (+$added), $(length(solutions(res))) returned, $(length(res.loops)) loops, return $(res.returncode), $(round(time() - t0)) s"); flush(stdout)
    idle = added <= 0 ? idle + 1 : 0
    if res.returncode == :heuristic_stop
        println("converged: $(res.returncode) after $total_loops loops"); flush(stdout); break
    elseif idle >= 2
        println("two batches without progress, stopping"); flush(stdout); break
    end
end
if time() - t0 >= cap_s
    println("stopped by the cap of $(cap_s) s: the count is a lower bound"); flush(stdout)
end
println("monodromy: $(length(sols)) solutions, $total_loops loops, $(round(time() - t0)) s"); flush(stdout)

# the solutions sit at the real parameters already; real ones have real coordinates
tol = 1e-8
real_idx = [k for (k, s) in enumerate(sols) if maximum(abs.(imag.(s))) < tol]
println("real solutions: $(length(real_idx))")
rows = DataFrame(k = Int[], is_real = Bool[], vmin = Float64[], residual = Float64[])
for (k, s) in enumerate(sols)
    isr = k in real_idx
    ev = real.(s[1:length(free)]); fv = real.(s[length(free)+1:end])
    push!(rows, (k, isr, isr ? minimum(sqrt.(ev .^ 2 .+ fv .^ 2)) : NaN, maximum(abs.(F(s, p_real)))))
end
CSV.write(out_file, rows)
if !isempty(real_idx)
    reals = DataFrame([Symbol("e$(i)") => [real(sols[k][t]) for k in real_idx] for (t, i) in enumerate(free)]...,
                      [Symbol("f$(i)") => [real(sols[k][length(free) + t]) for k in real_idx] for (t, i) in enumerate(free)]...)
    CSV.write(replace(out_file, ".csv" => "_real.csv"), reals)
end
println("done in $(round(time() - t0)) s")
