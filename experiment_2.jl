function baseline_adp(n)
    p = n + 1
    ones_vector = ones(p)
    J = tril(ones(p, p))
    J_inverse = inv(J)

    model = Model(Mosek.Optimizer)
    set_silent(model)

    @variable(model, λ[1:p] >= 0)
    @variable(model, Hλ[1:p, 1:p] >= 0)
    @variable(model, Y[1:p, 1:p])
    @variable(model, L[1:p, 1:p], Symmetric)

    @constraint(model, [i=1:p, j=i+1:p], Hλ[i, j] == 0)
    @constraint(model, [i=1:p, j=1:i], Y[i, j] == 0)
    Jλ = J * λ
    @constraint(model, Hλ * ones_vector .== Jλ)
    @constraint(model, sum(λ) == 1)
    @constraint(model, Y * ones_vector .== λ)
    @constraint(model, [i=1:p, j=i+1:p], L[i, j] <= 0)
    @constraint(model, L * ones_vector .== 0)

    Λ = [-Diagonal(Jλ) * J_inverse' zeros(p)
         λ'                         0]
    C = [-J_inverse * Hλ + Y
         zeros(1, p)]
    slack = [laplacian(Λ) C
             C'           L]
    @constraint(model, Symmetric(slack) in PSDCone())
    @objective(model, Min, tr(L) / 4)
    optimize!(model)

    status = termination_status(model)
    status == JuMP.MOI.OPTIMAL || error("Baseline SDP at n=$n returned $status")
    return (
        Hλ = value.(Hλ),
        Jλ = value.(Jλ),
        λ = value.(λ),
        Y = value.(Y),
        L = value.(L),
        objective = objective_value(model),
    )
end

function first_step_weights(solution)
    H = recover_H(solution.Hλ, solution.Jλ)
    return H[2, 1], H[2, 2]
end

function midpoint_rank(solution, n; threshold=1e-5)
    H = recover_H(solution.Hλ, solution.Jλ)
    m = n ÷ 2
    history = H[(m + 2):(n + 1), 1:(m + 1)]
    return (; n, m, rank=count(>(threshold), svdvals(history)))
end

function plot_matrix_structure(L, G)
    L_plot = heatmap(L - Diagonal(diag(L)); title="L except for diagonal", yflip=true)
    G_plot = heatmap(tril(G, -2); title="G below the first subdiagonal", yflip=true)
    return plot(L_plot, G_plot; layout=(1, 2), size=(900, 420),
                right_margin=12 * Plots.mm)
end
    
