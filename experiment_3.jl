function solve_euclidean_small_gap_adp(n)
    d = n + 1
    ones_vector = ones(d)
    J = tril(ones(d, d))
    J_inverse = inv(J)
    e0 = e_i(d, 1)
    Lambda0 = laplacian(-J_inverse' + e0 * e0')

    model = Model(Mosek.Optimizer)
    set_silent(model)
    for suffix in ("PFEAS", "DFEAS", "REL_GAP")
        set_optimizer_attribute(model, "MSK_DPAR_INTPNT_CO_TOL_" * suffix, 1e-10)
    end

    @variable(model, H_lambda_1[1:d, 1:d])
    @variable(model, lambda_1[1:d])
    @variable(model, alpha_1)
    @variable(model, Y_1[1:d, 1:d])
    @variable(model, L_2[1:d, 1:d], Symmetric)

    for i in 1:d, j in 1:d
        if j > i
            fix(H_lambda_1[i, j], 0.0)
        elseif j > 1
            set_lower_bound(H_lambda_1[i, j], 0.0)
        end
        if j <= i
            fix(Y_1[i, j], 0.0)
        else
            set_upper_bound(L_2[i, j], 0.0)
        end
    end

    @constraint(model, H_lambda_1 * ones_vector .== J * lambda_1)
    @expression(model, y_mass, lambda_1 - alpha_1 * e0)
    @constraint(model, Y_1 * ones_vector .== y_mass)
    @constraint(model, y_mass .>= 0)
    @constraint(model, sum(lambda_1) == 0)
    @constraint(model, L_2 * ones_vector .== 0)

    @expression(model, C, -J_inverse * H_lambda_1 +
                             alpha_1 * (e0 * e0') + Y_1)
    @constraint(model, Symmetric([Lambda0 C; C' L_2]) in PSDCone())
    @objective(model, Min, tr(L_2) / 4 + alpha_1)
    optimize!(model)
    assert_is_solved_and_feasible(model; allow_local=false)

    coefficients = (
        H_lambda_1=value.(H_lambda_1), lambda_1=value.(lambda_1), alpha_1=value(alpha_1),
        Y_1=value.(Y_1), L_2=Matrix(value.(L_2)),
    )
    return (; status=termination_status(model), objective=objective_value(model),
            dual_bound=objective_bound(model), coefficients)
end

function claimed_solution(n)
    d = n + 1
    ones_vector = ones(d)
    J = tril(ones(d, d))
    J_inverse = inv(J)
    e0, en = e_i(d, 1), e_i(d, d)
    identity_matrix = Matrix(1.0I, d, d)

    H_lambda_1 = 2 * (J - n * ones_vector * e0' - en * ones_vector' / (n + 1))
    lambda_1 = 2 * (ones_vector - n * e0 - en)
    alpha_1 = -2 * n^2 / (n + 1)
    Y_1 = 2 * (identity_matrix - J_inverse' - e0 * (ones_vector - e0)' / (n + 1))

    L_2 = zeros(d, d)
    L_2[1, 1] = n
    L_2[1, 2:end] .= -1.0
    L_2[2:end, 1] .= -1.0
    L_2[2:end, 2:end] .= (n + 1)^2 * Matrix(1.0I, n, n) - (n + 2) * ones(n, n)
    L_2 .*= 4 / (n + 1)^2
    return (; H_lambda_1, lambda_1, alpha_1, Y_1, L_2)
end