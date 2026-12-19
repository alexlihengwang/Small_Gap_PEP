function intrinsic_pep_common(n, m, c_end, bar_delta; restore=false)
    one_vec = ones(m+2)
    e_0, e_n, e_star = e_i(m+2,1), e_i(m+2,n+1), e_i(m+2,m+2)
    α_0 = 1
    tH_0 = [
        ones(m+1) * e_i(n+1, 1)' zeros(m+1)
        zeros(n+1)' 1
    ]

    opt_model = Model(Mosek.Optimizer)
    @variable(opt_model, α_1)
    @variable(opt_model, Λ_0[1:m+2, 1:m+2])
    @variable(opt_model, Λ_1[1:m+2, 1:m+2])
    @variable(opt_model, Θ_1[1:n+2, 1:m+2, 1:m+2])
    @variable(opt_model, Θ_2[1:n+2, 1:m+2, 1:m+2])
    @variable(opt_model, Y_1[1:n+1, 1:n+1])
    @variable(opt_model, Y_2[1:n+1, 1:n+1])
    @variable(opt_model, perspectives_1[i=1:m+2, j=i+1:m+2])
    @variable(opt_model, perspectives_2[i=1:m+2, j=i+1:m+2])

    @expression(opt_model, Λ_delta, Λ_0 + bar_delta * Λ_1)
    @expression(opt_model, Θ_delta, Θ_1 + bar_delta * Θ_2)
    @expression(opt_model, α_delta, α_0 + bar_delta * α_1)

    @constraint(opt_model, α_delta >= 0)
    @constraint(opt_model, [i=1:m+2, j=1:m+2; i!=j], Λ_0[i,j] >= 0)
    @constraint(opt_model, [i=1:m+2, j=1:m+2; i!=j], Λ_delta[i,j] >= 0)
    @constraint(opt_model, Λ_0' * one_vec .== 0)
    @constraint(opt_model, Λ_delta' * one_vec .== 0)
    @constraint(opt_model, - Λ_0 * one_vec + α_0 * (e_0 - e_star) .== e_n - e_star)
    @constraint(opt_model, - Λ_delta * one_vec + α_delta * (e_0 - e_star) .== e_n - e_star)

    @constraint(opt_model, [k=1:n+2,i=1:m+2, j=1:m+2; i!=j], Θ_1[k,i,j] >= 0)
    @constraint(opt_model, [k=1:n+2,i=1:m+2, j=1:m+2; i!=j], Θ_delta[k,i,j] >= 0)

    for i = 1:n+1, j = 1:i
        fix(Y_1[i,j], 0.0; force=true)
        fix(Y_2[i,j], 0.0; force=true)
    end

    @constraint(opt_model, sum(Θ_1; dims=3) .== 0)
    @constraint(opt_model, sum(Θ_delta; dims=3) .== 0)

    # S_i are the sum of Theta^{(i)} over dimension K
    S_1 = dropdims(sum(Θ_1; dims=1); dims=1)
    S_2 = dropdims(sum(Θ_2; dims=1); dims=1)
    S_delta = S_1 + bar_delta * S_2

    # B_i are the Theta^{(i)}_k' * ones arranged as a matrix
    B_1 = dropdims(sum(Θ_1; dims=2); dims=2)'
    B_2 = dropdims(sum(Θ_2; dims=2); dims=2)'

    # R_i are the linear terms showing up in the bilinear constraints
    block_mat_1 = [
        Y_1 -sum(Y_1; dims = 2)
        zeros(m-n+1, n+2)
    ]
    block_mat_2 = [
        Y_2 -sum(Y_2; dims = 2)
        zeros(m-n+1, n+2)
    ]
    R_1 = B_1 + block_mat_1 - Λ_1' * tH_0
    R_2 = B_2 + block_mat_2

    for i=1:m+2, j=i+1:m+2
        @constraint(opt_model, [perspectives_1[i,j],
            Λ_0[i,j] + Λ_0[j,i],
            S_1[i,j]
        ] in RotatedSecondOrderCone())
        @constraint(opt_model, [perspectives_2[i,j],
            Λ_delta[i,j] + Λ_delta[j,i],
            S_delta[i,j]
        ] in RotatedSecondOrderCone())
    end

    @constraint(opt_model, S_1 .== S_1')
    @constraint(opt_model, S_2 .== S_2')

    @constraint(opt_model, Λ_0' * tH_0 .== 0)

    Q_end = α_1 + sum(perspectives_2[i,j] for i in 1:m+2 for j in i+1:m+2)

    if restore
        # Allow signed residuals in both identities and minimize their absolute values.
        @variable(opt_model, pos_1[1:m+2, 1:n+2] >= 0)
        @variable(opt_model, pos_2[1:m+2, 1:n+2] >= 0)
        @variable(opt_model, neg_1[1:m+2, 1:n+2] >= 0)
        @variable(opt_model, neg_2[1:m+2, 1:n+2] >= 0)
        @variable(opt_model, endpoint_slack >= 0)
        R_1 += pos_1 - neg_1
        R_2 += pos_2 - neg_2

        @constraint(opt_model, bar_delta^2 * (Q_end + c_end) <= endpoint_slack)
        @objective(opt_model, Min, sum(pos_1) + sum(neg_1) + sum(pos_2) + sum(neg_2) + endpoint_slack)
    else
        @constraint(opt_model, Q_end <= -c_end)
        @objective(opt_model, Min,
            α_1 + sum(perspectives_1[i,j] for i in 1:m+2 for j in i+1:m+2)
        )
    end

    variables = (; α_1, Λ_0, Λ_1, Θ_1, Θ_2, Y_1, Y_2)

    return opt_model, variables, R_1, R_2, tH_0
end

function intrinsic_pep_fixed(n, m, c_end, bar_delta, tH_1; restore=false)
    opt_model, variables, R_1, R_2, tH_0 =
        intrinsic_pep_common(n, m, c_end, bar_delta; restore)
    minimum(tH_0 + bar_delta * tH_1) >= -1e-8 || return nothing

    (; Λ_0, Λ_1) = variables

    @constraint(opt_model, Λ_0' * tH_1 .== R_1)
    @constraint(opt_model, Λ_1' * tH_1 .== R_2)

    set_silent(opt_model)
    optimize!(opt_model)
    is_solved_and_feasible(opt_model; allow_almost=restore) || return nothing

    certificate = map(x -> value.(x), variables)
    if restore
        return (; tH_1, violation=objective_value(opt_model), certificate)
    end
    return (
        tH_1 = tH_1,
        c = -objective_value(opt_model),
        c_end = -value(variables.α_1) - sum(value.(opt_model[:perspectives_2])),
        certificate = certificate,
    )
end

function intrinsic_pep_fo(n, m, c_end, bar_delta, tH_1, cert; bounds=0.25, restore=false)
    opt_model, variables, R_1, R_2, tH_0 =
        intrinsic_pep_common(n, m, c_end, bar_delta; restore)

    (; Λ_0, Λ_1) = variables

    @variable(opt_model, dtH_1[1:m+2, 1:n+2])

    for i in 1:m+2, j in 1:n+2
        if i == 1 || i == m+2 || j > min(i, n+1)
            fix(dtH_1[i,j], 0.0; force=true)
        end
    end
    @constraint(opt_model, dtH_1 * ones(n+2) .== 0)
    @constraint(opt_model, tH_0 + bar_delta * (tH_1 + dtH_1) .>= 0)

    # Linearized constraints
    @constraint(opt_model, Λ_0' * tH_1 + cert.Λ_0' * dtH_1 .== R_1)
    @constraint(opt_model, Λ_1' * tH_1 + cert.Λ_1' * dtH_1 .== R_2)

    # Trust region
    width = bounds .* max.(1.0, abs.(tH_1))
    @constraint(opt_model, -width .<= dtH_1 .<= width)
    for (key, variable) in pairs(variables)
        width = bounds .* max.(1.0, abs.(cert[key]))
        @constraint(opt_model, -width .<= variable - cert[key] .<= width)
    end

    set_silent(opt_model)
    optimize!(opt_model)
    is_solved_and_feasible(opt_model; allow_almost=restore) || return nothing

    return value.(dtH_1)
end

function intrinsic_random_start(bar_delta, n, m, rng)
    tH_1 = zeros(m+2,n+2)

    # This arranges for tH(bar delta) = Frank-Wolfe with stepsizes bar_delta
    for i in 1:n, j in 1:i
        tH_1[i+1,j+1] = (1-bar_delta)^(i-j)
    end

    # Independent U[0,1] coefficients for auxiliary points (possibly scaled so that tH^{aux}(bar delta) is nonnegative)
    for i in n+2:m+1
        w = rand(rng,n)
        tH_1[i,2:n+1] .= w ./ max(1.0, bar_delta * sum(w))
    end
    tH_1[:,1] .= -vec(sum(tH_1; dims=2))
    return tH_1
end

# Attempt to prune auxiliary points if they are close
function intrinsic_prune_step(n, m, c_end, bar_delta, old, cert;
                              merge_tol, max_loss)
    H = cert.tH_1
    distance(A,i,j) = maximum(abs(A[i,k] - A[j,k]) for k in 2:n+1)
    candidates = Tuple{Float64,Int,Int}[]
    for j in n+2:m+1, i in 1:j-1
        d = distance(H,i,j)
        if d <= merge_tol && (d < distance(old,i,j) || d <= 1e-8)
            push!(candidates, (d,i,j))
        end
    end

    for (_,i,j) in sort!(candidates)
        # If both rows are auxiliary, try deleting each and keep the better c.
        best = nothing
        for r in (i > n+1 ? (i,j) : (j,))
            K = H[axes(H,1) .!= r,:]
            trial = intrinsic_pep_fixed(n,m-1,c_end,bar_delta,K)
            if trial !== nothing && isfinite(trial.c) && trial.c > 0 &&
                    (best === nothing || trial.c > best.c)
                best = trial
            end
        end
        if best !== nothing && n/best.c <= n/cert.c + max_loss
            return m-1, best
        end
    end
    return m, cert
end

function intrinsic_guess_opt(n, m, c_end, bar_delta;
                             rng=Random.default_rng(),
                             max_iters=12, bounds=1.0, tol=1e-7,
                             trust_region_multiplier=0.5,
                             restore_iters=max_iters, restore_bounds=bounds,
                             prune=false, merge_tol=0.14, max_loss=Inf)
    @assert 0 < trust_region_multiplier <= 1
    @assert merge_tol >= 0 && max_loss >= 0

    # randomly generate initial solution
    tH_1 = intrinsic_random_start(bar_delta, n, m, rng)
    cert = intrinsic_pep_fixed(n, m, c_end, bar_delta, tH_1)

    # if the search failed (e.g., tH_1 is not feasible for any certificate), then search locally for a feasible solution with ``restore=true''
    if cert === nothing
        cert = intrinsic_pep_fixed(n, m, c_end, bar_delta, tH_1; restore=true)
        cert === nothing && return nothing

        radius = restore_bounds
        for iter in 1:restore_iters
            cert.violation <= 1e-6 && break
            dtH_1 = intrinsic_pep_fo(n, m, c_end, bar_delta, cert.tH_1,
                cert.certificate; bounds=radius, restore=true)
            trial = dtH_1 === nothing ? nothing : intrinsic_pep_fixed(n, m, c_end,
                bar_delta, cert.tH_1 + dtH_1; restore=true)

            if trial !== nothing && trial.violation < cert.violation - 1e-8
                cert = trial
            else
                radius *= trust_region_multiplier
                radius < 1e-7 && break
            end
        end

        # Recheck the restored point with all original constraints.
        cert = intrinsic_pep_fixed(n, m, c_end, bar_delta, cert.tH_1)
    end
    (cert === nothing || !isfinite(cert.c) || cert.c <= 0) && return nothing

    # search for a locally optimal solution with (by default) ``restore=false''
    for iter in 1:max_iters
        dtH_1 = intrinsic_pep_fo(n, m, c_end, bar_delta, cert.tH_1,
                                 cert.certificate; bounds)
        trial = dtH_1 === nothing ? nothing :
            intrinsic_pep_fixed(n, m, c_end, bar_delta, cert.tH_1 + dtH_1)

        if trial !== nothing && isfinite(trial.c) && trial.c > cert.c + tol
            old = cert.tH_1
            cert = trial
            if prune && merge_tol > 0 && m > n
                m, cert = intrinsic_prune_step(n,m,c_end,bar_delta,old,cert;
                                               merge_tol,max_loss)
            end
        else
            bounds *= trust_region_multiplier
            bounds < 1e-7 && break
        end
    end

    # Delete auxiliary points that are not used
    if prune
        limit = n/cert.c + 1e-7
        for r in m+1:-1:n+2
            H = cert.tH_1
            K = H[axes(H,1) .!= r,:]
            trial = intrinsic_pep_fixed(n,m-1,c_end,bar_delta,K)
            if trial !== nothing && isfinite(trial.c) && trial.c > 0 && n/trial.c <= limit
                m -= 1
                cert = trial
            end
        end
    end

    return (tH_1=cert.tH_1, c=cert.c, c_end=cert.c_end,
            rate=n/cert.c, certificate=cert.certificate)
end

# Results grouped by n and m
function intrinsic_best_rates(all_trials)
    best = Dict{Tuple{Int,Int},NamedTuple}()
    for t in all_trials
        t.sol === nothing && continue
        key = (t.n,t.m)
        if !haskey(best,key) || t.sol.rate < best[key].rate
            best[key] = (; n=t.n, m=t.m, rate=t.sol.rate, input_m=t.input_m, seed=t.seed)
        end
    end
    return [best[k] for k in sort!(collect(keys(best)))]
end