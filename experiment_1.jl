function lambda_support(p)
    allowed = falses(p, p)
    for i in 1:(p - 1)
        allowed[i, i] = true
        allowed[p, i] = true
        if i > 1
            allowed[i - 1, i] = true
        end
    end
    return allowed
end

function support_violations(solution)
    cert = solution.certificate
    allowed = lambda_support(size(cert.Lambda, 1))
    return (
        lambda=maximum(abs, cert.Lambda[.!allowed]),
        psi=maximum(abs, tril(cert.Psi, -1)),
        x_star=maximum(abs, cert.X[:, end]),
    )
end

function pep_fixed(H, G, delta; restricted=false)
    n = size(H, 1)
    p = n + 1
    onevec = ones(p)
    e0, eN, estar = e_i(p, 1), e_i(p, n), e_i(p, p)
    tH, tG = augment(H), augment(G)

    opt_model = Model(Mosek.Optimizer)
    @variable(opt_model, α >= 0)
    @variable(opt_model, Λ[1:p, 1:p])
    @variable(opt_model, Φ[1:p, 1:p] >= 0, Symmetric)
    @variable(opt_model, Ψ[1:p, 1:p])

    @constraint(opt_model, [i=1:p, j=1:p; i != j], Λ[i, j] >= 0)
    @constraint(opt_model, [i=1:p, j=1:p; i != j], Ψ[i, j] >= 0)
    @constraint(opt_model, Λ' * onevec .== 0)
    @constraint(opt_model, Ψ * onevec .== 0)
    @constraint(opt_model, α * (e0 - estar) - Λ * onevec .== eN - estar)

    X = Λ' * tH - tG' * Ψ

    if restricted
        allowed = lambda_support(p)
        @constraint(opt_model, [i=1:p, j=1:p; !allowed[i, j]], Λ[i, j] == 0)
        @constraint(opt_model, [i=1:p, j=1:i-1], Ψ[i, j] == 0)
        @constraint(opt_model, X[:, end] .== 0)
    end

    top_left = laplacian(Λ)
    bottom_right = laplacian(Φ)
    slack = [top_left X
             X'       bottom_right]
    @constraint(opt_model, Symmetric(slack) in PSDCone())

    if isinf(delta)
        fix(α, 0.0; force=true)
        @objective(opt_model, Min, sum(Φ) / 2)
    else
        @objective(opt_model, Min, sum(Φ) / 2 + α * delta)
    end

    set_silent(opt_model)
    optimize!(opt_model)
    is_solved_and_feasible(opt_model) || return nothing

    return (
        rate=objective_value(opt_model),
        Lambda=value.(Λ),
        Psi=value.(Ψ),
        X=value.(X),
    )
end

function pep_fo(H, G, cert, delta; bounds=1e-2, restricted=false)
    n = size(H, 1)
    p = n + 1
    onevec = ones(p)
    e0, eN, estar = e_i(p, 1), e_i(p, n), e_i(p, p)
    tH, tG = augment(H), augment(G)
    Λ0, Ψ0 = cert.Lambda, cert.Psi

    opt_model = Model(Mosek.Optimizer)
    @variable(opt_model, -bounds <= dH[1:n, 1:n] <= bounds)
    @variable(opt_model, -bounds <= dG[1:n, 1:n] <= bounds)
    @variable(opt_model, -bounds <= dΛ[1:p, 1:p] <= bounds)
    @variable(opt_model, -bounds <= dΨ[1:p, 1:p] <= bounds)
    @variable(opt_model, Φ[1:p, 1:p] >= 0, Symmetric)
    @variable(opt_model, α >= 0)

    for i in 1:n
        for j in (i + 1):n
            fix(dH[i, j], 0.0; force=true)
        end
        for j in i:n
            fix(dG[i, j], 0.0; force=true)
        end
    end
    @constraint(opt_model, H + dH .>= 0)
    @constraint(opt_model, dH * ones(n) .== 0)

    Λ, Ψ = Λ0 + dΛ, Ψ0 + dΨ
    @constraint(opt_model, [i=1:p, j=1:p; i != j], Λ[i, j] >= 0)
    @constraint(opt_model, [i=1:p, j=1:p; i != j], Ψ[i, j] >= 0)
    @constraint(opt_model, Λ' * onevec .== 0)
    @constraint(opt_model, Ψ * onevec .== 0)
    @constraint(opt_model, α * (e0 - estar) - Λ * onevec .== eN - estar)

    dtH, dtG = augment(dH, 0.0), augment(dG, 0.0)
    X = Λ0' * tH - tG' * Ψ0 +
        dΛ' * tH + Λ0' * dtH -
        dtG' * Ψ0 - tG' * dΨ

    if restricted
        allowed = lambda_support(p)
        @constraint(opt_model, [i=1:p, j=1:p; !allowed[i, j]], Λ[i, j] == 0)
        @constraint(opt_model, [i=1:p, j=1:i-1], Ψ[i, j] == 0)
        @constraint(opt_model, X[:, end] .== 0)
    end

    top_left = laplacian(Λ)
    bottom_right = laplacian(Φ)
    slack = [top_left X
             X'       bottom_right]
    @constraint(opt_model, Symmetric(slack) in PSDCone())

    if isinf(delta)
        fix(α, 0.0; force=true)
        @objective(opt_model, Min, sum(Φ) / 2)
    else
        @objective(opt_model, Min, sum(Φ) / 2 + α * delta)
    end

    set_silent(opt_model)
    optimize!(opt_model)
    is_solved_and_feasible(opt_model) || return nothing

    return (dH=value.(dH), dG=value.(dG))
end

function random_start(rng, N, delta)
    H = tril(randexp(rng, N + 1, N + 1))
    if isinf(delta)
        H[end, 1] = 0.0
    end
    H ./= sum(H, dims=2)
    G = tril(rand(rng, N + 1, N + 1), -1)
    return H, G
end

function guess_opt(N, delta; restricted=false, max_iters=100,
                   bounds=1e-2, tol=1e-8, random_seed=1)
    
    rng = MersenneTwister(random_seed)
    H, G = random_start(rng, N, delta)
    cert = pep_fixed(H, G, delta; restricted=restricted)
    cert === nothing && return nothing

    for iter in 1:max_iters
        step = pep_fo(H, G, cert, delta; bounds=bounds, restricted=restricted)
        step === nothing && break

        accepted = false
        t = 1.0
        for k in 1:8
            Hnew = H + t * step.dH
            Gnew = G + t * step.dG

            # Validate the candidate using Eq. (4) before accepting it.
            trial = pep_fixed(Hnew, Gnew, delta; restricted=restricted)
            if trial !== nothing && trial.rate < cert.rate - tol
                H, G, cert = Hnew, Gnew, trial
                accepted = true
                break
            end
            t /= 2
        end

        if !accepted
            bounds /= 2
            bounds < 1e-7 && break
        end
    end

    return (H=H, G=G, rate=cert.rate, certificate=cert)
end