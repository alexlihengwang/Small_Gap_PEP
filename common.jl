function e_i(n, i)
    coordinate = zeros(n)
    coordinate[i] = 1
    return coordinate
end
function augment(M, star_entry=1.0)
    n = size(M, 1)
    return [M zeros(n)
            zeros(1, n) star_entry]
end
function laplacian(W)
    ones_vector = ones(size(W, 1))
    return Diagonal(W * ones_vector + W' * ones_vector) - W - W'
end
function recover_H(Hλ, Jλ)
    H = zeros(size(Hλ))
    for i in eachindex(Jλ)
        if Jλ[i] > 0
            H[i, :] .= Hλ[i, :] ./ Jλ[i]
        else
            H[i, 1] = 1
        end
    end
    return H
end
