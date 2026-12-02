
using LinearAlgebra
using Printf
using JuMP
using Random

import MathOptInterface as MOI
import Mosek
import MosekTools
include("/Users/jason/Desktop/QuantumBootstrap/topics/OperatorAlgebra.jl")

function TFIM(L::Int, J::Number=1.0, g::Number=1.0; periodic::Bool=true)
    1 <= L <= 64 || throw(ArgumentError("TFIM requires 1 <= L <= 64"))
    Htfim = zero(PauliOperator{UInt64})

    if periodic
        for i in 0:L-1
            j = (i + 1) % L
            i != j && (Htfim -= J * (pz(i) * pz(j)))
        end
    else
        for i in 0:L-2
            Htfim -= J * (pz(i) * pz(i + 1))
        end
    end

    for i in 0:L-1
        Htfim -= g * px(i)
    end
    return Htfim
end

function build_translational_sigma(
    representatives::AbstractVector{<:PauliOperator{T}},
    L::Integer,
) where {T<:Unsigned}

    d = length(representatives)

    # sigma[a, r + 1] represents σ_{a,r}, since translations use r = 0,...,L-1.
    sigma = Matrix{PauliOperator{T}}(undef, d, L)
    sigma_labels = Matrix{String}(undef, d, L)

    for (a, representative) in enumerate(representatives)
        length(representative.terms) == 1 ||
            throw(ArgumentError(
                "Representative $a must be a single Pauli string.",
            ))

        for r in 0:(L - 1)
            sigma[a, r + 1] =
                translate_operator(representative, r, L)
            operator_label = sprint(
                show,
                MIME"text/plain"(),
                sigma[a, r + 1],
            )
            sigma_labels[a, r + 1] =
                "σ[$a,$r] = $operator_label"
        end
    end

    return sigma, sigma_labels
end

function canonical_translation_monomial(
    O::PauliOperator{T},
    L::Integer,
) where {T<:Unsigned}

    length(O.terms) == 1 ||
        throw(ArgumentError("O must contain exactly one Pauli monomial."))

    best_key = nothing
    best_coefficient = 0.0 + 0.0im
    best_order = nothing

    for r in 0:(L - 1)
        translated = translate_operator(O, r, L)

        length(translated.terms) == 1 ||
            throw(ArgumentError(
                "A translated operator is not one Pauli monomial."
            ))

        key, coefficient = only(translated.terms)

        order = (
            count_ones(key.x | key.z),
            key.x | key.z,
            key.x,
            key.z,
        )

        if best_order === nothing || order < best_order
            best_key = key
            best_coefficient = ComplexF64(coefficient)
            best_order = order
        end
    end

    return best_key, best_coefficient
end

function product_data(
    sigma::AbstractMatrix{<:PauliOperator{T}},
) where {T<:Unsigned}

    d, L = size(sigma)

    orbit_keys = Array{PKey{T}}(undef, d, d, L)
    orbit_coefficients =
        Array{ComplexF64}(undef, d, d, L)

    unique_orbit_keys = Set{PKey{T}}()

    for a in 1:d
        for b in 1:d
            for δ in 0:(L - 1)
                product =
                    adj(sigma[a, 1]) * sigma[b, δ + 1]

                key, coefficient =
                    canonical_translation_monomial(product, L)

                orbit_keys[a, b, δ + 1] = key
                orbit_coefficients[a, b, δ + 1] = coefficient

                push!(unique_orbit_keys, key)
            end
        end
    end

    Q_keys = sort!(
        collect(unique_orbit_keys);
        by = key -> (
            count_ones(key.x | key.z),
            key.x | key.z,
            key.x,
            key.z,
        ),
    )

    Q = [
        PauliOperator{T}(
            Dict{PKey{T},ComplexF64}(
                key => 1.0 + 0.0im
            )
        )
        for key in Q_keys
    ]

    Q_index = Dict(
        key => μ
        for (μ, key) in enumerate(Q_keys)
    )

    C = map(orbit_keys, orbit_coefficients) do key, coefficient
        (
            mu = Q_index[key],
            coefficient = coefficient,
        )
    end

    return Q, C
end

function momentum_product_data(
    Q::AbstractVector{<:PauliOperator},
    C::AbstractArray;
    tol::Real = TOL,
)
    d₁, d₂, L = size(C)
    d = d₁
    nQ = length(Q)

    nQ > 0 || throw(ArgumentError("Q cannot be empty."))
    L > 0 || throw(ArgumentError("The translation dimension cannot be empty."))

    # Momentum convention:
    # kₙ = 2πn/L,  n = 0,...,L-1
    # G_k_mu[a,b,n+1,μ]
    #     = Σ_δ exp(-ikₙδ) Cᵘ_abδ
    momentum_numbers = collect(0:(L - 1))
    k_values = 2π .* momentum_numbers ./ L

    phase_table = Matrix{ComplexF64}(undef, L, L)

    for n in 0:(L - 1)
        k = k_values[n + 1]

        for δ in 0:(L - 1)
            phase_table[n + 1, δ + 1] = cis(-k * δ)
        end
    end

    # Dimensions:
    #
    # G_k_mu[a,b,k_index,μ]
    G_k_mu = zeros(ComplexF64, d, d, L, nQ)

    for a in 1:d
        for b in 1:d
            for δ in 0:(L - 1)
                entry = C[a, b, δ + 1]

                μ = entry.mu
                coefficient = ComplexF64(entry.coefficient)

                1 <= μ <= nQ ||
                    throw(ArgumentError(
                        "C[$a,$b,$(δ + 1)] refers to invalid Q index μ=$μ.",
                    ))

                for k_index in 1:L
                    G_k_mu[a, b, k_index, μ] +=
                        phase_table[k_index, δ + 1] * coefficient
                end
            end
        end
    end

    # Remove numerical Fourier noise.
    for index in eachindex(G_k_mu)
        if abs(G_k_mu[index]) < tol
            G_k_mu[index] = 0.0 + 0.0im
        end
    end

    # minus_k_index[k_index] gives the array index of momentum -k.
    minus_k_index = [
        mod(-n, L) + 1
        for n in momentum_numbers
    ]

    Q_labels = [
        "Q[$μ] = " * sprint(show, MIME"text/plain"(), Q[μ])
        for μ in eachindex(Q)
    ]

    return (
        G_k_mu = G_k_mu,
        k_values = k_values,
        momentum_numbers = momentum_numbers,
        phase_table = phase_table,
        minus_k_index = minus_k_index,
        Q_labels = Q_labels,
        nQ = nQ,
    )
end

function represent_orbits(
    O::PauliOperator{T},
    Q::AbstractVector{<:PauliOperator{T}},
    L::Integer;
    tol::Real=TOL,
) where {T<:Unsigned}

    Q_index = Dict(
        only(keys(q.terms)) => (μ, only(values(q.terms)))
        for (μ, q) in enumerate(Q)
    )

    coefficients = zeros(ComplexF64, length(Q))

    for (key, coefficient) in O.terms
        term = PauliOperator{T}(
            Dict{PKey{T},ComplexF64}(
                key => ComplexF64(coefficient)
            )
        )

        canonical_key, canonical_coefficient =
            canonical_translation_monomial(term, L)

        haskey(Q_index, canonical_key) ||
            throw(ArgumentError(
                "A translation orbit of O is not contained in Q."
            ))

        μ, Q_coefficient = Q_index[canonical_key]

        # Accumulate terms belonging to the same orbit.
        coefficients[μ] +=
            canonical_coefficient / Q_coefficient
    end

    coefficients[abs.(coefficients) .< tol] .= 0
    return coefficients
end

function represent_tfim(
    H::PauliOperator{T},
    Q::AbstractVector{<:PauliOperator{T}},
    L::Integer;
    tol::Real=TOL,
) where {T<:Unsigned}

    h = represent_orbits(H, Q, L; tol=tol) ./ L

    maximum(abs.(imag.(h))) <= 100tol ||
        throw(ArgumentError(
            "The translation-reduced Hamiltonian coefficients are not real."
        ))

    h[abs.(h) .< tol] .= 0
    return h
end

function orthonormalize_subspace(X; tol=1e-10)
    F = svd(X)
    r = count(s -> s > tol * F.S[1], F.S)

    r > 0 || throw(ArgumentError("X has zero numerical rank."))

    return F.U[:, 1:r]
end

function stationarity_coefficients(
    H,
    sigmas,
    moment_basis,
    L;
    tol::Real=TOL,
)
    d = size(sigmas, 1)
    D = zeros(Float64, d, length(moment_basis))

    for a in 1:d
        O = sigmas[a, 1]
        S = (-1.0im) * (H * O - O * H)

        coefficients =
            represent_orbits(S, moment_basis, L; tol=tol)

        maximum(abs.(imag.(coefficients))) <= 100tol ||
            throw(ArgumentError(
                "-i[H,sigma[$a,0]] is not real in the orbit basis."
            ))

        D[a, :] .= real.(coefficients)
    end

    D[abs.(D) .< tol] .= 0
    return D
end


function solve_bootstrap_bdd(
    L,
    sigmas,
    moment_basis,
    identity_index,
    hcoeff,
    Gcoeff,
    first_moment_coeff,
    momenta,
    Q;
    D_stationarity=nothing,
    show_progress=false,
)
    d, Lsigma = size(sigmas)
    nQmom = length(moment_basis)
    nk = length(momenta)

    Lsigma == L ||
        throw(DimensionMismatch("size(sigmas, 2) must equal L."))

    size(Gcoeff) == (d, d, nk, nQmom) ||
        throw(DimensionMismatch(
            "Gcoeff must have size (d, d, length(momenta), length(moment_basis))."
        ))

    size(first_moment_coeff) == (d, nQmom) ||
        throw(DimensionMismatch(
            "first_moment_coeff must have size (d, length(moment_basis))."
        ))

    length(hcoeff) == nQmom ||
        throw(DimensionMismatch(
            "hcoeff must have length length(moment_basis)."
        ))

    1 <= identity_index <= nQmom ||
        throw(ArgumentError("identity_index is outside moment_basis."))

    Qmatrix = ComplexF64.(Q)

    size(Qmatrix, 1) == d ||
        throw(DimensionMismatch("Q must have size (d, m)."))

    m = size(Qmatrix, 2)
    m > 0 || throw(ArgumentError("Q must contain at least one column."))

    orthogonality_error = norm(
        Qmatrix' * Qmatrix - Matrix{ComplexF64}(I, m, m),
        Inf,
    )

    orthogonality_error <= 1e-8 ||
        throw(ArgumentError(
            "The columns of Q are not orthonormal; error = $orthogonality_error."
        ))

    zero_momenta = findall(
        k -> abs(cis(Float64(real(k))) - 1) <= 1e-10,
        momenta,
    )

    length(zero_momenta) == 1 ||
        throw(ArgumentError(
            "momenta must contain exactly one k = 0 mode."
        ))

    zero_momentum_index = only(zero_momenta)

    maximum(abs, imag.(ComplexF64.(hcoeff))) <= 1e-10 ||
        throw(ArgumentError("The Hamiltonian coefficients must be real."))

    if D_stationarity !== nothing
        size(D_stationarity, 2) == nQmom ||
            throw(DimensionMismatch(
                "D_stationarity must have length(moment_basis) columns."
            ))
    end

    # Identify Hamiltonian moments and their anchored sigma directions.
    hamiltonian_moment_indices = [
        μ for μ in eachindex(hcoeff)
        if μ != identity_index && abs(hcoeff[μ]) > 1e-12
    ]

    hamiltonian_sigma_indices = Int[]

    for μ in hamiltonian_moment_indices
        matches = Int[]

        for a in 1:d
            row = ComplexF64.(first_moment_coeff[a, :])
            nonzero = findall(abs.(row) .> 1e-10)

            if nonzero == [μ] && abs(abs(row[μ]) - 1) <= 1e-10
                push!(matches, a)
            end
        end

        length(matches) == 1 ||
            throw(ArgumentError(
                "Hamiltonian moment $μ must match exactly one sigma type."
            ))

        push!(hamiltonian_sigma_indices, only(matches))
    end

    nanchors = length(hamiltonian_sigma_indices)
    hamiltonian_directions = zeros(ComplexF64, d, nanchors)

    for (j, a) in enumerate(hamiltonian_sigma_indices)
        hamiltonian_directions[a, j] = 1
    end

    # For TFIM: R = [H₁ H₂ Q].
    R = hcat(hamiltonian_directions, Qmatrix)
    ncombined = size(R, 2)

    # Hermitian coefficients of R† G_k(y) R.
    projected_Gcoeff = zeros(
        ComplexF64, ncombined, ncombined, nk, nQmom
    )

    for k_index in 1:nk, μ in 1:nQmom
        A = R' * ComplexF64.(Gcoeff[:, :, k_index, μ]) * R
        projected_Gcoeff[:, :, k_index, μ] .= (A + A') / 2
    end

    # Ordinary transpose is intentional:
    # <P_α> = sum_a R[a, α] <sigma_a>.
    projected_first_moment_coeff =
        transpose(R) * ComplexF64.(first_moment_coeff)

    model = Model(MosekTools.Optimizer)
    show_progress || set_silent(model)

    @variable(model, y[1:nQmom])
    @constraint(model, y[identity_index] == 1)

    # Every nonidentity moment is the expectation of a Pauli string.
    for μ in 1:nQmom
        μ == identity_index && continue

        set_lower_bound(y[μ], -1.0)
        set_upper_bound(y[μ],  1.0)
    end
    
    if D_stationarity !== nothing
        @constraint(
            model,
            D_stationarity * y .== zeros(size(D_stationarity, 1)),
        )
    end

    first_re = Vector{JuMP.AffExpr}(undef, ncombined)
    first_im = Vector{JuMP.AffExpr}(undef, ncombined)

    for α in 1:ncombined
        first_re[α] = @expression(
            model,
            sum(
                real(projected_first_moment_coeff[α, μ]) * y[μ]
                for μ in 1:nQmom
            ),
        )

        first_im[α] = @expression(
            model,
            sum(
                imag(projected_first_moment_coeff[α, μ]) * y[μ]
                for μ in 1:nQmom
            ),
        )
    end

    sqrtL = sqrt(Float64(L))
    one_affine = @expression(model, 1.0)
    zero_affine = @expression(model, 0.0)

    # Retain references so we can extract the PSD dual matrices.
    psd_constraints = Vector{JuMP.ConstraintRef}(undef, nk)

    for k_index in 1:nk
        G_re = Matrix{JuMP.AffExpr}(undef, ncombined, ncombined)
        G_im = Matrix{JuMP.AffExpr}(undef, ncombined, ncombined)

        for α in 1:ncombined, β in 1:ncombined
            G_re[α, β] = @expression(
                model,
                sum(
                    real(projected_Gcoeff[α, β, k_index, μ]) * y[μ]
                    for μ in 1:nQmom
                ),
            )

            G_im[α, β] = @expression(
                model,
                sum(
                    imag(projected_Gcoeff[α, β, k_index, μ]) * y[μ]
                    for μ in 1:nQmom
                ),
            )
        end

        if k_index == zero_momentum_index
            # Identity appears only in the zero-momentum block.
            #
            # M₀ = [1             sqrt(L) <R>ᵀ;
            #       sqrt(L) <R>*  R† G₀(y) R].
            M_re = vcat(
                hcat(
                    reshape([one_affine], 1, 1),
                    permutedims(sqrtL .* first_re),
                ),
                hcat(
                    reshape(sqrtL .* first_re, ncombined, 1),
                    G_re,
                ),
            )

            M_im = vcat(
                hcat(
                    reshape([zero_affine], 1, 1),
                    permutedims(sqrtL .* first_im),
                ),
                hcat(
                    reshape(-sqrtL .* first_im, ncombined, 1),
                    G_im,
                ),
            )
        else
            M_re = G_re
            M_im = G_im
        end

        realified_block = vcat(
            hcat(M_re, -M_im),
            hcat(M_im,  M_re),
        )

        psd_constraints[k_index] = @constraint(
            model,
            Symmetric(realified_block) in PSDCone(),
        )
    end

    # Total energy objective.
    @objective(
        model,
        Min,
        L * sum(real(hcoeff[μ]) * y[μ] for μ in 1:nQmom),
    )

    optimize!(model)

    termination = JuMP.termination_status(model)
    primal = JuMP.primal_status(model)
    dual_state = JuMP.dual_status(model)

    have_primal = JuMP.has_values(model) &&
        primal in (MOI.FEASIBLE_POINT, MOI.NEARLY_FEASIBLE_POINT)

    have_dual = JuMP.has_duals(model) &&
        dual_state in (MOI.FEASIBLE_POINT, MOI.NEARLY_FEASIBLE_POINT)

    # Defaults for unsuccessful solves.
    moments = nothing
    rho = nothing
    G_matrices = nothing
    first_moments = nothing
    Gamma = nothing
    bound = NaN
    dual_bound = NaN
    relative_duality_gap = NaN

    # Every calculation involving moments belongs inside this guard.
    if have_primal
        moments = JuMP.value.(y)
        bound = JuMP.objective_value(model)

        rho = zero(moment_basis[identity_index])
        for μ in 1:nQmom
            rho += (moments[μ] / 2.0^L) * moment_basis[μ]
        end

        G_matrices = Vector{Matrix{ComplexF64}}(undef, nk)

        for k_index in 1:nk
            Gk = zeros(ComplexF64, d, d)

            for μ in 1:nQmom
                Gk .+= Gcoeff[:, :, k_index, μ] .* moments[μ]
            end

            G_matrices[k_index] =
                Matrix{ComplexF64}((Gk + Gk') / 2)
        end

        first_moments = ComplexF64.(first_moment_coeff * moments)
    end

    if have_dual
        Gamma = Vector{Matrix{ComplexF64}}(undef, nk)

        for k_index in 1:nk
            W = Matrix{Float64}(
                JuMP.dual(psd_constraints[k_index])
            )
            W = (W + W') / 2

            nblock = size(W, 1) ÷ 2
            a = 1:nblock
            b = (nblock + 1):(2 * nblock)

            Z = W[a, a] + W[b, b] +
                im * (W[b, a] - W[a, b])

            Gamma[k_index] = Matrix{ComplexF64}((Z + Z') / 2)
        end

        dual_bound = JuMP.dual_objective_value(model)
    end

    if have_primal && have_dual
        relative_duality_gap = abs(bound - dual_bound) /
            max(1.0, abs(bound), abs(dual_bound))
    end

    return (
        rho = rho,
        bound = bound,
        moments = moments,
        Gamma = Gamma,
        termination_status = termination,
        primal_status = primal,
        dual_status = dual_state,
        dual_bound = dual_bound,
        relative_duality_gap = relative_duality_gap,
        X = copy(R),
        G_matrices = G_matrices,
        first_moments = first_moments,
        L = L,
        nanchors = size(R, 2) - size(Qmatrix, 2),
        zero_momentum_index = zero_momentum_index,
    )
end



function coordinate_subspaces(q, m)
    subsets = Vector{Vector{Int}}()
    S = collect(1:m)

    while true
        push!(subsets, copy(S))

        j = m
        while j >= 1 && S[j] == q - m + j
            j -= 1
        end
        
        j == 0 && break

        S[j] += 1

        for k in (j + 1):m
            S[k] = S[k - 1] + 1
        end
    end

    return subsets
end

function coordinate_distance(U, labels=collect(axes(U, 1)))
    q, m = size(U)

    distances = [
        (
            rows=S,
            labels=labels[S],
            distance=sqrt(
                max(0.0, m - sum(abs2, @view U[S, :]))
            ),
        )
        for S in coordinate_subspaces(q, m)
    ]

    sort!(distances; by=x -> x.distance)
    return distances
end
