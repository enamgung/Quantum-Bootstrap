using LinearAlgebra
using Printf
using JuMP
using MosekTools
import MathOptInterface as MOI

include(joinpath(@__DIR__, "..", "..", "OperatorAlgebra.jl"))

const SDP_OPTIMIZER = MosekTools.Optimizer

struct FixedPauliOPE
    index::Matrix{Int}
    coefficient::Matrix{ComplexF64}
    moment_entries::Vector{Vector{Tuple{Int,Int,ComplexF64}}}
    moment_count::Int
    auxiliary_count::Int
end

@inline function single_pauli_term(A::PauliOperator)
    length(A.terms) == 1 || throw(ArgumentError(
        "the auxiliary dictionary must contain single Pauli strings; found " *
        "$(length(A.terms)) terms",
    ))
    return first(A.terms)
end

@inline pauli_string(k::PKey{T}) where {T<:Unsigned} =
    PauliOperator{T}(Dict{PKey{T},ComplexF64}(k => 1.0 + 0.0im))

@inline hermitian_part(A::AbstractMatrix) = (A + adjoint(A)) / 2

function numerical_rank(A::AbstractMatrix, rank_tol::Float64)
    isempty(A) && return 0
    singular_values = svdvals(Matrix(A))
    scale = max(1.0, maximum(singular_values))
    return count(s -> s > rank_tol * scale, singular_values)
end

function configure_mosek!(
    model::Model;
    tol_gap_rel::Float64,
    tol_feas::Float64,
    max_iter::Int,
)
    set_optimizer_attribute(model, "MSK_IPAR_INTPNT_MAX_ITERATIONS", max_iter)
    set_optimizer_attribute(model, "MSK_DPAR_INTPNT_CO_TOL_PFEAS", tol_feas)
    set_optimizer_attribute(model, "MSK_DPAR_INTPNT_CO_TOL_DFEAS", tol_feas)
    set_optimizer_attribute(model, "MSK_DPAR_INTPNT_CO_TOL_REL_GAP", tol_gap_rel)
    return nothing
end

function pauli_expansion(
    basis::AbstractVector{PauliOperator{T}},
    coefficients::AbstractVector{<:Number};
    coefficient_tol::Float64=1e-14,
) where {T<:Unsigned}
    length(basis) == length(coefficients) || throw(DimensionMismatch(
        "basis and coefficient lengths differ",
    ))

    terms = Dict{PKey{T},ComplexF64}()
    for mu in eachindex(basis, coefficients)
        c = ComplexF64(coefficients[mu])
        abs(c) > coefficient_tol || continue
        key, basis_coefficient = single_pauli_term(basis[mu])
        terms[key] = get(terms, key, 0.0 + 0.0im) + c * basis_coefficient
    end
    return PauliOperator{T}(terms)
end


"""
    fixed_operator_coefficients(fixed_data, A; algebra_tol=1e-12)

Expand a Hermitian Pauli operator `A` in the already fixed moment basis. This
function never enlarges the moment basis: it throws an error if any Pauli
string in `A` is absent from the fixed closure.
"""
function fixed_operator_coefficients(
    fixed_data,
    A::PauliOperator{T};
    algebra_tol::Float64=1e-12,
) where {T<:Unsigned}
    coefficients = zeros(Float64, fixed_data.ope.moment_count)

    for (key, coefficient) in A.terms
        abs(coefficient) > algebra_tol || continue
        abs(imag(coefficient)) <= algebra_tol || error(
            "scalar positivity operator is not Hermitian",
        )

        mu = get(fixed_data.basis_index, key, 0)
        mu != 0 || error(
            "scalar positivity operator contains a Pauli string outside the " *
            "fixed moment closure",
        )
        coefficients[mu] += real(coefficient)
    end

    reconstructed = pauli_expansion(fixed_data.moment_basis, coefficients)
    residual = norm(A - reconstructed) / max(1.0, norm(A))
    residual <= 100 * algebra_tol || error(
        "failed to reconstruct a scalar positivity operator in the fixed basis; " *
        "relative residual=$residual",
    )
    return coefficients
end

"""
    prepare_scalar_positivity_cuts(fixed_data, positivity_operators)

Convert operators `P_a` into fixed coefficient vectors for constraints

    <P_a> >= 0.

Each input entry must have fields `label` and `operator`.
"""
function prepare_scalar_positivity_cuts(
    fixed_data,
    positivity_operators;
    algebra_tol::Float64=1e-12,
)
    cuts = NamedTuple[]
    for entry in positivity_operators
        coefficients = fixed_operator_coefficients(
            fixed_data,
            entry.operator;
            algebra_tol=algebra_tol,
        )
        push!(cuts, (
            label=String(entry.label),
            coefficients=coefficients,
        ))
    end
    return cuts
end

"""
    build_fixed_ope(auxiliary, H; algebra_tol=1e-12)

Construct once the fixed Hermitian Pauli moment basis

    Q = span_Herm{I, H, B_i^dagger B_j}

and the sparse product representation

    B_i^dagger B_j = coefficient[i,j] * Q[index[i,j]].

The auxiliary operators must be single Pauli strings. They may be repeated or
scaled; linear dependence is removed later using their Hilbert-space Gram
matrix.
"""
function build_fixed_ope(
    auxiliary::AbstractVector{PauliOperator{T}},
    Hop::PauliOperator{T};
    algebra_tol::Float64=1e-12,
) where {T<:Unsigned}
    isempty(auxiliary) && throw(ArgumentError("auxiliary dictionary must be nonempty"))

    raw_count = length(auxiliary)
    product_keys = Matrix{PKey{T}}(undef, raw_count, raw_count)
    product_coefficients = Matrix{ComplexF64}(undef, raw_count, raw_count)
    moment_keys = Set{PKey{T}}()

    identity = unit(PauliOperator{T})
    identity_key, identity_coefficient = single_pauli_term(identity)
    abs(identity_coefficient - 1.0) <= algebra_tol || error(
        "the identity operator does not have unit Pauli coefficient",
    )
    push!(moment_keys, identity_key)

    for (key, coefficient) in Hop.terms
        abs(coefficient) > algebra_tol || continue
        abs(imag(coefficient)) <= algebra_tol || error(
            "Hamiltonian contains a non-real coefficient for a Hermitian Pauli string",
        )
        push!(moment_keys, key)
    end

    adjoints = PauliOperator{T}[H(B) for B in auxiliary]
    for i in 1:raw_count
        _, c = single_pauli_term(auxiliary[i])
        abs(c) > algebra_tol || throw(ArgumentError(
            "auxiliary dictionary contains a numerically zero Pauli string",
        ))

        for j in i:raw_count
            product = adjoints[i] * auxiliary[j]
            key, coefficient = single_pauli_term(product)
            abs(coefficient) > algebra_tol || error(
                "auxiliary product B[$i]^dagger B[$j] vanished numerically",
            )

            product_keys[i, j] = key
            product_coefficients[i, j] = coefficient
            product_keys[j, i] = key
            product_coefficients[j, i] = conj(coefficient)
            push!(moment_keys, key)
        end
    end

    sorted_keys = sort!(collect(moment_keys); by=key -> (key.x, key.z))
    moment_basis = PauliOperator{T}[pauli_string(key) for key in sorted_keys]
    basis_index = Dict{PKey{T},Int}(key => mu for (mu, key) in pairs(sorted_keys))

    index = Matrix{Int}(undef, raw_count, raw_count)
    for i in 1:raw_count, j in 1:raw_count
        index[i, j] = basis_index[product_keys[i, j]]
    end

    moment_entries = [Tuple{Int,Int,ComplexF64}[] for _ in eachindex(moment_basis)]
    for i in 1:raw_count, j in 1:raw_count
        mu = index[i, j]
        push!(moment_entries[mu], (i, j, product_coefficients[i, j]))
    end

    ope = FixedPauliOPE(
        index,
        product_coefficients,
        moment_entries,
        length(moment_basis),
        raw_count,
    )

    trace_coefficients = Float64[real(trace(Q)) for Q in moment_basis]
    count(c -> abs(c) > algebra_tol, trace_coefficients) == 1 || error(
        "fixed moment basis must contain exactly one identity Pauli string",
    )

    energy_coefficients = zeros(Float64, length(moment_basis))
    for (key, coefficient) in Hop.terms
        abs(coefficient) > algebra_tol || continue
        mu = get(basis_index, key, 0)
        mu == 0 && error("Hamiltonian term is absent from the fixed moment basis")
        energy_coefficients[mu] += real(coefficient)
    end

    reconstructed_H = pauli_expansion(moment_basis, energy_coefficients)
    norm(Hop - reconstructed_H) <= 100 * algebra_tol * max(1.0, norm(Hop)) || error(
        "fixed moment basis does not reconstruct the Hamiltonian",
    )

    return (
        moment_basis=moment_basis,
        ope=ope,
        trace_coefficients=trace_coefficients,
        energy_coefficients=energy_coefficients,
        identity_key=identity_key,
        basis_index=basis_index,
    )
end

function auxiliary_gram(auxiliary::AbstractVector{<:PauliOperator})
    n = length(auxiliary)
    S = Matrix{ComplexF64}(undef, n, n)
    for i in 1:n
        for j in i:n
            value = ComplexF64(inner(auxiliary[i], auxiliary[j]))
            S[i, j] = value
            S[j, i] = conj(value)
        end
    end
    return Matrix(hermitian_part(S))
end

"""
    independent_metric_basis(S, rank_tol)

Return V whose columns span the numerically independent auxiliary directions
and satisfy V^dagger S V = I. The same `rank_tol` is used for every numerical
rank reported by the algorithm.
"""
function independent_metric_basis(S::AbstractMatrix, rank_tol::Float64)
    eig = eigen(Hermitian(hermitian_part(S)))
    scale = max(1.0, maximum(abs.(eig.values)))
    threshold = rank_tol * scale

    minimum(eig.values) >= -threshold || error(
        "auxiliary Gram matrix is not positive semidefinite within rank tolerance",
    )

    keep = findall(value -> value > threshold, eig.values)
    isempty(keep) && error("auxiliary dictionary has numerical rank zero")

    V = eig.vectors[:, keep] * Diagonal(1.0 ./ sqrt.(eig.values[keep]))
    metric_residual = norm(adjoint(V) * S * V - I, Inf)
    metric_residual <= 100 * rank_tol || error(
        "failed to construct an S-orthonormal independent auxiliary basis",
    )
    return V
end

function project_operator_to_dictionary(
    auxiliary::AbstractVector{PauliOperator{T}},
    independent_basis::AbstractMatrix,
    target::PauliOperator{T},
) where {T<:Unsigned}
    overlaps = ComplexF64[inner(B, target) for B in auxiliary]
    independent_coefficients = adjoint(independent_basis) * overlaps
    raw_coefficients = independent_basis * independent_coefficients

    target_norm_squared = real(inner(target, target))
    projected_norm_squared = real(dot(independent_coefficients, independent_coefficients))
    residual_squared = max(0.0, target_norm_squared - projected_norm_squared)
    relative_residual = sqrt(residual_squared) / max(sqrt(target_norm_squared), eps(Float64))

    return raw_coefficients, relative_residual
end

function phi_coefficients(
    ope::FixedPauliOPE,
    U::AbstractMatrix,
    X::AbstractMatrix,
)
    size(U, 1) == ope.auxiliary_count || throw(DimensionMismatch(
        "active coefficient matrix has the wrong auxiliary dimension",
    ))
    size(X) == (size(U, 2), size(U, 2)) || throw(DimensionMismatch(
        "coefficient matrix X has the wrong active dimension",
    ))

    lifted = U * X * adjoint(U)
    coefficients = zeros(ComplexF64, ope.moment_count)
    for i in 1:ope.auxiliary_count, j in 1:ope.auxiliary_count
        mu = ope.index[i, j]
        coefficients[mu] += ope.coefficient[i, j] * lifted[j, i]
    end
    return coefficients
end

"""
    build_initial_anchor(...)

Use the deterministic Pauli fallback anchor consisting of I and the distinct
Hermitian Pauli strings occurring in H. The dictionary must represent every
anchor operator. The returned columns are S-orthonormal.
"""
function build_initial_anchor(
    auxiliary::AbstractVector{PauliOperator{T}},
    Hop::PauliOperator{T},
    S::AbstractMatrix,
    independent_basis::AbstractMatrix,
    fixed_data;
    rank_tol::Float64,
    representation_tol::Float64,
    algebra_tol::Float64,
) where {T<:Unsigned}
    identity = unit(PauliOperator{T})
    identity_key, _ = single_pauli_term(identity)

    hamiltonian_keys = PKey{T}[]
    hamiltonian_coefficients = Float64[]
    identity_energy = 0.0

    for key in sort!(collect(keys(Hop.terms)); by=key -> (key.x, key.z))
        coefficient = Hop.terms[key]
        abs(coefficient) > algebra_tol || continue
        abs(imag(coefficient)) <= algebra_tol || error(
            "fallback anchor requires a Hermitian Pauli Hamiltonian",
        )
        if key == identity_key
            identity_energy += real(coefficient)
        else
            push!(hamiltonian_keys, key)
            push!(hamiltonian_coefficients, real(coefficient))
        end
    end

    targets = PauliOperator{T}[identity]
    append!(targets, PauliOperator{T}[pauli_string(key) for key in hamiltonian_keys])

    U_target = Matrix{ComplexF64}(undef, length(auxiliary), length(targets))
    for alpha in eachindex(targets)
        coefficients, residual = project_operator_to_dictionary(
            auxiliary,
            independent_basis,
            targets[alpha],
        )
        residual <= representation_tol || error(
            "initial anchor operator $alpha is not represented by the auxiliary " *
            "dictionary; relative residual=$residual",
        )
        U_target[:, alpha] = coefficients
    end

    target_gram = hermitian_part(adjoint(U_target) * S * U_target)
    target_rank = numerical_rank(target_gram, rank_tol)
    target_rank == size(U_target, 2) || error(
        "deterministic initial anchor is numerically dependent",
    )

    factor = cholesky(Hermitian(target_gram); check=true).U
    U0 = U_target / factor
    active_metric_residual = norm(adjoint(U0) * S * U0 - I, Inf)
    active_metric_residual <= 100 * rank_tol || error(
        "initial active subspace is not S-orthonormal",
    )

    r0 = size(U0, 2)
    W_target = Matrix{ComplexF64}(I, r0, r0) / r0
    K_target = identity_energy * W_target
    for k in eachindex(hamiltonian_coefficients)
        coefficient = hamiltonian_coefficients[k]
        K_target[1, k + 1] += coefficient / 2
        K_target[k + 1, 1] += coefficient / 2
    end

    W0 = factor * W_target * adjoint(factor)
    K0 = factor * K_target * adjoint(factor)
    W0 = Matrix(hermitian_part(W0))
    K0 = Matrix(hermitian_part(K0))

    identity_target = zeros(ComplexF64, fixed_data.ope.moment_count)
    identity_target[fixed_data.basis_index[identity_key]] = 1.0
    hamiltonian_target = ComplexF64.(fixed_data.energy_coefficients)

    identity_representation = phi_coefficients(fixed_data.ope, U0, W0)
    hamiltonian_representation = phi_coefficients(fixed_data.ope, U0, K0)

    identity_residual = norm(identity_representation - identity_target) /
                        max(1.0, norm(identity_target))
    hamiltonian_residual = norm(hamiltonian_representation - hamiltonian_target) /
                           max(1.0, norm(hamiltonian_target))
    minimum_W_eigenvalue = eigmin(Hermitian(W0))

    boundedness_passed =
        identity_residual <= representation_tol &&
        hamiltonian_residual <= representation_tol &&
        minimum_W_eigenvalue > rank_tol &&
        norm(K0 - adjoint(K0), Inf) <= representation_tol

    boundedness_passed || error(
        "initial boundedness checks failed: identity residual=$identity_residual, " *
        "Hamiltonian residual=$hamiltonian_residual, " *
        "lambda_min(W0)=$minimum_W_eigenvalue",
    )

    return (
        U0=U0,
        W0=W0,
        K0=K0,
        identity_residual=identity_residual,
        hamiltonian_residual=hamiltonian_residual,
        minimum_W_eigenvalue=minimum_W_eigenvalue,
        boundedness_passed=boundedness_passed,
    )
end

function evaluate_full_gram(ope::FixedPauliOPE, moments::AbstractVector{<:Real})
    length(moments) == ope.moment_count || throw(DimensionMismatch(
        "moment vector has the wrong fixed dimension",
    ))

    G = Matrix{ComplexF64}(undef, ope.auxiliary_count, ope.auxiliary_count)
    for i in 1:ope.auxiliary_count, j in 1:ope.auxiliary_count
        G[i, j] = ope.coefficient[i, j] * moments[ope.index[i, j]]
    end
    return Matrix(hermitian_part(G))
end

"""
    build_active_ope(ope, U)

Contract the fixed auxiliary OPE with the current active coefficient matrix.
The returned tensor satisfies

    A_alpha^dagger A_beta = sum_mu C[mu, alpha, beta] Q_mu,
    A_alpha = sum_i U[i, alpha] B_i.

This tensor is rebuilt before every SDP. No symbolic products or new moments
are introduced.
"""
function build_active_ope(ope::FixedPauliOPE, U::AbstractMatrix)
    n, r = size(U)
    n == ope.auxiliary_count || throw(DimensionMismatch(
        "active coefficient matrix has the wrong auxiliary dimension",
    ))

    C = zeros(ComplexF64, ope.moment_count, r, r)
    for mu in 1:ope.moment_count
        Cmu = @view C[mu, :, :]
        for (i, j, coefficient) in ope.moment_entries[mu]
            for alpha in 1:r, beta in 1:r
                Cmu[alpha, beta] +=
                    conj(U[i, alpha]) * coefficient * U[j, beta]
            end
        end
        Cmu .= hermitian_part(Cmu)
    end
    return C
end

function evaluate_active_gram(
    active_ope::AbstractArray{<:Number,3},
    moments::AbstractVector{<:Real},
)
    moment_count, r1, r2 = size(active_ope)
    r1 == r2 || throw(DimensionMismatch("active OPE blocks must be square"))
    length(moments) == moment_count || throw(DimensionMismatch(
        "moment vector and active OPE have different moment dimensions",
    ))

    Gactive = zeros(ComplexF64, r1, r1)
    for mu in 1:moment_count
        Cmu = @view active_ope[mu, :, :]
        Gactive .+= moments[mu] .* Cmu
    end
    return Matrix(hermitian_part(Gactive))
end


function active_certificate_coefficients(
    active_ope::AbstractArray{<:Number,3},
    dual_matrix::AbstractMatrix,
)
    moment_count, r1, r2 = size(active_ope)
    r1 == r2 || throw(DimensionMismatch("active OPE blocks must be square"))
    size(dual_matrix) == (r1, r2) || throw(DimensionMismatch(
        "dual matrix has the wrong active dimension",
    ))

    Gamma = hermitian_part(dual_matrix)
    coefficients = zeros(ComplexF64, moment_count)
    for mu in 1:moment_count
        Cmu = @view active_ope[mu, :, :]
        coefficients[mu] = tr(Gamma * Cmu)
    end
    return coefficients
end

function dual_spectrum_summary(
    dual_matrix::AbstractMatrix;
    eigenvalue_tol::Float64=1e-8,
)
    eig = eigen(Hermitian(hermitian_part(dual_matrix)))
    values = Float64.(eig.values)
    scale = max(1.0, maximum(abs.(values)))
    threshold = eigenvalue_tol * scale
    positive = sort(values[values .> threshold]; rev=true)
    total_weight = sum(positive)

    leading_share = isempty(positive) || total_weight == 0.0 ? 0.0 :
                    positive[1] / total_weight
    leading_five_share = isempty(positive) || total_weight == 0.0 ? 0.0 :
                         sum(positive[1:min(5, length(positive))]) / total_weight

    return (
        minimum_eigenvalue=minimum(values),
        numerical_rank=length(positive),
        positive_eigenvalues=positive,
        total_weight=total_weight,
        leading_share=leading_share,
        leading_five_share=leading_five_share,
    )
end

function print_leading_dual_directions(
    labels::AbstractVector{<:AbstractString},
    U::AbstractMatrix,
    dual_matrix::AbstractMatrix;
    maximum_directions::Int=6,
    maximum_terms::Int=10,
    eigenvalue_tol::Float64=1e-8,
    coefficient_tol::Float64=5e-2,
)
    size(U, 1) == length(labels) || throw(DimensionMismatch(
        "operator labels do not match the auxiliary dictionary",
    ))

    eig = eigen(Hermitian(hermitian_part(dual_matrix)))
    values = Float64.(eig.values)
    scale = max(1.0, maximum(abs.(values)))
    threshold = eigenvalue_tol * scale
    order = sortperm(values; rev=true)

    printed = 0
    for k in order
        lambda = values[k]
        lambda > threshold || continue
        printed += 1
        printed > maximum_directions && break

        raw = U * eig.vectors[:, k]
        raw_scale = maximum(abs.(raw))
        selected = raw_scale == 0.0 ? Int[] : findall(
            index -> abs(raw[index]) >= coefficient_tol * raw_scale,
            eachindex(raw),
        )
        selected = sort(selected; by=index -> abs(raw[index]), rev=true)
        selected = selected[1:min(maximum_terms, length(selected))]

        @printf("  dual direction %d: lambda=%.6e\n", printed, lambda)
        for index in selected
            coefficient = raw[index]
            @printf(
                "    %+.6e%+.6ei  %s\n",
                real(coefficient),
                imag(coefficient),
                labels[index],
            )
        end
    end
    return nothing
end

function add_active_psd_constraint!(
    model::Model,
    y,
    active_ope::AbstractArray{<:Number,3};
    coefficient_tol::Float64,
)
    moment_count, r1, r2 = size(active_ope)
    r1 == r2 || throw(DimensionMismatch("active OPE blocks must be square"))
    length(y) == moment_count || throw(DimensionMismatch(
        "SDP variables and active OPE have different moment dimensions",
    ))

    block_re = [AffExpr(0.0) for _ in 1:r1, _ in 1:r1]
    block_im = [AffExpr(0.0) for _ in 1:r1, _ in 1:r1]

    for mu in 1:moment_count, alpha in 1:r1, beta in 1:r1
        coefficient = active_ope[mu, alpha, beta]
        re = real(coefficient)
        im_part = imag(coefficient)

        if abs(re) > coefficient_tol
            add_to_expression!(block_re[alpha, beta], re, y[mu])
        end
        if abs(im_part) > coefficient_tol
            add_to_expression!(block_im[alpha, beta], im_part, y[mu])
        end
    end

    complex_block = [
        block_re[alpha, beta] + im * block_im[alpha, beta]
        for alpha in 1:r1, beta in 1:r1
    ]

    # Keep the native Hermitian cone constraint so JuMP can return its
    # Hermitian dual matrix directly. MosekTools bridges this to the real
    # representation expected by MOSEK.
    return @constraint(
        model,
        Hermitian(complex_block) in HermitianPSDCone(),
    )
end


function add_scalar_positivity_constraints!(
    model::Model,
    y,
    scalar_cuts;
    coefficient_tol::Float64,
)
    constraints = ConstraintRef[]

    for cut in scalar_cuts
        length(cut.coefficients) == length(y) || throw(DimensionMismatch(
            "scalar positivity cut has the wrong moment dimension",
        ))

        expression = AffExpr(0.0)
        for mu in eachindex(cut.coefficients)
            coefficient = cut.coefficients[mu]
            abs(coefficient) > coefficient_tol || continue
            add_to_expression!(expression, coefficient, y[mu])
        end
        push!(constraints, @constraint(model, expression >= 0.0))
    end

    return constraints
end

function solve_active_sdp(
    fixed_data,
    active_ope::AbstractArray{<:Number,3};
    scalar_cuts=NamedTuple[],
    previous_moments=nothing,
    optimizer=SDP_OPTIMIZER,
    set_mosek_attributes::Bool=true,
    tol_gap_rel::Float64=1e-8,
    tol_feas::Float64=1e-8,
    max_iter::Int=2_000_000,
    coefficient_tol::Float64=1e-13,
)
    moment_count = fixed_data.ope.moment_count
    length(fixed_data.moment_basis) == moment_count || error(
        "fixed moment basis dimension changed unexpectedly",
    )
    size(active_ope, 1) == moment_count || throw(DimensionMismatch(
        "active OPE has the wrong fixed moment dimension",
    ))

    model = Model(optimizer)
    set_mosek_attributes && configure_mosek!(
        model;
        tol_gap_rel=tol_gap_rel,
        tol_feas=tol_feas,
        max_iter=max_iter,
    )

    @variable(model, y[1:moment_count])
    if previous_moments !== nothing
        length(previous_moments) == moment_count || throw(DimensionMismatch(
            "warm-start moment vector has the wrong fixed dimension",
        ))
        for mu in 1:moment_count
            set_start_value(y[mu], previous_moments[mu])
        end
    end

    psd_constraint = add_active_psd_constraint!(
        model,
        y,
        active_ope;
        coefficient_tol=coefficient_tol,
    )
    scalar_constraints = add_scalar_positivity_constraints!(
        model,
        y,
        scalar_cuts;
        coefficient_tol=coefficient_tol,
    )
    normalization_constraint = @constraint(
        model,
        dot(fixed_data.trace_coefficients, y) == 1.0,
    )
    @objective(model, Min, dot(fixed_data.energy_coefficients, y))

    optimize!(model)

    termination = termination_status(model)
    primal_stat = primal_status(model)
    dual_stat = dual_status(model)
    primal_feasible = has_values(model) &&
                      (primal_stat == MOI.FEASIBLE_POINT || primal_stat == MOI.NEARLY_FEASIBLE_POINT)
    dual_feasible = dual_stat == MOI.FEASIBLE_POINT || dual_stat == MOI.NEARLY_FEASIBLE_POINT

    (primal_feasible && dual_feasible) || return (
        success=false,
        termination_status=termination,
        primal_status=primal_stat,
        dual_status=dual_stat,
        moments=Float64[],
        lower_bound=NaN,
        primal_objective=NaN,
        dual_matrix=zeros(ComplexF64, 0, 0),
        normalization_dual=NaN,
        scalar_cut_values=Float64[],
        scalar_cut_duals=Float64[],
        minimum_scalar_cut_value=NaN,
        scalar_cut_complementarity=NaN,
        certificate_residual=NaN,
        complementarity=NaN,
        dual_minimum_eigenvalue=NaN,
        dual_rank=0,
        leading_dual_share=NaN,
        leading_five_dual_share=NaN,
    )

    moments = Float64.(value.(y))
    all(isfinite, moments) || error("solver returned non-finite moment values")
    primal_objective = dot(fixed_data.energy_coefficients, moments)
    lower_bound = Float64(objective_bound(model))
    isfinite(lower_bound) || error("optimizer returned a non-finite objective bound")

    gap_slack = max(
        100 * tol_feas,
        10 * tol_gap_rel * max(1.0, abs(primal_objective), abs(lower_bound)),
    )
    lower_bound <= primal_objective + gap_slack || error(
        "dual lower bound exceeds the primal objective beyond solver tolerance",
    )

    dual_matrix = Matrix(hermitian_part(Matrix(dual(psd_constraint))))
    normalization_dual = Float64(dual(normalization_constraint))
    scalar_cut_values = Float64[
        dot(cut.coefficients, moments)
        for cut in scalar_cuts
    ]
    scalar_cut_duals = Float64[
        dual(constraint)
        for constraint in scalar_constraints
    ]

    dual_sign_slack = max(100 * tol_feas, 1e-8)
    all(value -> value >= -dual_sign_slack, scalar_cut_duals) || error(
        "solver returned a negative dual multiplier for a scalar positivity cut",
    )

    certificate_coefficients = active_certificate_coefficients(
        active_ope,
        dual_matrix,
    )
    for (cut, multiplier) in zip(scalar_cuts, scalar_cut_duals)
        certificate_coefficients .+= multiplier .* ComplexF64.(cut.coefficients)
    end
    certificate_target =
        ComplexF64.(fixed_data.energy_coefficients) .-
        lower_bound .* ComplexF64.(fixed_data.trace_coefficients)
    certificate_residual =
        norm(certificate_coefficients - certificate_target) /
        max(1.0, norm(certificate_target))

    active_gram = evaluate_active_gram(active_ope, moments)
    psd_complementarity = real(tr(dual_matrix * active_gram))
    scalar_cut_complementarity = sum(scalar_cut_duals .* scalar_cut_values)
    complementarity = psd_complementarity + scalar_cut_complementarity
    minimum_scalar_cut_value = isempty(scalar_cut_values) ? NaN : minimum(scalar_cut_values)
    dual_summary = dual_spectrum_summary(dual_matrix)

    return (
        success=true,
        termination_status=termination,
        primal_status=primal_stat,
        dual_status=dual_stat,
        moments=moments,
        lower_bound=lower_bound,
        primal_objective=primal_objective,
        dual_matrix=dual_matrix,
        normalization_dual=normalization_dual,
        scalar_cut_values=scalar_cut_values,
        scalar_cut_duals=scalar_cut_duals,
        minimum_scalar_cut_value=minimum_scalar_cut_value,
        scalar_cut_complementarity=scalar_cut_complementarity,
        certificate_residual=certificate_residual,
        complementarity=complementarity,
        dual_minimum_eigenvalue=dual_summary.minimum_eigenvalue,
        dual_rank=dual_summary.numerical_rank,
        leading_dual_share=dual_summary.leading_share,
        leading_five_dual_share=dual_summary.leading_five_share,
    )
end

"""
    residual_metric_basis(S, V, U; rank_tol, eps_span)

Return an S-orthonormal basis R for the part of the independent auxiliary
space that is outside the current active span U. Thus

    U^dagger S R = 0,    R^dagger S R = I.

The Hamiltonian-direction search is performed only in this residual space, so
any selected operator is guaranteed to enlarge the active moment matrix.
"""
function residual_metric_basis(
    S::AbstractMatrix,
    independent_basis::AbstractMatrix,
    U::AbstractMatrix;
    rank_tol::Float64,
    eps_span::Float64,
)
    auxiliary_rank = size(independent_basis, 2)
    active_dimension = size(U, 2)
    active_dimension <= auxiliary_rank || error(
        "active dimension exceeds the independent auxiliary rank",
    )

    remaining_dimension = auxiliary_rank - active_dimension
    remaining_dimension == 0 && return zeros(
        ComplexF64,
        size(U, 1),
        0,
    )

    coordinates = adjoint(independent_basis) * S * U
    coordinate_residual = norm(adjoint(coordinates) * coordinates - I, Inf)
    coordinate_residual <= max(100 * rank_tol, 10 * eps_span) || error(
        "active subspace is not contained in the independent auxiliary span",
    )

    projector = hermitian_part(
        Matrix{ComplexF64}(I, auxiliary_rank, auxiliary_rank) -
        coordinates * adjoint(coordinates),
    )
    projector_eig = eigen(Hermitian(projector))
    order = sortperm(projector_eig.values; rev=true)
    keep = order[1:remaining_dimension]

    minimum(projector_eig.values[keep]) > 0.5 || error(
        "failed to identify the residual auxiliary subspace",
    )
    if active_dimension > 0
        rejected = order[(remaining_dimension + 1):end]
        maximum(projector_eig.values[rejected]) < 0.5 || error(
            "residual auxiliary projector has an ambiguous numerical rank",
        )
    end

    R = independent_basis * projector_eig.vectors[:, keep]

    # Remove roundoff-level components in the active span, then normalize.
    R -= U * (adjoint(U) * (S * R))
    residual_gram = hermitian_part(adjoint(R) * S * R)
    residual_eig = eigen(Hermitian(residual_gram))
    residual_scale = max(1.0, maximum(abs.(residual_eig.values)))
    threshold = max(rank_tol^2 * residual_scale, eps_span^2)

    all(value -> value > threshold, residual_eig.values) || error(
        "residual auxiliary basis lost numerical rank",
    )
    R = R * residual_eig.vectors *
        Diagonal(1.0 ./ sqrt.(residual_eig.values))

    tolerance = max(100 * rank_tol, 10 * eps_span)
    norm(adjoint(U) * S * R, Inf) <= tolerance || error(
        "residual auxiliary basis is not S-orthogonal to the active span",
    )
    norm(adjoint(R) * S * R - I, Inf) <= tolerance || error(
        "residual auxiliary basis is not S-orthonormal",
    )
    return R
end

function fixed_overlap_matrix(
    ope::FixedPauliOPE,
    operator_coefficients::AbstractVector{<:Number};
    coefficient_tol::Float64,
)
    length(operator_coefficients) == ope.moment_count || throw(DimensionMismatch(
        "operator coefficients and fixed OPE have different moment dimensions",
    ))

    M = zeros(ComplexF64, ope.auxiliary_count, ope.auxiliary_count)
    for mu in 1:ope.moment_count
        weight = ComplexF64(operator_coefficients[mu])
        abs(weight) > coefficient_tol || continue

        for (i, j, product_coefficient) in ope.moment_entries[mu]
            M[i, j] += conj(weight) * product_coefficient
        end
    end
    return Matrix(hermitian_part(M))
end

"""
    hamiltonian_crossing_direction(...)

Let C_a be an S-orthonormal basis for the unused auxiliary directions. Build

    (M_I)_{ab} = <I, C_a^dagger C_b>,
    (M_H)_{ab} = <H, C_a^dagger C_b>.

On the support of M_I, solve

    M_H v = mu M_I v.

Only mu > 0 gives a finite positive crossing of M_I - t M_H. The largest
positive mu has the earliest crossing t_cross = 1 / mu. Return that single
operator direction, S-orthonormalized and ready to append to U.
"""
function hamiltonian_crossing_direction(
    M_I_full::AbstractMatrix,
    M_H_full::AbstractMatrix,
    S::AbstractMatrix,
    independent_basis::AbstractMatrix,
    U::AbstractMatrix;
    rank_tol::Float64,
    eps_span::Float64,
    eps_mu::Float64,
)
    R = residual_metric_basis(
        S,
        independent_basis,
        U;
        rank_tol=rank_tol,
        eps_span=eps_span,
    )
    remaining_dimension = size(R, 2)

    if remaining_dimension == 0
        return (
            found=false,
            direction=zeros(ComplexF64, size(U, 1), 0),
            remaining_dimension=0,
            identity_support_rank=0,
            positive_mu_count=0,
            mu=NaN,
            crossing_time=NaN,
            identity_metric_residual=NaN,
        )
    end

    size(M_I_full) == size(M_H_full) || throw(DimensionMismatch(
        "full Hamiltonian-cut matrices have different dimensions",
    ))
    size(M_I_full, 1) == size(U, 1) || throw(DimensionMismatch(
        "Hamiltonian-cut matrices have the wrong auxiliary dimension",
    ))

    M_I = hermitian_part(adjoint(R) * M_I_full * R)
    M_H = hermitian_part(adjoint(R) * M_H_full * R)

    identity_eig = eigen(Hermitian(M_I))
    identity_values = Float64.(identity_eig.values)
    identity_scale = max(1.0, maximum(abs.(identity_values)))
    identity_threshold = rank_tol * identity_scale

    minimum(identity_values) >= -identity_threshold || error(
        "Hamiltonian-cut identity matrix M_I is not positive semidefinite",
    )

    keep = findall(value -> value > identity_threshold, identity_values)
    identity_support_rank = length(keep)
    if identity_support_rank == 0
        return (
            found=false,
            direction=zeros(ComplexF64, size(U, 1), 0),
            remaining_dimension=remaining_dimension,
            identity_support_rank=0,
            positive_mu_count=0,
            mu=NaN,
            crossing_time=NaN,
            identity_metric_residual=NaN,
        )
    end

    W = identity_eig.vectors[:, keep] *
        Diagonal(1.0 ./ sqrt.(identity_values[keep]))
    identity_metric_residual = norm(adjoint(W) * M_I * W - I, Inf)
    identity_metric_residual <= 100 * rank_tol || error(
        "failed to whiten the support of M_I",
    )

    whitened_H = hermitian_part(adjoint(W) * M_H * W)
    hamiltonian_eig = eigen(Hermitian(whitened_H))
    mu_values = Float64.(hamiltonian_eig.values)
    mu_scale = max(1.0, maximum(abs.(mu_values)))
    mu_threshold = eps_mu * mu_scale
    positive = findall(value -> value > mu_threshold, mu_values)

    if isempty(positive)
        return (
            found=false,
            direction=zeros(ComplexF64, size(U, 1), 0),
            remaining_dimension=remaining_dimension,
            identity_support_rank=identity_support_rank,
            positive_mu_count=0,
            mu=NaN,
            crossing_time=NaN,
            identity_metric_residual=identity_metric_residual,
        )
    end

    selected = positive[argmax(mu_values[positive])]
    mu = mu_values[selected]
    reduced_coefficients = W * hamiltonian_eig.vectors[:, selected]

    # Normalize first in the M_I metric, exactly as in the generalized
    # eigenvalue derivation.
    mi_norm_squared = real(
        dot(reduced_coefficients, M_I * reduced_coefficients),
    )
    mi_norm_squared > identity_threshold || error(
        "selected Hamiltonian direction has zero M_I norm",
    )
    reduced_coefficients ./= sqrt(mi_norm_squared)

    direction = R * reduced_coefficients

    # The active PSD block uses the auxiliary Hilbert-space metric S, so make
    # the returned column S-orthonormal without changing its Rayleigh quotient.
    direction -= U * (adjoint(U) * (S * direction))
    s_norm_squared = real(dot(direction, S * direction))
    s_norm_squared > eps_span^2 || error(
        "selected Hamiltonian direction lies in the active span",
    )
    direction ./= sqrt(s_norm_squared)
    Z = reshape(direction, :, 1)

    tolerance = max(100 * rank_tol, 10 * eps_span)
    norm(adjoint(U) * S * Z, Inf) <= tolerance || error(
        "Hamiltonian direction is not S-orthogonal to the active span",
    )
    norm(adjoint(Z) * S * Z - I, Inf) <= tolerance || error(
        "Hamiltonian direction is not S-normalized",
    )

    return (
        found=true,
        direction=Z,
        remaining_dimension=remaining_dimension,
        identity_support_rank=identity_support_rank,
        positive_mu_count=length(positive),
        mu=mu,
        crossing_time=1.0 / mu,
        identity_metric_residual=identity_metric_residual,
    )
end

function full_gram_diagnostics(
    G::AbstractMatrix,
    independent_basis::AbstractMatrix;
    eps_psd::Float64,
)
    reduced_G = hermitian_part(adjoint(independent_basis) * G * independent_basis)
    eigenvalues = Float64.(eigvals(Hermitian(reduced_G)))
    return (
        minimum_eigenvalue=minimum(eigenvalues),
        negative_count=count(value -> value < -eps_psd, eigenvalues),
    )
end

function append_active_directions(
    U::AbstractMatrix,
    Z::AbstractMatrix,
    S::AbstractMatrix;
    rank_tol::Float64,
    eps_span::Float64,
)
    size(U, 1) == size(Z, 1) || throw(DimensionMismatch(
        "active and new direction matrices have different auxiliary dimensions",
    ))
    size(Z, 2) > 0 || return Matrix(U)

    U_next = hcat(U, Z)
    norm(U_next[:, 1:size(U, 2)] - U, Inf) == 0 || error(
        "active subspaces are not nested",
    )

    tolerance = max(100 * rank_tol, 10 * eps_span)
    norm(adjoint(U_next) * S * U_next - I, Inf) <= tolerance || error(
        "updated active subspace is not S-orthonormal",
    )
    return U_next
end

"""
    fixed_moment_adaptive_bootstrap(H, auxiliary; ...)

Solve a sequence of SDPs with one fixed moment vector. At each iteration:

1. rebuild and impose the full active PSD block U^dagger G(y) U >= 0;
2. form an S-orthonormal basis C for the unused auxiliary directions;
3. construct M_I and M_H from C_a^dagger C_b;
4. solve M_H v = mu M_I v on the positive support of M_I;
5. append only the direction with the largest positive mu, equivalently the
   earliest positive crossing t_cross = 1 / mu.

The SDP solution is still used to report whether the full auxiliary Gram
matrix is PSD, but its negative eigenvectors are never used to choose the next
operator. The fixed moment basis and fixed auxiliary OPE never change.
"""
function fixed_moment_adaptive_bootstrap(
    Hop::PauliOperator{T},
    auxiliary::AbstractVector{PauliOperator{T}};
    max_sdps::Int=30,
    eps_psd::Float64=1e-8,
    eps_span::Float64=1e-8,
    eps_mu::Float64=1e-10,
    rank_tol::Float64=1e-10,
    representation_tol::Float64=1e-9,
    monotonicity_tol::Float64=1e-7,
    algebra_tol::Float64=1e-12,
    coefficient_tol::Float64=1e-13,
    optimizer=SDP_OPTIMIZER,
    set_mosek_attributes::Bool=true,
    tol_gap_rel::Float64=1e-8,
    tol_feas::Float64=1e-8,
    max_iter::Int=2_000_000,
) where {T<:Unsigned}
    max_sdps >= 1 || throw(ArgumentError("max_sdps must be at least one"))
    eps_psd > 0 || throw(ArgumentError("eps_psd must be positive"))
    eps_span > 0 || throw(ArgumentError("eps_span must be positive"))
    eps_mu > 0 || throw(ArgumentError("eps_mu must be positive"))
    rank_tol > 0 || throw(ArgumentError("rank_tol must be positive"))

    fixed_data = build_fixed_ope(auxiliary, Hop; algebra_tol=algebra_tol)
    fixed_moment_count = length(fixed_data.moment_basis)

    identity_coefficients = zeros(ComplexF64, fixed_data.ope.moment_count)
    identity_index = fixed_data.basis_index[fixed_data.identity_key]
    identity_coefficients[identity_index] = 1.0
    M_I_full = fixed_overlap_matrix(
        fixed_data.ope,
        identity_coefficients;
        coefficient_tol=coefficient_tol,
    )
    M_H_full = fixed_overlap_matrix(
        fixed_data.ope,
        fixed_data.energy_coefficients;
        coefficient_tol=coefficient_tol,
    )

    S = auxiliary_gram(auxiliary)
    independent_basis = independent_metric_basis(S, rank_tol)
    auxiliary_rank = size(independent_basis, 2)

    anchor = build_initial_anchor(
        auxiliary,
        Hop,
        S,
        independent_basis,
        fixed_data;
        rank_tol=rank_tol,
        representation_tol=representation_tol,
        algebra_tol=algebra_tol,
    )
    U = anchor.U0

    println("raw auxiliary count = ", length(auxiliary))
    println("auxiliary numerical rank = ", auxiliary_rank)
    println("fixed moment-basis dimension = ", fixed_moment_count)
    println("initial active dimension = ", size(U, 2))
    @printf("identity representation residual = %.6e\n", anchor.identity_residual)
    @printf("Hamiltonian representation residual = %.6e\n", anchor.hamiltonian_residual)
    @printf("smallest eigenvalue of W0 = %.6e\n", anchor.minimum_W_eigenvalue)

    history = NamedTuple[]
    previous_moments = nothing
    previous_bound = -Inf
    final_solution = nothing
    final_active_ope = nothing
    final_minimum_eigenvalue = NaN
    final_crossing_mu = NaN
    final_crossing_time = NaN
    stop_reason = :maximum_sdps

    for iteration in 1:max_sdps
        size(U, 2) <= auxiliary_rank || error(
            "active dimension exceeds the independent auxiliary rank",
        )
        active_rank = numerical_rank(adjoint(U) * S * U, rank_tol)
        active_rank == size(U, 2) || error(
            "active coefficient matrix lost numerical rank",
        )

        active_ope = build_active_ope(fixed_data.ope, U)
        size(active_ope) == (fixed_moment_count, size(U, 2), size(U, 2)) || error(
            "active OPE has an inconsistent dimension",
        )
        final_active_ope = active_ope

        solution = solve_active_sdp(
            fixed_data,
            active_ope;
            previous_moments=previous_moments,
            optimizer=optimizer,
            set_mosek_attributes=set_mosek_attributes,
            tol_gap_rel=tol_gap_rel,
            tol_feas=tol_feas,
            max_iter=max_iter,
            coefficient_tol=coefficient_tol,
        )

        if !solution.success
            @printf(
                "iteration=%d status=%s lower_bound=NaN active_dimension=%d added=false\n",
                iteration,
                string(solution.termination_status),
                size(U, 2),
            )
            stop_reason = :solver_failure
            final_solution = solution
            break
        end

        length(solution.moments) == fixed_moment_count || error(
            "solver changed the fixed number of moment variables",
        )

        monotone_slack = isfinite(previous_bound) ? max(
            monotonicity_tol,
            100 * tol_feas,
            10 * tol_gap_rel * max(1.0, abs(previous_bound), abs(solution.lower_bound)),
        ) : max(monotonicity_tol, 100 * tol_feas)
        if isfinite(previous_bound)
            solution.lower_bound + monotone_slack >= previous_bound || error(
                "lower bound decreased beyond monotonicity tolerance",
            )
        end
        improvement = isfinite(previous_bound) ? solution.lower_bound - previous_bound : 0.0
        abs(improvement) <= monotone_slack && (improvement = 0.0)

        G = evaluate_full_gram(fixed_data.ope, solution.moments)
        active_G = evaluate_active_gram(active_ope, solution.moments)
        direct_active_G = hermitian_part(adjoint(U) * G * U)
        reconstruction_residual = norm(active_G - direct_active_G) /
                                  max(1.0, norm(direct_active_G))
        reconstruction_residual <= max(100 * rank_tol, 1e-10) || error(
            "active OPE does not reconstruct U^dagger G(y) U",
        )

        active_minimum_eigenvalue = eigmin(Hermitian(active_G))
        active_feasibility_slack = max(100 * tol_feas, eps_psd)
        active_minimum_eigenvalue >= -active_feasibility_slack || error(
            "solver returned a point violating the active PSD block",
        )

        full_G_rank = numerical_rank(G, rank_tol)
        full_diagnostics = full_gram_diagnostics(
            G,
            independent_basis;
            eps_psd=eps_psd,
        )
        final_minimum_eigenvalue = full_diagnostics.minimum_eigenvalue

        crossing = hamiltonian_crossing_direction(
            M_I_full,
            M_H_full,
            S,
            independent_basis,
            U;
            rank_tol=rank_tol,
            eps_span=eps_span,
            eps_mu=eps_mu,
        )
        final_crossing_mu = crossing.mu
        final_crossing_time = crossing.crossing_time

        should_add =
            full_diagnostics.negative_count > 0 &&
            crossing.found &&
            iteration < max_sdps

        @printf(
            "iteration=%d status=%s lower_bound=%.12g improvement=%.6e active_dimension=%d active_rank=%d full_G_rank=%d full_lambda_min=%.6e negative_count=%d remaining=%d mu=%.6e t_cross=%.6e added=%s\n",
            iteration,
            string(solution.termination_status),
            solution.lower_bound,
            improvement,
            size(U, 2),
            active_rank,
            full_G_rank,
            full_diagnostics.minimum_eigenvalue,
            full_diagnostics.negative_count,
            crossing.remaining_dimension,
            crossing.mu,
            crossing.crossing_time,
            string(should_add),
        )

        push!(history, (
            iteration=iteration,
            lower_bound=solution.lower_bound,
            primal_objective=solution.primal_objective,
            active_dimension=size(U, 2),
            active_rank=active_rank,
            full_G_rank=full_G_rank,
            minimum_generalized_eigenvalue=full_diagnostics.minimum_eigenvalue,
            negative_count=full_diagnostics.negative_count,
            remaining_dimension=crossing.remaining_dimension,
            identity_support_rank=crossing.identity_support_rank,
            positive_mu_count=crossing.positive_mu_count,
            crossing_mu=crossing.mu,
            crossing_time=crossing.crossing_time,
            added=should_add,
            termination_status=solution.termination_status,
        ))

        final_solution = solution
        previous_moments = solution.moments
        previous_bound = solution.lower_bound

        if full_diagnostics.negative_count == 0
            stop_reason = :full_auxiliary_psd
            break
        elseif crossing.remaining_dimension == 0
            stop_reason = :auxiliary_span_exhausted
            break
        elseif !crossing.found
            stop_reason = :no_positive_hamiltonian_crossing
            break
        elseif iteration == max_sdps
            stop_reason = :maximum_sdps
            break
        end

        U = append_active_directions(
            U,
            crossing.direction,
            S;
            rank_tol=rank_tol,
            eps_span=eps_span,
        )
    end

    final_bound = NaN
    if final_solution !== nothing && final_solution.success
        final_bound = final_solution.lower_bound
    end
    final_active_rank = numerical_rank(adjoint(U) * S * U, rank_tol)

    @printf("final lower bound = %.12g\n", final_bound)
    println("number of successful SDPs = ", length(history))
    println("final active dimension and rank = ", size(U, 2), " and ", final_active_rank)
    @printf("final smallest generalized eigenvalue = %.6e\n", final_minimum_eigenvalue)
    @printf("last Hamiltonian crossing mu and time = %.6e and %.6e\n", final_crossing_mu, final_crossing_time)
    println("stopping reason = ", stop_reason)

    return (
        solution=final_solution,
        history=history,
        stop_reason=stop_reason,
        active_coefficients=U,
        active_ope=final_active_ope,
        auxiliary_gram=S,
        independent_auxiliary_basis=independent_basis,
        fixed_moment_basis=fixed_data.moment_basis,
        fixed_ope=fixed_data.ope,
        anchor_W=anchor.W0,
        anchor_K=anchor.K0,
    )
end

function tfim_local_dictionary(
    Hop::PauliOperator{UInt64},
    L::Int;
    max_local_range::Int=2,
    periodic::Bool=true,
    algebra_tol::Float64=1e-12,
)
    1 <= L <= 64 || throw(ArgumentError(
        "L must satisfy 1 <= L <= 64",
    ))
    1 <= max_local_range <= L || throw(ArgumentError(
        "max_local_range must satisfy 1 <= max_local_range <= L",
    ))

    dictionary = PauliOperator{UInt64}[]
    seen = Set{PKey{UInt64}}()

    function add_string!(A::PauliOperator{UInt64})
        key, coefficient = single_pauli_term(A)

        abs(coefficient) > algebra_tol || return
        key in seen && return

        push!(seen, key)
        push!(dictionary, pauli_string(key))
        return
    end

    identity = unit(PauliOperator{UInt64})
    add_string!(identity)

    # Include every Pauli string whose support fits inside a contiguous
    # block of at most max_local_range sites.
    #
    # For width > 1, requiring nonidentity operators at both endpoints
    # avoids regenerating strings already included at a smaller range.
    for width in 1:max_local_range
        starts = periodic ? (0:L-1) : (0:(L - width))

        for first_site in starts
            site_indices = if periodic
                [
                    mod(first_site + offset, L)
                    for offset in 0:width-1
                ]
            else
                collect(first_site:(first_site + width - 1))
            end

            # Digit convention:
            #   0 -> I
            #   1 -> X
            #   2 -> Y
            #   3 -> Z
            for code in 1:(4^width - 1)
                digits = code
                local_digits = Vector{Int}(undef, width)

                for offset in 1:width
                    local_digits[offset] = digits % 4
                    digits ÷= 4
                end

                # The endpoints determine the actual local range.
                if width > 1 &&
                   (local_digits[1] == 0 || local_digits[end] == 0)
                    continue
                end

                A = identity

                for (site, digit) in zip(site_indices, local_digits)
                    if digit == 1
                        A = A * px(site)
                    elseif digit == 2
                        A = A * py(site)
                    elseif digit == 3
                        A = A * pz(site)
                    end
                end

                add_string!(A)
            end
        end
    end

    # Ensure that every Pauli string appearing in H is represented.
    # For TFIM with max_local_range >= 2, these terms should already
    # be included, but this makes the requirement explicit.
    for key in sort!(
        collect(keys(Hop.terms));
        by=key -> (key.x, key.z),
    )
        abs(Hop.terms[key]) > algebra_tol || continue
        add_string!(pauli_string(key))
    end

    return dictionary
end



"""
    tfim_T_operator(L, i; periodic=true)

Construct

    T_i = X_i X_{i+1} + X_i Z_{i+1} Z_{i+2} + Z_i Z_{i+2}.
"""
function tfim_T_operator(
    L::Int,
    i::Int;
    periodic::Bool=true,
)
    L >= 3 || throw(ArgumentError("T_i requires L >= 3"))

    if periodic
        0 <= i <= L - 1 || throw(ArgumentError(
            "periodic T_i index must satisfy 0 <= i <= L-1",
        ))
        j = mod(i + 1, L)
        k = mod(i + 2, L)
    else
        0 <= i <= L - 3 || throw(ArgumentError(
            "open-chain T_i index must satisfy 0 <= i <= L-3",
        ))
        j = i + 1
        k = i + 2
    end

    return px(i) * px(j) +
           px(i) * pz(j) * pz(k) +
           pz(i) * pz(k)
end

"""
    tfim_T_positivity_operators(L; periodic=true)

Construct the exact closure-preserving scalar positivity operators

    P_i = sqrt(3) I - T_i,

so that imposing `<P_i> >= 0` is exactly `<T_i> <= sqrt(3)`. The identity
`T_i^2 = 3I` is checked algebraically before each cut is returned.
"""
function tfim_T_positivity_operators(
    L::Int;
    periodic::Bool=true,
    algebra_tol::Float64=1e-12,
)
    identity = unit(PauliOperator{UInt64})
    starts = periodic ? (0:L-1) : (0:L-3)
    positivity_operators = NamedTuple[]

    for i in starts
        T_i = tfim_T_operator(L, i; periodic=periodic)
        square_residual = norm(T_i * T_i - 3.0 * identity)
        square_residual <= 100 * algebra_tol || error(
            "T[$i]^2 != 3I within algebra tolerance; residual=$square_residual",
        )

        push!(positivity_operators, (
            label="sqrt(3) I - T[$i]",
            operator=sqrt(3.0) * identity - T_i,
        ))
    end

    return positivity_operators
end

function tfim_subset_dictionary(
    Hop::PauliOperator{UInt64},
    L::Int;
    include_y::Bool,
    include_z::Bool,
    periodic::Bool=true,
    algebra_tol::Float64=1e-12,
)
    1 <= L <= 64 || throw(ArgumentError("L must satisfy 1 <= L <= 64"))

    operators = PauliOperator{UInt64}[]
    labels = String[]
    seen = Set{PKey{UInt64}}()

    function add_string!(A::PauliOperator{UInt64}, label::AbstractString)
        key, coefficient = single_pauli_term(A)
        abs(coefficient) > algebra_tol || return
        key in seen && return
        push!(seen, key)
        push!(operators, pauli_string(key))
        push!(labels, String(label))
        return
    end

    identity = unit(PauliOperator{UInt64})
    add_string!(identity, "I")

    # Anchor operators: every transverse-field string X_i and every Ising
    # bond string B_i = Z_i Z_{i+1}.
    for i in 0:L-1
        add_string!(px(i), "X[$i]")
    end

    bond_range = periodic ? (0:L-1) : (0:L-2)
    for i in bond_range
        j = periodic ? mod(i + 1, L) : i + 1
        add_string!(pz(i) * pz(j), "Z[$i]Z[$j]")
    end

    if include_y
        for i in 0:L-1
            add_string!(py(i), "Y[$i]")
        end
    end

    if include_z
        for i in 0:L-1
            add_string!(pz(i), "Z[$i]")
        end
    end

    # Explicitly verify that every Hamiltonian string is represented.
    for key in keys(Hop.terms)
        abs(Hop.terms[key]) > algebra_tol || continue
        key in seen || error(
            "subset dictionary does not represent every Hamiltonian string",
        )
    end

    return (operators=operators, labels=labels)
end

function run_full_subset_bootstrap(
    Hop::PauliOperator{T},
    subset;
    subset_name::AbstractString,
    scalar_positivity_operators=NamedTuple[],
    rank_tol::Float64=1e-10,
    algebra_tol::Float64=1e-12,
    coefficient_tol::Float64=1e-13,
    optimizer=SDP_OPTIMIZER,
    set_mosek_attributes::Bool=true,
    tol_gap_rel::Float64=1e-8,
    tol_feas::Float64=1e-8,
    max_iter::Int=2_000_000,
) where {T<:Unsigned}
    auxiliary = subset.operators
    labels = subset.labels

    fixed_data = build_fixed_ope(auxiliary, Hop; algebra_tol=algebra_tol)
    scalar_cuts = prepare_scalar_positivity_cuts(
        fixed_data,
        scalar_positivity_operators;
        algebra_tol=algebra_tol,
    )
    S = auxiliary_gram(auxiliary)
    U = independent_metric_basis(S, rank_tol)
    active_ope = build_active_ope(fixed_data.ope, U)

    println()
    println("================ ", subset_name, " ================")
    println("auxiliary count and rank = ", length(auxiliary), " and ", size(U, 2))
    println("fixed moment-basis dimension = ", fixed_data.ope.moment_count)
    println("scalar positivity cuts = ", length(scalar_cuts))

    solution = solve_active_sdp(
        fixed_data,
        active_ope;
        scalar_cuts=scalar_cuts,
        optimizer=optimizer,
        set_mosek_attributes=set_mosek_attributes,
        tol_gap_rel=tol_gap_rel,
        tol_feas=tol_feas,
        max_iter=max_iter,
        coefficient_tol=coefficient_tol,
    )

    if !solution.success
        println("status = ", solution.termination_status)
        return (
            name=String(subset_name),
            subset=subset,
            fixed_data=fixed_data,
            active_coefficients=U,
            active_ope=active_ope,
            scalar_cuts=scalar_cuts,
            solution=solution,
        )
    end

    @printf("lower bound = %.12f\n", solution.lower_bound)
    @printf("primal objective = %.12f\n", solution.primal_objective)
    @printf("dual certificate residual = %.6e\n", solution.certificate_residual)
    @printf("dual complementarity = %.6e\n", solution.complementarity)
    if !isempty(scalar_cuts)
        @printf("minimum scalar-cut slack = %.6e\n", solution.minimum_scalar_cut_value)
        @printf("scalar-cut complementarity = %.6e\n", solution.scalar_cut_complementarity)
        active_cut_count = count(value -> value > 1e-8, solution.scalar_cut_duals)
        println("active scalar-cut duals = ", active_cut_count)
    end
    @printf("smallest dual eigenvalue = %.6e\n", solution.dual_minimum_eigenvalue)
    println("dual numerical rank = ", solution.dual_rank)
    @printf("leading dual-eigenvalue share = %.6f\n", solution.leading_dual_share)
    @printf("leading-five dual-eigenvalue share = %.6f\n", solution.leading_five_dual_share)

    print_leading_dual_directions(
        labels,
        U,
        solution.dual_matrix;
        maximum_directions=5,
        maximum_terms=12,
    )

    return (
        name=String(subset_name),
        subset=subset,
        fixed_data=fixed_data,
        active_coefficients=U,
        active_ope=active_ope,
        scalar_cuts=scalar_cuts,
        solution=solution,
    )
end

function run_T_cut_comparison(
    Hop::PauliOperator{UInt64},
    L::Int;
    periodic::Bool=true,
)
    anchor = tfim_subset_dictionary(
        Hop,
        L;
        include_y=false,
        include_z=false,
        periodic=periodic,
    )
    T_positivity = tfim_T_positivity_operators(
        L;
        periodic=periodic,
    )

    baseline = run_full_subset_bootstrap(
        Hop,
        anchor;
        subset_name="anchor only",
    )
    with_T = run_full_subset_bootstrap(
        Hop,
        anchor;
        subset_name="anchor + T_i scalar positivity",
        scalar_positivity_operators=T_positivity,
    )

    println()
    println("================ T-CUT SUMMARY ================")
    @printf("anchor lower bound = %.12f\n", baseline.solution.lower_bound)
    @printf("anchor + T_i lower bound = %.12f\n", with_T.solution.lower_bound)
    @printf(
        "T_i improvement = %.12e\n",
        with_T.solution.lower_bound - baseline.solution.lower_bound,
    )

    return (baseline=baseline, with_T=with_T)
end

function run_three_subset_comparison(
    Hop::PauliOperator{UInt64},
    L::Int;
    periodic::Bool=true,
)
    cases = [
        (
            name="anchor + all Z_i",
            subset=tfim_subset_dictionary(
                Hop,
                L;
                include_y=false,
                include_z=true,
                periodic=periodic,
            ),
        ),
        (
            name="anchor + all Y_i",
            subset=tfim_subset_dictionary(
                Hop,
                L;
                include_y=true,
                include_z=false,
                periodic=periodic,
            ),
        ),
        (
            name="anchor + all Y_i and Z_i",
            subset=tfim_subset_dictionary(
                Hop,
                L;
                include_y=true,
                include_z=true,
                periodic=periodic,
            ),
        ),
    ]

    results = NamedTuple[]
    for case in cases
        push!(results, run_full_subset_bootstrap(
            Hop,
            case.subset;
            subset_name=case.name,
        ))
    end

    println()
    println("================ SUBSET SUMMARY ================")
    @printf("%-30s  %16s  %12s  %12s\n", "subset", "lower bound", "dual rank", "lead share")
    for result in results
        solution = result.solution
        if solution.success
            @printf(
                "%-30s  %16.10f  %12d  %12.6f\n",
                result.name,
                solution.lower_bound,
                solution.dual_rank,
                solution.leading_dual_share,
            )
        else
            @printf("%-30s  %16s  %12s  %12s\n", result.name, "FAILED", "-", "-")
        end
    end

    return results
end


function TFIM(
    L::Int,
    J::Number=1.0,
    g::Number=1.0;
    periodic::Bool=true,
)
    1 <= L <= 64 || throw(ArgumentError(
        "TFIM requires 1 <= L <= 64",
    ))

    Htfim = zero(PauliOperator{UInt64})

    if periodic
        for i in 0:L-1
            j = (i + 1) % L

            if i != j
                Htfim -= J * (pz(i) * pz(j))
            end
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


function main()
    L = 20
    periodic = true

    Htfim = TFIM(
        L,
        1.0,
        1.0;
        periodic=periodic,
    )

    return run_T_cut_comparison(
        Htfim,
        L;
        periodic=periodic,
    )
end


main()
