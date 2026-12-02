using LinearAlgebra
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

@inline pauli_string(key::PKey{T}) where {T<:Unsigned} =
    PauliOperator{T}(Dict{PKey{T},ComplexF64}(key => 1.0 + 0.0im))

@inline hermitian_part(A::AbstractMatrix) = (A + adjoint(A)) / 2

function numerical_rank(A::AbstractMatrix, rank_tol::Float64)
    isempty(A) && return 0
    values = svdvals(Matrix(A))
    threshold = rank_tol * max(1.0, maximum(values))
    return count(value -> value > threshold, values)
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
        coefficient = ComplexF64(coefficients[mu])
        abs(coefficient) > coefficient_tol || continue
        key, basis_coefficient = single_pauli_term(basis[mu])
        terms[key] = get(terms, key, 0.0 + 0.0im) +
                     coefficient * basis_coefficient
    end
    return PauliOperator{T}(terms)
end

function operator_from_dictionary(
    auxiliary::AbstractVector{PauliOperator{T}},
    coefficients::AbstractVector{<:Number};
    coefficient_tol::Float64=1e-14,
) where {T<:Unsigned}
    length(auxiliary) == length(coefficients) || throw(DimensionMismatch(
        "dictionary and coefficient lengths differ",
    ))

    result = zero(PauliOperator{T})
    for i in eachindex(auxiliary, coefficients)
        coefficient = ComplexF64(coefficients[i])
        abs(coefficient) > coefficient_tol || continue
        result += coefficient * auxiliary[i]
    end
    return result
end

"""
    build_fixed_ope(auxiliary, H)

Construct the fixed Hermitian Pauli moment basis containing I, every term in H,
and every product B_i^dagger B_j. The auxiliary operators must be single Pauli
strings.
"""
function build_fixed_ope(
    auxiliary::AbstractVector{PauliOperator{T}},
    Hop::PauliOperator{T};
    algebra_tol::Float64=1e-12,
) where {T<:Unsigned}
    isempty(auxiliary) && throw(ArgumentError("auxiliary dictionary must be nonempty"))

    count_auxiliary = length(auxiliary)
    product_keys = Matrix{PKey{T}}(undef, count_auxiliary, count_auxiliary)
    product_coefficients = Matrix{ComplexF64}(undef, count_auxiliary, count_auxiliary)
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
            "Hamiltonian contains a non-real Pauli coefficient",
        )
        push!(moment_keys, key)
    end

    adjoints = PauliOperator{T}[H(B) for B in auxiliary]
    for i in 1:count_auxiliary
        _, coefficient = single_pauli_term(auxiliary[i])
        abs(coefficient) > algebra_tol || error(
            "auxiliary dictionary contains a numerically zero Pauli string",
        )

        for j in i:count_auxiliary
            product = adjoints[i] * auxiliary[j]
            key, product_coefficient = single_pauli_term(product)
            abs(product_coefficient) > algebra_tol || error(
                "auxiliary product B[$i]^dagger B[$j] vanished numerically",
            )

            product_keys[i, j] = key
            product_coefficients[i, j] = product_coefficient
            product_keys[j, i] = key
            product_coefficients[j, i] = conj(product_coefficient)
            push!(moment_keys, key)
        end
    end

    sorted_keys = sort!(collect(moment_keys); by=key -> (key.x, key.z))
    moment_basis = PauliOperator{T}[pauli_string(key) for key in sorted_keys]
    basis_index = Dict(key => mu for (mu, key) in pairs(sorted_keys))

    index = Matrix{Int}(undef, count_auxiliary, count_auxiliary)
    for i in 1:count_auxiliary, j in 1:count_auxiliary
        index[i, j] = basis_index[product_keys[i, j]]
    end

    moment_entries = [Tuple{Int,Int,ComplexF64}[] for _ in eachindex(moment_basis)]
    for i in 1:count_auxiliary, j in 1:count_auxiliary
        push!(
            moment_entries[index[i, j]],
            (i, j, product_coefficients[i, j]),
        )
    end

    trace_coefficients = Float64[real(trace(Q)) for Q in moment_basis]
    identity_index = basis_index[identity_key]
    abs(trace_coefficients[identity_index] - 1.0) <= algebra_tol || error(
        "trace normalization must represent the identity with coefficient one",
    )
    for mu in eachindex(trace_coefficients)
        mu == identity_index && continue
        abs(trace_coefficients[mu]) <= algebra_tol || error(
            "a nonidentity Pauli string has nonzero normalized trace",
        )
    end

    energy_coefficients = zeros(Float64, length(moment_basis))
    for (key, coefficient) in Hop.terms
        abs(coefficient) > algebra_tol || continue
        mu = get(basis_index, key, 0)
        mu == 0 && error("Hamiltonian term is absent from the moment basis")
        energy_coefficients[mu] += real(coefficient)
    end

    reconstructed_H = pauli_expansion(moment_basis, energy_coefficients)
    norm(Hop - reconstructed_H) <= 100 * algebra_tol * max(1.0, norm(Hop)) || error(
        "the fixed moment basis does not reconstruct the Hamiltonian",
    )

    ope = FixedPauliOPE(
        index,
        product_coefficients,
        moment_entries,
        length(moment_basis),
        count_auxiliary,
    )

    return (
        moment_basis=moment_basis,
        ope=ope,
        trace_coefficients=trace_coefficients,
        energy_coefficients=energy_coefficients,
        identity_index=identity_index,
    )
end

function auxiliary_gram(auxiliary::AbstractVector{<:PauliOperator})
    count_auxiliary = length(auxiliary)
    S = Matrix{ComplexF64}(undef, count_auxiliary, count_auxiliary)
    for i in 1:count_auxiliary
        for j in i:count_auxiliary
            value = ComplexF64(inner(auxiliary[i], auxiliary[j]))
            S[i, j] = value
            S[j, i] = conj(value)
        end
    end
    return Matrix(hermitian_part(S))
end

function independent_metric_basis(S::AbstractMatrix, rank_tol::Float64)
    decomposition = eigen(Hermitian(hermitian_part(S)))
    scale = max(1.0, maximum(abs.(decomposition.values)))
    threshold = rank_tol * scale

    minimum(decomposition.values) >= -threshold || error(
        "auxiliary Hilbert-space Gram matrix is not positive semidefinite",
    )

    keep = findall(value -> value > threshold, decomposition.values)
    isempty(keep) && error("auxiliary dictionary has numerical rank zero")

    V = decomposition.vectors[:, keep] *
        Diagonal(1.0 ./ sqrt.(decomposition.values[keep]))

    norm(adjoint(V) * S * V - I, Inf) <= 100 * rank_tol || error(
        "failed to construct an S-orthonormal auxiliary basis",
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
    relative_residual = sqrt(residual_squared) /
                        max(sqrt(target_norm_squared), eps(Float64))

    return raw_coefficients, relative_residual
end

function phi_coefficients(
    ope::FixedPauliOPE,
    U::AbstractMatrix,
    X::AbstractMatrix,
)
    size(U, 1) == ope.auxiliary_count || throw(DimensionMismatch(
        "coefficient matrix U has the wrong auxiliary dimension",
    ))
    size(X) == (size(U, 2), size(U, 2)) || throw(DimensionMismatch(
        "matrix X has the wrong coordinate dimension",
    ))

    lifted = U * X * adjoint(U)
    coefficients = zeros(ComplexF64, ope.moment_count)
    for i in 1:ope.auxiliary_count, j in 1:ope.auxiliary_count
        mu = ope.index[i, j]
        coefficients[mu] += ope.coefficient[i, j] * lifted[j, i]
    end
    return coefficients
end

function square_coefficients(
    ope::FixedPauliOPE,
    U::AbstractMatrix,
    vector::AbstractVector,
)
    length(vector) == size(U, 2) || throw(DimensionMismatch(
        "certificate vector has the wrong coordinate dimension",
    ))
    return phi_coefficients(ope, U, vector * adjoint(vector))
end

function real_coefficients(
    coefficients::AbstractVector{<:Number};
    tolerance::Float64,
)
    imaginary_residual = isempty(coefficients) ? 0.0 : maximum(abs.(imag.(coefficients)))
    coefficient_scale = isempty(coefficients) ? 0.0 : maximum(abs.(coefficients))
    scale = max(1.0, coefficient_scale)
    imaginary_residual <= tolerance * scale || error(
        "a Hermitian operator has a non-real moment expansion; residual=$imaginary_residual",
    )
    return Float64.(real.(coefficients))
end

function build_active_ope(ope::FixedPauliOPE, U::AbstractMatrix)
    count_auxiliary, active_dimension = size(U)
    count_auxiliary == ope.auxiliary_count || throw(DimensionMismatch(
        "active coefficient matrix has the wrong auxiliary dimension",
    ))

    C = zeros(ComplexF64, ope.moment_count, active_dimension, active_dimension)
    for mu in 1:ope.moment_count
        Cmu = @view C[mu, :, :]
        for (i, j, coefficient) in ope.moment_entries[mu]
            for alpha in 1:active_dimension, beta in 1:active_dimension
                Cmu[alpha, beta] +=
                    conj(U[i, alpha]) * coefficient * U[j, beta]
            end
        end
        Cmu .= hermitian_part(Cmu)
    end
    return C
end

function evaluate_gram(
    active_ope::AbstractArray{<:Number,3},
    moments::AbstractVector{<:Real},
)
    moment_count, row_count, column_count = size(active_ope)
    row_count == column_count || throw(DimensionMismatch(
        "active OPE blocks must be square",
    ))
    length(moments) == moment_count || throw(DimensionMismatch(
        "moment vector and OPE have different dimensions",
    ))

    gram = zeros(ComplexF64, row_count, row_count)
    for mu in 1:moment_count
        Cmu = @view active_ope[mu, :, :]
        gram .+= moments[mu] .* Cmu
    end
    return Matrix(hermitian_part(gram))
end

function add_psd_constraint!(
    model::Model,
    y,
    active_ope::AbstractArray{<:Number,3};
    coefficient_tol::Float64,
)
    moment_count, row_count, column_count = size(active_ope)
    row_count == column_count || throw(DimensionMismatch(
        "active OPE blocks must be square",
    ))
    length(y) == moment_count || throw(DimensionMismatch(
        "SDP variables and OPE have different moment dimensions",
    ))

    block_re = [AffExpr(0.0) for _ in 1:row_count, _ in 1:row_count]
    block_im = [AffExpr(0.0) for _ in 1:row_count, _ in 1:row_count]

    for mu in 1:moment_count, alpha in 1:row_count, beta in 1:row_count
        coefficient = active_ope[mu, alpha, beta]
        re = real(coefficient)
        im = imag(coefficient)
        abs(re) > coefficient_tol && add_to_expression!(
            block_re[alpha, beta],
            re,
            y[mu],
        )
        abs(im) > coefficient_tol && add_to_expression!(
            block_im[alpha, beta],
            im,
            y[mu],
        )
    end

    realified = [block_re -block_im; block_im block_re]
    return @constraint(model, Symmetric(realified) in PSDCone())
end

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
            "the initial anchor requires a Hermitian Pauli Hamiltonian",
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
            "initial anchor operator $alpha is absent from the auxiliary dictionary",
        )
        U_target[:, alpha] = coefficients
    end

    target_gram = hermitian_part(adjoint(U_target) * S * U_target)
    numerical_rank(target_gram, rank_tol) == size(U_target, 2) || error(
        "initial anchor operators are numerically dependent",
    )

    factor = cholesky(Hermitian(target_gram); check=true).U
    U0 = U_target / factor
    norm(adjoint(U0) * S * U0 - I, Inf) <= 100 * rank_tol || error(
        "initial anchor is not S-orthonormal",
    )

    anchor_dimension = size(U0, 2)
    W_target = Matrix{ComplexF64}(I, anchor_dimension, anchor_dimension) /
               anchor_dimension
    K_target = identity_energy * W_target
    for k in eachindex(hamiltonian_coefficients)
        coefficient = hamiltonian_coefficients[k]
        K_target[1, k + 1] += coefficient / 2
        K_target[k + 1, 1] += coefficient / 2
    end

    W0 = Matrix(hermitian_part(factor * W_target * adjoint(factor)))
    K0 = Matrix(hermitian_part(factor * K_target * adjoint(factor)))

    identity_target = zeros(ComplexF64, fixed_data.ope.moment_count)
    identity_target[fixed_data.identity_index] = 1.0
    hamiltonian_target = ComplexF64.(fixed_data.energy_coefficients)

    identity_residual = norm(
        phi_coefficients(fixed_data.ope, U0, W0) - identity_target,
    ) / max(1.0, norm(identity_target))
    hamiltonian_residual = norm(
        phi_coefficients(fixed_data.ope, U0, K0) - hamiltonian_target,
    ) / max(1.0, norm(hamiltonian_target))
    minimum_W_eigenvalue = eigmin(Hermitian(W0))

    identity_residual <= representation_tol || error(
        "initial anchor does not represent the identity",
    )
    hamiltonian_residual <= representation_tol || error(
        "initial anchor does not represent the Hamiltonian",
    )
    minimum_W_eigenvalue > rank_tol || error(
        "initial anchor does not provide a strictly positive identity representation",
    )

    return (
        U0=U0,
        identity_residual=identity_residual,
        hamiltonian_residual=hamiltonian_residual,
        minimum_W_eigenvalue=minimum_W_eigenvalue,
    )
end

function solver_succeeded(model::Model)
    primal = primal_status(model)
    dual = dual_status(model)
    primal_ok = has_values(model) &&
                (primal == MOI.FEASIBLE_POINT || primal == MOI.NEARLY_FEASIBLE_POINT)
    dual_ok = dual == MOI.FEASIBLE_POINT || dual == MOI.NEARLY_FEASIBLE_POINT
    return primal_ok && dual_ok
end

function realified_dual_to_complex(Y::AbstractMatrix)
    size(Y, 1) == size(Y, 2) || throw(DimensionMismatch(
        "real PSD dual matrix must be square",
    ))
    iseven(size(Y, 1)) || throw(DimensionMismatch(
        "real PSD dual matrix must have even dimension",
    ))

    n = size(Y, 1) ÷ 2
    P = @view Y[1:n, 1:n]
    Q = @view Y[1:n, n + 1:2n]
    R = @view Y[n + 1:2n, n + 1:2n]
    return Matrix(hermitian_part(P + R + im * (transpose(Q) - Q)))
end

function extract_dual_certificate(
    psd_constraint,
    normalization_constraint,
    fixed_data,
    full_coordinates::AbstractMatrix;
    verification_tol::Float64,
)
    real_dual = Matrix{Float64}(dual(psd_constraint))
    dual_scale = max(1.0, LinearAlgebra.opnorm(real_dual))
    eigmin(Hermitian(real_dual)) >= -verification_tol * dual_scale || error(
        "the solver returned a non-PSD Gram dual",
    )

    E = Float64(dual(normalization_constraint))
    X = realified_dual_to_complex(real_dual)
    target = ComplexF64.(
        fixed_data.energy_coefficients .-
        E .* fixed_data.trace_coefficients,
    )
    represented = phi_coefficients(fixed_data.ope, full_coordinates, X)
    coefficient_residual = norm(represented - target) / max(1.0, norm(target))
    coefficient_residual <= verification_tol || error(
        "dual coefficient identity failed; residual=$coefficient_residual",
    )

    decomposition = eigen(Hermitian(X))
    matrix_scale = max(1.0, maximum(abs.(decomposition.values)))
    minimum_eigenvalue = minimum(decomposition.values)
    minimum_eigenvalue >= -verification_tol * matrix_scale || error(
        "the recovered complex dual matrix is not positive semidefinite",
    )

    clipped_values = max.(Float64.(decomposition.values), 0.0)
    X = decomposition.vectors * Diagonal(clipped_values) * adjoint(decomposition.vectors)
    X = Matrix(hermitian_part(X))

    represented = phi_coefficients(fixed_data.ope, full_coordinates, X)
    projected_residual = norm(represented - target) / max(1.0, norm(target))
    projected_residual <= verification_tol || error(
        "removing numerical negative eigenvalues destroyed the dual identity; " *
        "residual=$projected_residual",
    )

    return (
        X=X,
        E=E,
        coefficient_residual=projected_residual,
        minimum_eigenvalue=eigmin(Hermitian(X)),
    )
end

function factor_dual_certificate(
    certificate,
    fixed_data,
    full_coordinates::AbstractMatrix;
    rank_tol::Float64,
    verification_tol::Float64,
)
    decomposition = eigen(Hermitian(certificate.X))
    maximum_eigenvalue = maximum(decomposition.values)
    threshold = rank_tol * max(1.0, maximum_eigenvalue)
    keep = findall(value -> value > threshold, decomposition.values)
    isempty(keep) && error("optimal dual certificate has numerical rank zero")

    factors = decomposition.vectors[:, keep] *
              Diagonal(sqrt.(decomposition.values[keep]))
    factored_X = factors * adjoint(factors)

    target = ComplexF64.(
        fixed_data.energy_coefficients .-
        certificate.E .* fixed_data.trace_coefficients,
    )
    represented = phi_coefficients(fixed_data.ope, full_coordinates, factored_X)
    residual = norm(represented - target) / max(1.0, norm(target))
    residual <= verification_tol || error(
        "rank truncation destroyed the sum-of-squares identity; " *
        "residual=$residual. Reduce rank_tol.",
    )

    return (
        factors=factors,
        rank=size(factors, 2),
        coefficient_residual=residual,
        eigenvalues=Float64.(decomposition.values[keep]),
    )
end

function solve_full_dictionary_sdp(
    fixed_data,
    full_coordinates::AbstractMatrix;
    optimizer=SDP_OPTIMIZER,
    set_mosek_attributes::Bool=true,
    tol_gap_rel::Float64=1e-8,
    tol_feas::Float64=1e-8,
    max_iter::Int=2_000_000,
    coefficient_tol::Float64=1e-13,
    verification_tol::Float64=1e-6,
    rank_tol::Float64=1e-9,
)
    full_ope = build_active_ope(fixed_data.ope, full_coordinates)
    moment_count = fixed_data.ope.moment_count

    model = Model(optimizer)
    set_mosek_attributes && configure_mosek!(
        model;
        tol_gap_rel=tol_gap_rel,
        tol_feas=tol_feas,
        max_iter=max_iter,
    )

    @variable(model, y[1:moment_count])
    psd_constraint = add_psd_constraint!(
        model,
        y,
        full_ope;
        coefficient_tol=coefficient_tol,
    )
    normalization_constraint = @constraint(
        model,
        dot(fixed_data.trace_coefficients, y) == 1.0,
    )
    @objective(model, Min, dot(fixed_data.energy_coefficients, y))

    optimize!(model)
    solver_succeeded(model) || error(
        "full-dictionary SDP failed: $(termination_status(model))",
    )

    moments = Float64.(value.(y))
    primal_objective = dot(fixed_data.energy_coefficients, moments)
    lower_bound = Float64(objective_bound(model))
    gram = evaluate_gram(full_ope, moments)

    certificate = extract_dual_certificate(
        psd_constraint,
        normalization_constraint,
        fixed_data,
        full_coordinates;
        verification_tol=verification_tol,
    )

    gap = primal_objective - certificate.E
    complementarity = real(tr(certificate.X * gram))
    scale = max(1.0, abs(primal_objective), abs(certificate.E))
    abs(gap) <= verification_tol * scale || error(
        "primal-dual gap is too large: $gap",
    )
    abs(complementarity) <= verification_tol * max(1.0, LinearAlgebra.opnorm(certificate.X) * LinearAlgebra.opnorm(gram)) || error(
        "complementarity failed: $complementarity",
    )

    return (
        model=model,
        moments=moments,
        primal_objective=primal_objective,
        lower_bound=lower_bound,
        gram=gram,
        gram_rank=numerical_rank(gram, rank_tol),
        full_ope=full_ope,
        certificate=certificate,
    )
end

"""
    dual_certificate_sequential_bootstrap(H, auxiliary)

1. Solve the complete auxiliary Gram SDP once.
2. Extract and verify its optimal dual sum-of-squares certificate.
3. Start again from the small anchor PSD block.
4. At each reduced solve, choose the most negative direction inside the
   remaining dual factor space and add only the scalar inequality

       L(A^dagger A) >= 0.

The remaining factors are rotated into the orthogonal complement of the chosen
direction, so selected squares plus remaining squares always reconstruct the
same dual certificate.
"""
function dual_certificate_sequential_bootstrap(
    Hop::PauliOperator{T},
    auxiliary::AbstractVector{PauliOperator{T}};
    rank_tol::Float64=1e-9,
    representation_tol::Float64=1e-9,
    algebra_tol::Float64=1e-12,
    coefficient_tol::Float64=1e-13,
    verification_tol::Float64=1e-6,
    target_tol::Float64=1e-6,
    violation_tol::Float64=1e-8,
    max_certificate_cuts::Int=typemax(Int),
    optimizer=SDP_OPTIMIZER,
    set_mosek_attributes::Bool=true,
    tol_gap_rel::Float64=1e-8,
    tol_feas::Float64=1e-8,
    max_iter::Int=2_000_000,
) where {T<:Unsigned}
    fixed_data = build_fixed_ope(auxiliary, Hop; algebra_tol=algebra_tol)
    S = auxiliary_gram(auxiliary)
    full_coordinates = independent_metric_basis(S, rank_tol)

    anchor = build_initial_anchor(
        auxiliary,
        Hop,
        S,
        full_coordinates,
        fixed_data;
        rank_tol=rank_tol,
        representation_tol=representation_tol,
        algebra_tol=algebra_tol,
    )

    println("raw auxiliary count = ", length(auxiliary))
    println("independent auxiliary dimension = ", size(full_coordinates, 2))
    println("fixed moment count = ", fixed_data.ope.moment_count)
    println("initial anchor dimension = ", size(anchor.U0, 2))

    full_solution = solve_full_dictionary_sdp(
        fixed_data,
        full_coordinates;
        optimizer=optimizer,
        set_mosek_attributes=set_mosek_attributes,
        tol_gap_rel=tol_gap_rel,
        tol_feas=tol_feas,
        max_iter=max_iter,
        coefficient_tol=coefficient_tol,
        verification_tol=verification_tol,
        rank_tol=rank_tol,
    )

    factorization = factor_dual_certificate(
        full_solution.certificate,
        fixed_data,
        full_coordinates;
        rank_tol=rank_tol,
        verification_tol=verification_tol,
    )

    certificate_raw_factors = full_coordinates * factorization.factors
    certificate_operators = PauliOperator{T}[
        operator_from_dictionary(auxiliary, certificate_raw_factors[:, column])
        for column in axes(certificate_raw_factors, 2)
    ]

    println("full SDP lower bound = ", full_solution.certificate.E)
    println("full Gram numerical rank = ", full_solution.gram_rank)
    println("dual certificate numerical rank = ", factorization.rank)
    println("dual coefficient residual = ", factorization.coefficient_residual)

    anchor_ope = build_active_ope(fixed_data.ope, anchor.U0)
    moment_count = fixed_data.ope.moment_count

    model = Model(optimizer)
    set_mosek_attributes && configure_mosek!(
        model;
        tol_gap_rel=tol_gap_rel,
        tol_feas=tol_feas,
        max_iter=max_iter,
    )

    @variable(model, y[1:moment_count])
    add_psd_constraint!(
        model,
        y,
        anchor_ope;
        coefficient_tol=coefficient_tol,
    )
    @constraint(model, dot(fixed_data.trace_coefficients, y) == 1.0)
    @objective(model, Min, dot(fixed_data.energy_coefficients, y))

    remaining_factors = Matrix(factorization.factors)
    selected_independent_coefficients = Vector{Vector{ComplexF64}}()
    selected_raw_coefficients = Vector{Vector{ComplexF64}}()
    selected_operators = PauliOperator{T}[]
    cut_constraints = Any[]
    history = NamedTuple[]
    stop_reason = :maximum_certificate_cuts

    maximum_cuts = min(max_certificate_cuts, factorization.rank)

    for solve_number in 0:maximum_cuts
        optimize!(model)
        solver_succeeded(model) || error(
            "reduced SDP failed after $(length(cut_constraints)) cuts: " *
            string(termination_status(model)),
        )

        moments = Float64.(value.(y))
        primal_objective = dot(fixed_data.energy_coefficients, moments)
        lower_bound = Float64(objective_bound(model))
        energy_gap_to_certificate = primal_objective - full_solution.certificate.E

        push!(history, (
            solve_number=solve_number + 1,
            cuts=length(cut_constraints),
            lower_bound=lower_bound,
            primal_objective=primal_objective,
            energy_gap_to_certificate=energy_gap_to_certificate,
        ))

        println(
            "reduced solve ", solve_number + 1,
            ": cuts = ", length(cut_constraints),
            ", lower bound = ", lower_bound,
            ", gap to full certificate = ",
            lower_bound - full_solution.certificate.E,
        )

        if lower_bound >= full_solution.certificate.E - target_tol
            stop_reason = :certificate_bound_reached
            break
        end

        solve_number == maximum_cuts && break
        size(remaining_factors, 2) > 0 || error(
            "certificate factors were exhausted before reaching the certified bound",
        )

        full_gram = evaluate_gram(full_solution.full_ope, moments)
        remaining_gram = Matrix(hermitian_part(
            adjoint(remaining_factors) * full_gram * remaining_factors,
        ))
        decomposition = eigen(Hermitian(remaining_gram))
        minimum_value = Float64(decomposition.values[1])
        direction = decomposition.vectors[:, 1]

        minimum_value < -violation_tol || error(
            "the reduced energy is below the certified bound, but the remaining " *
            "certificate space has no violated direction; minimum=$minimum_value",
        )

        independent_coefficients = remaining_factors * direction
        raw_coefficients = full_coordinates * independent_coefficients
        coefficients = real_coefficients(
            square_coefficients(
                fixed_data.ope,
                full_coordinates,
                independent_coefficients,
            );
            tolerance=verification_tol,
        )

        cut = @constraint(
            model,
            sum(coefficients[mu] * y[mu] for mu in 1:moment_count) >= 0.0,
        )
        push!(cut_constraints, cut)
        push!(selected_independent_coefficients, collect(independent_coefficients))
        push!(selected_raw_coefficients, collect(raw_coefficients))
        push!(
            selected_operators,
            operator_from_dictionary(auxiliary, raw_coefficients),
        )

        println(
            "  added certificate operator ", length(cut_constraints),
            " with current violation ", minimum_value,
        )

        if size(remaining_factors, 2) == 1
            remaining_factors = zeros(ComplexF64, size(remaining_factors, 1), 0)
        else
            complement = decomposition.vectors[:, 2:end]
            remaining_factors = remaining_factors * complement
        end
    end

    final_lower_bound = history[end].lower_bound
    if stop_reason == :certificate_bound_reached
        final_lower_bound <= full_solution.primal_objective + target_tol || println(
            "reduced bootstrap exceeded the full SDP optimum beyond tolerance",
        )
    end

    selected_matrix = zeros(ComplexF64, size(full_solution.certificate.X))
    for vector in selected_independent_coefficients
        selected_matrix .+= vector * adjoint(vector)
    end
    remaining_matrix = remaining_factors * adjoint(remaining_factors)
    decomposition_residual = norm(
        selected_matrix + remaining_matrix - full_solution.certificate.X,
    ) / max(1.0, norm(full_solution.certificate.X))
    decomposition_residual <= verification_tol || error(
        "sequential factor rotations did not preserve the dual matrix; " *
        "residual=$decomposition_residual",
    )

    println("final reduced lower bound = ", final_lower_bound)
    println("certificate cuts used = ", length(cut_constraints))
    println("stopping reason = ", stop_reason)

    return (
        full_solution=full_solution,
        certificate=factorization,
        certificate_raw_factors=certificate_raw_factors,
        certificate_operators=certificate_operators,
        history=history,
        stop_reason=stop_reason,
        final_lower_bound=final_lower_bound,
        selected_independent_coefficients=selected_independent_coefficients,
        selected_raw_coefficients=selected_raw_coefficients,
        selected_operators=selected_operators,
        remaining_factors=remaining_factors,
        decomposition_residual=decomposition_residual,
        fixed_moment_basis=fixed_data.moment_basis,
        fixed_ope=fixed_data.ope,
        initial_anchor=anchor.U0,
    )
end

function tfim_auxiliary_dictionary(
    Hop::PauliOperator{UInt64},
    L::Int;
    periodic::Bool=true,
    algebra_tol::Float64=1e-12,
)
    1 <= L <= 64 || throw(ArgumentError("TFIM requires 1 <= L <= 64"))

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

    add_string!(unit(PauliOperator{UInt64}))
    for site in 0:L-1
        add_string!(px(site))
        add_string!(py(site))
        add_string!(pz(site))
    end

    bond_count = periodic ? L : L - 1
    for site in 0:bond_count-1
        neighbor = periodic ? mod(site + 1, L) : site + 1
        add_string!(pz(site) * pz(neighbor))
    end

    for (key, coefficient) in Hop.terms
        abs(coefficient) > algebra_tol || continue
        add_string!(pauli_string(key))
    end

    return dictionary
end

function TFIM(
    L::Int,
    J::Number=1.0,
    g::Number=1.0;
    periodic::Bool=true,
)
    1 <= L <= 64 || throw(ArgumentError("TFIM requires 1 <= L <= 64"))

    Htfim = zero(PauliOperator{UInt64})
    bond_count = periodic ? L : L - 1
    for site in 0:bond_count-1
        neighbor = periodic ? mod(site + 1, L) : site + 1
        site == neighbor && continue
        Htfim -= J * (pz(site) * pz(neighbor))
    end
    for site in 0:L-1
        Htfim -= g * px(site)
    end
    return Htfim
end

function main()
    L = 20
    periodic = true
    Htfim = TFIM(L, 1.0, 1.0; periodic=periodic)
    auxiliary = tfim_auxiliary_dictionary(
        Htfim,
        L;
        periodic=periodic,
    )

    println("local auxiliary dictionary size = ", length(auxiliary))

    return dual_certificate_sequential_bootstrap(
        Htfim,
        auxiliary;
        rank_tol=1e-9,
        representation_tol=1e-9,
        verification_tol=1e-6,
        target_tol=1e-6,
        violation_tol=1e-8,
        tol_gap_rel=1e-8,
        tol_feas=1e-8,
        max_iter=2_000_000,
    )
end

main()
