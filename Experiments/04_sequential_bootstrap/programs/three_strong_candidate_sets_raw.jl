using LinearAlgebra
using JuMP
using MosekTools
import MathOptInterface as MOI

include(joinpath(@__DIR__, "..", "..", "OperatorAlgebra.jl"))

const SDP_OPTIMIZER = MosekTools.Optimizer

normalized_trace(op::Operator) = real(trace(op))
hermitian_part(op::Operator) = (op + H(op)) / 2
antihermitian_part_as_hermitian(op::Operator) = (op - H(op)) / (-2im)

function sdp_solver_attributes(;
    tol_gap_rel::Float64=1e-8,
    tol_feas::Float64=1e-8,
    max_iter::Int=2_000_000,
)
    return Dict{String,Any}(
        "MSK_IPAR_INTPNT_MAX_ITERATIONS" => max_iter,
        "MSK_DPAR_INTPNT_CO_TOL_PFEAS" => tol_feas,
        "MSK_DPAR_INTPNT_CO_TOL_DFEAS" => tol_feas,
        "MSK_DPAR_INTPNT_CO_TOL_REL_GAP" => tol_gap_rel,
        "MSK_DPAR_INTPNT_CO_TOL_MU_RED" => tol_gap_rel,
    )
end

function configure_sdp_solver!(
    model::Model;
    show_progress::Bool=false,
    sdp_silent::Bool=false,
    tol_gap_rel::Float64=1e-8,
    tol_feas::Float64=1e-8,
    max_iter::Int=2_000_000,
    solver_attributes::Union{Nothing,Dict{String,Any}}=nothing,
)
    if sdp_silent || !show_progress
        set_silent(model)
    end

    attrs = solver_attributes === nothing ?
        sdp_solver_attributes(
            tol_gap_rel=tol_gap_rel,
            tol_feas=tol_feas,
            max_iter=max_iter,
        ) :
        solver_attributes

    for (name, value) in attrs
        set_optimizer_attribute(model, name, value)
    end

    return model
end

function linear_combination(
    coeffs::AbstractVector,
    operators::AbstractVector{O},
) where {O<:Operator}
    isempty(operators) && error("Cannot form a linear combination of an empty operator list.")
    length(coeffs) == length(operators) || error(
        "Coefficient/operator length mismatch: $(length(coeffs)) versus $(length(operators))."
    )

    result = zero(operators[1])
    @inbounds for i in eachindex(operators)
        !iszero(coeffs[i]) && (result += coeffs[i] * operators[i])
    end
    return result
end

function pauli_string(key::PKey{T}) where {T<:Unsigned}
    return PauliOperator{T}(Dict{PKey{T},ComplexF64}(key => 1.0 + 0im))
end

function pauli_basis_index(
    basis::AbstractVector{PauliOperator{T}};
    coefficient_tol::Float64=1e-12,
) where {T<:Unsigned}
    index = Dict{PKey{T},Int}()
    for (mu, operator) in enumerate(basis)
        length(operator.terms) == 1 || error(
            "The global moment basis must contain individual Pauli strings only."
        )
        key, coefficient = first(operator.terms)
        abs(coefficient - (1.0 + 0im)) <= coefficient_tol || error(
            "A global Pauli-string basis element is not unit normalized."
        )
        haskey(index, key) && error("Duplicate Pauli string in the global moment basis.")
        index[key] = mu
    end
    return index
end

function append_pauli_strings(
    basis::AbstractVector{PauliOperator{T}},
    operators::AbstractVector{PauliOperator{T}};
    tol::Float64=1e-12,
) where {T<:Unsigned}
    extended = PauliOperator{T}[basis...]
    added = PauliOperator{T}[]
    seen = Set{PKey{T}}(keys(pauli_basis_index(extended)))

    for operator in operators
        for (key, coefficient) in operator.terms
            if abs(coefficient) > tol && !(key in seen)
                string_operator = pauli_string(key)
                push!(extended, string_operator)
                push!(added, string_operator)
                push!(seen, key)
            end
        end
    end
    return extended, added
end

function append_product_pauli_strings(
    basis::AbstractVector{PauliOperator{T}},
    products::AbstractMatrix{PauliOperator{T}};
    tol::Float64=1e-12,
) where {T<:Unsigned}
    extended = PauliOperator{T}[basis...]
    added = PauliOperator{T}[]
    seen = Set{PKey{T}}(keys(pauli_basis_index(extended)))
    r = size(products, 1)

    @inbounds for a in 1:r
        for b in a:r
            for (key, coefficient) in products[a, b].terms
                if abs(coefficient) > tol && !(key in seen)
                    string_operator = pauli_string(key)
                    push!(extended, string_operator)
                    push!(added, string_operator)
                    push!(seen, key)
                end
            end
        end
    end
    return extended, added
end

function build_product_cache(
    operators::AbstractVector{O},
) where {O<:Operator}
    r = length(operators)
    r > 0 || error("A PSD block must contain at least one positivity operator.")

    products = fill(zero(operators[1]), r, r)
    adjoints = O[H(A) for A in operators]

    @inbounds for a in 1:r
        for b in a:r
            product = adjoints[a] * operators[b]
            products[a, b] = product
            products[b, a] = a == b ? product : H(product)
        end
    end

    return products
end

function build_block_ope(
    rho_basis::AbstractVector{PauliOperator{T}},
    products::AbstractMatrix{PauliOperator{T}};
    coefficient_tol::Float64=1e-10,
) where {T<:Unsigned}
    r = size(products, 1)
    m = length(rho_basis)
    basis_index = pauli_basis_index(rho_basis)
    ope = zeros(ComplexF64, r, r, m)

    @inbounds for a in 1:r
        for b in a:r
            for (key, coefficient) in products[a, b].terms
                mu = get(basis_index, key, 0)
                mu > 0 || error(
                    "A PSD-block product contains a Pauli string outside the global moment basis."
                )
                if a == b
                    abs(imag(coefficient)) <= coefficient_tol || error(
                        "A diagonal PSD-block product has a nonreal Pauli coefficient."
                    )
                    ope[a, a, mu] = real(coefficient) + 0im
                else
                    ope[a, b, mu] = coefficient
                    ope[b, a, mu] = conj(coefficient)
                end
            end
        end
    end
    return ope
end

struct PSDBlock{O<:Operator}
    operators::Vector{O}
    products::Matrix{O}
    ope::Array{ComplexF64,3}
end

struct BlockBootstrapSpace{O<:Operator}
    rho_basis::Vector{O}
    blocks::Vector{PSDBlock{O}}
    stationarity_ops::Vector{O}
    linear_constraint_ops::Vector{O}
end

function pad_block_ope(
    block::PSDBlock{O},
    new_moment_dimension::Int,
) where {O<:Operator}
    old_moment_dimension = size(block.ope, 3)
    new_moment_dimension >= old_moment_dimension || error(
        "Cannot shrink a stored PSD block coefficient tensor."
    )

    if new_moment_dimension == old_moment_dimension
        return block
    end

    r = length(block.operators)
    padded_ope = zeros(ComplexF64, r, r, new_moment_dimension)
    padded_ope[:, :, 1:old_moment_dimension] .= block.ope

    return PSDBlock{O}(block.operators, block.products, padded_ope)
end

function rho_commutator_as_hermitian(
    test_operator::O,
    Hop::O,
) where {O<:Operator}
    return hermitian_part((-im) * commutate(test_operator, Hop))
end

function build_stationarity_operators(
    Hop::O,
    positivity_operators::AbstractVector{O},
    extra_test_operators::AbstractVector{O};
    impose_stationarity::Bool=true,
    tol::Float64=1e-12,
) where {O<:Operator}
    impose_stationarity || return O[]

    raw_tests = O[positivity_operators...]
    append!(raw_tests, extra_test_operators)

    hermitian_tests = O[]
    for test in raw_tests
        htest = hermitian_part(test)
        atest = antihermitian_part_as_hermitian(test)
        norm(htest) > tol && push!(hermitian_tests, htest)
        norm(atest) > tol && push!(hermitian_tests, atest)
    end

    stationarity_ops = O[]
    for test in hermitian_tests
        commutator_operator = rho_commutator_as_hermitian(test, Hop)
        norm(commutator_operator) > tol && push!(stationarity_ops, commutator_operator)
    end

    return stationarity_ops
end

function build_initial_block_space(
    Hop::O,
    initial_operators::AbstractVector{O};
    impose_stationarity::Bool=true,
    stationarity_test_ops::AbstractVector{O}=O[],
    linear_constraints::AbstractVector{O}=O[],
    tol::Float64=1e-12,
) where {O<:Operator}
    isempty(initial_operators) && error(
        "initial_operators is empty. Pass the exact positivity list defining M_0."
    )

    # The initial operators are used exactly as supplied. I and H are moment
    # seeds only; they are not inserted into M_0 unless the caller includes them.
    initial_block_operators = O[initial_operators...]
    initial_products = build_product_cache(initial_block_operators)

    stationarity_ops = build_stationarity_operators(
        Hop,
        initial_block_operators,
        stationarity_test_ops;
        impose_stationarity=impose_stationarity,
        tol=tol,
    )

    exact_linear_ops = O[]
    for constraint in linear_constraints
        hermitian_constraint = hermitian_part(constraint)
        norm(hermitian_constraint) > tol && push!(exact_linear_ops, hermitian_constraint)
    end

    rho_seeds = O[unit(Hop), hermitian_part(Hop)]
    append!(rho_seeds, stationarity_ops)
    append!(rho_seeds, exact_linear_ops)

    rho_basis, _ = append_pauli_strings(O[], rho_seeds; tol=tol)
    rho_basis, _ = append_product_pauli_strings(
        rho_basis,
        initial_products;
        tol=tol,
    )
    initial_ope = build_block_ope(rho_basis, initial_products)
    initial_block = PSDBlock{O}(initial_block_operators, initial_products, initial_ope)

    space = BlockBootstrapSpace{O}(
        rho_basis,
        PSDBlock{O}[initial_block],
        stationarity_ops,
        exact_linear_ops,
    )

    return space
end

function extend_global_moment_basis_with_block(
    space::BlockBootstrapSpace{O},
    new_operators::AbstractVector{O};
    tol::Float64=1e-12,
) where {O<:Operator}
    isempty(new_operators) && error("Cannot add an empty PSD block.")

    new_products = build_product_cache(new_operators)
    println("append product pauli")
    extended_rho_basis, added_moments = append_product_pauli_strings(
        space.rho_basis,
        new_products;
        tol=tol,
    )

    new_moment_dimension = length(extended_rho_basis)

    # Earlier blocks are not reconstructed. Their old OPE tensors are copied
    # exactly and padded by zeros, so M_0 and every prior M_t are unchanged.
    extended_blocks = PSDBlock{O}[
        pad_block_ope(block, new_moment_dimension)
        for block in space.blocks
    ]

    new_ope = build_block_ope(extended_rho_basis, new_products)
    push!(extended_blocks, PSDBlock{O}(O[new_operators...], new_products, new_ope))

    extended_space = BlockBootstrapSpace{O}(
        extended_rho_basis,
        extended_blocks,
        space.stationarity_ops,
        space.linear_constraint_ops,
    )



    return extended_space, length(added_moments)
end

function exact_zero_constraint_matrix(
    rho_basis::AbstractVector{PauliOperator{T}},
    constraint_ops::AbstractVector{PauliOperator{T}};
    representation_tol::Float64=1e-8,
    imag_tol::Float64=1e-10,
) where {T<:Unsigned}
    m = length(rho_basis)
    basis_index = pauli_basis_index(rho_basis)
    A = zeros(Float64, length(constraint_ops), m)
    max_representation_residual = 0.0
    max_imaginary_coefficient = 0.0

    for (row, constraint) in enumerate(constraint_ops)
        row_residual = 0.0
        for (key, coefficient) in constraint.terms
            mu = get(basis_index, key, 0)
            if mu == 0
                row_residual += abs(coefficient)
            else
                A[row, mu] = real(coefficient)
                max_imaginary_coefficient = max(
                    max_imaginary_coefficient,
                    abs(imag(coefficient)),
                )
            end
        end
        max_representation_residual = max(max_representation_residual, row_residual)
    end

    max_representation_residual <= representation_tol || error(
        "A zero-expectation constraint is outside the global moment span: " *
        "maximum sparse residual = $max_representation_residual."
    )
    max_imaginary_coefficient <= imag_tol || error(
        "A Hermitian zero-expectation constraint has imaginary moment coefficients of size " *
        "$max_imaginary_coefficient."
    )
    return A
end

function realified_psd_coefficients(ope::Array{ComplexF64,3})
    m = size(ope, 3)
    coefficients = Vector{Matrix{Float64}}(undef, m)

    for mu in 1:m
        F = ope[:, :, mu]
        realification = [real.(F) -imag.(F); imag.(F) real.(F)]
        coefficients[mu] = Matrix(
            Symmetric(0.5 .* (realification + transpose(realification)))
        )
    end

    return coefficients
end

function solve_block_sdp(
    Hop::O,
    space::BlockBootstrapSpace{O};
    show_progress::Bool=true,
    sdp_silent::Bool=false,
    optimizer=SDP_OPTIMIZER,
    solver_attributes::Union{Nothing,Dict{String,Any}}=nothing,
    tol_gap_rel::Float64=1e-8,
    tol_feas::Float64=1e-8,
    max_iter::Int=2_000_000,
    constraint_representation_tol::Float64=1e-8,
    constraint_imag_tol::Float64=1e-10,
) where {O<:Operator}
    m = length(space.rho_basis)
    nblocks = length(space.blocks)

    trace_coefficients = Float64[
        normalized_trace(moment_operator)
        for moment_operator in space.rho_basis
    ]
    energy_coefficients = Float64[
        real(inner(moment_operator, Hop))
        for moment_operator in space.rho_basis
    ]

    stationarity_matrix = exact_zero_constraint_matrix(
        space.rho_basis,
        space.stationarity_ops;
        representation_tol=constraint_representation_tol,
        imag_tol=constraint_imag_tol,
    )
    linear_constraint_matrix = exact_zero_constraint_matrix(
        space.rho_basis,
        space.linear_constraint_ops;
        representation_tol=constraint_representation_tol,
        imag_tol=constraint_imag_tol,
    )

    model = Model(optimizer)
    configure_sdp_solver!(
        model;
        show_progress=show_progress,
        sdp_silent=sdp_silent,
        tol_gap_rel=tol_gap_rel,
        tol_feas=tol_feas,
        max_iter=max_iter,
        solver_attributes=solver_attributes,
    )

    @variable(model, y[1:m])

    gram_expressions = Any[]

    for block in space.blocks
        realified_coefficients = realified_psd_coefficients(block.ope)
        real_block_size = size(realified_coefficients[1], 1)

        gram_expression = @expression(
            model,
            [row=1:real_block_size, col=1:real_block_size],
            sum(
                realified_coefficients[mu][row, col] * y[mu]
                for mu in 1:m
            ),
        )
        push!(gram_expressions, gram_expression)
        @constraint(model, gram_expression in PSDCone())
    end

    @constraint(
        model,
        sum(trace_coefficients[mu] * y[mu] for mu in 1:m) == 1.0,
    )

    nstationarity = size(stationarity_matrix, 1)
    if nstationarity > 0
        @constraint(
            model,
            [row=1:nstationarity],
            sum(stationarity_matrix[row, mu] * y[mu] for mu in 1:m) == 0.0,
        )
    end

    nlinear = size(linear_constraint_matrix, 1)
    if nlinear > 0
        @constraint(
            model,
            [row=1:nlinear],
            sum(linear_constraint_matrix[row, mu] * y[mu] for mu in 1:m) == 0.0,
        )
    end

    @objective(
        model,
        Min,
        sum(energy_coefficients[mu] * y[mu] for mu in 1:m),
    )

    optimize!(model)

    termination = termination_status(model)
    primal = primal_status(model)
    dual = dual_status(model)

    primal_is_point = primal == MOI.FEASIBLE_POINT ||
                      primal == MOI.NEARLY_FEASIBLE_POINT

    if !primal_is_point || !has_values(model)
        println("SDP termination status = ", termination)
        println("SDP primal status      = ", primal)
        println("SDP dual status        = ", dual)
        return nothing
    end

    coefficients = Float64.(value.(y))
    rho = linear_combination(coefficients, space.rho_basis)
    primal_objective = objective_value(model)
    lower_bound = try
        objective_bound(model)
    catch
        primal_objective
    end

    trace_value = dot(trace_coefficients, coefficients)
    primal_energy = real(inner(rho, Hop))

    block_min_eigenvalues = Float64[]
    for gram_expression in gram_expressions
        gram_value = Matrix(value.(gram_expression))
        push!(
            block_min_eigenvalues,
            eigmin(Symmetric(0.5 .* (gram_value + transpose(gram_value)))),
        )
    end

    stationarity_residual = size(stationarity_matrix, 1) == 0 ?
        0.0 :
        LinearAlgebra.norm(stationarity_matrix * coefficients)

    linear_constraint_residual = size(linear_constraint_matrix, 1) == 0 ?
        0.0 :
        LinearAlgebra.norm(linear_constraint_matrix * coefficients)

    if show_progress
        println(
            "SDP: status=", termination,
            ", moments=", m,
            ", blocks=", nblocks,
            ", lower bound=", lower_bound,
            ", min block eig=", minimum(block_min_eigenvalues),
            ", residual=", max(stationarity_residual, linear_constraint_residual),
        )
    end

    return (
        rho=rho,
        energy=lower_bound,
        lower_bound=lower_bound,
        primal_objective=primal_objective,
        primal_energy=primal_energy,
        coeffs=coefficients,
        trace=trace_value,
        model=model,
        y=y,
        space=space,
        block_min_eigenvalues=block_min_eigenvalues,
        stationarity_matrix=stationarity_matrix,
        stationarity_residual=stationarity_residual,
        linear_constraint_matrix=linear_constraint_matrix,
        linear_constraint_residual=linear_constraint_residual,
    )
end

function remove_initial_pauli_span(
    initial_operators::AbstractVector{PauliOperator{T}},
    candidates::AbstractVector{PauliOperator{T}};
    tol::Float64=1e-10,
) where {T<:Unsigned}
    occupied = Set{PKey{T}}()
    for operator in initial_operators
        length(operator.terms) == 1 || error(
            "Fast candidate filtering requires M_0 to use individual Pauli strings."
        )
        key, _ = first(operator.terms)
        push!(occupied, key)
    end

    filtered = PauliOperator{T}[]
    for candidate in candidates
        residual_terms = Dict{PKey{T},ComplexF64}()
        for (key, coefficient) in candidate.terms
            if abs(coefficient) > tol && !(key in occupied)
                residual_terms[key] = coefficient
            end
        end
        residual = PauliOperator{T}(residual_terms)
        residual_norm = norm(residual)
        residual_norm > tol && push!(filtered, residual / residual_norm)
    end
    return filtered
end

function remove_selected_directions(
    candidate_basis::AbstractVector{O},
    selected_directions::AbstractVector{<:AbstractVector};
    atol::Float64=1e-12,
    rtol::Float64=1e-10,
    operator_tol::Float64=1e-10,
) where {O<:Operator}
    isempty(selected_directions) && return O[candidate_basis...]

    q = length(candidate_basis)
    V = Matrix{ComplexF64}(hcat(selected_directions...))
    size(V, 1) == q || error(
        "Selected Hamiltonian directions do not match the candidate basis."
    )

    decomposition = svd(V; full=true)
    singular_scale = isempty(decomposition.S) ? 1.0 : maximum(decomposition.S)
    threshold = max(atol, rtol * singular_scale)
    selected_rank = count(value -> value > threshold, decomposition.S)
    selected_rank >= q && return O[]

    complement = @view decomposition.U[:, selected_rank + 1:q]
    remaining = O[]
    sizehint!(remaining, size(complement, 2))
    for j in axes(complement, 2)
        direction = linear_combination(@view(complement[:, j]), candidate_basis)
        norm(direction) > operator_tol && push!(remaining, direction)
    end
    return remaining
end

function as_hermitian_matrix(matrix::AbstractMatrix{<:Number})
    A = Matrix{ComplexF64}(matrix)
    return Hermitian(0.5 .* (A + A'))
end

function build_hamiltonian_direction_matrices(
    Hop::O,
    rho_basis::AbstractVector{O},
    candidate_basis::AbstractVector{O},
    product_cache::AbstractMatrix{O};
    trace_tol::Float64=1e-12,
) where {O<:Operator}
    trace_index = findfirst(
        moment_operator -> abs(normalized_trace(moment_operator)) > trace_tol,
        rho_basis,
    )
    trace_index === nothing && error(
        "No global moment-basis element has nonzero trace."
    )

    trace_operator = rho_basis[trace_index]
    trace_value = normalized_trace(trace_operator)
    identity_direction = trace_operator / trace_value

    trace_coefficients = Float64[
        normalized_trace(moment_operator)
        for moment_operator in rho_basis
    ]
    energy_coefficients = Float64[
        real(inner(moment_operator, Hop))
        for moment_operator in rho_basis
    ]

    reference_energy = real(inner(trace_operator, Hop)) / trace_value
    traceless_energy_coefficients = energy_coefficients .-
        reference_energy .* trace_coefficients
    hamiltonian_direction = linear_combination(
        traceless_energy_coefficients,
        rho_basis,
    )

    q = length(candidate_basis)
    M_I = zeros(ComplexF64, q, q)
    M_H = zeros(ComplexF64, q, q)

    @inbounds for a in 1:q
        for b in a:q
            product = product_cache[a, b]
            identity_value = inner(identity_direction, product)
            hamiltonian_value = inner(hamiltonian_direction, product)

            M_I[a, b] = identity_value
            M_I[b, a] = conj(identity_value)
            M_H[a, b] = hamiltonian_value
            M_H[b, a] = conj(hamiltonian_value)
        end
    end

    return (
        M_I=as_hermitian_matrix(M_I),
        M_H=as_hermitian_matrix(M_H),
    )
end

function solve_hamiltonian_direction_eigenproblem(
    M_I::Hermitian,
    M_H::Hermitian,
    candidate_basis::AbstractVector{O};
    mu_cutoff::Float64=1e-12,
    max_sector_rank::Union{Nothing,Int}=nothing,
    mi_atol::Float64=1e-12,
    mi_rtol::Float64=1e-10,
    identity_tol::Float64=1e-10,
    null_hamiltonian_tol::Float64=1e-10,
    operator_tol::Float64=1e-10,
    show_progress::Bool=false,
) where {O<:Operator}
    q = size(M_I, 1)
    max_sector_rank === nothing || max_sector_rank >= 0 || error(
        "max_sector_rank must be nonnegative or nothing."
    )
    q == length(candidate_basis) || error(
        "Hamiltonian-direction matrix size does not match the candidate basis."
    )
    size(M_H) == (q, q) || error("M_I and M_H must have the same size.")
    q > 0 || return (
        operators=O[],
        directions=Vector{Vector{ComplexF64}}(),
        selected_mus=Float64[],
        largest_mu=-Inf,
        crossing_time=Inf,
        retained_rank=0,
        discarded_rank=0,
        max_discarded_hamiltonian=-Inf,
        used_identity_fast_path=false,
    )

    A = Matrix(M_I)
    B = Matrix(M_H)
    identity_error = LinearAlgebra.opnorm(A - Matrix{ComplexF64}(I, q, q), Inf)
    identity_scale = max(LinearAlgebra.opnorm(A, Inf), 1.0)
    use_identity_fast_path = identity_error <= identity_tol * identity_scale

    local all_mus::Vector{Float64}
    local all_vectors::Matrix{ComplexF64}
    local retained_rank::Int
    local discarded_rank::Int
    local max_discarded_hamiltonian::Float64

    if use_identity_fast_path
        eigH = eigen(Hermitian(B))
        all_vectors = Matrix{ComplexF64}(eigH.vectors)
        all_mus = Float64[]
        sizehint!(all_mus, q)

        for j in 1:q
            v = @view all_vectors[:, j]
            normalization = real(dot(v, A * v))
            normalization > mi_atol || error(
                "M_I was classified as identity-like, but a candidate has nonpositive M_I norm."
            )
            v ./= sqrt(normalization)
            push!(all_mus, real(dot(v, B * v)))
        end

        retained_rank = q
        discarded_rank = 0
        max_discarded_hamiltonian = -Inf
    else
        eigI = eigen(Hermitian(A))
        lambda_I = real.(eigI.values)
        lambda_scale = max(maximum(abs, lambda_I), 1.0)
        support_threshold = max(mi_atol, mi_rtol * lambda_scale)

        minimum(lambda_I) >= -support_threshold || error(
            "M_I is not numerically positive semidefinite: minimum eigenvalue = $(minimum(lambda_I))."
        )

        support = findall(lambda -> lambda > support_threshold, lambda_I)
        discarded = findall(lambda -> lambda <= support_threshold, lambda_I)
        retained_rank = length(support)
        discarded_rank = length(discarded)

        retained_rank > 0 || error(
            "M_I has no numerically positive support, so v†M_Iv = 1 cannot be imposed."
        )
        Uplus = @view eigI.vectors[:, support]

        if discarded_rank > 0
            U0 = @view eigI.vectors[:, discarded]
            eigH0 = eigen(Hermitian(Matrix(U0' * B * U0)))
            discarded_hamiltonian = real.(eigH0.values)
            max_discarded_hamiltonian = maximum(discarded_hamiltonian)
            hamiltonian_scale = max(opnorm(B, Inf), 1.0)
            null_threshold = null_hamiltonian_tol * hamiltonian_scale

            max_discarded_hamiltonian <= null_threshold || error(
                "Unbounded Hamiltonian direction: the discarded null space of M_I contains " *
                "v with v†M_Hv = $max_discarded_hamiltonian > 0."
            )

            zero_modes = findall(value -> abs(value) <= null_threshold, discarded_hamiltonian)
            if !isempty(zero_modes)
                Vzero = @view eigH0.vectors[:, zero_modes]
                Uzero = Matrix(U0 * Vzero)
                null_support_coupling = opnorm(Uzero' * B * Uplus, 2)
                null_support_coupling <= null_threshold || error(
                    "Unbounded Hamiltonian direction: an M_I-null, M_H-null direction " *
                    "couples to the retained support with norm $null_support_coupling."
                )
            end
        else
            max_discarded_hamiltonian = -Inf
        end

        inv_sqrt_lambda = 1.0 ./ sqrt.(lambda_I[support])
        whitener = Matrix(Uplus * Diagonal(inv_sqrt_lambda))
        K = Hermitian(Matrix(whitener' * B * whitener))
        eigK = eigen(K)

        all_mus = Float64.(real.(eigK.values))
        all_vectors = Matrix{ComplexF64}(whitener * eigK.vectors)

        for j in axes(all_vectors, 2)
            v = @view all_vectors[:, j]
            normalization = real(dot(v, A * v))
            normalization > mi_atol || error(
                "A reconstructed generalized eigenvector has nonpositive M_I norm."
            )
            v ./= sqrt(normalization)
            all_mus[j] = real(dot(v, B * v))
        end
    end

    order = sortperm(all_mus; rev=true)
    selected = Int[index for index in order if all_mus[index] > mu_cutoff]
    if max_sector_rank !== nothing && length(selected) > max_sector_rank
        resize!(selected, max_sector_rank)
    end

    operators = O[]
    directions = Vector{Vector{ComplexF64}}()
    selected_mus = Float64[]
    sizehint!(operators, length(selected))
    sizehint!(directions, length(selected))
    sizehint!(selected_mus, length(selected))

    for index in selected
        v = Vector{ComplexF64}(@view all_vectors[:, index])
        normalization = real(dot(v, A * v))
        abs(normalization - 1.0) <= 100 * eps(Float64) * max(q, 1) ||
            (v ./= sqrt(normalization))

        direction = linear_combination(v, candidate_basis)
        norm(direction) > operator_tol || error(
            "A selected generalized eigenvector reconstructed a numerically zero operator."
        )

        push!(operators, direction)
        push!(directions, v)
        push!(selected_mus, real(dot(v, B * v)))
    end

    largest_mu = isempty(all_mus) ? -Inf : maximum(all_mus)
    crossing_time = largest_mu > 0 ? inv(largest_mu) : Inf

    if show_progress
        println(
            "Hamiltonian direction: candidates=", q,
            ", rank(M_I)=", retained_rank,
            ", discarded=", discarded_rank,
            ", largest mu=", largest_mu,
            ", crossing=", crossing_time,
            ", selected=", length(operators),
        )
    end

    return (
        operators=operators,
        directions=directions,
        selected_mus=selected_mus,
        largest_mu=largest_mu,
        crossing_time=crossing_time,
        retained_rank=retained_rank,
        discarded_rank=discarded_rank,
        max_discarded_hamiltonian=max_discarded_hamiltonian,
        used_identity_fast_path=use_identity_fast_path,
    )
end

function block_sequential_psd_bootstrap(
    Hop::O,
    initial_operators::AbstractVector{O},
    hamiltonian_candidates::AbstractVector{O};
    nsteps::Int=10,
    max_sector_rank::Union{Nothing,Int}=nothing,
    impose_stationarity::Bool=true,
    stationarity_test_ops::AbstractVector{O}=O[],
    linear_constraints::AbstractVector{O}=O[],
    operator_tol::Float64=1e-10,
    moment_tol::Float64=1e-12,
    closure_tol::Float64=1e-8,
    hamiltonian_mu_cutoff::Float64=1e-12,
    hamiltonian_mi_atol::Float64=1e-12,
    hamiltonian_mi_rtol::Float64=1e-10,
    hamiltonian_identity_tol::Float64=1e-10,
    hamiltonian_null_tol::Float64=1e-10,
    show_progress::Bool=true,
    sdp_silent::Bool=false,
    optimizer=SDP_OPTIMIZER,
    solver_attributes::Union{Nothing,Dict{String,Any}}=nothing,
    tol_gap_rel::Float64=1e-8,
    tol_feas::Float64=1e-8,
    max_iter::Int=2_000_000,
) where {O<:Operator}
    nsteps >= 0 || error("nsteps must be nonnegative.")

    space = build_initial_block_space(
        Hop,
        initial_operators;
        impose_stationarity=impose_stationarity,
        stationarity_test_ops=stationarity_test_ops,
        linear_constraints=linear_constraints,
        tol=moment_tol,
    )

    solution = solve_block_sdp(
        Hop,
        space;
        show_progress=show_progress,
        sdp_silent=sdp_silent,
        optimizer=optimizer,
        solver_attributes=solver_attributes,
        tol_gap_rel=tol_gap_rel,
        tol_feas=tol_feas,
        max_iter=max_iter,
        constraint_representation_tol=closure_tol,
    )
    solution === nothing && error("The initial SDP did not return a primal point.")

    history = Any[(
        stage=:initial,
        step=0,
        lower_bound=solution.lower_bound,
        moment_dimension=length(space.rho_basis),
        block_count=length(space.blocks),
        block_sizes=[length(block.operators) for block in space.blocks],
    )]

    if show_progress
        println("Initial block-sequential SDP:")
        println("    M_0 size                     = ", length(space.blocks[1].operators))
        println("    global moment dimension      = ", length(space.rho_basis))
        println("    lower bound                  = ", solution.lower_bound)
    end

    candidate_basis = remove_initial_pauli_span(
        initial_operators,
        hamiltonian_candidates;
        tol=operator_tol,
    )

    for step in 1:nsteps

        if isempty(candidate_basis)
            println("Stopping: no unselected Hamiltonian-direction candidates remain.")
            push!(history, (
                stage=:no_new_candidates,
                step=step,
                lower_bound=solution.lower_bound,
            ))
            break
        end

        candidate_products = build_product_cache(candidate_basis)
        direction_matrices = build_hamiltonian_direction_matrices(
            Hop,
            space.rho_basis,
            candidate_basis,
            candidate_products;
            trace_tol=moment_tol,
        )

        direction_solution = solve_hamiltonian_direction_eigenproblem(
            direction_matrices.M_I,
            direction_matrices.M_H,
            candidate_basis;
            mu_cutoff=hamiltonian_mu_cutoff,
            max_sector_rank=max_sector_rank,
            mi_atol=hamiltonian_mi_atol,
            mi_rtol=hamiltonian_mi_rtol,
            identity_tol=hamiltonian_identity_tol,
            null_hamiltonian_tol=hamiltonian_null_tol,
            operator_tol=operator_tol,
            show_progress=show_progress,
        )

        if isempty(direction_solution.operators)
            println(
                "Stopping: no Hamiltonian direction has mu > ",
                hamiltonian_mu_cutoff,
                "; largest mu = ",
                direction_solution.largest_mu,
                ".",
            )
            push!(history, (
                stage=:no_positive_hamiltonian_direction,
                step=step,
                mu=direction_solution.largest_mu,
                crossing_time=direction_solution.crossing_time,
                retained_M_I_rank=direction_solution.retained_rank,
                discarded_M_I_rank=direction_solution.discarded_rank,
                lower_bound=solution.lower_bound,
            ))
            break
        end

        sector_operators = direction_solution.operators

        previous_lower_bound = solution.lower_bound
        previous_moment_dimension = length(space.rho_basis)
        println("extend global moment")
        space, new_moment_count = extend_global_moment_basis_with_block(
            space,
            sector_operators;
            tol=moment_tol,
        )
        println("solve block sdp")
        new_solution = solve_block_sdp(
            Hop,
            space;
            show_progress=show_progress,
            sdp_silent=sdp_silent,
            optimizer=optimizer,
            solver_attributes=solver_attributes,
            tol_gap_rel=tol_gap_rel,
            tol_feas=tol_feas,
            max_iter=max_iter,
            constraint_representation_tol=closure_tol,
        )

        if new_solution === nothing
            error("The SDP failed after adding PSD block $step.")
        end

        solution = new_solution
        improvement = solution.lower_bound - previous_lower_bound
        candidate_basis = remove_selected_directions(
            candidate_basis,
            direction_solution.directions;
            atol=hamiltonian_mi_atol,
            rtol=hamiltonian_mi_rtol,
            operator_tol=operator_tol,
        )

        println(
            "Step ", step,
            ": sector=", length(sector_operators),
            ", new moments=", new_moment_count,
            ", largest mu=", direction_solution.largest_mu,
            ", remaining candidates=", length(candidate_basis),
            ", lower bound=", solution.lower_bound,
            ", improvement=", improvement,
        )

        push!(history, (
            stage=:block,
            step=step,
            lower_bound=solution.lower_bound,
            improvement=improvement,
            mu=direction_solution.largest_mu,
            crossing_time=direction_solution.crossing_time,
            retained_M_I_rank=direction_solution.retained_rank,
            discarded_M_I_rank=direction_solution.discarded_rank,
            max_discarded_hamiltonian=direction_solution.max_discarded_hamiltonian,
            identity_fast_path=direction_solution.used_identity_fast_path,
            sector_rank=length(sector_operators),
            selected_eigenvalues=direction_solution.selected_mus,
            selected_directions=direction_solution.directions,
            remaining_candidate_count=length(candidate_basis),
            new_moment_count=new_moment_count,
            previous_moment_dimension=previous_moment_dimension,
            moment_dimension=length(space.rho_basis),
            block_count=length(space.blocks),
            block_sizes=[length(block.operators) for block in space.blocks],
        ))

        # Do not stop merely because one block gives no immediate improvement.
        # Distinct blocks can become useful only collectively.
    end

    return (
        rho=solution.rho,
        energy=solution.lower_bound,
        lower_bound=solution.lower_bound,
        primal_energy=solution.primal_energy,
        coeffs=solution.coeffs,
        history=history,
        space=space,
        solution=solution,
        initial_block=space.blocks[1],
        blocks=space.blocks,
        moment_dimension=length(space.rho_basis),
        block_sizes=[length(block.operators) for block in space.blocks],
    )
end

function TFIM(
    L::Int,
    J::Number=1.0,
    g::Number=1.0;
    periodic::Bool=true,
)
    1 <= L <= 64 || error("UInt64 Pauli operators require 1 <= L <= 64.")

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


# =====================================================================
# Three stronger Hamiltonian-direction candidate families
#
# Every family is lifted by the same unitary R:
#
#     Q_a = R * A_a.
#
# Therefore
#
#     Q_a^dagger Q_b = A_a^dagger A_b,
#
# while the Q_a themselves are high-support operators that are genuinely new
# relative to the initial local positivity span. This preserves the separate-
# block rule: no M_0--M_t cross entries are constructed.
# =====================================================================

function global_z_lift(L::Int)
    R = unit(PauliOperator{UInt64})
    for site in 0:L-1
        R *= pz(site)
    end
    return R
end

function tfim_global_parity(L::Int)
    1 <= L <= 64 || error("UInt64 Pauli operators require 1 <= L <= 64.")

    P = unit(PauliOperator{UInt64})
    for site in 0:L-1
        P *= px(site)
    end
    return hermitian_part(P)
end

function parity_sector_constraint(L::Int, p::Integer=+1)
    p == 1 || p == -1 || error("p must be +1 for even parity or -1 for odd parity.")

    Iop = unit(PauliOperator{UInt64})
    P = tfim_global_parity(L)
    return hermitian_part((Iop - p * P) / 2)
end

function lifted_T_sector_candidates(
    L::Int;
    periodic::Bool=true,
    tol::Float64=1e-10,
)
    L >= 3 || error("The T_i sector requires L >= 3.")

    R = global_z_lift(L)
    base = PauliOperator{UInt64}[unit(PauliOperator{UInt64})]

    last_start = periodic ? L - 1 : L - 3
    for i in 0:last_start
        ip1 = periodic ? mod(i + 1, L) : i + 1
        ip2 = periodic ? mod(i + 2, L) : i + 2

        T_i = px(i) * px(ip1) +
              px(i) * pz(ip1) * pz(ip2) +
              pz(i) * pz(ip2)

        norm(T_i) > tol && push!(base, T_i / sqrt(3.0))
    end

    return PauliOperator{UInt64}[R * A for A in base]
end

function lifted_jordan_wigner_majorana_candidates(
    L::Int;
    tol::Float64=1e-10,
)
    L >= 2 || error("The Majorana sector requires L >= 2.")

    Iop = unit(PauliOperator{UInt64})
    R = global_z_lift(L)
    base = PauliOperator{UInt64}[Iop]

    x_prefix = Iop
    for site in 0:L-1
        gamma_even = x_prefix * pz(site)
        gamma_odd = x_prefix * py(site)

        norm(gamma_even) > tol && push!(base, gamma_even)
        norm(gamma_odd) > tol && push!(base, gamma_odd)

        x_prefix *= px(site)
    end

    return PauliOperator{UInt64}[R * A for A in base]
end

function lifted_range3_momentum_candidates(
    L::Int;
    periodic::Bool=true,
    momenta::AbstractVector{Int}=unique(Int[0, 1, L - 1, L ÷ 2]),
    tol::Float64=1e-10,
)
    L >= 3 || error("The range-three sector requires L >= 3.")

    Iop = unit(PauliOperator{UInt64})
    R = global_z_lift(L)
    base = PauliOperator{UInt64}[Iop]

    valid_momenta = unique(mod.(momenta, L))

    for left_label in 1:3
        for middle_label in 0:3
            for right_label in 1:3
                for momentum in valid_momenta
                    mode = zero(PauliOperator{UInt64})
                    nstarts = periodic ? L : L - 2

                    for start in 0:nstarts-1
                        local_operator = Iop
                        labels = (left_label, middle_label, right_label)

                        for offset in 0:2
                            site = periodic ? mod(start + offset, L) : start + offset
                            label = labels[offset + 1]

                            if label == 1
                                local_operator *= px(site)
                            elseif label == 2
                                local_operator *= py(site)
                            elseif label == 3
                                local_operator *= pz(site)
                            end
                        end

                        phase = periodic ? cis(2π * momentum * start / L) : 1.0 + 0im
                        mode += phase * local_operator
                    end

                    norm(mode) > tol && push!(base, mode / sqrt(nstarts))
                end
            end
        end
    end

    return PauliOperator{UInt64}[R * A for A in base]
end

# =====================================================================
# Example
#
# candidate_choice = :T_sector
#     Smallest and cheapest. The block contains the exact T_i^2 = 3I cuts
#     and all T_i^dagger T_j cross constraints.
#
# candidate_choice = :majorana
#     Best TFIM-specific choice. The block is equivalent to the Gram matrix of
#     {I, gamma_1, ..., gamma_2L}; its off-diagonal moments are Majorana
#     bilinears, the natural variables of the free-fermion TFIM.
#
# candidate_choice = :range3
#     Largest generic choice. It uses every full-support three-site Pauli word
#     in the selected momentum channels and captures many noncommuting local
#     compatibility constraints absent from the small seed family.
# =====================================================================

L = 20
periodic_model = true
H2 = TFIM(L, 1.0, 1.0; periodic=periodic_model)
Iop = unit(PauliOperator{UInt64})

# Keep M_0 unchanged from the previous replacement file.
initial_operators_test = PauliOperator{UInt64}[]
max_local_range = 1
periodic_local = true

for r in 1:max_local_range
    nwords = 4^r

    for code0 in 0:nwords-1
        code = code0
        word = Vector{Int}(undef, r)

        for a in 1:r
            word[a] = code % 4
            code ÷= 4
        end

        all(iszero, word) && continue
        r > 1 && (word[1] == 0 || word[end] == 0) && continue

        nstarts = periodic_local ? L : L - r + 1
        nstarts <= 0 && continue

        for start in 0:nstarts-1
            operator = Iop

            for a in 1:r
                site = periodic_local ? mod(start + a - 1, L) : start + a - 1

                if word[a] == 1
                    operator *= px(site)
                elseif word[a] == 2
                    operator *= py(site)
                elseif word[a] == 3
                    operator *= pz(site)
                end
            end

            push!(initial_operators_test, hermitian_part(operator))
        end
    end
end

candidate_choice = :majorana

hamiltonian_candidates_test = if candidate_choice == :T_sector
    lifted_T_sector_candidates(
        L;
        periodic=periodic_model,
    )
elseif candidate_choice == :majorana
    lifted_jordan_wigner_majorana_candidates(L)
elseif candidate_choice == :range3
    lifted_range3_momentum_candidates(
        L;
        periodic=periodic_model,
        momenta=unique(Int[0, 1, L - 1, L ÷ 2]),
    )
else
    error("candidate_choice must be :T_sector, :majorana, or :range3.")
end

println("================ BLOCK-SEQUENTIAL PSD BOOTSTRAP ================")
println("candidate family                = ", candidate_choice)
println("initial positivity count        = ", length(initial_operators_test))
println("Hamiltonian candidate count     = ", length(hamiltonian_candidates_test))

result = block_sequential_psd_bootstrap(
    H2,
    initial_operators_test,
    hamiltonian_candidates_test;
    nsteps=2,
    max_sector_rank=nothing,
    impose_stationarity=false,
    stationarity_test_ops=PauliOperator{UInt64}[],
    linear_constraints=PauliOperator{UInt64}[parity_sector_constraint(L, +1)],
    operator_tol=1e-10,
    moment_tol=1e-12,
    closure_tol=1e-8,
    hamiltonian_mu_cutoff=1e-12,
    hamiltonian_mi_atol=1e-12,
    hamiltonian_mi_rtol=1e-10,
    hamiltonian_identity_tol=1e-10,
    hamiltonian_null_tol=1e-10,
    show_progress=true,
    sdp_silent=true,
    optimizer=SDP_OPTIMIZER,
    tol_gap_rel=1e-8,
    tol_feas=1e-8,
    max_iter=2_000_000,
)

println("================ FINAL SUMMARY ================================")
println("candidate family             = ", candidate_choice)
println("lower bound                  = ", result.lower_bound)
println("global moment dimension      = ", result.moment_dimension)
println("PSD block sizes              = ", result.block_sizes)
println("number of sequential blocks  = ", length(result.blocks) - 1)
println("===============================================================")
