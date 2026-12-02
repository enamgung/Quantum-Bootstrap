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

function orthonormalize_against(
    previous::AbstractVector{O},
    candidates::AbstractVector{O};
    tol::Float64=1e-10,
) where {O<:Operator}
    basis = O[previous...]
    added = O[]

    for candidate in candidates
        residual = candidate
        for _ in 1:2
            for q in basis
                residual -= inner(q, residual) * q
            end
        end

        residual_norm = norm(residual)
        if residual_norm > tol
            q = residual / residual_norm
            push!(basis, q)
            push!(added, q)
        end
    end

    return basis, added
end

function orthonormal_span(
    operators::AbstractVector{O};
    tol::Float64=1e-10,
) where {O<:Operator}
    basis, _ = orthonormalize_against(O[], operators; tol=tol)
    return basis
end

function operator_sparse_bound(op::Operator)
    return sum(abs, values(op.terms); init=0.0)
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

function product_moment_candidates(
    products::AbstractMatrix{O};
    tol::Float64=1e-12,
) where {O<:Operator}
    r = size(products, 1)
    candidates = O[]

    @inbounds for a in 1:r
        for b in a:r
            product = products[a, b]

            hermitian_component = hermitian_part(product)
            norm(hermitian_component) > tol && push!(candidates, hermitian_component)

            if a != b
                antihermitian_component = antihermitian_part_as_hermitian(product)
                norm(antihermitian_component) > tol && push!(candidates, antihermitian_component)
            end
        end
    end

    return candidates
end

function build_block_ope(
    rho_basis::AbstractVector{O},
    products::AbstractMatrix{O},
) where {O<:Operator}
    r = size(products, 1)
    m = length(rho_basis)
    ope = zeros(ComplexF64, r, r, m)

    @inbounds for a in 1:r
        for b in a:r
            product = products[a, b]
            for mu in 1:m
                coefficient = inner(rho_basis[mu], product)
                if a == b
                    ope[a, b, mu] = real(coefficient) + 0im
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
    closure_tol::Float64=1e-8,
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
    append!(rho_seeds, product_moment_candidates(initial_products; tol=tol))
    append!(rho_seeds, stationarity_ops)
    append!(rho_seeds, exact_linear_ops)

    rho_basis, _ = orthonormalize_against(O[], rho_seeds; tol=tol)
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
    closure_tol::Float64=1e-8,
) where {O<:Operator}
    isempty(new_operators) && error("Cannot add an empty PSD block.")

    new_products = build_product_cache(new_operators)
    new_moment_candidates = product_moment_candidates(new_products; tol=tol)

    extended_rho_basis, added_moments = orthonormalize_against(
        space.rho_basis,
        new_moment_candidates;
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

function certify_block_closure(
    space::BlockBootstrapSpace{O};
    tolerance::Float64=1e-8,
) where {O<:Operator}
    max_norm_residual = 0.0
    max_relative_residual = 0.0
    max_sparse_residual = 0.0
    worst_block = 0
    worst_pair = (0, 0)

    for (block_index, block) in enumerate(space.blocks)
        r = length(block.operators)
        m = length(space.rho_basis)

        @inbounds for a in 1:r
            for b in 1:r
                coefficients = ComplexF64[block.ope[a, b, mu] for mu in 1:m]
                represented = linear_combination(coefficients, space.rho_basis)
                residual = block.products[a, b] - represented

                norm_residual = norm(residual)
                relative_residual = norm_residual /
                    max(norm(block.products[a, b]), eps(Float64))
                sparse_residual = operator_sparse_bound(residual)

                if sparse_residual > max_sparse_residual
                    max_sparse_residual = sparse_residual
                    worst_block = block_index
                    worst_pair = (a, b)
                end

                max_norm_residual = max(max_norm_residual, norm_residual)
                max_relative_residual = max(max_relative_residual, relative_residual)
            end
        end
    end

    return (
        certified=max_sparse_residual <= tolerance,
        max_norm_residual=max_norm_residual,
        max_relative_residual=max_relative_residual,
        max_sparse_residual=max_sparse_residual,
        worst_block=worst_block,
        worst_pair=worst_pair,
    )
end

function exact_zero_constraint_matrix(
    rho_basis::AbstractVector{O},
    constraint_ops::AbstractVector{O};
    representation_tol::Float64=1e-8,
    imag_tol::Float64=1e-10,
) where {O<:Operator}
    m = length(rho_basis)
    A = zeros(Float64, length(constraint_ops), m)
    max_representation_residual = 0.0
    max_imaginary_coefficient = 0.0

    for (row, constraint) in enumerate(constraint_ops)
        coefficients = ComplexF64[inner(rho_basis[mu], constraint) for mu in 1:m]
        row_max_imaginary = isempty(coefficients) ? 0.0 : maximum(abs.(imag.(coefficients)))
        max_imaginary_coefficient = max(
            max_imaginary_coefficient,
            row_max_imaginary,
        )
        A[row, :] .= real.(coefficients)

        represented = linear_combination(coefficients, rho_basis)
        residual = operator_sparse_bound(constraint - represented)
        max_representation_residual = max(max_representation_residual, residual)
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
        println("SDP solved:")
        println("    termination status          = ", termination)
        println("    moment dimension            = ", m)
        println("    PSD block count             = ", nblocks)
        println("    PSD block sizes             = ", [length(block.operators) for block in space.blocks])
        println("    dual lower bound            = ", lower_bound)
        println("    primal objective            = ", primal_objective)
        println("    reconstructed energy        = ", primal_energy)
        println("    trace                       = ", trace_value)
        println("    minimum block eigenvalue    = ", minimum(block_min_eigenvalues))
        println("    stationarity residual       = ", stationarity_residual)
        println("    linear-constraint residual  = ", linear_constraint_residual)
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

function all_positivity_operators(
    space::BlockBootstrapSpace{O},
) where {O<:Operator}
    operators = O[]
    for block in space.blocks
        append!(operators, block.operators)
    end
    return operators
end

function genuinely_new_candidate_basis(
    space::BlockBootstrapSpace{O},
    candidates::AbstractVector{O};
    tol::Float64=1e-10,
) where {O<:Operator}
    existing_span = orthonormal_span(all_positivity_operators(space); tol=tol)
    _, new_candidates = orthonormalize_against(existing_span, candidates; tol=tol)
    return new_candidates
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

function skew_imaginary_affine_matrix(model::Model, q::Int)
    pairs = Tuple{Int,Int}[]
    for a in 1:q
        for b in (a + 1):q
            push!(pairs, (a, b))
        end
    end

    xi = JuMP.VariableRef[]
    if !isempty(pairs)
        xi = @variable(model, [1:length(pairs)])
    end

    X_I = Matrix{JuMP.AffExpr}(undef, q, q)
    for a in 1:q
        for b in 1:q
            X_I[a, b] = JuMP.AffExpr(0.0)
        end
    end

    for k in eachindex(pairs)
        a, b = pairs[k]
        X_I[a, b] = 1.0 * xi[k]
        X_I[b, a] = -1.0 * xi[k]
    end

    return xi, pairs, X_I
end

function hermitian_trace_expression(
    matrix::AbstractMatrix{<:Number},
    X_R,
    X_I::AbstractMatrix{JuMP.AffExpr},
)
    q = size(matrix, 1)
    expression = JuMP.AffExpr(0.0)

    @inbounds for a in 1:q
        for b in 1:q
            real_coefficient = real(matrix[a, b])
            imag_coefficient = imag(matrix[a, b])

            if real_coefficient != 0.0
                JuMP.add_to_expression!(expression, real_coefficient, X_R[a, b])
            end
            if imag_coefficient != 0.0
                expression = expression + imag_coefficient * X_I[a, b]
            end
        end
    end

    return expression
end

function solve_hamiltonian_direction_sdp(
    M_I::Hermitian,
    M_H::Hermitian;
    show_progress::Bool=false,
    sdp_silent::Bool=true,
    optimizer=SDP_OPTIMIZER,
    solver_attributes::Union{Nothing,Dict{String,Any}}=nothing,
    tol_gap_rel::Float64=1e-8,
    tol_feas::Float64=1e-8,
    max_iter::Int=2_000_000,
) 
    q = size(M_I, 1)
    q > 0 || return nothing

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

    @variable(model, X_R[1:q, 1:q], Symmetric)
    xi, skew_pairs, X_I = skew_imaginary_affine_matrix(model, q)

    realification = Matrix{JuMP.AffExpr}(undef, 2q, 2q)
    @inbounds for a in 1:q
        for b in 1:q
            realification[a, b] = 1.0 * X_R[a, b]
            realification[a, q + b] = -X_I[a, b]
            realification[q + a, b] = X_I[a, b]
            realification[q + a, q + b] = 1.0 * X_R[a, b]
        end
    end

    @constraint(model, realification in PSDCone())

    identity_expression = hermitian_trace_expression(Matrix(M_I), X_R, X_I)
    hamiltonian_expression = hermitian_trace_expression(Matrix(M_H), X_R, X_I)

    @constraint(model, identity_expression == 1.0)
    @objective(model, Max, hamiltonian_expression)

    optimize!(model)

    termination = termination_status(model)
    primal = primal_status(model)
    primal_is_point = primal == MOI.FEASIBLE_POINT ||
                      primal == MOI.NEARLY_FEASIBLE_POINT

    if !primal_is_point || !has_values(model)
        if show_progress
            println("Hamiltonian-direction SDP termination status = ", termination)
            println("Hamiltonian-direction SDP primal status      = ", primal)
        end
        return nothing
    end

    X_R_value = Matrix(value.(X_R))
    X_I_value = zeros(Float64, q, q)
    for k in eachindex(skew_pairs)
        a, b = skew_pairs[k]
        value_k = value(xi[k])
        X_I_value[a, b] = value_k
        X_I_value[b, a] = -value_k
    end

    X = ComplexF64.(X_R_value) .+ im .* ComplexF64.(X_I_value)
    X = 0.5 .* (X + X')

    mu = real(LinearAlgebra.tr(Matrix(M_H) * X))
    identity_residual = real(LinearAlgebra.tr(Matrix(M_I) * X)) - 1.0
    min_eigenvalue = eigmin(Hermitian(X))

    if show_progress
        println("Hamiltonian-direction SDP:")
        println("    candidate dimension          = ", q)
        println("    mu                           = ", mu)
        println("    crossing time                = ", mu > 0 ? 1.0 / mu : Inf)
        println("    min eigenvalue of X          = ", min_eigenvalue)
        println("    identity normalization error = ", identity_residual)
    end

    return (
        X=X,
        mu=mu,
        crossing_time=mu > 0 ? 1.0 / mu : Inf,
        min_eigenvalue=min_eigenvalue,
        identity_residual=identity_residual,
        model=model,
    )
end

function extract_new_sector(
    X::AbstractMatrix{<:Number},
    candidate_basis::AbstractVector{O};
    eigenvalue_tol::Float64=1e-8,
    operator_tol::Float64=1e-10,
    max_sector_rank::Union{Nothing,Int}=nothing,
) where {O<:Operator}
    eig = eigen(as_hermitian_matrix(X))
    eigenvalues = real.(eig.values)
    largest_eigenvalue = isempty(eigenvalues) ? 0.0 : maximum(eigenvalues)
    threshold = max(eigenvalue_tol, eigenvalue_tol * largest_eigenvalue)

    selected = findall(value -> value > threshold, eigenvalues)
    sort!(selected; by=index -> eigenvalues[index], rev=true)

    if max_sector_rank !== nothing && length(selected) > max_sector_rank
        selected = selected[1:max_sector_rank]
    end

    sector_operators = O[]
    for index in selected
        direction = linear_combination(eig.vectors[:, index], candidate_basis)
        direction_norm = norm(direction)
        direction_norm > operator_tol && push!(
            sector_operators,
            direction / direction_norm,
        )
    end

    sector_basis = orthonormal_span(sector_operators; tol=operator_tol)

    return (
        operators=sector_basis,
        selected_eigenvalues=eigenvalues[selected],
        numerical_rank=length(sector_basis),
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
    x_eigenvalue_tol::Float64=1e-8,
    x_psd_tol::Float64=1e-8,
    x_feasibility_tol::Float64=1e-8,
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
        closure_tol=closure_tol,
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

    for step in 1:nsteps
        candidate_basis = genuinely_new_candidate_basis(
            space,
            hamiltonian_candidates;
            tol=operator_tol,
        )

        if isempty(candidate_basis)
            println("Stopping: no genuinely new Hamiltonian-direction candidates remain.")
            push!(history, (
                stage=:no_new_candidates,
                step=step,
                lower_bound=solution.lower_bound,
            ))
            break
        end
        println("Step ", step, ": ", length(candidate_basis), " genuinely new Hamiltonian-direction candidates remain.")
        candidate_products = build_product_cache(candidate_basis)
        println("    candidate product cache size = ", size(candidate_products))
        direction_matrices = build_hamiltonian_direction_matrices(
            Hop,
            space.rho_basis,
            candidate_basis,
            candidate_products;
            trace_tol=moment_tol,
        )
        println("    Hamiltonian-direction matrices built.")

        direction_solution = solve_hamiltonian_direction_sdp(
            direction_matrices.M_I,
            direction_matrices.M_H;
            show_progress=show_progress,
            sdp_silent=true,
            optimizer=optimizer,
            solver_attributes=solver_attributes,
            tol_gap_rel=tol_gap_rel,
            tol_feas=tol_feas,
            max_iter=max_iter,
        )
        println("    Hamiltonian-direction SDP solved.")
        if direction_solution === nothing
            println("Stopping: the Hamiltonian-direction SDP returned no usable point.")
            push!(history, (
                stage=:hamiltonian_direction_failure,
                step=step,
                lower_bound=solution.lower_bound,
            ))
            break
        end

        if direction_solution.mu <= hamiltonian_mu_cutoff
            println(
                "Stopping: no positive Hamiltonian direction remains; mu = ",
                direction_solution.mu,
                ".",
            )
            push!(history, (
                stage=:no_positive_hamiltonian_direction,
                step=step,
                mu=direction_solution.mu,
                lower_bound=solution.lower_bound,
            ))
            break
        end

        if direction_solution.min_eigenvalue < -x_psd_tol ||
           abs(direction_solution.identity_residual) > x_feasibility_tol
            println("Stopping: the Hamiltonian-direction matrix X failed numerical certification.")
            push!(history, (
                stage=:hamiltonian_direction_certification_failure,
                step=step,
                mu=direction_solution.mu,
                min_eigenvalue=direction_solution.min_eigenvalue,
                identity_residual=direction_solution.identity_residual,
                lower_bound=solution.lower_bound,
            ))
            break
        end

        sector = extract_new_sector(
            direction_solution.X,
            candidate_basis;
            eigenvalue_tol=x_eigenvalue_tol,
            operator_tol=operator_tol,
            max_sector_rank=max_sector_rank,
        )

        if isempty(sector.operators)
            println("Stopping: X contained no numerically nonzero new positivity direction.")
            push!(history, (
                stage=:empty_sector,
                step=step,
                mu=direction_solution.mu,
                lower_bound=solution.lower_bound,
            ))
            break
        end

        previous_lower_bound = solution.lower_bound
        previous_moment_dimension = length(space.rho_basis)

        space, new_moment_count = extend_global_moment_basis_with_block(
            space,
            sector.operators;
            tol=moment_tol,
            closure_tol=closure_tol,
        )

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

        println("Block-sequential step ", step, ":")
        println("    new PSD block size           = ", length(sector.operators))
        println("    new moments added            = ", new_moment_count)
        println("    total moment dimension       = ", length(space.rho_basis))
        println("    total PSD blocks             = ", length(space.blocks))
        println("    Hamiltonian-direction mu     = ", direction_solution.mu)
        println("    lower bound                  = ", solution.lower_bound)
        println("    lower-bound improvement      = ", improvement)

        push!(history, (
            stage=:block,
            step=step,
            lower_bound=solution.lower_bound,
            improvement=improvement,
            mu=direction_solution.mu,
            crossing_time=direction_solution.crossing_time,
            sector_rank=length(sector.operators),
            selected_eigenvalues=sector.selected_eigenvalues,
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

L = 5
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

candidate_choice = :range3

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
    linear_constraints=PauliOperator{UInt64}[],
    operator_tol=1e-10,
    moment_tol=1e-12,
    closure_tol=1e-8,
    hamiltonian_mu_cutoff=1e-12,
    x_eigenvalue_tol=1e-8,
    x_psd_tol=1e-8,
    x_feasibility_tol=1e-8,
    show_progress=true,
    sdp_silent=false,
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
