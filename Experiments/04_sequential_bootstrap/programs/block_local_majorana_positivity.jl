using LinearAlgebra
using JuMP
using MosekTools
import MathOptInterface as MOI

include(joinpath(@__DIR__, "..", "..", "OperatorAlgebra.jl"))

const SDP_OPTIMIZER = MosekTools.Optimizer

struct PauliOPE
    index::Matrix{Int}
    coefficient::Matrix{ComplexF64}
end

@inline function single_pauli_term(A::PauliOperator)
    length(A.terms) == 1 || throw(ArgumentError(
        "expected a single Pauli string, found $(length(A.terms)) terms",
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

"""
    build_rho_moment_basis(rho_basis, H)

Keep the original local Pauli strings as the rho dictionary. The fixed moment
basis contains I, every term in H, and every product R_i^dagger R_j of those
rho operators.
"""
function build_rho_moment_basis(
    rho_basis::AbstractVector{PauliOperator{T}},
    Hop::PauliOperator{T};
    algebra_tol::Float64=1e-12,
) where {T<:Unsigned}
    isempty(rho_basis) && throw(ArgumentError("rho basis must be nonempty"))

    identity = unit(PauliOperator{T})
    identity_key, identity_coefficient = single_pauli_term(identity)
    abs(identity_coefficient - 1.0) <= algebra_tol || error(
        "identity does not have unit Pauli coefficient",
    )

    moment_keys = Set{PKey{T}}([identity_key])

    for (key, coefficient) in Hop.terms
        abs(coefficient) > algebra_tol || continue
        abs(imag(coefficient)) <= algebra_tol || error(
            "Hamiltonian contains a non-real Pauli coefficient",
        )
        push!(moment_keys, key)
    end

    adjoints = PauliOperator{T}[H(R) for R in rho_basis]
    for i in eachindex(rho_basis)
        single_pauli_term(rho_basis[i])
        for j in i:length(rho_basis)
            product = adjoints[i] * rho_basis[j]
            key, coefficient = single_pauli_term(product)
            abs(coefficient) > algebra_tol || error(
                "rho product R[$i]^dagger R[$j] vanished numerically",
            )
            push!(moment_keys, key)
        end
    end

    sorted_keys = sort!(collect(moment_keys); by=key -> (key.x, key.z))
    moment_basis = PauliOperator{T}[pauli_string(key) for key in sorted_keys]
    basis_index = Dict(key => mu for (mu, key) in pairs(sorted_keys))

    trace_coefficients = Float64[real(trace(Q)) for Q in moment_basis]
    identity_index = basis_index[identity_key]
    abs(trace_coefficients[identity_index] - 1.0) <= algebra_tol || error(
        "trace normalization does not represent the identity",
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
        mu == 0 && error("Hamiltonian term is absent from the rho moment basis")
        energy_coefficients[mu] += real(coefficient)
    end

    return (
        moment_basis=moment_basis,
        basis_index=basis_index,
        trace_coefficients=trace_coefficients,
        energy_coefficients=energy_coefficients,
        identity_index=identity_index,
    )
end

"""
    build_ope(positivity_operators, basis_index)

Build the OPE for one full positivity block. Every product A_alpha^dagger A_beta
must already be present in the fixed rho moment basis.
"""
function build_ope(
    positivity_operators::AbstractVector{PauliOperator{T}},
    basis_index::AbstractDict{PKey{T},Int};
    algebra_tol::Float64=1e-12,
) where {T<:Unsigned}
    isempty(positivity_operators) && throw(ArgumentError(
        "positivity operator block must be nonempty",
    ))

    count_operators = length(positivity_operators)
    index = Matrix{Int}(undef, count_operators, count_operators)
    coefficient = Matrix{ComplexF64}(undef, count_operators, count_operators)
    adjoints = PauliOperator{T}[H(A) for A in positivity_operators]

    for alpha in 1:count_operators
        single_pauli_term(positivity_operators[alpha])
        for beta in alpha:count_operators
            product = adjoints[alpha] * positivity_operators[beta]
            key, value = single_pauli_term(product)
            abs(value) > algebra_tol || error(
                "positivity product A[$alpha]^dagger A[$beta] vanished numerically",
            )

            mu = get(basis_index, key, 0)
            mu == 0 && error(
                "Majorana product A[$alpha]^dagger A[$beta] is absent from the " *
                "fixed local-Pauli rho moment basis. With the current rho basis, " *
                "use block_size=2 or explicitly enlarge the rho moment basis.",
            )

            index[alpha, beta] = mu
            coefficient[alpha, beta] = value
            index[beta, alpha] = mu
            coefficient[beta, alpha] = conj(value)
        end
    end

    return PauliOPE(index, coefficient)
end

function add_psd_constraint!(
    model::Model,
    y,
    ope::PauliOPE;
    coefficient_tol::Float64,
)
    row_count, column_count = size(ope.index)
    row_count == column_count || throw(DimensionMismatch("OPE must be square"))

    block_re = [AffExpr(0.0) for _ in 1:row_count, _ in 1:row_count]
    block_im = [AffExpr(0.0) for _ in 1:row_count, _ in 1:row_count]

    for alpha in 1:row_count, beta in 1:row_count
        mu = ope.index[alpha, beta]
        value = ope.coefficient[alpha, beta]
        re = real(value)
        im = imag(value)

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

function evaluate_gram(ope::PauliOPE, moments::AbstractVector{<:Real})
    count_operators = size(ope.index, 1)
    gram = Matrix{ComplexF64}(undef, count_operators, count_operators)

    for alpha in 1:count_operators, beta in 1:count_operators
        gram[alpha, beta] =
            ope.coefficient[alpha, beta] * moments[ope.index[alpha, beta]]
    end

    return Matrix(hermitian_part(gram))
end

function solver_succeeded(model::Model)
    primal = primal_status(model)
    dual = dual_status(model)
    primal_ok = has_values(model) &&
                (primal == MOI.FEASIBLE_POINT || primal == MOI.NEARLY_FEASIBLE_POINT)
    dual_ok = dual == MOI.FEASIBLE_POINT || dual == MOI.NEARLY_FEASIBLE_POINT
    return primal_ok && dual_ok
end

"""
    block_local_majorana(L, block_size; periodic=true)

Return one Majorana positivity block for every translated interval. For a block
starting at site i, the operators are

    Z_i, Y_i,
    X_i Z_{i+1}, X_i Y_{i+1},
    X_i X_{i+1} Z_{i+2}, X_i X_{i+1} Y_{i+2}, ...

Each translated block is imposed as a separate PSD matrix. This avoids forming
one large Gram matrix containing cross terms between distant blocks.
"""
function block_local_majorana(
    L::Int,
    block_size::Int;
    periodic::Bool=true,
)
    1 <= L <= 64 || throw(ArgumentError("requires 1 <= L <= 64"))
    1 <= block_size <= L || throw(ArgumentError(
        "block_size must satisfy 1 <= block_size <= L",
    ))

    block_count = periodic ? L : L - block_size + 1
    blocks = Vector{Vector{PauliOperator{UInt64}}}(undef, block_count)

    for block_index in 1:block_count
        start_site = block_index - 1
        prefix = unit(PauliOperator{UInt64})
        operators = PauliOperator{UInt64}[]
        sizehint!(operators, 2 * block_size)

        for offset in 0:block_size-1
            site = periodic ? mod(start_site + offset, L) : start_site + offset
            push!(operators, prefix * pz(site))
            push!(operators, prefix * py(site))
            prefix = prefix * px(site)
        end

        blocks[block_index] = operators
    end

    return blocks
end

"""
    initial_block_majorana_bootstrap(H, rho_basis, positivity_blocks)

Solve one SDP with the fixed local-Pauli rho moment basis and all translated
block-local Majorana PSD constraints. No dual-certificate cuts and no
sequential updates are added.
"""
function initial_block_majorana_bootstrap(
    Hop::PauliOperator{T},
    rho_basis::AbstractVector{PauliOperator{T}},
    positivity_blocks::AbstractVector{<:AbstractVector{PauliOperator{T}}};
    algebra_tol::Float64=1e-12,
    coefficient_tol::Float64=1e-13,
    rank_tol::Float64=1e-9,
    optimizer=SDP_OPTIMIZER,
    set_mosek_attributes::Bool=true,
    tol_gap_rel::Float64=1e-8,
    tol_feas::Float64=1e-8,
    max_iter::Int=2_000_000,
) where {T<:Unsigned}
    isempty(positivity_blocks) && throw(ArgumentError(
        "at least one Majorana positivity block is required",
    ))

    fixed_data = build_rho_moment_basis(
        rho_basis,
        Hop;
        algebra_tol=algebra_tol,
    )

    opes = PauliOPE[
        build_ope(
            block,
            fixed_data.basis_index;
            algebra_tol=algebra_tol,
        )
        for block in positivity_blocks
    ]

    moment_count = length(fixed_data.moment_basis)
    model = Model(optimizer)
    set_mosek_attributes && configure_mosek!(
        model;
        tol_gap_rel=tol_gap_rel,
        tol_feas=tol_feas,
        max_iter=max_iter,
    )

    @variable(model, y[1:moment_count])
    psd_constraints = [
        add_psd_constraint!(
            model,
            y,
            ope;
            coefficient_tol=coefficient_tol,
        )
        for ope in opes
    ]

    @constraint(model, dot(fixed_data.trace_coefficients, y) == 1.0)
    @objective(model, Min, dot(fixed_data.energy_coefficients, y))

    optimize!(model)
    solver_succeeded(model) || error(
        "initial block-Majorana SDP failed: $(termination_status(model))",
    )

    moments = Float64.(value.(y))
    grams = [evaluate_gram(ope, moments) for ope in opes]
    minimum_gram_eigenvalue = minimum(eigmin(Hermitian(gram)) for gram in grams)

    return (
        model=model,
        moments=moments,
        lower_bound=Float64(objective_bound(model)),
        primal_objective=dot(fixed_data.energy_coefficients, moments),
        minimum_gram_eigenvalue=minimum_gram_eigenvalue,
        gram_ranks=[numerical_rank(gram, rank_tol) for gram in grams],
        fixed_moment_basis=fixed_data.moment_basis,
        positivity_blocks=positivity_blocks,
        positivity_opes=opes,
        psd_constraints=psd_constraints,
    )
end

function tfim_rho_basis(
    Hop::PauliOperator{UInt64},
    L::Int;
    periodic::Bool=true,
    algebra_tol::Float64=1e-12,
)
    1 <= L <= 64 || throw(ArgumentError("TFIM requires 1 <= L <= 64"))

    basis = PauliOperator{UInt64}[]
    seen = Set{PKey{UInt64}}()

    function add_string!(A::PauliOperator{UInt64})
        key, coefficient = single_pauli_term(A)
        abs(coefficient) > algebra_tol || return
        key in seen && return
        push!(seen, key)
        push!(basis, pauli_string(key))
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
        site == neighbor && continue
        add_string!(pz(site) * pz(neighbor))
    end

    for (key, coefficient) in Hop.terms
        abs(coefficient) > algebra_tol || continue
        add_string!(pauli_string(key))
    end

    return basis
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

    # The unchanged local-Pauli rho moment basis represents the complete
    # two-site Majorana Gram matrix. Larger Majorana blocks require adding
    # their longer Jordan-Wigner product strings to the rho moment basis.
    block_size = 2

    Htfim = TFIM(L, 1.0, 1.0; periodic=periodic)
    rho_basis = tfim_rho_basis(Htfim, L; periodic=periodic)
    positivity_blocks = block_local_majorana(
        L,
        block_size;
        periodic=periodic,
    )

    println("rho operator count = ", length(rho_basis))
    println("Majorana block size = ", block_size)
    println("translated PSD blocks = ", length(positivity_blocks))
    println("operators per PSD block = ", length(positivity_blocks[1]))

    result = initial_block_majorana_bootstrap(
        Htfim,
        rho_basis,
        positivity_blocks;
        rank_tol=1e-9,
        tol_gap_rel=1e-8,
        tol_feas=1e-8,
        max_iter=2_000_000,
    )

    println("fixed moment count = ", length(result.fixed_moment_basis))
    println("lower bound = ", result.lower_bound)
    println("primal objective = ", result.primal_objective)
    println("minimum Majorana Gram eigenvalue = ", result.minimum_gram_eigenvalue)

    return result
end

main()
