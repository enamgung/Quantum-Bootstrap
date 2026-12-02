using LinearAlgebra
using Random
using JuMP
using MosekTools
import MathOptInterface as MOI

include(joinpath(@__DIR__, "..", "..", "OperatorAlgebra.jl"))

const SDP_OPTIMIZER = MosekTools.Optimizer

function sdp_solver_attributes(;
    tol_gap_abs::Float64=1e-10,
    tol_gap_rel::Float64=1e-10,
    tol_feas::Float64=1e-10,
    max_iter::Int=10_000,
)
    return Dict{String,Any}(
        "MSK_IPAR_INTPNT_MAX_ITERATIONS" => max_iter,
        "MSK_DPAR_INTPNT_CO_TOL_PFEAS" => tol_feas,
        "MSK_DPAR_INTPNT_CO_TOL_DFEAS" => tol_feas,
        "MSK_DPAR_INTPNT_CO_TOL_REL_GAP" => tol_gap_rel,
        "MSK_DPAR_INTPNT_CO_TOL_MU_RED" => min(tol_gap_abs, tol_gap_rel),
    )
end

function configure_sdp_solver!(
    model::Model;
    show_progress::Bool=false,
    sdp_silent::Bool=false,
    tol_gap_abs::Float64=1e-10,
    tol_gap_rel::Float64=1e-10,
    tol_feas::Float64=1e-10,
    max_iter::Int=10_000,
    solver_attributes::Union{Nothing,Dict{String,Any}}=nothing,
)
    if sdp_silent || !show_progress
        set_silent(model)
    end

    attrs = solver_attributes === nothing ?
        sdp_solver_attributes(
            tol_gap_abs=tol_gap_abs,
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


normalized_trace(op::Operator) = real(trace(op))

hermitian_part(op::Operator) = (op + H(op)) / 2
antihermitian_part_as_hermitian(op::Operator) = (op - H(op)) / (-2im)

function normalize_operator(A::O; tol::Float64=1e-10) where {O<:Operator}
    nrm = norm(A)
    if nrm < tol
        println("WARNING: requested normalization of a near-zero operator; norm=$nrm, tol=$tol. Returning it unchanged.")
        return A
    end
    return A / nrm
end

function linear_combination(coeffs::AbstractVector, ops::AbstractVector{O}) where {O<:Operator}
    if isempty(ops)
        println("WARNING: linear_combination received an empty operator list. Returning zero(O).")
        return zero(O)
    end

    nuse = min(length(coeffs), length(ops))
    if length(coeffs) != length(ops)
        println("WARNING: coefficient/operator length mismatch: $(length(coeffs)) versus $(length(ops)). Using the first $nuse entries.")
    end

    acc = zero(ops[1])
    @inbounds for i in 1:nuse
        !iszero(coeffs[i]) && (acc += coeffs[i] * ops[i])
    end
    return acc
end


# The first bootstrap is built from user-selected initial positivity operators.
# There is intentionally no Krylov/Lanczos bootstrap in this file. I and H are
# inserted automatically by sequential_mixed_product_bootstrap.

function orthonormalize_against(previous::AbstractVector{O}, candidates::AbstractVector{O}; tol::Float64=1e-8) where {O<:Operator}
    basis = O[previous...]
    added = O[]

    for A0 in candidates
        w = A0
        for _ in 1:2, q in basis
            w -= inner(q, w) * q
        end
        nrm = norm(w)
        if nrm >= tol
            q = w / nrm
            push!(basis, q)
            push!(added, q)
        end
    end

    return basis, added
end

function _can_reuse_product_cache(pos_basis::AbstractVector{O}, old_pos_basis::AbstractVector{O}; tol::Float64=1e-8) where {O<:Operator}
    length(old_pos_basis) <= length(pos_basis) || return false
    @inbounds for i in eachindex(old_pos_basis)
        norm(pos_basis[i] - old_pos_basis[i]) <= tol || return false
    end
    return true
end
function mixed_rho_candidates(
    pos_basis::AbstractVector{O},
    product_cache::AbstractMatrix{O};
    old_pos_dim::Int=0,
    tol::Float64=1e-10,
) where {O<:Operator}

    p = length(pos_basis)
    old_pos_dim = clamp(old_pos_dim, 0, p)
    candidates = O[]

    # When an old positivity prefix is available, only products involving at
    # least one newly added positivity operator can add a new rho direction.
    # Read those products from product_cache instead of multiplying operators
    # a second time.
    @inbounds for j in 1:p
        for k in max(j, old_pos_dim + 1):p
            Pjk = product_cache[j, k]

            HP = hermitian_part(Pjk)
            norm(HP) >= tol && push!(candidates, HP)

            if j != k
                AP = antihermitian_part_as_hermitian(Pjk)
                norm(AP) >= tol && push!(candidates, AP)
            end
        end
    end

    return candidates
end

function representation_residual(op::O, basis::AbstractVector{O}) where {O<:Operator}
    proj = zero(op)
    for q in basis
        proj += inner(q, op) * q
    end
    return norm(op - proj) / max(norm(op), eps(Float64))
end

function build_mixed_product_cache(
    pos_basis::AbstractVector{O};
    old_pos_basis::Union{Nothing,AbstractVector{O}}=nothing,
    old_product_cache::Union{Nothing,AbstractMatrix{O}}=nothing,
    tol::Float64=1e-8,
) where {O<:Operator}
    p = length(pos_basis)
    products = fill(zero(pos_basis[1]), p, p)

    can_reuse = old_pos_basis !== nothing &&
                old_product_cache !== nothing &&
                _can_reuse_product_cache(pos_basis, old_pos_basis; tol=tol)
    old_p = can_reuse ? length(old_pos_basis) : 0

    if can_reuse
        @inbounds for j in 1:old_p, k in 1:old_p
            products[j, k] = old_product_cache[j, k]
        end
    end

    adj_pos = O[H(B) for B in pos_basis]
    @inbounds for j in 1:p
        Bjdag = adj_pos[j]
        for k in j:p
            can_reuse && j <= old_p && k <= old_p && continue
            Pjk = Bjdag * pos_basis[k]
            products[j, k] = Pjk
            products[k, j] = j == k ? Pjk : H(Pjk)
        end
    end

    return products
end

function build_exact_mixed_ope(
    rho_basis::AbstractVector{O},
    pos_basis::AbstractVector{O},
    product_cache::AbstractMatrix{O};
    previous_space=nothing,
    tol::Float64=1e-8,
) where {O<:Operator}
    p = length(pos_basis)
    m = length(rho_basis)
    ope = zeros(ComplexF64, p, p, m)

    old_p = 0
    old_m = 0
    reused_old_ope = false

    if previous_space !== nothing
        old_p_candidate = length(previous_space.pos_basis)
        old_m_candidate = length(previous_space.rho_basis)

        pos_prefix_matches = old_p_candidate <= p &&
            _can_reuse_product_cache(pos_basis, previous_space.pos_basis; tol=tol)
        rho_prefix_matches = old_m_candidate <= m
        if rho_prefix_matches
            @inbounds for mu in 1:old_m_candidate
                if norm(rho_basis[mu] - previous_space.rho_basis[mu]) > tol
                    rho_prefix_matches = false
                    break
                end
            end
        end

        old_shape_matches = size(previous_space.ope, 1) == old_p_candidate &&
                            size(previous_space.ope, 2) == old_p_candidate &&
                            size(previous_space.ope, 3) == old_m_candidate

        if pos_prefix_matches && rho_prefix_matches && old_shape_matches
            old_p = old_p_candidate
            old_m = old_m_candidate
            ope[1:old_p, 1:old_p, 1:old_m] .= previous_space.ope
            reused_old_ope = true
        end
    end

    if reused_old_ope
        # The old positivity block against the old rho basis is copied exactly.
        # Only its coefficients along newly appended rho directions are new.
        @inbounds for j in 1:old_p
            for k in j:old_p
                Pjk = product_cache[j, k]
                for mu in (old_m + 1):m
                    val = inner(rho_basis[mu], Pjk)
                    if j == k
                        ope[j, k, mu] = real(val) + 0im
                    else
                        ope[j, k, mu] = val
                        ope[k, j, mu] = conj(val)
                    end
                end
            end
        end

        # Compute all rho coefficients only for rows/columns involving at least
        # one newly added positivity operator.
        @inbounds for j in 1:p
            for k in max(j, old_p + 1):p
                Pjk = product_cache[j, k]
                for mu in 1:m
                    val = inner(rho_basis[mu], Pjk)
                    if j == k
                        ope[j, k, mu] = real(val) + 0im
                    else
                        ope[j, k, mu] = val
                        ope[k, j, mu] = conj(val)
                    end
                end
            end
        end
    else
        # Full construction is needed only for the initial solve or when the
        # previous positivity/rho bases are not exact prefixes of the new ones.
        @inbounds for j in 1:p
            for k in j:p
                Pjk = product_cache[j, k]
                for mu in 1:m
                    val = inner(rho_basis[mu], Pjk)
                    if j == k
                        ope[j, k, mu] = real(val) + 0im
                    else
                        ope[j, k, mu] = val
                        ope[k, j, mu] = conj(val)
                    end
                end
            end
        end
    end

    return ope, (
        reused=reused_old_ope,
        old_pos_dim=old_p,
        old_rho_dim=old_m,
        new_pos_dim=p - old_p,
        new_rho_dim=m - old_m,
    )
end

struct MixedProductBootstrapSpace{O<:Operator}
    base_pos_dim::Int
    base_moment_dim::Int
    base_basis::Vector{O}
    pos_basis::Vector{O}
    rho_basis::Vector{O}
    product_cache::Matrix{O}
    ope::Array{ComplexF64,3}
    nbase_pos::Int
    nrho_from_candidates::Int
end

function build_mixed_product_space(
    Hop::O,
    initial_basis::AbstractVector{O},
    extra_ops::AbstractVector{O};
    initial_rho_operators::AbstractVector{O}=O[],
    tol::Float64=1e-8,
    show_progress::Bool=false,
    previous_space::Union{Nothing,MixedProductBootstrapSpace{O}}=nothing,
    commutator_basis_tol::Float64=tol,
    stationarity_test_ops=nothing,
    impose_stationarity::Bool=true,
    linear_constraints::AbstractVector{O}=O[],
) where {O<:Operator}

    initial_pos_basis = O[initial_basis...]
    if isempty(initial_pos_basis)
        println("WARNING: initial positivity basis was empty. Using I and H.")
        _, initial_pos_basis = orthonormalize_against(
            O[],
            O[unit(Hop), hermitian_part(Hop)];
            tol=tol,
        )
    end

    # Preserve the previous positivity basis as an exact prefix whenever the
    # initial operators and all previously accepted cuts are unchanged. Only
    # newly appended cuts are orthogonalized in that case.
    reused_pos_prefix = false
    old_extra_count = 0

    if previous_space !== nothing
        same_initial = length(previous_space.base_basis) == length(initial_pos_basis)
        if same_initial
            @inbounds for i in eachindex(initial_pos_basis)
                if norm(previous_space.base_basis[i] - initial_pos_basis[i]) > tol
                    same_initial = false
                    break
                end
            end
        end

        old_extra_count = length(previous_space.pos_basis) - length(initial_pos_basis)
        same_old_cuts = same_initial &&
                        0 <= old_extra_count <= length(extra_ops)
        if same_old_cuts
            @inbounds for a in 1:old_extra_count
                old_index = length(initial_pos_basis) + a
                if norm(previous_space.pos_basis[old_index] - extra_ops[a]) > tol
                    same_old_cuts = false
                    break
                end
            end
        end

        if same_old_cuts
            new_extra_ops = O[extra_ops[a] for a in (old_extra_count + 1):length(extra_ops)]
            pos_basis, added_pos = orthonormalize_against(
                previous_space.pos_basis,
                new_extra_ops;
                tol=tol,
            )
            reused_pos_prefix = true
        else
            pos_basis, added_pos = orthonormalize_against(
                initial_pos_basis,
                extra_ops;
                tol=tol,
            )
        end
    else
        pos_basis, added_pos = orthonormalize_against(
            initial_pos_basis,
            extra_ops;
            tol=tol,
        )
    end

    product_cache = build_mixed_product_cache(pos_basis;
        old_pos_basis=reused_pos_prefix ? previous_space.pos_basis : nothing,
        old_product_cache=reused_pos_prefix ? previous_space.product_cache : nothing,
        tol=tol,
    )

    # Reuse the complete previous rho basis as an exact prefix. It already spans
    # all old products, stationarity operators, and external constraints. Only
    # products involving at least one new positivity operator are candidates for
    # new moment directions.
    old_pos_dim = reused_pos_prefix ? length(previous_space.pos_basis) : 0
    if reused_pos_prefix
        seeded_rho_basis = O[previous_space.rho_basis...]
    else
        raw_rho_seed = isempty(initial_rho_operators) ?
            O[unit(Hop), hermitian_part(Hop)] :
            O[initial_rho_operators...]
        _, seeded_rho_basis = orthonormalize_against(
            O[],
            raw_rho_seed;
            tol=tol,
        )
    end

    rho_candidates = mixed_rho_candidates(
        pos_basis,
        product_cache;
        old_pos_dim=old_pos_dim,
        tol=tol,
    )
    product_rho_basis, added_product_rho = orthonormalize_against(
        seeded_rho_basis,
        rho_candidates;
        tol=tol,
    )

    # Weak stationarity is imposed exactly in the final moment basis through
    #     L(-i[O_a,H]) = 0.
    # By default O_a runs over every current positivity operator, including the
    # initial operators and every sequential A_bad cut.
    raw_tests = impose_stationarity ? O[pos_basis...] : O[]
    if impose_stationarity && stationarity_test_ops !== nothing
        append!(raw_tests, stationarity_test_ops)
    end
    tests = O[]
    for Otest in raw_tests
        Oherm = hermitian_part(Otest)
        Oanti = antihermitian_part_as_hermitian(Otest)
        norm(Oherm) > commutator_basis_tol && push!(tests, Oherm)
        norm(Oanti) > commutator_basis_tol && push!(tests, Oanti)
    end

    stationarity_ops = O[]
    for Otest in tests
        D = rho_commutator_as_hermitian(Otest, Hop)
        norm(D) > commutator_basis_tol && push!(stationarity_ops, D)
    end

    # Every supplied C is inserted into the moment basis before imposing
    # Tr(C rho)=0. This includes symmetry-sector projectors/constraints.
    exact_linear_ops = O[]
    for C0 in linear_constraints
        C = hermitian_part(C0)
        norm(C) > commutator_basis_tol && push!(exact_linear_ops, C)
    end

    exact_constraint_candidates = O[stationarity_ops...]
    append!(exact_constraint_candidates, exact_linear_ops)
    rho_basis, added_exact_rho = orthonormalize_against(
        product_rho_basis,
        exact_constraint_candidates;
        tol=tol,
    )

    ope, ope_reuse = build_exact_mixed_ope(
        rho_basis,
        pos_basis,
        product_cache;
        previous_space=reused_pos_prefix ? previous_space : nothing,
        tol=tol,
    )

    base_moment_dim = previous_space === nothing ? length(rho_basis) : previous_space.base_moment_dim

    if show_progress
        println("exact-product bootstrap space:")
        println("    initial positivity size       = ", length(initial_pos_basis))
        println("    added independent A size      = ", length(added_pos))
        println("    total positivity B size       = ", length(pos_basis))
        println("    reused old positivity prefix  = ", reused_pos_prefix)
        println("    reused old product cache      = ", reused_pos_prefix)
        println("    reused old OPE block          = ", ope_reuse.reused)
        println("    copied OPE prefix dimensions  = ", (ope_reuse.old_pos_dim, ope_reuse.old_pos_dim, ope_reuse.old_rho_dim))
        println("    newly added positivity size   = ", ope_reuse.new_pos_dim)
        println("    newly added rho size          = ", ope_reuse.new_rho_dim)
        println("    new product rho candidates    = ", length(rho_candidates))
        println("    added product rho size        = ", length(added_product_rho))
        println("    stationarity imposed          = ", impose_stationarity)
        println("    stationarity test components  = ", length(tests))
        println("    nonzero -i[O,H] operators     = ", length(stationarity_ops))
        println("    exact external operators      = ", length(exact_linear_ops))
        println("    added exact-constraint rho size= ", length(added_exact_rho))
        println("    total rho basis size          = ", length(rho_basis))
        println("    OPE shape                     = ", size(ope))
        println("    I representation residual     = ", representation_residual(unit(Hop), rho_basis))
        println("    H representation residual     = ", representation_residual(Hop, rho_basis))
    end

    return MixedProductBootstrapSpace{O}(
        length(initial_pos_basis),
        base_moment_dim,
        initial_pos_basis,
        pos_basis,
        rho_basis,
        product_cache,
        ope,
        length(initial_pos_basis),
        length(rho_candidates),
    )
end

function reconstruct(space::MixedProductBootstrapSpace{O}, coeffs::AbstractVector) where {O<:Operator}
    if length(coeffs) != length(space.rho_basis)
        println("WARNING: reconstruction coefficient length $(length(coeffs)) does not match rho basis length $(length(space.rho_basis)).")
    end
    return linear_combination(coeffs, space.rho_basis)
end

function rho_commutator_as_hermitian(Otest::O, Hop::O) where {O<:Operator}
    # For Hermitian Otest and Hop, -i[Otest,Hop] is Hermitian and
    # <[H,Otest]> = 0 is equivalent to <-i[Otest,H]> = 0.
    return hermitian_part((-im) * commutate(Otest, Hop))
end

"""
    exact_zero_expectation_constraint_data(rho_basis, constraint_ops; ...)

Construct exact homogeneous moment equalities

    A * y = 0,

where `y[mu] = L(Q_mu)` and every Hermitian constraint operator satisfies

    C_a = sum_mu A[a,mu] Q_mu

inside the final moment basis. Numerical anomalies are printed and the run
continues, so the returned diagnostics must be checked before calling a result
certified.
"""
function exact_zero_expectation_constraint_data(
    rho_basis::AbstractVector{O},
    constraint_ops::AbstractVector{O};
    zero_tol::Float64=1e-12,
    representation_tol::Float64=1e-8,
    basis_orthogonality_tol::Float64=1e-8,
    imag_tol::Float64=1e-10,
) where {O<:Operator}
    if isempty(rho_basis)
        println("WARNING: exact_zero_expectation_constraint_data received an empty rho basis. No equality rows will be imposed.")
        return (
            matrix=zeros(Float64, 0, 0),
            residual_operator_bounds=Float64[],
            residual_norms=Float64[],
            residual_relative_norms=Float64[],
            constraint_norms=Float64[],
            max_imag_overlaps=Float64[],
            kept_indices=Int[],
            skipped_zero_indices=collect(eachindex(constraint_ops)),
            constraint_ops=O[],
            represented_parts=O[],
            residual_ops=O[],
            gram=zeros(Float64, 0, 0),
            gram_max_error=Inf,
            gram_max_imag=Inf,
            gram_min_eig=-Inf,
        )
    end

    m = length(rho_basis)

    # The interpretation y_mu = L(Q_mu) is cleanest for an orthonormal
    # Hermitian moment basis. Unexpected Gram data is reported but does not stop
    # the run.
    gram = zeros(Float64, m, m)
    gram_max_imag = 0.0
    @inbounds for mu in 1:m
        diagval = inner(rho_basis[mu], rho_basis[mu])
        gram[mu, mu] = real(diagval)
        gram_max_imag = max(gram_max_imag, abs(imag(diagval)))
        for nu in (mu + 1):m
            val = inner(rho_basis[mu], rho_basis[nu])
            gram[mu, nu] = real(val)
            gram[nu, mu] = real(val)
            gram_max_imag = max(gram_max_imag, abs(imag(val)))
        end
    end

    identity_gram = Matrix{Float64}(I, m, m)
    gram_max_error = maximum(abs.(gram .- identity_gram))
    gram_min_eig = eigmin(Symmetric(0.5 .* (gram + transpose(gram))))

    if gram_max_error > basis_orthogonality_tol ||
       gram_max_imag > basis_orthogonality_tol ||
       gram_min_eig <= 0.0
        println(
            "WARNING: rho basis is not orthonormal enough for an exact moment SDP: " *
            "max |Re(G)-I|=$gram_max_error, max |Im(G)|=$gram_max_imag, " *
            "min eig(Re(G))=$gram_min_eig, tolerance=$basis_orthogonality_tol. Continuing."
        )
    end

    rows = Vector{Vector{Float64}}()
    residual_operator_bounds = Float64[]
    residual_norms = Float64[]
    residual_relative_norms = Float64[]
    constraint_norms = Float64[]
    max_imag_overlaps = Float64[]
    kept_indices = Int[]
    skipped_zero_indices = Int[]
    represented_parts = O[]
    residual_ops = O[]
    kept_constraint_ops = O[]

    for (a, C0) in enumerate(constraint_ops)
        C = hermitian_part(C0)
        Cnorm = norm(C)

        if Cnorm <= zero_tol
            push!(skipped_zero_indices, a)
            continue
        end

        rhs = zeros(Float64, m)
        max_imag = 0.0
        @inbounds for mu in 1:m
            val = inner(rho_basis[mu], C)
            rhs[mu] = real(val)
            max_imag = max(max_imag, abs(imag(val)))
        end

        if max_imag > imag_tol
            println(
                "WARNING: exact zero-expectation row $a has imaginary coefficients of size " *
                "$max_imag > imag_tol=$imag_tol. Using their real parts and continuing."
            )
        end

        # Solve in the actual Gram metric. Fall back to a pseudoinverse if the
        # Gram solve is numerically singular.
        coeffs = try
            gram \ rhs
        catch err
            println("WARNING: Gram solve failed for exact row $a: ", err, ". Using pinv(gram) * rhs.")
            pinv(gram) * rhs
        end
        represented = linear_combination(coeffs, rho_basis)
        residual = hermitian_part(C - represented)
        residual_norm = norm(residual)
        residual_relative = residual_norm / max(Cnorm, eps(Float64))
        residual_operator_bound = sum(abs, values(residual.terms); init=0.0)

        if residual_operator_bound > representation_tol
            println(
                "WARNING: exact zero-expectation operator $a is not fully contained in the final " *
                "rho basis: omitted operator bound=$residual_operator_bound, " *
                "relative residual=$residual_relative, tolerance=$representation_tol. " *
                "The projected equality will still be imposed."
            )
        end

        push!(rows, coeffs)
        push!(residual_operator_bounds, residual_operator_bound)
        push!(residual_norms, residual_norm)
        push!(residual_relative_norms, residual_relative)
        push!(constraint_norms, Cnorm)
        push!(max_imag_overlaps, max_imag)
        push!(kept_indices, a)
        push!(represented_parts, represented)
        push!(residual_ops, residual)
        push!(kept_constraint_ops, C)
    end

    A = zeros(Float64, length(rows), m)
    @inbounds for a in eachindex(rows)
        A[a, :] .= rows[a]
    end

    return (
        matrix=A,
        residual_operator_bounds=residual_operator_bounds,
        residual_norms=residual_norms,
        residual_relative_norms=residual_relative_norms,
        constraint_norms=constraint_norms,
        max_imag_overlaps=max_imag_overlaps,
        kept_indices=kept_indices,
        skipped_zero_indices=skipped_zero_indices,
        constraint_ops=kept_constraint_ops,
        represented_parts=represented_parts,
        residual_ops=residual_ops,
        gram=gram,
        gram_max_error=gram_max_error,
        gram_max_imag=gram_max_imag,
        gram_min_eig=gram_min_eig,
    )
end

"""
    certify_mixed_product_closure(Hop, space; tolerance)

Check the algebraic identities used to build the PSD Gram matrix:

    B_i^dagger B_j = sum_mu ope[i,j,mu] Q_mu.

If this closure fails, the exact ground-state moment vector is not guaranteed to
produce the matrix assembled by the SDP. The failure is reported, but the run
continues as requested.
"""
function certify_mixed_product_closure(
    Hop::O,
    space::MixedProductBootstrapSpace{O};
    tolerance::Float64=1e-8,
) where {O<:Operator}
    p = length(space.pos_basis)
    m = length(space.rho_basis)

    max_absolute_residual = 0.0
    max_relative_residual = 0.0
    max_operator_bound = 0.0
    worst_pair = (0, 0)

    @inbounds for i in 1:p
        for j in 1:p
            # Reuse the exact cached product instead of multiplying B_i^dagger
            # B_j again during certification.
            product = space.product_cache[i, j]
            coeffs = ComplexF64[space.ope[i, j, mu] for mu in 1:m]
            represented = linear_combination(coeffs, space.rho_basis)
            residual = product - represented

            abs_residual = norm(residual)
            rel_residual = abs_residual / max(norm(product), eps(Float64))
            operator_bound = sum(abs, values(residual.terms); init=0.0)

            if rel_residual > max_relative_residual
                max_relative_residual = rel_residual
                worst_pair = (i, j)
            end
            max_absolute_residual = max(max_absolute_residual, abs_residual)
            max_operator_bound = max(max_operator_bound, operator_bound)
        end
    end

    # The trace and objective rows are also moment expansions.  Verify the
    # exact coefficient formulas used by the SDP, not merely product closure.
    Iop = unit(Hop)
    icoeffs = ComplexF64[trace(Q) for Q in space.rho_basis]
    hcoeffs = ComplexF64[inner(Q, Hop) for Q in space.rho_basis]

    Iresidual = Iop - linear_combination(icoeffs, space.rho_basis)
    Hresidual = Hop - linear_combination(hcoeffs, space.rho_basis)

    identity_operator_bound = sum(abs, values(Iresidual.terms); init=0.0)
    hamiltonian_operator_bound = sum(abs, values(Hresidual.terms); init=0.0)
    identity_relative_residual = norm(Iresidual) / max(norm(Iop), eps(Float64))
    hamiltonian_relative_residual = norm(Hresidual) / max(norm(Hop), eps(Float64))

    certified = max(
        max_operator_bound,
        identity_operator_bound,
        hamiltonian_operator_bound,
    ) <= tolerance

    return (
        certified=certified,
        tolerance=tolerance,
        max_absolute_residual=max_absolute_residual,
        max_relative_residual=max_relative_residual,
        max_operator_bound=max_operator_bound,
        worst_pair=worst_pair,
        identity_operator_bound=identity_operator_bound,
        hamiltonian_operator_bound=hamiltonian_operator_bound,
        identity_relative_residual=identity_relative_residual,
        hamiltonian_relative_residual=hamiltonian_relative_residual,
    )
end

function _realified_psd_mats(ope::Array{ComplexF64,3})
    m = size(ope, 3)
    mats = Vector{Matrix{Float64}}(undef, m)
    for μ in 1:m
        F = ope[:, :, μ]
        R = [real.(F) -imag.(F); imag.(F) real.(F)]
        mats[μ] = Matrix(Symmetric(0.5 .* (R + transpose(R))))
    end
    return mats
end


_is_primal_point_status(status) =
    status == MOI.FEASIBLE_POINT || status == MOI.NEARLY_FEASIBLE_POINT

_is_primal_certificate_status(status) =
    status == MOI.INFEASIBILITY_CERTIFICATE ||
    status == MOI.NEARLY_INFEASIBILITY_CERTIFICATE

"""
    certify_initial_sdp_unboundedness(Hop, space; ...)

Certify unboundedness of the INITIAL SDP only.

The initial SDP is

    minimize     e' y
    subject to   M(y) = sum_mu F_mu y_mu >= 0,
                 t' y = 1,
                 S y = 0,
                 A y = 0.

This routine first checks that the affine slice is nonempty (phase-I
feasibility). It then searches for the strongest possible escape direction,
an exactly PSD-invisible null direction d satisfying

    sum_mu F_mu d_mu = 0,
    t' d = 0,
    S d = 0,
    A d = 0,
    e' d = -1.

If such d exists and y0 is feasible, then

    y(lambda) = y0 + lambda d

has exactly the same moment matrix, normalization, stationarity, and external
linear constraints for every lambda >= 0, while

    e' y(lambda) = e' y0 - lambda -> -Inf.

That is an explicit algebraic certificate of an unbounded objective. No
sequential cuts, candidate X-SDP, or post-initial machinery is used here.

If the exact-null test fails, an optional second SDP searches for the more
general recession certificate M(d) >= 0 with the same homogeneous equalities
and e'd = -1.
"""
function certify_initial_sdp_unboundedness(
    Hop::O,
    space::MixedProductBootstrapSpace{O};
    commutator_basis_tol::Float64=1e-12,
    stationarity_test_ops=nothing,
    impose_stationarity::Bool=true,
    moment_basis_orthogonality_tol::Float64=1e-8,
    exact_constraint_tol::Float64=1e-12,
    linear_constraints::AbstractVector{O}=O[],
    linear_constraint_imag_tol::Float64=1e-10,
    null_svd_tol::Float64=1e-10,
    certificate_tol::Float64=1e-7,
    run_general_recession_test::Bool=true,
    optimizer=SDP_OPTIMIZER,
    solver_attributes::Union{Nothing,Dict{String,Any}}=nothing,
    tol_gap_abs::Float64=1e-10,
    tol_gap_rel::Float64=1e-10,
    tol_feas::Float64=1e-10,
    max_iter::Int=200_000,
    show_progress::Bool=true,
    sdp_silent::Bool=true,
) where {O<:Operator}

    m = length(space.rho_basis)
    preal = 2 * length(space.pos_basis)

    F = _realified_psd_mats(space.ope)
    tr_vec = Float64[normalized_trace(Q) for Q in space.rho_basis]
    e_vec = Float64[real(inner(Q, Hop)) for Q in space.rho_basis]

    # ------------------------------------------------------------
    # Rebuild exactly the SAME homogeneous equality rows used by
    # solve_mixed_product_sdp for the initial SDP.
    # ------------------------------------------------------------
    raw_tests = impose_stationarity ? O[space.pos_basis...] : O[]
    if impose_stationarity && stationarity_test_ops !== nothing
        append!(raw_tests, stationarity_test_ops)
    end

    tests = O[]
    for Otest in raw_tests
        Oherm = hermitian_part(Otest)
        Oanti = antihermitian_part_as_hermitian(Otest)
        norm(Oherm) > commutator_basis_tol && push!(tests, Oherm)
        norm(Oanti) > commutator_basis_tol && push!(tests, Oanti)
    end

    stationarity_ops = O[]
    for Otest in tests
        D = rho_commutator_as_hermitian(Otest, Hop)
        norm(D) > commutator_basis_tol && push!(stationarity_ops, D)
    end

    stat_data = exact_zero_expectation_constraint_data(
        space.rho_basis,
        stationarity_ops;
        zero_tol=commutator_basis_tol,
        representation_tol=exact_constraint_tol,
        basis_orthogonality_tol=moment_basis_orthogonality_tol,
        imag_tol=linear_constraint_imag_tol,
    )
    S = stat_data.matrix

    exact_linear_ops = O[]
    for C0 in linear_constraints
        C = hermitian_part(C0)
        norm(C) > commutator_basis_tol && push!(exact_linear_ops, C)
    end

    linear_data = exact_zero_expectation_constraint_data(
        space.rho_basis,
        exact_linear_ops;
        zero_tol=commutator_basis_tol,
        representation_tol=exact_constraint_tol,
        basis_orthogonality_tol=moment_basis_orthogonality_tol,
        imag_tol=linear_constraint_imag_tol,
    )
    Alinear = linear_data.matrix

    nstat = size(S, 1)
    nlinear = size(Alinear, 1)

    # ------------------------------------------------------------
    # Phase I: prove the INITIAL affine slice actually contains a
    # feasible point y0. This is needed for a complete unboundedness
    # certificate, not merely a homogeneous escape direction.
    # ------------------------------------------------------------
    phase1_model = Model(optimizer)
    configure_sdp_solver!(
        phase1_model;
        show_progress=false,
        sdp_silent=true,
        tol_gap_abs=tol_gap_abs,
        tol_gap_rel=tol_gap_rel,
        tol_feas=tol_feas,
        max_iter=max_iter,
        solver_attributes=solver_attributes,
    )

    @variable(phase1_model, y0[1:m])
    @expression(phase1_model, M0[row=1:preal, col=1:preal],
        sum(F[mu][row, col] * y0[mu] for mu in 1:m)
    )
    @constraint(phase1_model, M0 in PSDCone())
    @constraint(phase1_model,
        sum(tr_vec[mu] * y0[mu] for mu in 1:m) == 1.0
    )
    if nstat > 0
        @constraint(phase1_model, [a=1:nstat],
            sum(S[a, mu] * y0[mu] for mu in 1:m) == 0.0
        )
    end
    if nlinear > 0
        @constraint(phase1_model, [a=1:nlinear],
            sum(Alinear[a, mu] * y0[mu] for mu in 1:m) == 0.0
        )
    end
    @objective(phase1_model, Min, 0.0)

    phase1_exception = nothing
    try
        optimize!(phase1_model)
    catch err
        phase1_exception = err
        println("WARNING: initial-SDP phase-I feasibility solve threw an exception: ", err)
    end

    phase1_status = phase1_exception === nothing ? termination_status(phase1_model) : MOI.OTHER_ERROR
    phase1_pstat = phase1_exception === nothing ? primal_status(phase1_model) : MOI.NO_SOLUTION
    phase1_feasible = phase1_exception === nothing &&
                      _is_primal_point_status(phase1_pstat) &&
                      has_values(phase1_model)

    y0_value = phase1_feasible ? Float64.(value.(y0)) : Float64[]
    phase1_trace_residual = phase1_feasible ? abs(dot(tr_vec, y0_value) - 1.0) : Inf
    phase1_stationarity_residual = phase1_feasible && nstat > 0 ?
        LinearAlgebra.norm(S * y0_value) : (phase1_feasible ? 0.0 : Inf)
    phase1_linear_residual = phase1_feasible && nlinear > 0 ?
        LinearAlgebra.norm(Alinear * y0_value) : (phase1_feasible ? 0.0 : Inf)
    phase1_min_eig = if phase1_feasible
        M0_value = zeros(Float64, preal, preal)
        @inbounds for mu in 1:m
            M0_value .+= y0_value[mu] .* F[mu]
        end
        eigmin(Symmetric(0.5 .* (M0_value + transpose(M0_value))))
    else
        -Inf
    end

    phase1_numerically_feasible = phase1_feasible &&
        phase1_trace_residual <= certificate_tol &&
        phase1_stationarity_residual <= certificate_tol &&
        phase1_linear_residual <= certificate_tol &&
        phase1_min_eig >= -certificate_tol

    # ------------------------------------------------------------
    # Exact null-escape test.
    # Stack all independent entries of M(d)=0 together with every
    # homogeneous equality. Then inspect the nullspace by SVD.
    # ------------------------------------------------------------
    ntri = preal * (preal + 1) ÷ 2
    Mmap = zeros(Float64, ntri, m)
    row = 0
    @inbounds for i in 1:preal
        for j in i:preal
            row += 1
            for mu in 1:m
                Mmap[row, mu] = F[mu][i, j]
            end
        end
    end

    Kblocks = Matrix{Float64}[Mmap, reshape(tr_vec, 1, m)]
    nstat > 0 && push!(Kblocks, S)
    nlinear > 0 && push!(Kblocks, Alinear)
    K = vcat(Kblocks...)

    Ksvd = svd(K; full=true)
    sigma = Ksvd.S
    sigma_scale = isempty(sigma) ? 1.0 : max(maximum(sigma), 1.0)
    numerical_rank = count(s -> s > null_svd_tol * sigma_scale, sigma)
    V = Matrix(adjoint(Ksvd.Vt))
    nullity = max(m - numerical_rank, 0)
    N = nullity > 0 ? V[:, numerical_rank + 1:m] : zeros(Float64, m, 0)

    objective_projection = nullity > 0 ? N * (transpose(N) * e_vec) : zeros(Float64, m)
    objective_projection_norm = LinearAlgebra.norm(objective_projection)
    objective_scale = max(LinearAlgebra.norm(e_vec), 1.0)
    exact_null_candidate = objective_projection_norm > null_svd_tol * objective_scale

    d_null = Float64[]
    null_objective = Inf
    null_trace = Inf
    null_stationarity = Inf
    null_linear = Inf
    null_matrix_norm = Inf
    null_min_eig = -Inf
    null_direction_norm = Inf

    if exact_null_candidate
        denom = dot(e_vec, objective_projection)
        if abs(denom) > eps(Float64)
            # Minimum-Euclidean-norm vector inside Null(K) with e'd = -1.
            d_null = Float64.(-objective_projection ./ denom)

            Mdir = zeros(Float64, preal, preal)
            @inbounds for mu in 1:m
                Mdir .+= d_null[mu] .* F[mu]
            end
            Mdir = 0.5 .* (Mdir + transpose(Mdir))

            null_objective = dot(e_vec, d_null)
            null_trace = dot(tr_vec, d_null)
            null_stationarity = nstat == 0 ? 0.0 : LinearAlgebra.norm(S * d_null)
            null_linear = nlinear == 0 ? 0.0 : LinearAlgebra.norm(Alinear * d_null)
            null_matrix_norm = LinearAlgebra.norm(Mdir)
            null_min_eig = eigmin(Symmetric(Mdir))
            null_direction_norm = LinearAlgebra.norm(d_null)
        end
    end

    exact_null_certified = phase1_numerically_feasible &&
        !isempty(d_null) &&
        abs(null_objective + 1.0) <= certificate_tol &&
        abs(null_trace) <= certificate_tol &&
        null_stationarity <= certificate_tol &&
        null_linear <= certificate_tol &&
        null_matrix_norm <= certificate_tol

    # ------------------------------------------------------------
    # Optional general recession test:
    #       M(d) >= 0, t'd=0, Sd=0, Ad=0, e'd=-1.
    # This is weaker structurally than M(d)=0, but still gives a
    # rigorous linear-ray certificate if the exact-null test fails.
    # ------------------------------------------------------------
    recession_model = nothing
    recession_status = MOI.OPTIMIZE_NOT_CALLED
    recession_pstat = MOI.NO_SOLUTION
    d_recession = Float64[]
    recession_objective = Inf
    recession_trace = Inf
    recession_stationarity = Inf
    recession_linear = Inf
    recession_min_eig = -Inf
    recession_certified = false

    if run_general_recession_test && !exact_null_certified
        recession_model = Model(optimizer)
        configure_sdp_solver!(
            recession_model;
            show_progress=false,
            sdp_silent=true,
            tol_gap_abs=tol_gap_abs,
            tol_gap_rel=tol_gap_rel,
            tol_feas=tol_feas,
            max_iter=max_iter,
            solver_attributes=solver_attributes,
        )

        @variable(recession_model, d[1:m])
        @expression(recession_model, Md[row=1:preal, col=1:preal],
            sum(F[mu][row, col] * d[mu] for mu in 1:m)
        )
        @constraint(recession_model, Md in PSDCone())
        @constraint(recession_model,
            sum(tr_vec[mu] * d[mu] for mu in 1:m) == 0.0
        )
        if nstat > 0
            @constraint(recession_model, [a=1:nstat],
                sum(S[a, mu] * d[mu] for mu in 1:m) == 0.0
            )
        end
        if nlinear > 0
            @constraint(recession_model, [a=1:nlinear],
                sum(Alinear[a, mu] * d[mu] for mu in 1:m) == 0.0
            )
        end
        @constraint(recession_model,
            sum(e_vec[mu] * d[mu] for mu in 1:m) == -1.0
        )
        @objective(recession_model, Min, 0.0)

        recession_exception = nothing
        try
            optimize!(recession_model)
        catch err
            recession_exception = err
            println("WARNING: initial-SDP recession test threw an exception: ", err)
        end

        if recession_exception === nothing
            recession_status = termination_status(recession_model)
            recession_pstat = primal_status(recession_model)
        else
            recession_status = MOI.OTHER_ERROR
            recession_pstat = MOI.NO_SOLUTION
        end

        recession_feasible = recession_exception === nothing &&
                             _is_primal_point_status(recession_pstat) &&
                             has_values(recession_model)

        if recession_feasible
            d_recession = Float64.(value.(d))
            Md_value = zeros(Float64, preal, preal)
            @inbounds for mu in 1:m
                Md_value .+= d_recession[mu] .* F[mu]
            end
            Md_value = 0.5 .* (Md_value + transpose(Md_value))

            recession_objective = dot(e_vec, d_recession)
            recession_trace = dot(tr_vec, d_recession)
            recession_stationarity = nstat == 0 ? 0.0 : LinearAlgebra.norm(S * d_recession)
            recession_linear = nlinear == 0 ? 0.0 : LinearAlgebra.norm(Alinear * d_recession)
            recession_min_eig = eigmin(Symmetric(Md_value))

            recession_certified = phase1_numerically_feasible &&
                abs(recession_objective + 1.0) <= certificate_tol &&
                abs(recession_trace) <= certificate_tol &&
                recession_stationarity <= certificate_tol &&
                recession_linear <= certificate_tol &&
                recession_min_eig >= -certificate_tol
        end
    end

    certified_unbounded = exact_null_certified || recession_certified

    # ------------------------------------------------------------
    # Structural diagnostics: no raw operators are printed.
    # ------------------------------------------------------------
    I_span_residual = representation_residual(unit(Hop), space.pos_basis)
    H_span_residual = representation_residual(Hop, space.pos_basis)
    objective_support = findall(mu -> abs(e_vec[mu]) > 100 * eps(Float64) * objective_scale, 1:m)

    d_report = exact_null_certified ? d_null : (recession_certified ? d_recession : Float64[])
    top_direction_indices = if isempty(d_report)
        Int[]
    else
        k = min(12, m)
        sortperm(abs.(d_report); rev=true)[1:k]
    end

    if show_progress
        println("================ INITIAL SDP UNBOUNDEDNESS TEST ================")
        println("This test uses ONLY the initial positivity/moment SDP.")
        println("    moment dimension m              = ", m)
        println("    positivity dimension p          = ", length(space.pos_basis))
        println("    stationarity rows                = ", nstat)
        println("    external equality rows           = ", nlinear)
        println("    objective-support indices        = ", objective_support)
        println("    I positivity-span residual       = ", I_span_residual)
        println("    H positivity-span residual       = ", H_span_residual)
        println("phase-I feasibility:")
        println("    termination_status               = ", phase1_status)
        println("    primal_status                    = ", phase1_pstat)
        println("    numerically feasible             = ", phase1_numerically_feasible)
        println("    |t'y0 - 1|                       = ", phase1_trace_residual)
        println("    min eig M(y0)                    = ", phase1_min_eig)
        println("    ||S y0||_2                       = ", phase1_stationarity_residual)
        println("    ||A y0||_2                       = ", phase1_linear_residual)
        println("exact PSD-invisible null test:")
        println("    stacked constraint-map rank      = ", numerical_rank, " / ", m)
        println("    nullity                          = ", nullity)
        println("    ||Proj_Null(K)(e)||_2            = ", objective_projection_norm)
        println("    exact-null certificate found     = ", exact_null_certified)
        if !isempty(d_null)
            println("    e'd                              = ", null_objective)
            println("    t'd                              = ", null_trace)
            println("    ||S d||_2                        = ", null_stationarity)
            println("    ||A d||_2                        = ", null_linear)
            println("    ||M(d)||_F                       = ", null_matrix_norm)
            println("    min eig M(d)                     = ", null_min_eig)
            println("    ||d||_2                          = ", null_direction_norm)
        end
        if run_general_recession_test && !exact_null_certified
            println("general recession-ray test:")
            println("    termination_status               = ", recession_status)
            println("    primal_status                    = ", recession_pstat)
            println("    recession certificate found      = ", recession_certified)
            if !isempty(d_recession)
                println("    e'd                              = ", recession_objective)
                println("    t'd                              = ", recession_trace)
                println("    ||S d||_2                        = ", recession_stationarity)
                println("    ||A d||_2                        = ", recession_linear)
                println("    min eig M(d)                     = ", recession_min_eig)
            end
        end
        println("CERTIFIED INITIAL SDP UNBOUNDED      = ", certified_unbounded)
        if certified_unbounded
            println("Proof: choose the phase-I feasible point y0 and the reported d.")
            if exact_null_certified
                println("For every lambda >= 0, M(y0+lambda*d)=M(y0) exactly, all equalities are unchanged,")
            else
                println("For every lambda >= 0, M(y0+lambda*d)=M(y0)+lambda*M(d) remains PSD, all equalities are unchanged,")
            end
            println("while e'(y0+lambda*d)=e'y0-lambda -> -Inf.")
        end
        if !isempty(top_direction_indices)
            println("largest certificate coordinates (indices only; raw operators are not printed):")
            for mu in top_direction_indices
                println(
                    "    mu=", mu,
                    "  d_mu=", d_report[mu],
                    "  e_mu=", e_vec[mu],
                    "  e_mu*d_mu=", e_vec[mu] * d_report[mu],
                    "  ||F_mu||_F=", LinearAlgebra.norm(F[mu]),
                )
            end
        end
        println("================================================================")
    end

    return (
        certified_unbounded=certified_unbounded,
        exact_null_certified=exact_null_certified,
        recession_certified=recession_certified,
        phase1_numerically_feasible=phase1_numerically_feasible,
        phase1_status=phase1_status,
        phase1_primal_status=phase1_pstat,
        phase1_point=y0_value,
        phase1_trace_residual=phase1_trace_residual,
        phase1_min_eig=phase1_min_eig,
        phase1_stationarity_residual=phase1_stationarity_residual,
        phase1_linear_residual=phase1_linear_residual,
        constraint_map_rank=numerical_rank,
        nullity=nullity,
        objective_projection_norm=objective_projection_norm,
        null_direction=d_null,
        null_objective=null_objective,
        null_trace=null_trace,
        null_stationarity_residual=null_stationarity,
        null_linear_residual=null_linear,
        null_matrix_norm=null_matrix_norm,
        null_min_eig=null_min_eig,
        recession_direction=d_recession,
        recession_objective=recession_objective,
        recession_trace=recession_trace,
        recession_stationarity_residual=recession_stationarity,
        recession_linear_residual=recession_linear,
        recession_min_eig=recession_min_eig,
        I_positivity_span_residual=I_span_residual,
        H_positivity_span_residual=H_span_residual,
        objective_coefficients=e_vec,
        trace_coefficients=tr_vec,
        stationarity_matrix=S,
        linear_constraint_matrix=Alinear,
        top_direction_indices=top_direction_indices,
    )
end

function solve_mixed_product_sdp(Hop::O, space::MixedProductBootstrapSpace{O};
    show_progress::Bool=false,
    sdp_silent::Bool=false,
    tol_gap_abs::Float64=1e-12,
    tol_gap_rel::Float64=1e-8,
    tol_feas::Float64=1e-8,
    max_iter::Int=200_000,
    optimizer=SDP_OPTIMIZER,
    solver_attributes::Union{Nothing,Dict{String,Any}}=nothing,
    commutator_basis_tol::Float64=1e-12,
    stationarity_test_ops=nothing,
    impose_stationarity::Bool=true,
    moment_basis_orthogonality_tol::Float64=1e-8,
    mixed_product_closure_tol::Float64=1e-8,
    exact_constraint_tol::Float64=commutator_basis_tol,
    require_certified_closure::Bool=true,
    linear_constraints::AbstractVector{O}=O[],
    linear_constraint_imag_tol::Float64=1e-10,
) where {O<:Operator}
    if !require_certified_closure
        println("WARNING: require_certified_closure=false. The solve will continue, but the result must not be labeled certified without checking closure diagnostics.")
    end

    m = length(space.rho_basis)
    preal = 2 * length(space.pos_basis)

    closure_report = certify_mixed_product_closure(
        Hop,
        space;
        tolerance=mixed_product_closure_tol,
    )
    if !closure_report.certified
        println(
            "WARNING: mixed-product closure is outside tolerance. " *
            "max product bound=$(closure_report.max_operator_bound), " *
            "I bound=$(closure_report.identity_operator_bound), " *
            "H bound=$(closure_report.hamiltonian_operator_bound), " *
            "tolerance=$mixed_product_closure_tol. Continuing."
        )
    end

    F = _realified_psd_mats(space.ope)
    tr_vec = Float64[normalized_trace(Q) for Q in space.rho_basis]
    e_vec = Float64[real(inner(Q, Hop)) for Q in space.rho_basis]
    base_m = space.base_moment_dim

    # Build the same weak-stationarity operators that were inserted into the
    # final rho basis by build_mixed_product_space.
    raw_tests = impose_stationarity ? O[space.pos_basis...] : O[]
    if impose_stationarity && stationarity_test_ops !== nothing
        append!(raw_tests, stationarity_test_ops)
    end
    tests = O[]
    for Otest in raw_tests
        Oherm = hermitian_part(Otest)
        Oanti = antihermitian_part_as_hermitian(Otest)
        norm(Oherm) > commutator_basis_tol && push!(tests, Oherm)
        norm(Oanti) > commutator_basis_tol && push!(tests, Oanti)
    end

    stationarity_ops = O[]
    stationarity_relative_norms = Float64[]
    for Otest in tests
        D = rho_commutator_as_hermitian(Otest, Hop)
        relative_norm = norm(D) / max(
            norm(Otest) * max(norm(Hop), eps(Float64)),
            eps(Float64),
        )
        if norm(D) > commutator_basis_tol
            push!(stationarity_ops, D)
            push!(stationarity_relative_norms, relative_norm)
        end
    end

    stat_data = exact_zero_expectation_constraint_data(
        space.rho_basis,
        stationarity_ops;
        zero_tol=commutator_basis_tol,
        representation_tol=exact_constraint_tol,
        basis_orthogonality_tol=moment_basis_orthogonality_tol,
        imag_tol=linear_constraint_imag_tol,
    )
    S = stat_data.matrix
    nstat = size(S, 1)

    exact_linear_ops = O[]
    for C0 in linear_constraints
        C = hermitian_part(C0)
        norm(C) > commutator_basis_tol && push!(exact_linear_ops, C)
    end

    linear_data = exact_zero_expectation_constraint_data(
        space.rho_basis,
        exact_linear_ops;
        zero_tol=commutator_basis_tol,
        representation_tol=exact_constraint_tol,
        basis_orthogonality_tol=moment_basis_orthogonality_tol,
        imag_tol=linear_constraint_imag_tol,
    )
    Alinear = linear_data.matrix
    nlinear = size(Alinear, 1)
    linear_row_norms = Float64[LinearAlgebra.norm(view(Alinear, a, :)) for a in 1:nlinear]

    if show_progress
        println("certified mixed-product closure:")
        println("    certified                    = ", closure_report.certified)
        println("    tolerance                    = ", closure_report.tolerance)
        println("    max absolute residual        = ", closure_report.max_absolute_residual)
        println("    max relative residual        = ", closure_report.max_relative_residual)
        println("    max product operator bound   = ", closure_report.max_operator_bound)
        println("    identity operator bound      = ", closure_report.identity_operator_bound)
        println("    Hamiltonian operator bound   = ", closure_report.hamiltonian_operator_bound)
        println("    worst positivity pair        = ", closure_report.worst_pair)

        println("exact weak stationarity S*y = 0:")
        println("    imposed                      = ", impose_stationarity)
        println("    raw test operators           = ", length(raw_tests))
        println("    Hermitian test components    = ", length(tests))
        println("    zero commutators skipped     = ", length(tests) - length(stationarity_ops))
        println("    exact rows imposed           = ", nstat)
        println("    max operator residual bound  = ", isempty(stat_data.residual_operator_bounds) ? 0.0 : maximum(stat_data.residual_operator_bounds))
        println("    max relative residual norm   = ", isempty(stat_data.residual_relative_norms) ? 0.0 : maximum(stat_data.residual_relative_norms))
        println("    moment-basis max |Re(G)-I|   = ", stat_data.gram_max_error)
        println("    moment-basis max |Im(G)|     = ", stat_data.gram_max_imag)

        if nlinear > 0
            println("exact external equalities A*y = 0:")
            println("    number of rows               = ", nlinear)
            println("    max operator residual bound  = ", maximum(linear_data.residual_operator_bounds))
            for a in 1:nlinear
                println("    row ", a, ": |A[a,:]| = ", linear_row_norms[a])
            end
        end
    end

    if show_progress && m > base_m
        println("new rho-basis leakage:")
        println("    max |trace(new Q)| = ", maximum(abs.(tr_vec[base_m+1:end])))
        println("    max |<new Q,H>|    = ", maximum(abs.(e_vec[base_m+1:end])))
    end

    model = Model(optimizer)
    configure_sdp_solver!(model;
        show_progress=show_progress,
        sdp_silent=sdp_silent,
        tol_gap_abs=tol_gap_abs,
        tol_gap_rel=tol_gap_rel,
        tol_feas=tol_feas,
        max_iter=max_iter,
        solver_attributes=solver_attributes,
    )

    # Lower-bound logic. For an exact ground-state density rho_*, define
    # y_mu^* = Tr(rho_* Q_mu). Exact product closure gives a PSD Gram matrix,
    # exact trace/H closure gives the correct normalization and objective, and
    # [rho_*,H] = 0 gives S*y^* = 0. Hence y^* is primal feasible and
    #
    #     SDP optimum <= E_ground.
    #
    # A dual-feasible objective bound is then <= the SDP optimum, so the value
    # reported as `energy` below remains on the lower-bound side.
    #
    # y_mu is the moment L(Q_mu). Weak stationarity is imposed explicitly as
    # the homogeneous matrix equation S*y = 0.
    @variable(model, y[1:m])
    @expression(model, gram_real[row=1:preal, col=1:preal],
        sum(F[mu][row, col] * y[mu] for mu in 1:m)
    )
    @constraint(model, gram_real in PSDCone())
    @constraint(model, trace_normalization,
        sum(tr_vec[mu] * y[mu] for mu in 1:m) == 1.0
    )

    if nstat > 0
        @constraint(model, weak_stationarity[a=1:nstat],
            sum(S[a, mu] * y[mu] for mu in 1:m) == 0.0
        )
    end
    if nlinear > 0
        @constraint(model, hermitian_linear_constraints[a=1:nlinear],
            sum(Alinear[a, mu] * y[mu] for mu in 1:m) == 0.0
        )
    end

    @objective(model, Min, sum(e_vec[mu] * y[mu] for mu in 1:m))
    println("Solving the SDP with ", optimizer, " ...")
    ti=time()
    try
        optimize!(model)
    catch err
        println("WARNING: SDP optimizer threw an exception: ", err, ". Returning no new solution and continuing the sequential run.")
        return nothing
    end

    println("Time to solve the SDP: ", time() - ti)
    println("termination_status = ", termination_status(model))
    println("primal_status      = ", primal_status(model))
    println("raw_status         = ", raw_status(model))
    try
        # Keep the compact solve summary. The verbose JuMP summary prints every
        # SDP variable coefficient, which is prohibitively noisy for a large
        # rho basis.
        println(solution_summary(model; verbose=false))
    catch err
        println("WARNING: solution_summary failed: ", err)
    end

    term = termination_status(model)
    pstat = primal_status(model)
    dstat = dual_status(model)

    if _is_primal_certificate_status(pstat)
        println(
            "WARNING: solver returned a primal INFEASIBILITY CERTIFICATE, not a feasible moment vector. " *
            "Do not interpret value.(y) as rho/moments. termination_status=$term, primal_status=$pstat, dual_status=$dstat."
        )
        return nothing
    end

    if !_is_primal_point_status(pstat) || !has_values(model)
        println(
            "WARNING: SDP did not return a primal feasible point; termination_status=$term, " *
            "primal_status=$pstat, dual_status=$dstat."
        )
        return nothing
    end

    primal_objective = objective_value(model)
    lower_bound = try
        objective_bound(model)
    catch err
        println("WARNING: objective_bound failed: ", err, ". Using the primal objective as a diagnostic value.")
        primal_objective
    end

    coeffs = Float64.(value.(y))
    rho = reconstruct(space, coeffs)
    primal_energy = real(inner(rho, Hop))

    trace_rho = sum(tr_vec[mu] * coeffs[mu] for mu in 1:m)
    min_eig = eigmin(Matrix(Symmetric(value.(gram_real))))

    stationarity_values = nstat == 0 ? Float64[] : Float64.(S * coeffs)
    stationarity_residual = LinearAlgebra.norm(stationarity_values)

    linear_constraint_values = nlinear == 0 ? Float64[] : Float64.(Alinear * coeffs)
    linear_constraint_residual = LinearAlgebra.norm(linear_constraint_values)

    if show_progress
        println("    trace constraint Tr(rho) = 1")
        println("    reconstructed Tr        = ", trace_rho)
        println("    primal reconstructed <H>= ", primal_energy)
        println("    primal objective         = ", primal_objective)
        println("    dual lower bound         = ", lower_bound)
        println("    primal-dual gap          = ", primal_objective - lower_bound)
        println("    min eig real PSD         = ", min_eig)
        println("    ||S*y||_2                = ", stationarity_residual)
        for a in 1:nstat
            println("    stationarity row ", a, ": value = ", stationarity_values[a])
        end
        if nlinear > 0
            println("    ||A*y||_2                = ", linear_constraint_residual)
            for a in 1:nlinear
                println("    external row ", a, ": value = ", linear_constraint_values[a])
            end
        end
    end

    return (
        rho=rho,
        energy=lower_bound,
        lower_bound=lower_bound,
        primal_energy=primal_energy,
        primal_objective=primal_objective,
        coeffs=coeffs,
        model=model,
        y=y,
        x=y,
        gram_real=gram_real,
        space=space,
        min_eig=min_eig,
        trace=trace_rho,
        closure_report=closure_report,
        stationarity_matrix=S,
        stationarity_values=stationarity_values,
        stationarity_raw_test_ops=raw_tests,
        stationarity_test_ops=tests,
        stationarity_commutators=stationarity_ops,
        stationarity_relative_norms=stationarity_relative_norms,
        stationarity_constraint_data=stat_data,
        stationarity_residual=stationarity_residual,
        linear_constraint_matrix=Alinear,
        linear_constraint_row_norms=linear_row_norms,
        linear_constraint_values=linear_constraint_values,
        linear_constraint_residual=linear_constraint_residual,
        linear_constraint_ops=exact_linear_ops,
        linear_constraint_data=linear_data,
    )
end

mutable struct SequentialMixedBootstrapState{O<:Operator}
    H::O
    initial_basis::Vector{O}
    base_pos_dim::Int
    base_moment_dim::Int
    linear_cuts::Vector{Vector{Float64}}
    canonical_cuts::Vector{Vector{Float64}}
    cut_constraints::Vector{Any}
    tol::Float64
    last_space::Any
    last_solution::Any
    last_coeffs::Vector{Float64}
    last_rho::Union{Nothing,O}
    last_energy::Float64
end

function _canonical_positive_cut(g::AbstractVector{<:Real}; tol::Float64=1e-12)
    gn = LinearAlgebra.norm(g)
    gn > tol || return nothing
    # Do not flip the sign: g'y >= 0 and (-g)'y >= 0 are different inequalities.
    return Float64.(g ./ gn)
end

function _is_duplicate_positive_cut(
    state::SequentialMixedBootstrapState,
    g::AbstractVector{<:Real};
    zero_tol::Float64=1e-12,
    duplicate_tol::Float64=1e-8,
)
    gc = _canonical_positive_cut(g; tol=zero_tol)
    gc === nothing && return true, nothing

    for old in state.canonical_cuts
        if length(old) == length(gc) && LinearAlgebra.norm(old - gc) <= duplicate_tol
            return true, gc
        end
    end

    return false, gc
end

function add_fixed_moment_cut_and_resolve!(
    state::SequentialMixedBootstrapState{O},
    g::AbstractVector{<:Real};
    show_progress::Bool=false,
    cut_zero_tol::Float64=1e-12,
    duplicate_cut_tol::Float64=1e-8,
) where {O<:Operator}

    sol = state.last_solution
    sol === nothing && begin
        println("WARNING: no master-SDP solution is available; the fixed-moment cut cannot be inserted.")
        return nothing
    end
    hasproperty(sol, :model) || begin
        println("WARNING: the stored solution has no live JuMP model; the fixed-moment cut cannot be inserted.")
        return nothing
    end
    hasproperty(sol, :y) || begin
        println("WARNING: the stored solution has no y variables; the fixed-moment cut cannot be inserted.")
        return nothing
    end

    m = state.base_moment_dim
    if length(g) != m
        println("WARNING: proposed fixed-moment cut has length $(length(g)), but dim(y)=$m. Rejecting the cut.")
        return nothing
    end
    if length(sol.y) != m || length(state.last_coeffs) != m
        println(
            "WARNING: fixed-moment invariant already failed before cut insertion: " *
            "length(y)=$(length(sol.y)), length(last_coeffs)=$(length(state.last_coeffs)), expected=$m."
        )
        return nothing
    end

    duplicate, gc = _is_duplicate_positive_cut(
        state,
        g;
        zero_tol=cut_zero_tol,
        duplicate_tol=duplicate_cut_tol,
    )
    if gc === nothing
        println("WARNING: proposed positivity cut has numerically zero coefficient vector; skipping it.")
        return (
            duplicate=true,
            zero_cut=true,
            solution=sol,
            constraint=nothing,
            canonical=nothing,
        )
    end
    if duplicate
        println("NOTE: the closure-compatible positivity cut is a numerical duplicate of an existing cut; skipping it.")
        return (
            duplicate=true,
            zero_cut=false,
            solution=sol,
            constraint=nothing,
            canonical=gc,
        )
    end

    model = sol.model
    yvars = sol.y
    graw = Float64.(g)

    cut_ref = @constraint(
        model,
        sum(graw[mu] * yvars[mu] for mu in 1:m) >= 0.0,
    )

    solve_ok = true
    try
        optimize!(model)
    catch err
        solve_ok = false
        println("WARNING: master SDP threw an exception after adding the fixed-moment cut: ", err)
    end

    if !solve_ok || !has_values(model)
        try
            delete(model, cut_ref)
            optimize!(model)
        catch rollback_err
            println("WARNING: failed to roll back/re-solve the master SDP after a cut failure: ", rollback_err)
        end
        println("WARNING: rejected the new fixed-moment cut because the re-solve produced no primal values.")
        return nothing
    end

    primal_objective = objective_value(model)
    lower_bound = try
        objective_bound(model)
    catch err
        println("WARNING: objective_bound failed after adding a fixed-moment cut: ", err, ". Using the primal objective diagnostically.")
        primal_objective
    end

    coeffs = Float64.(value.(yvars))
    if length(coeffs) != m
        println("WARNING: dim(y) changed after the fixed-moment re-solve. This violates the algorithm invariant.")
        try
            delete(model, cut_ref)
            optimize!(model)
        catch rollback_err
            println("WARNING: failed to roll back the dimension-violating cut: ", rollback_err)
        end
        return nothing
    end

    rho = reconstruct(sol.space, coeffs)
    primal_energy = real(inner(rho, state.H))

    tr_vec = Float64[normalized_trace(Q) for Q in sol.space.rho_basis]
    trace_rho = sum(tr_vec[mu] * coeffs[mu] for mu in 1:m)

    min_eig = try
        eigmin(Matrix(Symmetric(value.(sol.gram_real))))
    catch err
        println("WARNING: could not recompute the master Gram minimum eigenvalue after the cut: ", err)
        NaN
    end

    stationarity_values = if hasproperty(sol, :stationarity_matrix)
        S = sol.stationarity_matrix
        size(S, 1) == 0 ? Float64[] : Float64.(S * coeffs)
    else
        Float64[]
    end
    stationarity_residual = LinearAlgebra.norm(stationarity_values)

    linear_constraint_values = if hasproperty(sol, :linear_constraint_matrix)
        Alinear = sol.linear_constraint_matrix
        size(Alinear, 1) == 0 ? Float64[] : Float64.(Alinear * coeffs)
    else
        Float64[]
    end
    linear_constraint_residual = LinearAlgebra.norm(linear_constraint_values)

    new_sol = merge(sol, (
        rho=rho,
        energy=lower_bound,
        lower_bound=lower_bound,
        primal_energy=primal_energy,
        primal_objective=primal_objective,
        coeffs=coeffs,
        min_eig=min_eig,
        trace=trace_rho,
        stationarity_values=stationarity_values,
        stationarity_residual=stationarity_residual,
        linear_constraint_values=linear_constraint_values,
        linear_constraint_residual=linear_constraint_residual,
    ))

    push!(state.linear_cuts, graw)
    push!(state.canonical_cuts, gc)
    push!(state.cut_constraints, cut_ref)

    state.last_solution = new_sol
    state.last_coeffs = coeffs
    state.last_rho = rho
    state.last_energy = lower_bound

    if show_progress
        println("fixed-moment master SDP re-solve:")
        println("    number of stored linear cuts = ", length(state.linear_cuts))
        println("    dim(y)                       = ", length(coeffs))
        println("    required fixed dim(y)        = ", state.base_moment_dim)
        println("    primal objective             = ", primal_objective)
        println("    dual lower bound             = ", lower_bound)
        println("    min eig initial PSD block    = ", min_eig)
    end

    return (
        duplicate=false,
        zero_cut=false,
        solution=new_sol,
        constraint=cut_ref,
        canonical=gc,
    )
end

expectation_AA(rho::O, A::O) where {O<:Operator} = real(inner(rho, H(A) * A))

function candidate_moment_matrix(rho::O, candidates::AbstractVector{O}) where {O<:Operator}
    n = length(candidates)
    M = zeros(ComplexF64, n, n)
    @inbounds for i in 1:n
        Cidag = H(candidates[i])
        for j in i:n
            val = inner(rho, Cidag * candidates[j])
            M[i, j] = val
            M[j, i] = conj(val)
        end
    end
    return Hermitian(M)
end

function orthonormalize_candidates(candidates::AbstractVector{O};
    tol::Float64=1e-10,
) where {O<:Operator}
    if isempty(candidates)
        println("WARNING: candidate list is empty.")
        return O[]
    end

    previous = O[]
    _, ortho_candidates = orthonormalize_against(previous, candidates; tol=tol)

    if isempty(ortho_candidates)
        println("WARNING: all candidates were linearly dependent or below tolerance tol=$tol.")
    end

    return ortho_candidates
end

function find_bad_directions(
    rho::O,
    candidates::AbstractVector{O};
    eig_cutoff::Float64=-1e-8,
    max_bad_dirs::Union{Int,Nothing}=nothing,
    ortho_tol::Float64=1e-10,
    show_progress::Bool=false,
) where {O<:Operator}

    if isempty(candidates)
        println("WARNING: find_bad_directions received an empty candidate list.")
        return (
            bad_dirs=Any[],
            lambda_min=Inf,
            eigenvalues=Float64[],
            eigenvectors=zeros(Float64, 0, 0),
            moment_matrix=Symmetric(zeros(Float64, 0, 0)),
            candidate_basis=O[],
        )
    end

    hermitian_candidates = O[]
    for C in candidates
        Ch = hermitian_part(C)
        norm(Ch) >= ortho_tol && push!(hermitian_candidates, Ch)
    end

    ortho_candidates = orthonormalize_candidates(hermitian_candidates; tol=ortho_tol)
    if isempty(ortho_candidates)
        return (
            bad_dirs=Any[],
            lambda_min=Inf,
            eigenvalues=Float64[],
            eigenvectors=zeros(Float64, 0, 0),
            moment_matrix=Symmetric(zeros(Float64, 0, 0)),
            candidate_basis=O[],
        )
    end

    if show_progress
        println("Hermitian commuting bad-direction preprocessing:")
        println("    raw candidate count          = ", length(candidates))
        println("    Hermitian candidate count    = ", length(hermitian_candidates))
        println("    orthonormal candidate count  = ", length(ortho_candidates))
    end

    M = candidate_moment_matrix(rho, ortho_candidates)

    # For Hermitian commuting candidates, this should be real symmetric.
    # Taking real.(M) forces the eigenvectors to be real, so A_bad remains Hermitian.
    Mreal = Symmetric(real.(Matrix(M)))

    eig = eigen(Mreal)
    evals = eig.values

    bad_inds = findall(λ -> λ < eig_cutoff, evals)

    if max_bad_dirs !== nothing && length(bad_inds) > max_bad_dirs
        bad_inds = bad_inds[1:max_bad_dirs]
    end

    bad_dirs = Any[]

    for idx in bad_inds
        v = eig.vectors[:, idx]
        A_bad = hermitian_part(linear_combination(v, ortho_candidates))

        push!(bad_dirs, (
            A_bad=A_bad,
            lambda=evals[idx],
            eigenvector=v,
            index=idx,
        ))
    end

    return (
        bad_dirs=bad_dirs,
        lambda_min=evals[1],
        eigenvalues=evals,
        eigenvectors=eig.vectors,
        moment_matrix=Mreal,
        candidate_basis=ortho_candidates,
    )
end




function _cut_rho_basis(space::MixedProductBootstrapSpace{O}) where {O<:Operator}
    return space.rho_basis
end

function _as_hermitian_matrix(M::AbstractMatrix{<:Number})
    A = Matrix{ComplexF64}(M)
    A = 0.5 .* (A + A')
    return Hermitian(A)
end

function _candidate_moment_matrix_from_basis_coeffs(
    coeffs::AbstractVector{<:Real},
    rho_basis::AbstractVector{O},
    candidates::AbstractVector{O},
) where {O<:Operator}

    ncoeff = min(length(coeffs), length(rho_basis))
    if length(coeffs) != length(rho_basis)
        println("WARNING: candidate-matrix coefficient/rho-basis length mismatch: $(length(coeffs)) versus $(length(rho_basis)). Using $ncoeff entries.")
    end

    nC = length(candidates)
    M = zeros(ComplexF64, nC, nC)

    @inbounds for i in 1:nC
        Cidag = H(candidates[i])
        for j in i:nC
            Pij = Cidag * candidates[j]
            val = 0.0 + 0.0im

            for μ in 1:ncoeff
                val += coeffs[μ] * inner(rho_basis[μ], Pij)
            end

            M[i, j] = val
            M[j, i] = conj(val)
        end
    end

    return _as_hermitian_matrix(M)
end

function _operator_sparse_coefficient_bound(op::Operator)
    return sum(abs, values(op.terms); init=0.0)
end

function _basis_gram_matrix(basis::AbstractVector{O}) where {O<:Operator}
    n = length(basis)
    G = zeros(ComplexF64, n, n)
    @inbounds for i in 1:n
        for j in i:n
            value = inner(basis[i], basis[j])
            G[i, j] = value
            G[j, i] = conj(value)
        end
    end
    return _as_hermitian_matrix(G)
end

function _coordinates_in_operator_span(
    op::O,
    basis::AbstractVector{O},
    gram::Hermitian;
    dependence_tol::Float64=1e-12,
) where {O<:Operator}

    n = length(basis)
    n == 0 && return ComplexF64[]

    rhs = ComplexF64[inner(basis[i], op) for i in 1:n]
    eigG = eigen(gram)
    vals = real.(eigG.values)
    scale = max(maximum(abs.(vals)), 1.0)
    keep = findall(v -> v > dependence_tol * scale, vals)

    coeffs = zeros(ComplexF64, n)
    if isempty(keep)
        return coeffs
    end

    U = eigG.vectors[:, keep]
    coeffs .= U * ((U' * rhs) ./ vals[keep])
    return coeffs
end
function build_fixed_moment_candidate_decomposition(
    space::MixedProductBootstrapSpace{O},
    candidates::AbstractVector{O};
    ortho_tol::Float64=1e-10,
    basis_dependence_tol::Float64=1e-12,
    residual_zero_tol::Float64=1e-10,
    decomposition_tol::Float64=1e-8,
    imag_tol::Float64=1e-10,
    show_progress::Bool=false,
) where {O<:Operator}

    # ============================================================
    # Candidate basis S_a
    # ============================================================

    S = orthonormalize_candidates(candidates; tol=ortho_tol)

    q = length(S)

    B = space.rho_basis
    m = length(B)

    if q == 0
        return (
            candidate_basis=S,
            fixed_basis=B,
            product_cache=Matrix{O}(undef, 0, 0),
            G_matrices=Matrix{ComplexF64}[],
            residual_basis=O[],
            K_matrices=Matrix{ComplexF64}[],
            max_product_reconstruction_norm=0.0,
            max_product_reconstruction_bound=0.0,
            max_diagonal_imag=0.0,
        )
    end


    # ============================================================
    # Exact candidate products S_a^\dagger S_b
    # ============================================================

    product_cache = build_mixed_product_cache(
        S;
        tol=ortho_tol,
    )


    # ============================================================
    # G_mu matrices
    #
    # Because B_mu is already an orthonormal operator basis,
    #
    #       g_mu = <B_mu, P_ab>
    #
    # directly.
    #
    # NO Gram matrix inversion/eigendecomposition is necessary.
    # ============================================================

    G = [
        zeros(ComplexF64, q, q)
        for _ in 1:m
    ]

    residual_products = Matrix{O}(undef, q, q)

    residual_components = O[]

    max_diagonal_imag = 0.0


    @inbounds for a in 1:q

        for b in a:q

            Pab = product_cache[a, b]


            # ----------------------------------------------------
            # Projection onto fixed moment space V
            # ----------------------------------------------------

            g = ComplexF64[
                inner(B[mu], Pab)
                for mu in 1:m
            ]


            Bpart = linear_combination(g, B)

            Rab = Pab - Bpart


            residual_products[a, b] = Rab

            residual_products[b, a] =
                a == b ? Rab : H(Rab)


            # ----------------------------------------------------
            # Fill G_mu matrices immediately.
            #
            # No need for provisional_G + second recomputation.
            # ----------------------------------------------------

            for mu in 1:m

                value = g[mu]

                if a == b

                    max_diagonal_imag = max(
                        max_diagonal_imag,
                        abs(imag(value)),
                    )

                    value = real(value) + 0im
                end

                G[mu][a, b] = value
                G[mu][b, a] = conj(value)
            end


            # ----------------------------------------------------
            # Collect outside-V Hermitian directions
            # ----------------------------------------------------

            Rh = hermitian_part(Rab)

            if _operator_sparse_coefficient_bound(Rh) >
               residual_zero_tol

                push!(
                    residual_components,
                    Rh,
                )
            end


            if a != b

                Ra =
                    antihermitian_part_as_hermitian(Rab)

                if _operator_sparse_coefficient_bound(Ra) >
                   residual_zero_tol

                    push!(
                        residual_components,
                        Ra,
                    )
                end
            end
        end
    end


    # ============================================================
    # Construct C_alpha residual basis
    #
    # C_alpha is orthonormalized against B_mu and against previous
    # residual directions.
    # ============================================================

    _, added_residual = orthonormalize_against(
        B,
        residual_components;
        tol=residual_zero_tol,
    )

    C = O[
        hermitian_part(Ca)
        for Ca in added_residual
    ]

    r = length(C)


    # ============================================================
    # K_alpha matrices
    #
    # Since C_alpha is orthonormal,
    #
    #       k_alpha = <C_alpha, R_ab>.
    #
    # Again: NO Gram eigenproblem.
    # ============================================================

    K = [
        zeros(ComplexF64, q, q)
        for _ in 1:r
    ]


    max_reconstruction_norm = 0.0

    max_reconstruction_bound = 0.0


    @inbounds for a in 1:q

        for b in a:q

            Rab = residual_products[a, b]


            k = ComplexF64[
                inner(C[alpha], Rab)
                for alpha in 1:r
            ]


            Cpart = linear_combination(
                k,
                C,
            )


            residual =
                Rab - Cpart


            max_reconstruction_norm =
                max(
                    max_reconstruction_norm,
                    norm(residual),
                )


            max_reconstruction_bound =
                max(
                    max_reconstruction_bound,
                    _operator_sparse_coefficient_bound(
                        residual,
                    ),
                )


            # ----------------------------------------------------
            # Fill K_alpha
            # ----------------------------------------------------

            for alpha in 1:r

                value = k[alpha]

                if a == b

                    max_diagonal_imag =
                        max(
                            max_diagonal_imag,
                            abs(imag(value)),
                        )

                    value =
                        real(value) + 0im
                end


                K[alpha][a, b] =
                    value

                K[alpha][b, a] =
                    conj(value)
            end
        end
    end


    # ============================================================
    # Diagnostics
    # ============================================================

    if max_diagonal_imag > imag_tol

        println(
            "WARNING: product-decomposition diagonal coefficients " *
            "had imaginary parts up to $max_diagonal_imag."
        )
    end


    if max_reconstruction_bound >
       decomposition_tol

        println(
            "WARNING: candidate-product decomposition outside " *
            "tolerance: max sparse residual = " *
            "$max_reconstruction_bound"
        )
    end


    if show_progress

        println(
            "fixed-moment candidate-product decomposition:"
        )

        println(
            "    fixed moment dimension m       = ",
            m,
        )

        println(
            "    candidate dimension q          = ",
            q,
        )

        println(
            "    candidate product count        = ",
            q * (q + 1) ÷ 2,
        )

        println(
            "    outside residual dimension r   = ",
            r,
        )

        println(
            "    number of G_mu matrices        = ",
            length(G),
        )

        println(
            "    number of K_alpha matrices     = ",
            length(K),
        )

        println(
            "    max product residual norm      = ",
            max_reconstruction_norm,
        )

        println(
            "    max sparse product residual    = ",
            max_reconstruction_bound,
        )

        println(
            "    max diagonal coefficient imag  = ",
            max_diagonal_imag,
        )
    end


    return (
        candidate_basis=S,
        fixed_basis=B,
        product_cache=product_cache,
        G_matrices=G,
        residual_basis=C,
        K_matrices=K,
        max_product_reconstruction_norm=
            max_reconstruction_norm,
        max_product_reconstruction_bound=
            max_reconstruction_bound,
        max_diagonal_imag=max_diagonal_imag,
    )
end

function build_hamiltonian_rayleigh_matrices(
    Hop::O,
    space::MixedProductBootstrapSpace{O},
    candidate_basis::AbstractVector{O},
    product_cache::AbstractMatrix{O};
    trace_tol::Float64=1e-10,
    show_progress::Bool=false,
) where {O<:Operator}

    B = space.rho_basis
    m = length(B)
    q = length(candidate_basis)

    trace_index = findfirst(Q -> abs(normalized_trace(Q)) >= trace_tol, B)
    trace_index === nothing && begin
        println("WARNING: no fixed moment-basis operator has nonzero trace; M_I and M_H cannot be constructed.")
        return nothing
    end

    Q1 = B[trace_index]
    trQ1 = normalized_trace(Q1)
    QI = Q1 / trQ1

    tr_vec = Float64[normalized_trace(Q) for Q in B]
    e_vec = Float64[real(inner(Q, Hop)) for Q in B]

    E0 = real(inner(Q1, Hop)) / trQ1
    eperp = e_vec .- E0 .* tr_vec
    QH = linear_combination(eperp, B)

    MIraw = zeros(ComplexF64, q, q)
    MHraw = zeros(ComplexF64, q, q)

    # This is exactly the old physical construction, now using the already
    # cached exact S_a^dagger S_b products.
    @inbounds for a in 1:q
        for b in a:q
            Pab = product_cache[a, b]
            vi = inner(QI, Pab)
            vh = inner(QH, Pab)

            MIraw[a, b] = vi
            MIraw[b, a] = conj(vi)
            MHraw[a, b] = vh
            MHraw[b, a] = conj(vh)
        end
    end

    MI = _as_hermitian_matrix(MIraw)
    MH = _as_hermitian_matrix(MHraw)

    if show_progress
        eigI = eigvals(MI)
        println("Hamiltonian Rayleigh matrices:")
        println("    fixed moment dimension m      = ", m)
        println("    candidate dimension q         = ", q)
        println("    E0 identity-reference energy  = ", E0)
        println("    min eig(M_I)                  = ", minimum(real.(eigI)))
        println("    max eig(M_I)                  = ", maximum(real.(eigI)))
    end

    return (
        M_I=MI,
        M_H=MH,
        Q_I=QI,
        Q_H=QH,
        E0=E0,
        eperp=eperp,
        trace_index=trace_index,
    )
end

function _skew_imaginary_affine_matrix(model::Model, q::Int)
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

    XI = Matrix{JuMP.AffExpr}(undef, q, q)
    for a in 1:q, b in 1:q
        XI[a, b] = JuMP.AffExpr(0.0)
    end

    for k in eachindex(pairs)
        a, b = pairs[k]
        XI[a, b] = 1.0 * xi[k]
        XI[b, a] = -1.0 * xi[k]
    end

    return xi, pairs, XI
end

function _hermitian_trace_expression(
    M::AbstractMatrix{<:Number},
    XR,
    XI::AbstractMatrix{JuMP.AffExpr},
)
    q = size(M, 1)
    expr = JuMP.AffExpr(0.0)

    @inbounds for a in 1:q
        for b in 1:q
            ar = real(M[a, b])
            ai = imag(M[a, b])
            if ar != 0.0
                JuMP.add_to_expression!(expr, ar, XR[a, b])
            end
            if ai != 0.0
                expr = expr + ai * XI[a, b]
            end
        end
    end

    return expr
end

function solve_closure_constrained_hamiltonian_x_sdp(
    M_I::Hermitian,
    M_H::Hermitian,
    K_matrices::AbstractVector{<:AbstractMatrix};
    show_progress::Bool=false,
    sdp_silent::Bool=false,
    tol_gap_abs::Float64=1e-10,
    tol_gap_rel::Float64=1e-10,
    tol_feas::Float64=1e-10,
    max_iter::Int=200_000,
    optimizer=SDP_OPTIMIZER,
    solver_attributes::Union{Nothing,Dict{String,Any}}=nothing,
    mu_cutoff::Float64=1e-12,
    psd_tol::Float64=1e-8,
    feasibility_tol::Float64=1e-8,
) 
    MI = Matrix{ComplexF64}(M_I)
    MH = Matrix{ComplexF64}(M_H)
    q = size(MI, 1)

    q == 0 && return (
        status=:empty,
        X=zeros(ComplexF64, 0, 0),
        mu=-Inf,
        crossing_time=Inf,
        min_eig_X=Inf,
        MI_residual=Inf,
        max_K_residual=Inf,
        model=nothing,
    )

    model = Model(optimizer)
    configure_sdp_solver!(
        model;
        show_progress=show_progress,
        sdp_silent=sdp_silent,
        tol_gap_abs=tol_gap_abs,
        tol_gap_rel=tol_gap_rel,
        tol_feas=tol_feas,
        max_iter=max_iter,
        solver_attributes=solver_attributes,
    )

    # X = XR + i XI, with XR symmetric and XI real skew-symmetric.
    # The realification [XR -XI; XI XR] >= 0 is equivalent to X >= 0.
    @variable(model, XR[1:q, 1:q], Symmetric)
    xi, skew_pairs, XI = _skew_imaginary_affine_matrix(model, q)

    Z = Matrix{JuMP.AffExpr}(undef, 2q, 2q)
    @inbounds for a in 1:q
        for b in 1:q
            Z[a, b] = 1.0 * XR[a, b]
            Z[a, q + b] = -XI[a, b]
            Z[q + a, b] = XI[a, b]
            Z[q + a, q + b] = 1.0 * XR[a, b]
        end
    end
    @constraint(model, X_realification_psd, Z in PSDCone())

    mi_expr = _hermitian_trace_expression(MI, XR, XI)
    @constraint(model, X_MI_normalization, mi_expr == 1.0)

    K_constraints = Any[]
    for alpha in eachindex(K_matrices)
        Kalpha = Matrix{ComplexF64}(K_matrices[alpha])
        kalpha_expr = _hermitian_trace_expression(Kalpha, XR, XI)
        push!(K_constraints, @constraint(model, kalpha_expr == 0.0))
    end

    mh_expr = _hermitian_trace_expression(MH, XR, XI)
    @objective(model, Max, mh_expr)

    try
        optimize!(model)
    catch err
        println("WARNING: auxiliary X-SDP optimizer threw an exception: ", err)
        return (
            status=:exception,
            error=string(err),
            X=zeros(ComplexF64, q, q),
            mu=-Inf,
            crossing_time=Inf,
            min_eig_X=-Inf,
            MI_residual=Inf,
            max_K_residual=Inf,
            model=model,
        )
    end

    term = termination_status(model)
    pstat = primal_status(model)

    if show_progress
        println("auxiliary closure-constrained X-SDP:")
        println("    termination_status            = ", term)
        println("    primal_status                 = ", pstat)
        println("    raw_status                    = ", raw_status(model))
    end

    if !has_values(model)
        # In particular, a singular M_I can make the pricing problem genuinely
        # unbounded if an M_I-null PSD direction survives all K constraints and
        # has positive M_H weight. Do not regularize M_I or invert it.
        return (
            status=term,
            X=zeros(ComplexF64, q, q),
            mu=term == MOI.DUAL_INFEASIBLE ? Inf : -Inf,
            crossing_time=term == MOI.DUAL_INFEASIBLE ? 0.0 : Inf,
            min_eig_X=-Inf,
            MI_residual=Inf,
            max_K_residual=Inf,
            model=model,
        )
    end

    XRval = Matrix(value.(XR))
    XIval = zeros(Float64, q, q)
    for k in eachindex(skew_pairs)
        a, b = skew_pairs[k]
        v = value(xi[k])
        XIval[a, b] = v
        XIval[b, a] = -v
    end

    X = ComplexF64.(XRval) .+ im .* ComplexF64.(XIval)
    X = 0.5 .* (X + X')

    mu = real(LinearAlgebra.tr(MH * X))
    mi_value = real(LinearAlgebra.tr(MI * X))
    MI_residual = mi_value - 1.0

    K_values = Float64[
        real(LinearAlgebra.tr(Matrix{ComplexF64}(Kalpha) * X))
        for Kalpha in K_matrices
    ]
    max_K_residual = isempty(K_values) ? 0.0 : maximum(abs.(K_values))
    min_eig_X = eigmin(Hermitian(X))

    if show_progress
        println("    mu = Tr(M_H X)                = ", mu)
        println("    t_cross                       = ", mu > mu_cutoff ? 1.0 / mu : Inf)
        println("    min eig(X)                    = ", min_eig_X)
        println("    Tr(M_I X) - 1                 = ", MI_residual)
        println("    max |Tr(K_alpha X)|           = ", max_K_residual)
    end

    if min_eig_X < -psd_tol
        println("WARNING: auxiliary X has min eigenvalue $min_eig_X < -psd_tol=$psd_tol.")
    end
    if abs(MI_residual) > feasibility_tol
        println("WARNING: auxiliary normalization residual $(abs(MI_residual)) exceeds feasibility_tol=$feasibility_tol.")
    end
    if max_K_residual > feasibility_tol
        println("WARNING: auxiliary closure residual $max_K_residual exceeds feasibility_tol=$feasibility_tol.")
    end

    return (
        status=term,
        X=X,
        mu=mu,
        crossing_time=mu > mu_cutoff ? 1.0 / mu : Inf,
        min_eig_X=min_eig_X,
        MI_value=mi_value,
        MI_residual=MI_residual,
        K_values=K_values,
        max_K_residual=max_K_residual,
        model=model,
    )
end

function reconstruct_fixed_moment_sos_cut(
    decomposition,
    X::AbstractMatrix{<:Number};
    closure_tol::Float64=1e-8,
    imag_tol::Float64=1e-8,
    show_progress::Bool=false,
)
    S = decomposition.candidate_basis
    B = decomposition.fixed_basis
    products = decomposition.product_cache
    G = decomposition.G_matrices
    K = decomposition.K_matrices

    q = length(S)
    m = length(B)

    QX = zero(B[1])
    @inbounds for a in 1:q
        for b in 1:q
            coeff = X[b, a]
            !iszero(coeff) && (QX += coeff * products[a, b])
        end
    end

    g_complex = ComplexF64[
        LinearAlgebra.tr(Matrix{ComplexF64}(G[mu]) * Matrix{ComplexF64}(X))
        for mu in 1:m
    ]
    max_g_imag = isempty(g_complex) ? 0.0 : maximum(abs.(imag.(g_complex)))
    g = Float64.(real.(g_complex))

    QV = linear_combination(g, B)
    closure_residual = QX - QV
    closure_norm = norm(closure_residual)
    closure_bound = _operator_sparse_coefficient_bound(closure_residual)

    K_values = ComplexF64[
        LinearAlgebra.tr(Matrix{ComplexF64}(Kalpha) * Matrix{ComplexF64}(X))
        for Kalpha in K
    ]
    max_K_complex_residual = isempty(K_values) ? 0.0 : maximum(abs.(K_values))

    hermiticity_residual = norm(QX - H(QX)) / max(norm(QX), eps(Float64))

    if max_g_imag > imag_tol
        println("WARNING: g_mu = Tr(G_mu X) has maximum imaginary part $max_g_imag > imag_tol=$imag_tol.")
    end
    if closure_bound > closure_tol
        println(
            "WARNING: Q(X) is not closed in the fixed moment span within tolerance: " *
            "sparse residual=$closure_bound, operator norm residual=$closure_norm, tolerance=$closure_tol."
        )
    end

    if show_progress
        println("Q(X) fixed-moment reconstruction:")
        println("    ||g||_2                       = ", LinearAlgebra.norm(g))
        println("    max |Im g_mu|                 = ", max_g_imag)
        println("    closure residual norm         = ", closure_norm)
        println("    closure sparse coeff residual = ", closure_bound)
        println("    max complex K residual        = ", max_K_complex_residual)
        println("    Q(X) Hermiticity residual     = ", hermiticity_residual)
    end

    return (
        Q=QX,
        g=g,
        g_complex=g_complex,
        represented_Q=QV,
        closure_residual=closure_residual,
        closure_residual_norm=closure_norm,
        closure_residual_bound=closure_bound,
        K_values=K_values,
        max_K_complex_residual=max_K_complex_residual,
        max_g_imag=max_g_imag,
        hermiticity_residual=hermiticity_residual,
    )
end

# Prevent Julia 1.11's optimizer from aggressively constant-propagating the many
# Bool/Symbol keyword arguments through this large orchestration routine.
Base.@constprop :none function sequential_mixed_product_bootstrap(Hop::O, candidates::AbstractVector{O};
    initial_operators::AbstractVector{O}=O[],
    show_progress::Bool=true,
    sdp_silent::Bool=false,
    tol::Float64=1e-12,
    n::Int=10,
    full_reorthogonalize::Bool=false,
    max_cuts::Int=20,
    violation_tol::Float64=1e-8,
    bad_eig_cutoff::Float64=-violation_tol,
    max_bad_directions::Union{Int,Nothing}=nothing,
    max_bad_dirs_per_iter::Union{Int,Nothing}=nothing,
    tol_gap_abs::Float64=1e-8,
    tol_gap_rel::Float64=1e-8,
    tol_feas::Float64=1e-8,
    max_iter::Int=2_000_000,
    return_state::Bool=false,
    cut_selection::Symbol=:hamiltonian_direction,
    hamiltonian_mu_cutoff::Float64=1e-12,
    hamiltonian_mi_support_tol::Float64=1e-10,
    hamiltonian_mi_regularization::Float64=1e-12,
    optimizer=SDP_OPTIMIZER,
    solver_attributes::Union{Nothing,Dict{String,Any}}=nothing,
    commutator_basis_tol::Float64=tol,
    stationarity_test_ops=nothing,
    moment_basis_orthogonality_tol::Float64=1e-8,
    mixed_product_closure_tol::Float64=1e-8,
    exact_constraint_tol::Float64=tol,
    require_certified_closure::Bool=true,
    linear_constraints::AbstractVector{O}=O[],
    linear_constraint_imag_tol::Float64=1e-10,
    candidate_basis_dependence_tol::Float64=1e-12,
    residual_zero_tol::Float64=1e-10,
    residual_decomposition_tol::Float64=1e-8,
    x_psd_tol::Float64=1e-8,
    x_feasibility_tol::Float64=1e-8,
    cut_zero_tol::Float64=1e-12,
    duplicate_cut_tol::Float64=1e-8,
    energy_improvement_tol::Float64=1e-8,
) where {O<:Operator}

    Base.@noinline

    n_rounds = max(n, 0)
    total_cut_limit = max(max_cuts, 0)

    if n < 0
        println("WARNING: n=$n is negative. Running zero fixed-moment sequential rounds.")
    end
    if max_cuts < 0
        println("WARNING: max_cuts=$max_cuts is negative. Adding zero fixed-moment cuts.")
    end
    if cut_selection != :hamiltonian_direction
        println("WARNING: cut_selection=$cut_selection is ignored. This implementation always uses the closure-constrained Hamiltonian X-SDP.")
    end
    if full_reorthogonalize
        println("NOTE: full_reorthogonalize is unused; the moment and positivity bases are frozen after the initial bootstrap.")
    end
    if max_bad_dirs_per_iter !== nothing || max_bad_directions !== nothing
        println("NOTE: max_bad_directions/max_bad_dirs_per_iter are retained only for call compatibility. The X-SDP returns one closure-compatible SOS cut per round.")
    end
    if hamiltonian_mi_support_tol != 1e-10 || hamiltonian_mi_regularization != 1e-12
        println("NOTE: M_I support truncation/regularization keywords are ignored. The auxiliary X-SDP uses Tr(M_I X)=1 directly and never inverts M_I.")
    end
    if bad_eig_cutoff != -violation_tol
        println("NOTE: bad_eig_cutoff is retained only for call compatibility and is unused by the X-SDP.")
    end
    if !require_certified_closure
        println("WARNING: initial product-closure certification is disabled; diagnostics will still be printed.")
    end

    initial_solver_attributes = solver_attributes === nothing ?
        sdp_solver_attributes(
            tol_gap_abs=tol_gap_abs,
            tol_gap_rel=tol_gap_rel,
            tol_feas=tol_feas,
            max_iter=max_iter,
        ) :
        solver_attributes

    println("------------------Start fixed-moment sequential bootstrap------------------")

    # I and H seed the rho basis. I and every user-supplied initial operator
    # form the initial positivity basis. build_mixed_product_space then adds
    # the complete pairwise product span B_i^dagger B_j to the rho basis.
    raw_initial_ops = O[unit(Hop), hermitian_part(Hop)]
    raw_initial_pos_ops = O[unit(Hop)]
    append!(raw_initial_pos_ops, initial_operators)
    initial_basis, added_initial = orthonormalize_against(
        O[],
        raw_initial_pos_ops;
        tol=tol,
    )

    if isempty(initial_basis)
        println("WARNING: no nonzero initial positivity operator survived.")
        Iop = unit(Hop)
        trI = normalized_trace(Iop)
        rho_fallback = abs(trI) > tol ? Iop / trI : Iop
        return (
            rho=rho_fallback,
            energy=NaN,
            lower_bound=NaN,
            primal_energy=real(inner(rho_fallback, Hop)),
            coeffs=Float64[],
            history=Any[],
            space=nothing,
            initial_basis=O[],
            linear_cuts=Vector{Vector{Float64}}(),
            cut_ops=O[],
            fixed_moment_dim=0,
            final_moment_dim=0,
        )
    end

    if show_progress
        println("initial positivity operators:")
        println("    automatic operators I         = 1")
        println("    user-supplied positivity ops  = ", length(initial_operators))
        println("    raw positivity operators      = ", length(raw_initial_pos_ops))
        println("    independent positivity operators = ", length(initial_basis))
        println("    dropped dependent/zero positivity ops = ", length(raw_initial_pos_ops) - length(initial_basis))
        println("    H positivity-span residual    = ", representation_residual(Hop, initial_basis))
        println("initial rho seed operators:")
        println("    raw rho seed operators I,H    = ", length(raw_initial_ops))
    end

    # This is the ONLY call that is allowed to construct/enlarge the moment
    # basis. After this point, initial_space.rho_basis is frozen forever.
    initial_space = try
        build_mixed_product_space(
            Hop,
            initial_basis,
            O[];
            initial_rho_operators=raw_initial_ops,
            tol=tol,
            show_progress=show_progress,
            previous_space=nothing,
            commutator_basis_tol=commutator_basis_tol,
            stationarity_test_ops=stationarity_test_ops,
            linear_constraints=linear_constraints,
        )
    catch err
        println("WARNING: initial fixed moment-space construction failed: ", err)
        Iop = unit(Hop)
        trI = normalized_trace(Iop)
        rho_fallback = abs(trI) > tol ? Iop / trI : Iop
        return (
            rho=rho_fallback,
            energy=NaN,
            lower_bound=NaN,
            primal_energy=real(inner(rho_fallback, Hop)),
            coeffs=Float64[],
            history=Any[(stage=:initial_space, error=string(err))],
            space=nothing,
            initial_basis=initial_basis,
            linear_cuts=Vector{Vector{Float64}}(),
            cut_ops=O[],
            fixed_moment_dim=0,
            final_moment_dim=0,
        )
    end

    initial_sol = try
        solve_mixed_product_sdp(
            Hop,
            initial_space;
            show_progress=show_progress,
            sdp_silent=sdp_silent,
            tol_gap_abs=tol_gap_abs,
            tol_gap_rel=tol_gap_rel,
            tol_feas=tol_feas,
            max_iter=max_iter,
            optimizer=optimizer,
            solver_attributes=initial_solver_attributes,
            commutator_basis_tol=commutator_basis_tol,
            stationarity_test_ops=stationarity_test_ops,
            moment_basis_orthogonality_tol=moment_basis_orthogonality_tol,
            mixed_product_closure_tol=mixed_product_closure_tol,
            exact_constraint_tol=exact_constraint_tol,
            require_certified_closure=require_certified_closure,
            linear_constraints=linear_constraints,
            linear_constraint_imag_tol=linear_constraint_imag_tol,
        )
    catch err
        println("WARNING: initial fixed-moment master SDP failed: ", err)
        nothing
    end

    if initial_sol === nothing || !hasproperty(initial_sol, :model) || !hasproperty(initial_sol, :y)
        println("WARNING: the initial master SDP has no live solution/model. Sequential fixed-moment cuts cannot proceed.")
        Iop = unit(Hop)
        trI = normalized_trace(Iop)
        rho_fallback = abs(trI) > tol ? Iop / trI : Iop
        return (
            rho=rho_fallback,
            energy=NaN,
            lower_bound=NaN,
            primal_energy=real(inner(rho_fallback, Hop)),
            coeffs=Float64[],
            history=Any[(stage=:initial_solve_failure,)],
            space=initial_space,
            initial_basis=initial_basis,
            linear_cuts=Vector{Vector{Float64}}(),
            cut_ops=O[],
            fixed_moment_dim=length(initial_space.rho_basis),
            final_moment_dim=length(initial_space.rho_basis),
        )
    end

    fixed_m = length(initial_space.rho_basis)
    if length(initial_sol.coeffs) != fixed_m || length(initial_sol.y) != fixed_m
        error(
            "Initial fixed-moment invariant failure: rho_basis=$fixed_m, " *
            "coeffs=$(length(initial_sol.coeffs)), y=$(length(initial_sol.y))."
        )
    end

    state = SequentialMixedBootstrapState{O}(
        Hop,
        initial_basis,
        length(initial_basis),
        fixed_m,
        Vector{Vector{Float64}}(),
        Vector{Vector{Float64}}(),
        Any[],
        tol,
        initial_space,
        initial_sol,
        initial_sol.coeffs,
        initial_sol.rho,
        initial_sol.lower_bound,
    )

    println("------------------Initial fixed-moment master SDP solved------------------")
    println("    FIXED dim(y) = ", fixed_m)

    history = Any[(
        stage=:initial,
        round=0,
        energy=initial_sol.lower_bound,
        primal_energy=initial_sol.primal_energy,
        fixed_moment_dim=fixed_m,
        n_initial_operators=length(initial_basis),
        n_linear_constraints=length(linear_constraints),
    )]

    # G_mu and K_alpha are determined only by the frozen V and candidate set S.
    # They are built once and never create master-SDP variables.
    println("    Building candidate-product decomposition...")
    decomposition = build_fixed_moment_candidate_decomposition(
        initial_space,
        candidates;
        ortho_tol=tol,
        basis_dependence_tol=candidate_basis_dependence_tol,
        residual_zero_tol=residual_zero_tol,
        decomposition_tol=residual_decomposition_tol,
        imag_tol=linear_constraint_imag_tol,
        show_progress=show_progress,
    )
    println("    Candidate-product decomposition complete: ")

    if decomposition.max_product_reconstruction_bound > residual_decomposition_tol
        error(
            "Candidate-product decomposition is not certified in V plus the residual basis: " *
            "max sparse residual=$(decomposition.max_product_reconstruction_bound), " *
            "tolerance=$residual_decomposition_tol. Refusing to generate positivity cuts."
        )
    end

    if isempty(decomposition.candidate_basis)
        println("No independent candidate operators survived; returning the initial fixed-moment solution.")
        result = (
            rho=state.last_rho,
            energy=state.last_energy,
            lower_bound=state.last_energy,
            primal_energy=state.last_solution.primal_energy,
            coeffs=state.last_coeffs,
            history=history,
            space=initial_space,
            initial_basis=initial_basis,
            linear_cuts=state.linear_cuts,
            cut_ops=O[],
            sequential_rounds=0,
            fixed_moment_dim=fixed_m,
            final_moment_dim=length(initial_space.rho_basis),
        )
        return return_state ? merge(result, (state=state, decomposition=decomposition)) : result
    end

    current_energy = state.last_energy
    total_added = 0

    for iter in 1:n_rounds
        total_added >= total_cut_limit && begin
            println("Reached max_cuts=$total_cut_limit fixed-moment cuts.")
            break
        end

        println("------------------Fixed-moment sequential round $iter / $n_rounds------------------")

        # Hard invariant: the same space object and same m are used every round.
        current_m = length(state.last_space.rho_basis)
        current_y_dim = length(state.last_solution.y)
        current_coeff_dim = length(state.last_coeffs)
        println("    fixed dim(y) invariant        = ", fixed_m)
        println("    current rho-basis dimension   = ", current_m)
        println("    current JuMP y dimension      = ", current_y_dim)

        if state.last_space !== initial_space ||
           current_m != fixed_m ||
           current_y_dim != fixed_m ||
           current_coeff_dim != fixed_m
            error(
                "Fixed-moment invariant violated in round $iter: " *
                "fixed_m=$fixed_m, rho_basis=$current_m, y=$current_y_dim, coeffs=$current_coeff_dim."
            )
        end

        energy_before = current_energy

        rayleigh = build_hamiltonian_rayleigh_matrices(
            Hop,
            initial_space,
            decomposition.candidate_basis,
            decomposition.product_cache;
            trace_tol=tol,
            show_progress=show_progress,
        )
        rayleigh === nothing && begin
            push!(history, (stage=:rayleigh_failure, round=iter, energy=current_energy))
            break
        end

        aux = solve_closure_constrained_hamiltonian_x_sdp(
            rayleigh.M_I,
            rayleigh.M_H,
            decomposition.K_matrices;
            show_progress=show_progress,
            sdp_silent=sdp_silent,
            tol_gap_abs=tol_gap_abs,
            tol_gap_rel=tol_gap_rel,
            tol_feas=tol_feas,
            max_iter=max_iter,
            optimizer=optimizer,
            solver_attributes=initial_solver_attributes,
            mu_cutoff=hamiltonian_mu_cutoff,
            psd_tol=x_psd_tol,
            feasibility_tol=x_feasibility_tol,
        )

        if !isfinite(aux.mu)
            if aux.mu == Inf
                println(
                    "Auxiliary X-SDP is unbounded above. With singular/semidefinite M_I this means a " *
                    "closure-compatible PSD direction can have zero M_I weight and positive M_H weight, " *
                    "so the formal earliest crossing is t=0. No finite optimizer X* exists to reconstruct a cut."
                )
            else
                println("Auxiliary X-SDP did not produce a finite useful optimum.")
            end
            push!(history, (
                stage=:auxiliary_failure,
                round=iter,
                status=aux.status,
                mu=aux.mu,
                energy=current_energy,
            ))
            break
        end

        if aux.mu <= hamiltonian_mu_cutoff
            println("No useful Hamiltonian-directed closure-compatible cut remains: mu=$(aux.mu).")
            push!(history, (
                stage=:no_positive_mu,
                round=iter,
                mu=aux.mu,
                energy=current_energy,
            ))
            break
        end

        if aux.min_eig_X < -x_psd_tol ||
           abs(aux.MI_residual) > x_feasibility_tol ||
           aux.max_K_residual > x_feasibility_tol
            println(
                "Stopping: the auxiliary X-SDP solution failed the requested numerical certification " *
                "(PSD, Tr(M_I X)=1, or residual cancellation). No cut is inserted."
            )
            push!(history, (
                stage=:auxiliary_certification_failure,
                round=iter,
                mu=aux.mu,
                min_eig_X=aux.min_eig_X,
                MI_residual=aux.MI_residual,
                max_K_residual=aux.max_K_residual,
                energy=current_energy,
            ))
            break
        end

        cut = reconstruct_fixed_moment_sos_cut(
            decomposition,
            aux.X;
            closure_tol=residual_decomposition_tol,
            imag_tol=linear_constraint_imag_tol,
            show_progress=show_progress,
        )

        if cut.closure_residual_bound > residual_decomposition_tol ||
           cut.max_g_imag > linear_constraint_imag_tol
            println(
                "Stopping: reconstructed Q(X*) is not certified inside the fixed moment span. " *
                "No master-SDP cut is inserted."
            )
            push!(history, (
                stage=:cut_closure_failure,
                round=iter,
                mu=aux.mu,
                closure_residual_norm=cut.closure_residual_norm,
                closure_residual_bound=cut.closure_residual_bound,
                max_g_imag=cut.max_g_imag,
                energy=current_energy,
            ))
            break
        end

        g = cut.g
        gnorm = LinearAlgebra.norm(g)
        cut_value_before = dot(g, state.last_coeffs)
        violated_before = cut_value_before < -violation_tol

        println("fixed-moment positivity-cut diagnostics:")
        println("    E_k                            = ", energy_before)
        println("    mu_k                           = ", aux.mu)
        println("    t_cross,k                      = ", aux.crossing_time)
        println("    min eig(X*)                    = ", aux.min_eig_X)
        println("    Tr(M_I X*) - 1                 = ", aux.MI_residual)
        println("    max |Tr(K_alpha X*)|           = ", aux.max_K_residual)
        println("    ||Q(X*) - sum g_mu B_mu||      = ", cut.closure_residual_norm)
        println("    sparse closure residual        = ", cut.closure_residual_bound)
        println("    ||g||_2                        = ", gnorm)
        println("    L_y*(Q(X*)) before cut         = ", cut_value_before)
        println("    current optimizer violates cut = ", violated_before)

        if gnorm <= cut_zero_tol
            println("Stopping: the X-SDP produced a numerically zero fixed-moment coefficient vector g.")
            push!(history, (
                stage=:zero_cut,
                round=iter,
                mu=aux.mu,
                crossing_time=aux.crossing_time,
                energy=current_energy,
            ))
            break
        end

        duplicate, _ = _is_duplicate_positive_cut(
            state,
            g;
            zero_tol=cut_zero_tol,
            duplicate_tol=duplicate_cut_tol,
        )
        if duplicate
            println(
                "Stopping: the X-SDP rediscovered an existing cut. With fixed V, fixed S, and fixed " *
                "Q_I/Q_H, the pricing SDP itself is iteration-independent unless the candidate set or pricing rule changes."
            )
            push!(history, (
                stage=:duplicate_cut,
                round=iter,
                mu=aux.mu,
                crossing_time=aux.crossing_time,
                cut_value_before=cut_value_before,
                energy=current_energy,
            ))
            break
        end

        resolved = add_fixed_moment_cut_and_resolve!(
            state,
            g;
            show_progress=show_progress,
            cut_zero_tol=cut_zero_tol,
            duplicate_cut_tol=duplicate_cut_tol,
        )
        resolved === nothing && begin
            push!(history, (
                stage=:master_resolve_failure,
                round=iter,
                mu=aux.mu,
                energy=current_energy,
            ))
            break
        end
        resolved.duplicate && begin
            push!(history, (
                stage=:duplicate_cut,
                round=iter,
                mu=aux.mu,
                energy=current_energy,
            ))
            break
        end

        total_added += 1
        current_energy = state.last_energy
        cut_value_after = dot(g, state.last_coeffs)
        energy_improvement = current_energy - energy_before

        # Re-check the hard invariant after the master SDP has been re-solved.
        final_round_m = length(state.last_space.rho_basis)
        final_round_y = length(state.last_solution.y)
        if final_round_m != fixed_m || final_round_y != fixed_m
            error(
                "Fixed-moment invariant violated after round $iter: " *
                "fixed_m=$fixed_m, rho_basis=$final_round_m, y=$final_round_y."
            )
        end

        println("    E_{k+1}                        = ", current_energy)
        println("    energy improvement             = ", energy_improvement)
        println("    L_y(Q(X*)) after cut           = ", cut_value_after)
        println("    dim(y) after re-solve          = ", final_round_y, " (UNCHANGED)")

        push!(history, (
            stage=:round,
            round=iter,
            energy_before=energy_before,
            energy=current_energy,
            energy_improvement=energy_improvement,
            mu=aux.mu,
            crossing_time=aux.crossing_time,
            min_eig_X=aux.min_eig_X,
            MI_residual=aux.MI_residual,
            max_K_residual=aux.max_K_residual,
            closure_residual_norm=cut.closure_residual_norm,
            closure_residual_bound=cut.closure_residual_bound,
            cut_value_before=cut_value_before,
            cut_violated_before=violated_before,
            cut_value_after=cut_value_after,
            fixed_moment_dim=fixed_m,
            final_moment_dim=final_round_m,
        ))

        if energy_improvement < energy_improvement_tol
            println(
                "Stopping: energy improvement $energy_improvement is below " *
                "energy_improvement_tol=$energy_improvement_tol."
            )
            break
        end
    end

    final_m = length(state.last_space.rho_basis)
    final_y_dim = length(state.last_solution.y)
    if final_m != fixed_m || final_y_dim != fixed_m
        error(
            "Final fixed-moment invariant failed: fixed_m=$fixed_m, " *
            "rho_basis=$final_m, y=$final_y_dim."
        )
    end

    println("------------------Fixed-moment sequential bootstrap finished------------------")
    println("    initial dim(y) = ", fixed_m)
    println("    final dim(y)   = ", final_y_dim)
    println("    invariant      = ", fixed_m == final_y_dim ? "UNCHANGED" : "VIOLATED")

    result = (
        rho=state.last_rho,
        energy=state.last_energy,
        lower_bound=state.last_energy,
        primal_energy=state.last_solution.primal_energy,
        coeffs=state.last_coeffs,
        history=history,
        space=initial_space,
        initial_basis=initial_basis,
        linear_cuts=state.linear_cuts,
        cut_ops=O[],  # deliberately empty: no A_bad is appended to the positivity basis
        sequential_rounds=n_rounds,
        max_fixed_moment_cuts=total_cut_limit,
        cuts_added=length(state.linear_cuts),
        fixed_moment_dim=fixed_m,
        final_moment_dim=final_m,
        candidate_decomposition=decomposition,
    )

    return return_state ? merge(result, (state=state,)) : result
end




orb(i::Int, s::Int) = 2 * i + s 
function Hubbard(L::Int, t::Number, U::Number)
    H = zero(FermionOperator{UInt64}())

    # Hopping: -t * Σ_{i,s} ( c†_{i,s} c_{i+1,s} + c†_{i+1,s} c_{i,s} ), PBC
    for i in 0:L-1
        ip1 = (i + 1) % L
        for s in (0, 1)
            j = orb(i, s)
            jp = orb(ip1, s)
            H -= t * (cdag(j) * c(jp) + cdag(jp) * c(j))
        end
    end

    # On-site interaction: U * Σ_i n_{i,↑} n_{i,↓}
    for i in 0:L-1
        jdn = orb(i, 0)
        jup = orb(i, 1)
        H += U * (n(jdn) * n(jup))
    end
    return H
end

# ---------------------------------------------------------------------
# Transverse-field Ising model:
#
#     H = -J * sum_i Z_i Z_{i+1} - g * sum_i X_i
#
# Site convention: sites are 0, 1, ..., L-1.
# This matches px(i), pz(i) in OperatorAlgebra.jl.
# ---------------------------------------------------------------------

function TFIM(L::Int, J::Number=1.0, g::Number=1.0; periodic::Bool=true)
    if L < 1 || L > 64
        println("WARNING: TFIM received L=$L, but UInt64 PauliOperator requires 1 <= L <= 64. Returning the zero Hamiltonian.")
        return zero(PauliOperator{UInt64})
    end

    Htfim = zero(PauliOperator{UInt64})

    # Ising interaction: -J * Z_i Z_{i+1}
    if periodic
        for i in 0:L-1
            j = (i + 1) % L
            i == j && continue
            Htfim += (-J) * (pz(i) * pz(j))
        end
    else
        for i in 0:L-2
            Htfim += (-J) * (pz(i) * pz(i + 1))
        end
    end

    # Transverse field: -g * X_i
    for i in 0:L-1
        Htfim += (-g) * px(i)
    end

    return Htfim
end

function tfim_global_parity(L::Int)
    if L < 1 || L > 64
        println("WARNING: tfim_global_parity received L=$L, but 1 <= L <= 64 is required. Returning the identity operator.")
        return unit(PauliOperator{UInt64})
    end

    P = unit(PauliOperator{UInt64})
    for i in 0:L-1
        P = P * px(i)
    end

    return hermitian_part(P)
end

function tfim_wrong_parity_constraint(L::Int, p::Integer)
    puse = p
    if p != 1 && p != -1
        puse = p >= 0 ? 1 : -1
        println("WARNING: parity sector p=$p is invalid. Using p=$puse and continuing.")
    end

    Iop = unit(PauliOperator{UInt64})
    P = tfim_global_parity(L)
    return hermitian_part((Iop - puse * P) / 2)
end

L = 10
H2 = TFIM(L, 1.0, 1.0; periodic=true)


candidates_test = PauliOperator{UInt64}[]
initial_operators_test = PauliOperator{UInt64}[]
Iop = unit(PauliOperator{UInt64})
max_local_range = 2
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

        all_identity = true
        for a in 1:r
            if word[a] != 0
                all_identity = false
                break
            end
        end
        all_identity && continue

        if r > 1 && (word[1] == 0 || word[end] == 0)
            continue
        end

        nstarts = periodic_local ? L : L - r + 1
        nstarts <= 0 && continue

        for start in 0:nstarts-1
            A = Iop

            for a in 1:r
                site = periodic_local ? ((start + a - 1) % L) : (start + a - 1)

                if word[a] == 1
                    A = A * px(site)
                elseif word[a] == 2
                    A = A * py(site)
                elseif word[a] == 3
                    A = A * pz(site)
                end
            end

            push!(initial_operators_test, hermitian_part(A))
        end
    end
end
"""
# Add any user-chosen initial positivity operators here.
# These operators are inserted into the initial positivity basis together with I.
# H remains a rho-basis seed and is not inserted as a positivity operator.
initial_operators_test = let
    candidates = PauliOperator{UInt64}[]

    Sz  = zero(PauliOperator{UInt64})
    Sy  = zero(PauliOperator{UInt64})
    Sx  = zero(PauliOperator{UInt64})
    Szz = zero(PauliOperator{UInt64})
    Szy = zero(PauliOperator{UInt64})
    Syy = zero(PauliOperator{UInt64})

    for i in 0:L-1
        ip1 = (i + 1) % L

        Sz  += pz(i)
        Sy  += py(i)
        Sx  += px(i)

        Szz += pz(i) * pz(ip1)
        Szy += pz(i) * py(ip1) + py(i) * pz(ip1)
        Syy += py(i) * py(ip1)
    end

    seeds = PauliOperator{UInt64}[Sz, Sy, Sx, Szz, Szy, Syy]

    for (seed_index, S) in enumerate(seeds)
        A_plus = hermitian_part(H2 * S)
        norm(A_plus) > 1e-10 && push!(candidates, A_plus)

        # Do not include A_minus for Sx or Szz.
        # These are seed indices 3 and 4 and satisfy an exact linear dependence.
        if seed_index != 3 && seed_index != 4
            A_minus = antihermitian_part_as_hermitian(H2 * S)
            norm(A_minus) > 1e-10 && push!(candidates, A_minus)
        end
    end

    println("new candidate count = ", length(candidates))

    for (a, A) in enumerate(candidates)
        rel_comm = norm(commutate(A, H2)) /
                   max(norm(A) * norm(H2), eps(Float64))

        println(
            "candidate ",
            a,
            " relative commutator with H = ",
            rel_comm,
        )
    end

    candidates
end
"""


println("================ RUNNING INITIAL SDP ONLY ================")
println("NOTE: this block intentionally does NOT call any sequential/candidate X-SDP machinery.")

# Construct exactly the requested initial SDP:
#   1. The positivity operators are ONLY P = initial_operators_test.
#      Neither I nor H is inserted into the positivity list.
#   2. The rho/moment basis is seeded by I and H, then enlarged by the
#      Hermitian and anti-Hermitian components of every P_j^dagger P_k.
#   3. The SDP imposes only M_jk(y)=L(P_j^dagger P_k) >= 0, Tr(rho)=1,
#      and minimizes L(H). No stationarity or parity/equality constraints are imposed.
raw_initial_ops_test = PauliOperator{UInt64}[unit(H2), H2]
initial_basis_test = copy(initial_operators_test)

println("actual initial basis diagnostics:")
println("    requested positivity operators P = initial_operators_test only")
println("    raw rho seed operators [I,H]     = ", length(raw_initial_ops_test))
println("    positivity operators P           = ", length(initial_basis_test))
println("    I is added only to rho basis      = true")
println("    H is added only to rho basis      = true")

initial_space_test = build_mixed_product_space(
    H2,
    initial_basis_test,
    PauliOperator{UInt64}[];
    initial_rho_operators=raw_initial_ops_test,
    tol=1e-12,
    show_progress=true,
    previous_space=nothing,
    commutator_basis_tol=1e-12,
    stationarity_test_ops=nothing,
    impose_stationarity=false,
    linear_constraints=PauliOperator{UInt64}[],
)



closure_audit_test = certify_mixed_product_closure(H2, initial_space_test; tolerance=1e-8)
closure_audit_test.certified || error(
    "The Q basis does not close all P_j^dagger P_k products within tolerance."
)
println("requested-construction audit:")
println("    positivity count P            = ", length(initial_space_test.pos_basis))
println("    Hermitian moment count Q      = ", length(initial_space_test.rho_basis))
println("    OPE shape (P,P,Q)             = ", size(initial_space_test.ope))
println("    product closure certified     = ", closure_audit_test.certified)
println("    no stationarity constraints   = true")
println("    no external equalities        = true")

ti=time()
initial_unboundedness_certificate = certify_initial_sdp_unboundedness(
    H2,
    initial_space_test;
    commutator_basis_tol=1e-12,
    stationarity_test_ops=nothing,
    impose_stationarity=false,
    moment_basis_orthogonality_tol=1e-8,
    exact_constraint_tol=1e-12,
    linear_constraints=PauliOperator{UInt64}[],
    linear_constraint_imag_tol=1e-10,
    null_svd_tol=1e-10,
    certificate_tol=1e-7,
    run_general_recession_test=true,
    optimizer=SDP_OPTIMIZER,
    show_progress=true,
    sdp_silent=true,
)
println("initial unboundedness test completed in ", time() - ti, " seconds."
)
size(initial_unboundedness_certificate.stationarity_matrix, 1) == 0 || error(
    "The unboundedness test unexpectedly imposed stationarity rows."
)
size(initial_unboundedness_certificate.linear_constraint_matrix, 1) == 0 || error(
    "The unboundedness test unexpectedly imposed external equality rows."
)

println("\nNow solving the same INITIAL SDP once, only to compare the solver status with the independent certificate.")
initial_solution_test = solve_mixed_product_sdp(
    H2,
    initial_space_test;
    show_progress=true,
    sdp_silent=false,
    tol_gap_abs=1e-8,
    tol_gap_rel=1e-8,
    tol_feas=1e-8,
    max_iter=2_000_000,
    optimizer=SDP_OPTIMIZER,
    commutator_basis_tol=1e-12,
    stationarity_test_ops=nothing,
    impose_stationarity=false,
    moment_basis_orthogonality_tol=1e-8,
    mixed_product_closure_tol=1e-8,
    exact_constraint_tol=1e-12,
    require_certified_closure=true,
    linear_constraints=PauliOperator{UInt64}[],
    linear_constraint_imag_tol=1e-10,
)

if initial_solution_test !== nothing
    size(initial_solution_test.stationarity_matrix, 1) == 0 || error(
        "The initial SDP unexpectedly imposed stationarity rows."
    )
    size(initial_solution_test.linear_constraint_matrix, 1) == 0 || error(
        "The initial SDP unexpectedly imposed external equality rows."
    )
end

println("\nINITIAL-ONLY SUMMARY")
println("    certified_unbounded          = ", initial_unboundedness_certificate.certified_unbounded)
println("    exact_null_certified         = ", initial_unboundedness_certificate.exact_null_certified)
println("    constraint-map rank/nullity  = ",
    initial_unboundedness_certificate.constraint_map_rank, "/",
    initial_unboundedness_certificate.nullity)
println("    H positivity-span residual   = ", initial_unboundedness_certificate.H_positivity_span_residual)
println("    initial solver returned point= ", initial_solution_test !== nothing)
println("===========================================================")
