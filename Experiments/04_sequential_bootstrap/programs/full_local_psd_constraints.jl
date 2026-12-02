using LinearAlgebra
using JuMP
using MosekTools
import MathOptInterface as MOI

include(joinpath(@__DIR__, "..", "..", "OperatorAlgebra.jl"))

const SDP_OPTIMIZER = MosekTools.Optimizer

normalized_trace(A::Operator) = real(trace(A))

struct PauliOPE
    index::Matrix{Int}
    coefficient::Matrix{ComplexF64}
    moment_count::Int
end

struct TwoSiteRegion
    sites::NTuple{2,Int}
    q_index::Matrix{Int}
end

const PAULI_MATRICES = (
    ComplexF64[1 0; 0 1],
    ComplexF64[0 1; 1 0],
    ComplexF64[0 -im; im 0],
    ComplexF64[1 0; 0 -1],
)

const TWO_SITE_PAULI_MATRICES = [
    kron(PAULI_MATRICES[a], PAULI_MATRICES[b])
    for a in 1:4, b in 1:4
]

@inline function single_pauli_term(A::PauliOperator)
    length(A.terms) == 1 || throw(ArgumentError(
        "expected a single Pauli string, found $(length(A.terms)) terms"
    ))
    return first(A.terms)
end

@inline pauli_string(k::PKey{T}) where {T<:Unsigned} =
    PauliOperator{T}(Dict{PKey{T},ComplexF64}(k => 1.0 + 0im))

"""
    build_product_closure(operator_set; seed_operators=[], tol=1e-12,
                          show_progress=false)

Build every product `Pᵢ†Pⱼ`. The returned moment basis `rho_basis` consists of
individual Pauli strings, never orthogonalized linear combinations.

All positivity operators must themselves be single Pauli strings. Seed
operators may be sums, but every seed term must already lie in the product
span. This prevents unconstrained moment variables from being introduced.
"""
function build_product_closure(
    operator_set::AbstractVector{PauliOperator{T}};
    seed_operators::AbstractVector{PauliOperator{T}}=PauliOperator{T}[],
    tol::Float64=1e-12,
    show_progress::Bool=false,
) where {T<:Unsigned}
    isempty(operator_set) && throw(ArgumentError("operator_set must be nonempty"))

    for P in operator_set
        pair = single_pauli_term(P)
        abs(pair.second) > tol || throw(ArgumentError(
            "operator_set contains a numerically zero Pauli string"
        ))
    end

    p = length(operator_set)
    products = Matrix{PauliOperator{T}}(undef, p, p)
    keys = Set{PKey{T}}()

    adjoints = PauliOperator{T}[H(P) for P in operator_set]
    @inbounds for i in 1:p
        for j in i:p
            A = adjoints[i] * operator_set[j]
            pair = single_pauli_term(A)
            abs(pair.second) > tol || error("P[$i]†P[$j] vanished numerically")

            products[i, j] = A
            products[j, i] = i == j ? A : H(A)
            push!(keys, pair.first)
        end
    end

    for (seed_index, A) in pairs(seed_operators)
        for (k, c) in A.terms
            abs(c) > tol || continue
            k in keys || error(
                "seed operator $seed_index contains a Pauli string outside " *
                "span{P_i†P_j}; adding it would create an unconstrained moment"
            )
        end
    end

    isempty(keys) && error("fixed moment basis is empty")
    sorted_keys = sort!(collect(keys); by=k -> (k.x, k.z))
    rho_basis = PauliOperator{T}[pauli_string(k) for k in sorted_keys]

    if show_progress
        println("product closure: positivity=$p, Pauli moments=$(length(rho_basis))")
    end

    return rho_basis, products
end

"""
    build_ope(rho_basis, products; show_progress=false)

For Pauli-string positivity operators, every product has the exact form

    Pᵢ†Pⱼ = coefficient[i,j] * Q[index[i,j]].

This sparse representation replaces the dense three-index OPE tensor.
"""
function build_ope(
    rho_basis::AbstractVector{PauliOperator{T}},
    products::AbstractMatrix{PauliOperator{T}};
    tol::Float64=1e-12,
    show_progress::Bool=false,
) where {T<:Unsigned}
    isempty(rho_basis) && throw(ArgumentError("rho_basis must be nonempty"))
    size(products, 1) == size(products, 2) ||
        throw(DimensionMismatch("products must be square"))

    basis_index = Dict{PKey{T},Int}()
    for (mu, Q) in pairs(rho_basis)
        pair = single_pauli_term(Q)
        abs(pair.second - 1) <= tol || throw(ArgumentError(
            "rho_basis[$mu] is not a unit-coefficient Pauli string"
        ))
        haskey(basis_index, pair.first) && error("duplicate Pauli string in rho_basis")
        basis_index[pair.first] = mu
    end

    p = size(products, 1)
    index = Matrix{Int}(undef, p, p)
    coefficient = Matrix{ComplexF64}(undef, p, p)
    max_residual = 0.0

    @inbounds for i in 1:p, j in 1:p
        pair = single_pauli_term(products[i, j])
        mu = get(basis_index, pair.first, 0)
        mu == 0 && error("product P[$i]†P[$j] is absent from rho_basis")

        index[i, j] = mu
        coefficient[i, j] = pair.second

        if show_progress
            reconstructed = pair.second * rho_basis[mu]
            residual = norm(products[i, j] - reconstructed) /
                       max(norm(products[i, j]), eps(Float64))
            max_residual = max(max_residual, residual)
        end
    end

    ope = PauliOPE(index, coefficient, length(rho_basis))

    if show_progress
        println("OPE: Gram size=$(p)x$(p), stored entries=$(p^2), max residual=$max_residual")
    end

    return ope
end


function pauli_expansion(
    rho_basis::AbstractVector{PauliOperator{T}},
    coefficients::AbstractVector{<:Number};
    tol::Float64=1e-14,
) where {T<:Unsigned}
    length(rho_basis) == length(coefficients) || throw(DimensionMismatch(
        "basis and coefficient lengths differ"
    ))

    terms = Dict{PKey{T},ComplexF64}()
    for mu in eachindex(rho_basis, coefficients)
        c = ComplexF64(coefficients[mu])
        abs(c) > tol || continue
        pair = single_pauli_term(rho_basis[mu])
        terms[pair.first] = c * pair.second
    end
    return PauliOperator{T}(terms)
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
    build_sdp_model(H, rho_basis, ope; ...)

Build the fixed-moment SDP once. Sequential cuts are later appended directly
to this same JuMP model.
"""
function build_sdp_model(
    Hop::PauliOperator{T},
    rho_basis::AbstractVector{PauliOperator{T}},
    ope::PauliOPE;
    show_progress::Bool=false,
    sdp_silent::Bool=false,
    tol_gap_rel::Float64=1e-8,
    tol_feas::Float64=1e-8,
    max_iter::Int=200_000,
    optimizer=SDP_OPTIMIZER,
    set_mosek_attributes::Bool=true,
) where {T<:Unsigned}
    m = length(rho_basis)
    p = size(ope.index, 1)

    size(ope.index) == (p, p) || error("invalid OPE index dimensions")
    size(ope.coefficient) == (p, p) || error("invalid OPE coefficient dimensions")
    ope.moment_count == m || throw(DimensionMismatch(
        "OPE was built for $(ope.moment_count) moments, but rho_basis has $m"
    ))

    trace_coeffs = Float64[normalized_trace(Q) for Q in rho_basis]
    energy_coeffs = Float64[real(inner(Q, Hop)) for Q in rho_basis]

    count(x -> abs(x) > 1e-12, trace_coeffs) == 1 || error(
        "rho_basis must contain exactly one identity Pauli string"
    )
    reconstructed_H = pauli_expansion(rho_basis, energy_coeffs)
    norm(Hop - reconstructed_H) <= 1e-9 ||
        error("Hamiltonian is not contained in rho_basis")

    model = Model(optimizer)
    sdp_silent && set_silent(model)
    set_mosek_attributes && configure_mosek!(
        model;
        tol_gap_rel=tol_gap_rel,
        tol_feas=tol_feas,
        max_iter=max_iter,
    )

    @variable(model, y[1:m])
    @expression(model, gram_re[i=1:p, j=1:p],
        real(ope.coefficient[i, j]) * y[ope.index[i, j]]
    )
    @expression(model, gram_im[i=1:p, j=1:p],
        imag(ope.coefficient[i, j]) * y[ope.index[i, j]]
    )

    gram = [gram_re -gram_im; gram_im gram_re]
    @constraint(model, Symmetric(gram) in PSDCone())
    @constraint(model, dot(trace_coeffs, y) == 1.0)
    @objective(model, Min, dot(energy_coeffs, y))

    show_progress && println(
        "SDP model: variables=$m, complex Gram=$(p)x$(p), real PSD=$(2p)x$(2p)"
    )

    return (
        model=model,
        y=y,
        rho_basis=rho_basis,
        ope=ope,
        trace_coeffs=trace_coeffs,
        energy_coeffs=energy_coeffs,
        tol_gap_rel=tol_gap_rel,
        tol_feas=tol_feas,
        cuts=Vector{Vector{Float64}}(),
        cut_constraints=Any[],
        local_psd_regions=TwoSiteRegion[],
        local_psd_constraints=Any[],
    )
end

function add_cut!(state, cut::AbstractVector{<:Real})
    m = length(state.rho_basis)
    length(cut) == m || throw(DimensionMismatch(
        "cut has length $(length(cut)); expected $m"
    ))

    cut_vector = Float64.(cut)
    all(isfinite, cut_vector) || throw(ArgumentError("cut contains non-finite coefficients"))
    support = findall(c -> abs(c) > 1e-14, cut_vector)
    isempty(support) && throw(ArgumentError("zero sequential cut is invalid"))

    model = state.model
    y = state.y
    constraint = @constraint(
        model,
        sum(cut_vector[mu] * y[mu] for mu in support) >= 0.0,
    )
    push!(state.cuts, cut_vector)
    push!(state.cut_constraints, constraint)
    return constraint
end

function solve_sdp!(state; show_progress::Bool=false)
    model = state.model
    optimize!(model)

    termination = termination_status(model)
    pstat = primal_status(model)
    dstat = dual_status(model)
    feasible = (pstat == MOI.FEASIBLE_POINT || pstat == MOI.NEARLY_FEASIBLE_POINT) &&
               has_values(model)

    if !feasible
        show_progress && println(
            "SDP failed: termination=$termination, primal=$pstat, dual=$dstat"
        )
        return nothing
    end

    coeffs = Float64.(value.(state.y))
    all(isfinite, coeffs) || error("solver returned non-finite moment values")

    primal_energy = dot(state.energy_coeffs, coeffs)
    energy_bound = try
        Float64(objective_bound(model))
    catch error_object
        error("optimizer did not provide an objective bound: $error_object")
    end
    isfinite(energy_bound) || error("optimizer returned a non-finite objective bound")

    gap_slack = max(
        100 * state.tol_feas,
        10 * state.tol_gap_rel * max(1.0, abs(primal_energy), abs(energy_bound)),
    )
    energy_bound <= primal_energy + gap_slack || error(
        "dual lower bound exceeds the primal objective beyond solver tolerance"
    )

    for mu in eachindex(state.y, coeffs)
        set_start_value(state.y[mu], coeffs[mu])
    end

    rho = pauli_expansion(state.rho_basis, coeffs)
    p = size(state.ope.index, 1)
    moment_matrix = Matrix{ComplexF64}(undef, p, p)
    @inbounds for i in 1:p, j in 1:p
        moment_matrix[i, j] =
            state.ope.coefficient[i, j] * coeffs[state.ope.index[i, j]]
    end
    moment_matrix = (moment_matrix + adjoint(moment_matrix)) / 2

    cut_values = Float64[dot(cut, coeffs) for cut in state.cuts]
    trace_value = dot(state.trace_coeffs, coeffs)
    normalization_residual = abs(trace_value - 1.0)
    gram_minimum_eigenvalue = eigmin(Hermitian(moment_matrix))
    minimum_local_eig = isempty(state.local_psd_regions) ? NaN :
        minimum_local_eigenvalue(coeffs, state.local_psd_regions)

    if show_progress
        println(
            "SDP: status=$termination, lower bound=$energy_bound, " *
            "primal objective=$primal_energy, cuts=$(length(state.cuts)), " *
            "local PSD blocks=$(length(state.local_psd_regions))"
        )
        println(
            "     normalization residual=$normalization_residual, " *
            "Gram min eig=$gram_minimum_eigenvalue"
        )
        !isempty(state.local_psd_regions) && println(
            "     minimum local min eig=$minimum_local_eig"
        )
        !isempty(cut_values) && println("     minimum cut value=$(minimum(cut_values))")
    end

    return (
        rho=rho,
        energy=energy_bound,
        bound=energy_bound,
        primal_energy=primal_energy,
        coeffs=coeffs,
        moment_matrix=moment_matrix,
        cut_values=cut_values,
        normalization_residual=normalization_residual,
        gram_minimum_eigenvalue=gram_minimum_eigenvalue,
        local_minimum_eigenvalue=minimum_local_eig,
        termination_status=termination,
        primal_status=pstat,
        dual_status=dstat,
    )
end

@inline function site_pauli(::Type{T}, code::Int, site::Int) where {T<:Unsigned}
    code == 0 && return unit(PauliOperator{T})
    code == 1 && return px(T, site)
    code == 2 && return py(T, site)
    code == 3 && return pz(T, site)
    throw(ArgumentError("Pauli code must be 0, 1, 2, or 3"))
end

"""
    build_two_site_regions(rho_basis, regions; show_progress=false)

Precompute the 16 fixed-moment indices required to reconstruct the two-qubit
pseudo-density matrix on every requested region.
"""
function build_two_site_regions(
    rho_basis::AbstractVector{PauliOperator{T}},
    regions::AbstractVector{<:Tuple{Int,Int}};
    show_progress::Bool=false,
) where {T<:Unsigned}
    isempty(regions) && throw(ArgumentError("regions must be nonempty"))

    basis_index = Dict{PKey{T},Int}()
    for (mu, Q) in pairs(rho_basis)
        pair = single_pauli_term(Q)
        haskey(basis_index, pair.first) && error("duplicate Pauli string in rho_basis")
        basis_index[pair.first] = mu
    end

    region_data = TwoSiteRegion[]
    seen = Set{Tuple{Int,Int}}()

    for (i, j) in regions
        i >= 0 && j >= 0 || throw(ArgumentError("site indices must be nonnegative"))
        i != j || throw(ArgumentError("a two-site region requires distinct sites"))

        canonical = minmax(i, j)
        canonical in seen && throw(ArgumentError("duplicate two-site region $canonical"))
        push!(seen, canonical)

        q_index = Matrix{Int}(undef, 4, 4)
        for a in 0:3, b in 0:3
            word = site_pauli(T, a, i) * site_pauli(T, b, j)
            pair = single_pauli_term(word)
            abs(pair.second - 1) <= 1e-12 || error(
                "unexpected phase in local Pauli word on region ($i,$j)"
            )

            mu = get(basis_index, pair.first, 0)
            mu == 0 && error(
                "rho_basis is missing local moment code ($a,$b) on region ($i,$j)"
            )
            q_index[a + 1, b + 1] = mu
        end

        push!(region_data, TwoSiteRegion((i, j), q_index))
    end

    show_progress && println("local regions: $(length(region_data)), moments per region=16")
    return region_data
end

function local_pseudo_density(coeffs::AbstractVector{<:Real}, region::TwoSiteRegion)
    rho = zeros(ComplexF64, 4, 4)
    @inbounds for a in 1:4, b in 1:4
        rho .+= (Float64(coeffs[region.q_index[a, b]]) / 4) .* TWO_SITE_PAULI_MATRICES[a, b]
    end
    return (rho + adjoint(rho)) / 2
end

function minimum_local_eigenvalue(
    coeffs::AbstractVector{<:Real},
    regions::AbstractVector{TwoSiteRegion},
)
    isempty(regions) && throw(ArgumentError("regions must be nonempty"))
    return minimum(
        eigmin(Hermitian(local_pseudo_density(coeffs, region)))
        for region in regions
    )
end

"""
    add_two_site_psd_constraints!(state, regions; show_progress=false)

Impose `rho_R(y) >= 0` for every two-site region `R` using the existing sixteen
Pauli moments on that region. Each complex `4 x 4` Hermitian constraint is
represented as an equivalent real `8 x 8` PSD constraint. No moment variables
or OPE entries are added.
"""
function add_two_site_psd_constraints!(
    state,
    regions::AbstractVector{TwoSiteRegion};
    show_progress::Bool=false,
)
    isempty(regions) && throw(ArgumentError("regions must be nonempty"))

    model = state.model
    y = state.y
    existing = Set(minmax(region.sites...) for region in state.local_psd_regions)
    added = 0

    for region in regions
        canonical = minmax(region.sites...)
        canonical in existing && throw(ArgumentError(
            "two-site PSD constraint already exists for region $canonical"
        ))

        rho_re = [AffExpr(0.0) for _ in 1:4, _ in 1:4]
        rho_im = [AffExpr(0.0) for _ in 1:4, _ in 1:4]

        @inbounds for a in 1:4, b in 1:4
            mu = region.q_index[a, b]
            pauli_matrix = TWO_SITE_PAULI_MATRICES[a, b]

            for row in 1:4, col in 1:4
                coefficient_re = real(pauli_matrix[row, col]) / 4
                coefficient_im = imag(pauli_matrix[row, col]) / 4

                coefficient_re == 0 || add_to_expression!(
                    rho_re[row, col], coefficient_re, y[mu]
                )
                coefficient_im == 0 || add_to_expression!(
                    rho_im[row, col], coefficient_im, y[mu]
                )
            end
        end

        realified_rho = [rho_re -rho_im; rho_im rho_re]
        constraint = @constraint(model, Symmetric(realified_rho) in PSDCone())

        push!(state.local_psd_regions, region)
        push!(state.local_psd_constraints, constraint)
        push!(existing, canonical)
        added += 1
    end

    show_progress && println(
        "two-site PSD: added=$added, total=$(length(state.local_psd_regions)), " *
        "real block size=8x8"
    )
    return nothing
end

function find_most_negative_region(
    coeffs::AbstractVector{<:Real},
    regions::AbstractVector{TwoSiteRegion},
)
    isempty(regions) && throw(ArgumentError("regions must be nonempty"))

    best_index = 0
    best_value = Inf
    best_vector = ComplexF64[]
    best_rho = zeros(ComplexF64, 4, 4)

    for (r, region) in pairs(regions)
        rho = local_pseudo_density(coeffs, region)
        abs(real(LinearAlgebra.tr(rho)) - 1.0) <= 1e-7 || error(
            "local pseudo-density matrix on $(region.sites) is not normalized"
        )
        eig = eigen(Hermitian(rho))
        value = eig.values[1]

        if value < best_value
            best_index = r
            best_value = value
            best_vector = Vector{ComplexF64}(eig.vectors[:, 1])
            best_rho = rho
        end
    end

    return (
        region_index=best_index,
        sites=regions[best_index].sites,
        eigenvalue=best_value,
        eigenvector=best_vector,
        rho=best_rho,
    )
end

"""
    build_projector_cut(rho_basis, region, eigenvector; ...)

Convert `|v><v|` into one linear inequality `cut' * y >= 0` using only the
existing 16 moments on the selected two-site region.
"""
function build_projector_cut(
    rho_basis::AbstractVector{PauliOperator{T}},
    region::TwoSiteRegion,
    eigenvector::AbstractVector{<:Number};
    coefficient_tol::Float64=1e-13,
) where {T<:Unsigned}
    length(eigenvector) == 4 || throw(DimensionMismatch(
        "two-site eigenvector must have length 4"
    ))

    v = ComplexF64.(eigenvector)
    nrm = LinearAlgebra.norm(v)
    nrm > 0 || throw(ArgumentError("eigenvector must be nonzero"))
    v ./= nrm
    projector = v * adjoint(v)

    cut = zeros(Float64, length(rho_basis))
    reconstructed_projector = zeros(ComplexF64, 4, 4)
    @inbounds for a in 1:4, b in 1:4
        overlap = LinearAlgebra.tr(TWO_SITE_PAULI_MATRICES[a, b] * projector)
        abs(imag(overlap)) <= 1e-12 || error("projector has a non-real Pauli coefficient")
        coefficient = real(overlap) / 4
        abs(coefficient) > coefficient_tol || continue
        cut[region.q_index[a, b]] += coefficient
        reconstructed_projector .+= coefficient .* TWO_SITE_PAULI_MATRICES[a, b]
    end

    projector_operator = pauli_expansion(
        rho_basis,
        cut;
        tol=coefficient_tol,
    )

    matrix_residual = LinearAlgebra.norm(projector * projector - projector)
    expansion_residual = LinearAlgebra.norm(reconstructed_projector - projector)
    return (
        coefficients=cut,
        projector=projector,
        operator=projector_operator,
        matrix_residual=matrix_residual,
        expansion_residual=expansion_residual,
    )
end

function same_cut(a::AbstractVector{<:Real}, b::AbstractVector{<:Real}; tol::Float64)
    na = LinearAlgebra.norm(a)
    nb = LinearAlgebra.norm(b)
    (na > 0 && nb > 0) || return false
    return LinearAlgebra.norm(a / na - b / nb) <= tol
end

"""
    sequential_bootstrap(H, rho_basis, ope, regions; ...)

Repeatedly solve the current SDP, find the most negative two-site
pseudo-density matrix, add its rank-one projector as a scalar positivity cut,
and re-solve without changing `rho_basis` or `ope`.
"""
function sequential_bootstrap(
    Hop::PauliOperator{T},
    rho_basis::AbstractVector{PauliOperator{T}},
    ope::PauliOPE,
    regions::AbstractVector{TwoSiteRegion};
    max_cuts::Int=50,
    cut_tol::Float64=1e-8,
    consistency_tol::Float64=1e-8,
    duplicate_tol::Float64=1e-9,
    show_progress::Bool=true,
    sdp_silent::Bool=false,
    tol_gap_rel::Float64=1e-8,
    tol_feas::Float64=1e-8,
    max_iter::Int=200_000,
    optimizer=SDP_OPTIMIZER,
    set_mosek_attributes::Bool=true,
) where {T<:Unsigned}
    max_cuts >= 0 || throw(ArgumentError("max_cuts must be nonnegative"))
    cut_tol > 0 || throw(ArgumentError("cut_tol must be positive"))
    consistency_tol > 0 || throw(ArgumentError("consistency_tol must be positive"))
    duplicate_tol > 0 || throw(ArgumentError("duplicate_tol must be positive"))
    isempty(regions) && throw(ArgumentError("regions must be nonempty"))

    state = build_sdp_model(
        Hop,
        rho_basis,
        ope;
        show_progress=show_progress,
        sdp_silent=sdp_silent,
        tol_gap_rel=tol_gap_rel,
        tol_feas=tol_feas,
        max_iter=max_iter,
        optimizer=optimizer,
        set_mosek_attributes=set_mosek_attributes,
    )

    cut_operators = PauliOperator{T}[]
    history = NamedTuple[]
    solution = nothing
    stop_reason = :max_cuts
    previous_energy = -Inf

    for iteration in 0:max_cuts
        solution = solve_sdp!(state; show_progress=false)

        if solution === nothing
            stop_reason = :solver_failure
            break
        end

        if !isempty(solution.cut_values)
            cut_slack = max(100 * tol_feas, 1e-9)
            minimum(solution.cut_values) >= -cut_slack || error(
                "solver returned a point that violates an accumulated cut"
            )
        end

        monotonicity_slack = max(
            100 * tol_feas,
            10 * tol_gap_rel * max(1.0, abs(previous_energy)),
        )
        solution.energy + monotonicity_slack >= previous_energy || error(
            "objective decreased after adding a valid positivity cut"
        )
        previous_energy = solution.energy

        worst = find_most_negative_region(solution.coeffs, regions)
        push!(history, (
            iteration=iteration,
            cuts=length(state.cuts),
            energy=solution.energy,
            primal_energy=solution.primal_energy,
            sites=worst.sites,
            minimum_local_eigenvalue=worst.eigenvalue,
        ))

        if show_progress
            println(
                "iteration=$iteration, cuts=$(length(state.cuts)), " *
                "lower bound=$(solution.energy), " *
                "primal objective=$(solution.primal_energy), " *
                "worst region=$(worst.sites), lambda_min=$(worst.eigenvalue)"
            )
        end

        if worst.eigenvalue >= -cut_tol
            stop_reason = :local_psd
            break
        end

        if iteration == max_cuts
            stop_reason = :max_cuts
            break
        end

        region = regions[worst.region_index]
        cut_data = build_projector_cut(rho_basis, region, worst.eigenvector)
        cut = cut_data.coefficients
        cut_value = dot(cut, solution.coeffs)

        cut_value < -cut_tol || error(
            "new projector cut does not remove the current solution"
        )
        abs(cut_value - worst.eigenvalue) <=
            consistency_tol * max(1.0, abs(worst.eigenvalue)) || error(
                "projector-cut mismatch: cut value=$cut_value, " *
                "eigenvalue=$(worst.eigenvalue)"
            )
        cut_data.matrix_residual <= consistency_tol || error(
            "rank-one projector matrix failed idempotence check"
        )
        cut_data.expansion_residual <= consistency_tol || error(
            "Pauli expansion does not reconstruct the rank-one projector"
        )

        if any(existing -> same_cut(existing, cut; tol=duplicate_tol), state.cuts)
            stop_reason = :duplicate_cut
            break
        end

        add_cut!(state, cut)
        push!(cut_operators, cut_data.operator)
    end

    return (
        solution=solution,
        cuts=state.cuts,
        cut_operators=cut_operators,
        history=history,
        stop_reason=stop_reason,
        state=state,
    )
end

"""
    full_two_site_bootstrap(H, rho_basis, ope, regions; ...)

Solve the initial one-site Gram SDP, add complete two-site PSD constraints on
all supplied regions at once, and solve again. This directly measures the
strongest improvement available from those local marginals within the fixed
moment basis.
"""
function full_two_site_bootstrap(
    Hop::PauliOperator{T},
    rho_basis::AbstractVector{PauliOperator{T}},
    ope::PauliOPE,
    regions::AbstractVector{TwoSiteRegion};
    verification_tol::Float64=1e-7,
    show_progress::Bool=true,
    sdp_silent::Bool=false,
    tol_gap_rel::Float64=1e-8,
    tol_feas::Float64=1e-8,
    max_iter::Int=200_000,
    optimizer=SDP_OPTIMIZER,
    set_mosek_attributes::Bool=true,
) where {T<:Unsigned}
    isempty(regions) && throw(ArgumentError("regions must be nonempty"))
    verification_tol > 0 || throw(ArgumentError("verification_tol must be positive"))

    state = build_sdp_model(
        Hop,
        rho_basis,
        ope;
        show_progress=show_progress,
        sdp_silent=sdp_silent,
        tol_gap_rel=tol_gap_rel,
        tol_feas=tol_feas,
        max_iter=max_iter,
        optimizer=optimizer,
        set_mosek_attributes=set_mosek_attributes,
    )

    initial_solution = solve_sdp!(state; show_progress=show_progress)
    initial_solution === nothing && return (
        initial_solution=nothing,
        strengthened_solution=nothing,
        initial_worst_region=nothing,
        strengthened_worst_region=nothing,
        energy_change=NaN,
        primal_energy_change=NaN,
        state=state,
    )

    initial_worst = find_most_negative_region(initial_solution.coeffs, regions)
    show_progress && println(
        "initial worst region=$(initial_worst.sites), " *
        "lambda_min=$(initial_worst.eigenvalue)"
    )

    add_two_site_psd_constraints!(state, regions; show_progress=show_progress)
    strengthened_solution = solve_sdp!(state; show_progress=show_progress)
    strengthened_solution === nothing && return (
        initial_solution=initial_solution,
        strengthened_solution=nothing,
        initial_worst_region=initial_worst,
        strengthened_worst_region=nothing,
        energy_change=NaN,
        primal_energy_change=NaN,
        state=state,
    )

    strengthened_worst = find_most_negative_region(strengthened_solution.coeffs, regions)
    energy_change = strengthened_solution.energy - initial_solution.energy
    primal_energy_change =
        strengthened_solution.primal_energy - initial_solution.primal_energy

    monotonicity_slack = max(
        verification_tol,
        10 * tol_feas,
        2 * tol_gap_rel * max(
            1.0,
            abs(initial_solution.energy),
            abs(strengthened_solution.energy),
        ),
    )
    if energy_change < -monotonicity_slack
        @warn "reported dual lower bound decreased after adding local PSD constraints" energy_change=energy_change allowed_numerical_slack=monotonicity_slack
    end

    local_feasibility_slack = max(verification_tol, 10 * tol_feas)
    strengthened_worst.eigenvalue >= -local_feasibility_slack || error(
        "full two-site PSD constraints are violated: worst local eigenvalue=" *
        "$(strengthened_worst.eigenvalue)"
    )

    show_progress && println(
        "full local PSD result: lower-bound change=$energy_change, " *
        "primal-objective change=$primal_energy_change, " *
        "worst local eigenvalue=$(strengthened_worst.eigenvalue)"
    )

    return (
        initial_solution=initial_solution,
        strengthened_solution=strengthened_solution,
        initial_worst_region=initial_worst,
        strengthened_worst_region=strengthened_worst,
        energy_change=energy_change,
        primal_energy_change=primal_energy_change,
        state=state,
    )
end

function one_site_pauli_positivity(L::Int; include_identity::Bool=true)
    1 <= L <= 64 || throw(ArgumentError("L must satisfy 1 <= L <= 64"))

    operators = PauliOperator{UInt64}[]
    include_identity && push!(operators, unit(PauliOperator{UInt64}))

    for site in 0:L-1
        push!(operators, px(site), py(site), pz(site))
    end

    return operators
end

function nearest_neighbor_regions(L::Int; periodic::Bool=true)
    L >= 2 || throw(ArgumentError("two-site cuts require L >= 2"))

    regions = Tuple{Int,Int}[(i, i + 1) for i in 0:L-2]
    periodic && L > 2 && push!(regions, (L - 1, 0))
    return regions
end

function all_two_site_regions(L::Int)
    L >= 2 || throw(ArgumentError("two-site cuts require L >= 2"))
    return Tuple{Int,Int}[(i, j) for i in 0:L-2 for j in i+1:L-1]
end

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

function main()
    L = 20
    H = TFIM(L, 1.0, 1.0; periodic=true)
    positivity = one_site_pauli_positivity(L; include_identity=true)

    println("================ FULL TWO-SITE PSD TEST ================")
    rho_basis, products = build_product_closure(
        positivity;
        seed_operators=PauliOperator{UInt64}[unit(H), H],
        show_progress=true,
    )
    ope = build_ope(rho_basis, products; show_progress=true)
    regions = build_two_site_regions(
        rho_basis,
        nearest_neighbor_regions(L; periodic=true);
        show_progress=true,
    )

    result = full_two_site_bootstrap(
        H,
        rho_basis,
        ope,
        regions;
        verification_tol=1e-7,
        show_progress=true,
        sdp_silent=false,
        tol_gap_rel=1e-8,
        tol_feas=1e-8,
        max_iter=2_000_000,
    )

    println("initial solution returned = ", result.initial_solution !== nothing)
    println("strengthened solution returned = ", result.strengthened_solution !== nothing)
    if result.initial_solution !== nothing
        println("initial lower bound = ", result.initial_solution.energy)
        println("initial primal objective = ", result.initial_solution.primal_energy)
        println(
            "initial worst local eigenvalue = ",
            result.initial_worst_region.eigenvalue,
            " on region ",
            result.initial_worst_region.sites,
        )
    end
    if result.strengthened_solution !== nothing
        println("full-local-PSD lower bound = ", result.strengthened_solution.energy)
        println(
            "full-local-PSD primal objective = ",
            result.strengthened_solution.primal_energy,
        )
        println("lower-bound change = ", result.energy_change)
        println("primal-objective change = ", result.primal_energy_change)
        println(
            "final worst local eigenvalue = ",
            result.strengthened_worst_region.eigenvalue,
            " on region ",
            result.strengthened_worst_region.sites,
        )
    end
    println("=========================================================")

    return result
end

main()
