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

@inline function single_pauli_term(A::PauliOperator)
    length(A.terms) == 1 || throw(ArgumentError(
        "expected a single Pauli string, found $(length(A.terms)) terms"
    ))
    return first(A.terms)
end

@inline pauli_string(k::PKey{T}) where {T<:Unsigned} =
    PauliOperator{T}(Dict{PKey{T},ComplexF64}(k => 1.0 + 0im))

"""
    build_product_closure(operator_set; seed_operators=[], ...)

Build all products `Pᵢ†Pⱼ`. The fixed moment basis consists of the individual
Pauli strings appearing in these products. Every seed term must already be in
that span, so no unconstrained moment is introduced.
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
            product = adjoints[i] * operator_set[j]
            pair = single_pauli_term(product)
            abs(pair.second) > tol || error("P[$i]†P[$j] vanished numerically")

            products[i, j] = product
            products[j, i] = i == j ? product : H(product)
            push!(keys, pair.first)
        end
    end

    for (seed_index, A) in pairs(seed_operators)
        for (key, coefficient) in A.terms
            abs(coefficient) > tol || continue
            key in keys || error(
                "seed operator $seed_index contains a Pauli string outside " *
                "span{P_i†P_j}"
            )
        end
    end

    sorted_keys = sort!(collect(keys); by=key -> (key.x, key.z))
    rho_basis = PauliOperator{T}[pauli_string(key) for key in sorted_keys]

    show_progress && println(
        "product closure: positivity=$p, Pauli moments=$(length(rho_basis))"
    )
    return rho_basis, products
end

"""
    build_ope(rho_basis, products; ...)

Store the exact sparse representation
`Pᵢ†Pⱼ = coefficient[i,j] * Q[index[i,j]]`.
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

    @inbounds for i in 1:p, j in 1:p
        pair = single_pauli_term(products[i, j])
        mu = get(basis_index, pair.first, 0)
        mu == 0 && error("product P[$i]†P[$j] is absent from rho_basis")
        index[i, j] = mu
        coefficient[i, j] = pair.second
    end

    show_progress && println("OPE: complex Gram size=$(p)x$(p)")
    return PauliOPE(index, coefficient, length(rho_basis))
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
        coefficient = ComplexF64(coefficients[mu])
        abs(coefficient) > tol || continue
        pair = single_pauli_term(rho_basis[mu])
        terms[pair.first] = coefficient * pair.second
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

Build the initial SDP. Later projected-power constraints are appended to this
same model, so the original Gram-matrix PSD constraint remains active.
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

    count(coefficient -> abs(coefficient) > 1e-12, trace_coeffs) == 1 || error(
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
        "initial SDP: variables=$m, complex Gram=$(p)x$(p), real PSD=$(2p)x$(2p)"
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
        projected_power_constraints=Any[],
    )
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

    p = size(state.ope.index, 1)
    moment_matrix = Matrix{ComplexF64}(undef, p, p)
    @inbounds for i in 1:p, j in 1:p
        moment_matrix[i, j] =
            state.ope.coefficient[i, j] * coeffs[state.ope.index[i, j]]
    end
    moment_matrix = (moment_matrix + adjoint(moment_matrix)) / 2

    show_progress && println(
        "SDP: status=$termination, lower bound=$energy_bound, " *
        "primal objective=$primal_energy, Gram min eig=$(eigmin(Hermitian(moment_matrix)))"
    )

    return (
        rho=pauli_expansion(state.rho_basis, coeffs),
        energy=energy_bound,
        bound=energy_bound,
        primal_energy=primal_energy,
        coeffs=coeffs,
        moment_matrix=moment_matrix,
        termination_status=termination,
        primal_status=pstat,
        dual_status=dstat,
    )
end

"""
    project_powers_to_two_site_regions(powers, rho_basis, regions)

Apply the normalized partial trace onto every requested two-site algebra. In
the Pauli basis this keeps only strings whose support is contained in the
region. Each Hamiltonian power is scanned once.
"""
function project_powers_to_two_site_regions(
    powers::AbstractVector{PauliOperator{T}},
    rho_basis::AbstractVector{PauliOperator{T}},
    regions::AbstractVector{<:Tuple{Int,Int}};
    tol::Float64=1e-11,
) where {T<:Unsigned}
    isempty(powers) && throw(ArgumentError("powers must be nonempty"))
    isempty(regions) && throw(ArgumentError("regions must be nonempty"))

    max_sites = 8 * sizeof(T)
    canonical_regions = Tuple{Int,Int}[]
    region_by_mask = Dict{T,Int}()
    regions_by_site = Dict{Int,Vector{Int}}()

    for region in regions
        i, j = minmax(region...)
        0 <= i < max_sites && 0 <= j < max_sites || throw(ArgumentError(
            "region $region is outside the site range supported by $T"
        ))
        i != j || throw(ArgumentError("a two-site region requires distinct sites"))

        mask = (one(T) << i) | (one(T) << j)
        haskey(region_by_mask, mask) && throw(ArgumentError(
            "duplicate two-site region"
        ))

        push!(canonical_regions, (i, j))
        region_index = length(canonical_regions)
        region_by_mask[mask] = region_index
        push!(get!(regions_by_site, i, Int[]), region_index)
        push!(get!(regions_by_site, j, Int[]), region_index)
    end

    basis_index = Dict{PKey{T},Int}()
    for (mu, Q) in pairs(rho_basis)
        pair = single_pauli_term(Q)
        haskey(basis_index, pair.first) && error("duplicate Pauli string in rho_basis")
        basis_index[pair.first] = mu
    end

    m = length(rho_basis)
    projected = [
        [zeros(Float64, m) for _ in eachindex(powers)]
        for _ in eachindex(canonical_regions)
    ]

    for (power_index, A) in pairs(powers)
        for (key, coefficient) in A.terms
            support_mask = key.x | key.z
            support_size = count_ones(support_mask)
            support_size <= 2 || continue

            abs(imag(coefficient)) <= tol * max(1.0, abs(coefficient)) || error(
                "projected Hermitian power has a non-real Pauli coefficient"
            )
            mu = get(basis_index, key, 0)
            mu == 0 && error(
                "rho_basis is missing a Pauli string with support size $support_size"
            )
            value = real(coefficient)

            if support_size == 0
                for region_index in eachindex(canonical_regions)
                    projected[region_index][power_index][mu] += value
                end
            elseif support_size == 1
                site = trailing_zeros(support_mask)
                for region_index in get(regions_by_site, site, Int[])
                    projected[region_index][power_index][mu] += value
                end
            else
                region_index = get(region_by_mask, support_mask, 0)
                region_index == 0 ||
                    (projected[region_index][power_index][mu] += value)
            end
        end
    end

    return canonical_regions, projected
end

"""
    add_projected_power_constraints!(state, H, regions, max_power, shift)

Let `K = H - shift*I`, where `shift` is a certified lower bound, so `K ⪰ 0`.
For every two-site region `R` and every `k = 1,...,max_power`, compute the
normalized partial trace `E_R(K^k)` and add the valid linear positivity cut

    L(E_R(K^k)) >= 0.

The cuts are appended to the existing JuMP model, so the original Gram PSD
constraint remains active.
"""
function add_projected_power_constraints!(
    state,
    Hop::PauliOperator{T},
    regions::AbstractVector{<:Tuple{Int,Int}},
    max_power::Int,
    shift::Real;
    coefficient_tol::Float64=1e-14,
    show_progress::Bool=false,
) where {T<:Unsigned}
    max_power >= 1 || throw(ArgumentError("max_power must be at least 1"))
    isempty(regions) && throw(ArgumentError("regions must be nonempty"))

    shifted_H = Hop - Float64(shift) * unit(Hop)
    powers = Vector{PauliOperator{T}}(undef, max_power + 1)
    powers[1] = unit(Hop)
    for power in 1:max_power
        product = powers[power] * shifted_H
        powers[power + 1] = 0.5 * (product + H(product))
        show_progress && println(
            "built shifted Hamiltonian power $power: terms=$(length(powers[power + 1].terms))"
        )
    end

    canonical_regions, projected = project_powers_to_two_site_regions(
        powers,
        state.rho_basis,
        regions,
    )

    model = state.model
    y = state.y
    constraint_records = NamedTuple[]

    for (region_index, region) in pairs(canonical_regions)
        for power in 1:max_power
            coefficients = projected[region_index][power + 1]
            support = findall(coefficient -> abs(coefficient) > coefficient_tol, coefficients)
            isempty(support) && continue

            constraint = @constraint(
                model,
                sum(coefficients[mu] * y[mu] for mu in support) >= 0.0,
            )
            push!(state.projected_power_constraints, constraint)
            push!(constraint_records, (
                region=region,
                power=power,
                coefficients=coefficients,
                constraint=constraint,
            ))
        end
    end

    show_progress && println(
        "projected-power stage: regions=$(length(canonical_regions)), " *
        "powers=1:$max_power, cuts=$(length(constraint_records))"
    )

    return (
        shift=Float64(shift),
        shifted_hamiltonian=shifted_H,
        powers=powers,
        regions=canonical_regions,
        projected_coefficients=projected,
        constraints=constraint_records,
        max_power=max_power,
    )
end

function minimum_projected_power_value(coeffs, data)
    minimum_value = Inf
    worst_region = nothing
    worst_power = 0

    for record in data.constraints
        value = dot(record.coefficients, coeffs)
        if value < minimum_value
            minimum_value = value
            worst_region = record.region
            worst_power = record.power
        end
    end

    return (
        value=minimum_value,
        region=worst_region,
        power=worst_power,
    )
end

"""
    projected_power_bootstrap(H, rho_basis, ope, regions; max_power, ...)

1. Solve the original bootstrap.
2. Use its certified lower bound to make `K = H - shift*I ⪰ 0`.
3. Add the two-site projected-power linear cuts while retaining the original
   PSD constraint.
4. Re-solve the strengthened SDP.
"""
function projected_power_bootstrap(
    Hop::PauliOperator{T},
    rho_basis::AbstractVector{PauliOperator{T}},
    ope::PauliOPE,
    regions::AbstractVector{<:Tuple{Int,Int}};
    max_power::Int,
    show_progress::Bool=true,
    sdp_silent::Bool=false,
    tol_gap_rel::Float64=1e-8,
    tol_feas::Float64=1e-8,
    max_iter::Int=200_000,
    optimizer=SDP_OPTIMIZER,
    set_mosek_attributes::Bool=true,
) where {T<:Unsigned}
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

    show_progress && println("\n================ INITIAL BOOTSTRAP ================")
    initial_solution = solve_sdp!(state; show_progress=show_progress)
    initial_solution === nothing && return (
        initial_solution=nothing,
        final_solution=nothing,
        projected_power_data=nothing,
        state=state,
    )

    bound_safety = max(
        100 * tol_feas,
        10 * tol_gap_rel * max(1.0, abs(initial_solution.energy)),
    )
    shift = initial_solution.energy - bound_safety

    show_progress && println("\n============= PROJECTED POWER CONSTRAINTS =============")
    show_progress && println(
        "certified shift = $shift (initial bound minus safety $bound_safety)"
    )
    power_data = add_projected_power_constraints!(
        state,
        Hop,
        regions,
        max_power,
        shift;
        show_progress=show_progress,
    )

    show_progress && println("\n================ STRENGTHENED SDP ================")
    final_solution = solve_sdp!(state; show_progress=show_progress)

    if final_solution !== nothing
        monotonicity_slack = max(
            100 * tol_feas,
            10 * tol_gap_rel * max(1.0, abs(initial_solution.energy)),
        )
        final_solution.energy + monotonicity_slack >= initial_solution.energy || error(
            "lower bound decreased after adding projected-power constraints"
        )

        worst = minimum_projected_power_value(final_solution.coeffs, power_data)
        constraint_slack = max(100 * tol_feas, 1e-8)
        worst.value >= -constraint_slack || error(
            "projected-power cut violation: power=$(worst.power), " *
            "region=$(worst.region), value=$(worst.value)"
        )
        show_progress && println(
            "minimum projected-power cut=$(worst.value), " *
            "power=$(worst.power), region=$(worst.region)"
        )
    end

    return (
        initial_solution=initial_solution,
        final_solution=final_solution,
        projected_power_data=power_data,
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

function all_two_site_regions(L::Int)
    L >= 2 || throw(ArgumentError("two-site constraints require L >= 2"))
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
    n = 4  # Highest shifted-Hamiltonian power projected onto each two-site region.
    Htfim = TFIM(L, 1.0, 1.0; periodic=true)

    positivity = one_site_pauli_positivity(L; include_identity=true)

    println("================ FIXED-MOMENT BOOTSTRAP ================")
    rho_basis, products = build_product_closure(
        positivity;
        seed_operators=PauliOperator{UInt64}[unit(Htfim), Htfim],
        show_progress=true,
    )
    ope = build_ope(rho_basis, products; show_progress=true)

    result = projected_power_bootstrap(
        Htfim,
        rho_basis,
        ope,
        all_two_site_regions(L);
        max_power=n,
        show_progress=true,
        sdp_silent=false,
        tol_gap_rel=1e-8,
        tol_feas=1e-8,
        max_iter=2_000_000,
    )

    println("\n===================== RESULT =====================")
    println("initial solution returned = ", result.initial_solution !== nothing)
    println("final solution returned = ", result.final_solution !== nothing)
    if result.initial_solution !== nothing
        println("initial lower bound = ", result.initial_solution.energy)
    end
    if result.final_solution !== nothing
        println("final lower bound = ", result.final_solution.energy)
        println(
            "improvement = ",
            result.final_solution.energy - result.initial_solution.energy,
        )
    end
    println("==================================================")

end

main()
