using LinearAlgebra
using JuMP
import MathOptInterface as MOI
using Clarabel
using Printf

include(joinpath(@__DIR__, "..", "..", "OperatorAlgebra.jl"))

# -----------------------------------------------------------------------------
# Krylov / Lanczos spaces
# -----------------------------------------------------------------------------

"""
    OperatorSpace

`basis` is the full Lanczos/Krylov basis of length `full_dim`.
`ope` is already cut to size `pos_dim × pos_dim × full_dim`.

The intended product-closed bootstrap is:

    full_dim = 2 * pos_dim
    rho basis:        basis[1:full_dim]
    positivity basis: basis[1:pos_dim]
    moment block:     ope[1:pos_dim, 1:pos_dim, 1:full_dim]
"""
struct OperatorSpace{O<:Operator}
    basis::Vector{O}
    ope::Array{Float64,3}      # pos_dim × pos_dim × full_dim
    T::Matrix{Float64}         # full_dim × full_dim Lanczos tridiagonal
    alphas::Vector{Float64}
    betas::Vector{Float64}
    pos_dim::Int
    full_dim::Int
end

"""
    QBootResult

Returned by `qboot(...; return_details=true)`.
"""
struct QBootResult{O<:Operator}
    rho::O
    energy::ComplexF64
    objective_value::Float64
    x::Vector{Float64}
    coeffs::Vector{Float64}
    space::OperatorSpace{O}
    termination_status
    primal_status
end

function _tridiagonal_from_lanczos(alphas::AbstractVector{<:Real}, betas::AbstractVector{<:Real})
    n = length(alphas)
    T = diagm(0 => Float64.(alphas))
    if n > 1
        length(betas) >= n - 1 || error("Need at least n-1 beta values to build the tridiagonal.")
        β = Float64.(betas[1:n-1])
        T .+= diagm(1 => β)
        T .+= diagm(-1 => β)
    end
    return T
end

"""
    _ope_from_lanczos_recurrence(alphas, betas; pos_dim)

Build the full polynomial stack `p_k(T)` from the `full_dim × full_dim`
Lanczos tridiagonal, then cut only the first two indices:

    full_ope[:, :, k] = p_{k-1}(T), k = 1,...,full_dim
    ope = full_ope[1:pos_dim, 1:pos_dim, :]

This is the key product-closure construction: the SDP has a positivity block of
size `pos_dim`, but moments/density variables through the full `2*pos_dim`
Krylov basis.
"""
function _ope_from_lanczos_recurrence(alphas::AbstractVector{<:Real},
                                      betas::AbstractVector{<:Real};
                                      pos_dim::Int)
    full_dim = length(alphas)
    1 <= pos_dim <= full_dim || error("pos_dim=$pos_dim must be between 1 and full_dim=$full_dim.")

    α = Float64.(alphas)
    β = Float64.(betas[1:max(full_dim - 1, 0)])
    T = _tridiagonal_from_lanczos(α, β)

    p_prev = zeros(Float64, full_dim, full_dim)
    p_curr = Matrix{Float64}(I, full_dim, full_dim)
    polys = Vector{Matrix{Float64}}(undef, full_dim)
    polys[1] = copy(p_curr)

    for k in 2:full_dim
        rhs = T * p_curr - α[k - 1] * p_curr
        if k > 2
            rhs .-= β[k - 2] .* p_prev
        end
        if abs(β[k - 1]) < 1e-12
            for kk in k:full_dim
                polys[kk] = zeros(Float64, full_dim, full_dim)
            end
            break
        end
        p_next = rhs / β[k - 1]
        polys[k] = copy(p_next)
        p_prev, p_curr = p_curr, p_next
    end

    ope = Array{Float64,3}(undef, pos_dim, pos_dim, full_dim)
    @inbounds for k in 1:full_dim
        ope[:, :, k] .= @view polys[k][1:pos_dim, 1:pos_dim]
    end
    return ope, T
end

"""
    krylov(H; pos_dim, full_dim=2*pos_dim, tol=1e-8, show_progress=false)

Build a full Lanczos/Krylov basis of length `full_dim`, but cut the OPE tensor
to `pos_dim × pos_dim × full_dim`.

Use `pos_dim=n` for the positivity basis size. The default `full_dim=2n` gives
moments through the product-closure space requested in the prompt.
"""
function krylov(H::O;
                pos_dim::Union{Int,Nothing}=nothing,
                n::Union{Int,Nothing}=nothing,
                full_dim::Union{Int,Nothing}=nothing,
                max_power::Union{Int,Nothing}=nothing,
                tol::Float64=1e-8,
                show_progress::Bool=false) where {O<:Operator}
    if n !== nothing
        pos_dim !== nothing && error("Specify only one of n and pos_dim.")
        pos_dim = n
    end
    if pos_dim === nothing
        max_power === nothing && error("Use krylov(H; pos_dim=n). Old max_power needs an integer.")
        # Compatibility with the old code's p_0,...,p_max_power convention.
        pos_dim = max_power + 1
    end
    full_dim === nothing && (full_dim = 2 * pos_dim)
    full_dim >= pos_dim || error("full_dim=$full_dim must be >= pos_dim=$pos_dim.")

    basis = O[unit(H)]
    alphas = Float64[]
    betas = Float64[]

    if show_progress
        println("Lanczos basis")
        println("    terms  weight   beta/norm")
        @printf("%2d: %6d %7.1f  %7.1e\n", 0, length(basis[end].terms), weight(basis[end]), 1.0)
    end

    # Need alpha_j for every kept vector q_j, including the final vector.  For the
    # first full_dim-1 vectors we also keep beta_j and the next vector.
    while length(alphas) < full_dim
        j = length(alphas) + 1
        new = H * basis[end]

        αc = inner(basis[end], new)
        α = real(αc)
        if abs(imag(αc)) > 100 * tol
            @warn "Lanczos alpha has a non-negligible imaginary part" j imag_alpha=imag(αc)
        end

        new = new - αc * basis[end]
        if !isempty(betas)
            new = new - betas[end] * basis[end - 1]
        end

        nrm = norm(new)
        push!(alphas, α)

        # We are done after computing alpha for the last requested vector.
        length(alphas) == full_dim && break

        if nrm < tol
            @warn "Lanczos terminated early before reaching requested full_dim" actual_dim=length(alphas) requested_full_dim=full_dim beta=nrm
            break
        end

        push!(betas, nrm)
        push!(basis, new / nrm)

        if show_progress
            @printf("%2d: %6d %7.1f  %7.1e\n",
                    length(basis) - 1, length(basis[end].terms), weight(basis[end]), nrm)
        end
    end

    actual_full_dim = length(alphas)
    actual_full_dim >= pos_dim || error("Lanczos only produced $actual_full_dim vectors, smaller than pos_dim=$pos_dim.")
    if actual_full_dim < full_dim
        full_dim = actual_full_dim
        basis = basis[1:full_dim]
        betas = betas[1:max(full_dim - 1, 0)]
    end

    ope, T = _ope_from_lanczos_recurrence(alphas, betas; pos_dim=pos_dim)
    return OperatorSpace{O}(basis, ope, T, alphas, betas, pos_dim, full_dim)
end

# Project any operator onto the full Krylov basis.
function represent(space::OperatorSpace{O}, X::O)::Vector{ComplexF64} where {O<:Operator}
    y = Vector{ComplexF64}(undef, length(space.basis))
    @inbounds for i in eachindex(space.basis)
        y[i] = inner(space.basis[i], X)
    end
    return y
end

# Reconstruct an operator from coefficients in the full Krylov basis.
function reconstruct(space::OperatorSpace{O}, coeffs::AbstractVector{<:Real})::O where {O<:Operator}
    length(coeffs) == length(space.basis) || error("coeff length $(length(coeffs)) != basis length $(length(space.basis))")
    acc = zero(space.basis[1])
    @inbounds for (c, p) in zip(coeffs, space.basis)
        acc = acc + c * p
    end
    return acc
end

# -----------------------------------------------------------------------------
# SDP bootstrap via JuMP + Clarabel
# -----------------------------------------------------------------------------

"""
    qboot(H; pos_dim, full_dim=2*pos_dim, return_details=false, ...)

Solve

    minimize    <rho, H>
    subject to  M(rho) ⪰ 0,
                Tr(rho) = 1,

where `rho = sum_k y[k] * basis[k]` uses the full `2n` Krylov basis,
while `M(rho)` is only the `n × n` positivity block.

Recommended call:

    result = qboot(H; pos_dim=n, return_details=true)
"""
function qboot(H::O;
               pos_dim::Union{Int,Nothing}=nothing,
               n::Union{Int,Nothing}=nothing,
               full_dim::Union{Int,Nothing}=nothing,
               max_power::Union{Int,Nothing}=nothing,
               tol::Float64=1e-8,
               show_progress::Bool=false,
               return_details::Bool=false,
               max_iter::Int=1000,
               tol_gap_abs::Float64=1e-8,
               tol_gap_rel::Float64=1e-8,
               tol_feas::Float64=1e-8) where {O<:Operator}

    if n !== nothing
        pos_dim !== nothing && error("Specify only one of n and pos_dim.")
        pos_dim = n
    end
    if pos_dim === nothing
        max_power === nothing && error("Specify qboot(H; pos_dim=n).")
        # Compatibility with the old code's p_0,...,p_max_power convention.
        pos_dim = max_power + 1
    end
    full_dim === nothing && (full_dim = 2 * pos_dim-1)
    full_dim >= pos_dim || error("full_dim=$full_dim must be >= pos_dim=$pos_dim.")

    space = krylov(H; pos_dim=pos_dim, full_dim=full_dim, tol=tol, show_progress=show_progress)
    d = space.full_dim
    p = space.pos_dim

    # Coefficients of the linear functionals Tr(rho) and <rho,H> in the full
    # Lanczos basis.  Since basis[1] = I and the algebra uses normalized trace,
    # tcoeff is normally [1,0,0,...], but computing it this way is safer if the
    # basis construction is changed later.
    tcoeff = real.(represent(space, unit(H)))
    hcoeff = real.(represent(space, H))

    model = Model(Clarabel.Optimizer)
    !show_progress && set_silent(model)
    set_optimizer_attribute(model, "max_iter", max_iter)
    set_optimizer_attribute(model, "tol_gap_abs", tol_gap_abs)
    set_optimizer_attribute(model, "tol_gap_rel", tol_gap_rel)
    set_optimizer_attribute(model, "tol_feas", tol_feas)

    # rho = sum_k y[k] basis[k], k=1,...,d.  The trace-normalization constraint
    # is Tr(rho)=1; with the current normalized-trace convention this is y[1]=1.
    @variable(model, y[1:d])
    @constraint(model, trace_normalization,
        sum(tcoeff[k] * y[k] for k in 1:d) == 1.0
    )

    # Positivity block M_ij = Tr(rho * basis_i * basis_j) for i,j <= pos_dim.
    # The OPE tensor has already been cut to pos_dim × pos_dim × full_dim.
    M = [sum(y[k] * 0.5 * (space.ope[i, j, k] + space.ope[j, i, k]) for k in 1:d)
         for i in 1:p, j in 1:p]
    @constraint(model, moment_psd, M in PSDCone())

    @objective(model, Min, sum(hcoeff[k] * y[k] for k in 1:d))
    optimize!(model)

    term = termination_status(model)
    prim = primal_status(model)
    if !(term in (MOI.OPTIMAL, MOI.ALMOST_OPTIMAL))
        @warn "Clarabel did not report optimality" termination_status=term primal_status=prim
    end
    has_values(model) || error("Clarabel did not return primal values; termination_status=$term, primal_status=$prim")

    coeffs = Float64.(value.(y))
    rho = reconstruct(space, coeffs)
    energy = inner(rho, H)
    obj = try
        objective_value(model)
    catch
        NaN
    end

    # Backwards compatibility: x stores the non-identity/free tail coefficients.
    xval = d >= 2 ? coeffs[2:end] : Float64[]
    result = QBootResult{O}(rho, energy, obj, xval, coeffs, space, term, prim)
    return return_details ? result : rho
end

# -----------------------------------------------------------------------------
# Hamiltonians
# -----------------------------------------------------------------------------

@inline orb(i::Int, s::Int)::Int = 2 * i + s   # s=0 up, s=1 down

"""
    Hubbard(L, t, U; periodic=true)

Fermionic Hubbard Hamiltonian using `FermionOperator`:

    H = -t Σ_{<ij>,s} (c†_{i,s} c_{j,s} + c†_{j,s} c_{i,s})
        + U Σ_i n_{i,↑} n_{i,↓}.
"""
function Hubbard(L::Int, t::Number=1.0, U::Number=1.0; periodic::Bool=true)
    H = zero(FermionOperator{UInt64})
    last_i = periodic ? L - 1 : L - 2
    for i in 0:last_i
        j = (i + 1) % L
        for s in (0, 1)
            H += -t * (cdag(orb(i, s)) * c(orb(j, s)) + cdag(orb(j, s)) * c(orb(i, s)))
        end
    end
    for i in 0:L-1
        H += U * (n(orb(i, 0)) * n(orb(i, 1)))
    end
    return H
end

"""
    TFIM(L; J=1.0, g=1.0, periodic=true)

Transverse-field Ising model using `PauliOperator`:

    H = -J Σ_i Z_i Z_{i+1} - g Σ_i X_i.
"""
function TFIM(L::Int; J::Number=1.0, g::Number=1.0, periodic::Bool=true)
    H = zero(PauliOperator{UInt64})
    last_i = periodic ? L - 1 : L - 2
    for i in 0:last_i
        j = (i + 1) % L
        H += -J * (pz(i) * pz(j))
    end
    for i in 0:L-1
        H += -g * px(i)
    end
    return H
end

"""
    Kitaev(L; μ=1.0, Δ=1.0, periodic=false)

Majorana Kitaev-chain test Hamiltonian retained as another option.
"""
function Kitaev(L::Int; μ::Number=1.0, Δ::Number=1.0, periodic::Bool=false)
    H = zero(MajoranaOperator{UInt64})
    for j in 0:L-1
        H += (0.5im * μ) * maj(2*j) * maj(2*j + 1)
    end
    for j in 0:L-2
        H += (0.5im * Δ) * maj(2*j + 1) * maj(2*j + 2)
    end
    if periodic && L > 1
        H += (0.5im * Δ) * maj(2*L - 1) * maj(0)
    end
    return H
end


"""
    make_hamiltonian(kind; L, ...)

Convenience constructor for switching tests without editing `qboot`.

Examples:

    H = make_hamiltonian(:hubbard; L=5, t=1.0, U=1.0, periodic=true)
    H = make_hamiltonian(:tfim; L=14, J=1.0, g=1.0, periodic=true)
    H = make_hamiltonian(:kitaev; L=8, mu=1.0, Delta=1.0, periodic=false)
"""
function make_hamiltonian(kind::Symbol;
                          L::Int,
                          t::Number=1.0,
                          U::Number=1.0,
                          J::Number=1.0,
                          g::Number=1.0,
                          mu::Number=1.0,
                          Delta::Number=1.0,
                          periodic::Bool=true)
    k = lowercase(String(kind))
    if k in ("hubbard", "fermion_hubbard", "fermi_hubbard")
        return Hubbard(L, t, U; periodic=periodic)
    elseif k in ("tfim", "ising", "transverse_field_ising")
        return TFIM(L; J=J, g=g, periodic=periodic)
    elseif k in ("kitaev", "majorana_kitaev")
        return Kitaev(L; μ=mu, Δ=Delta, periodic=periodic)
    else
        error("Unknown Hamiltonian kind $(kind). Use :hubbard, :tfim, or :kitaev.")
    end
end


if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    H = make_hamiltonian(:hubbard; L=5, t=1.0, U=1.0, periodic=true)
    start = time()
    result = qboot(H; pos_dim=12, show_progress=true, return_details=true)
    final = time()
    println("Time: ", final - start, " seconds")
    println("Energy: ", result.energy)
    println("Tr(rho): ", trace(result.rho))
end


# -----------------------------------------------------------------------------
# Energy-invisible-direction diagnostics for Krylov / mixed-product SDP
# -----------------------------------------------------------------------------
# Paste this block after qboot / OperatorSpace / QBootResult are defined.
# It assumes the existing fields:
#     result.coeffs
#     result.space.basis
#     result.space.ope
#     result.space.pos_dim
#     result.space.full_dim
# and the existing functions:
#     represent(space, X), unit(H)
#
# The four public tests are:
#     objective_kernel_diagnostic(result, H)
#     feasible_line_test(result, H, directions)
#     product_consistency_diagnostic(result, H)
#     dual_certificate_diagnostic(result, H)
#
# Matrix convention:
#     directions is a d × q matrix whose columns are coefficient-space directions Δ.

function _trace_energy_coeffs(space, H)
    tcoeff = real.(represent(space, unit(H)))
    hcoeff = real.(represent(space, H))
    return tcoeff, hcoeff
end

function _moment_matrix_from_coeffs(space, coeffs::AbstractVector{<:Real})
    d = space.full_dim
    p = space.pos_dim
    length(coeffs) == d || error("coeff length $(length(coeffs)) != space.full_dim=$d")

    M = zeros(Float64, p, p)
    @inbounds for k in 1:d
        ck = Float64(coeffs[k])
        if ck != 0.0
            for i in 1:p, j in 1:p
                M[i, j] += ck * 0.5 * (space.ope[i, j, k] + space.ope[j, i, k])
            end
        end
    end
    return Symmetric(0.5 .* (M .+ M'))
end

function _symvec_upper(M::AbstractMatrix{<:Real})
    p = size(M, 1)
    size(M, 2) == p || error("matrix must be square")
    v = zeros(Float64, div(p * (p + 1), 2))
    idx = 1
    @inbounds for j in 1:p
        for i in 1:j
            v[idx] = (i == j) ? Float64(M[i, j]) : sqrt(2.0) * Float64(M[i, j])
            idx += 1
        end
    end
    return v
end

function _moment_map_matrix(space)
    d = space.full_dim
    p = space.pos_dim
    A = zeros(Float64, div(p * (p + 1), 2), d)
    @inbounds for k in 1:d
        Mk = zeros(Float64, p, p)
        for i in 1:p, j in 1:p
            Mk[i, j] = 0.5 * (space.ope[i, j, k] + space.ope[j, i, k])
        end
        A[:, k] .= _symvec_upper(Mk)
    end
    return A
end

function _right_nullspace(A::AbstractMatrix{<:Real}; tol::Float64=1e-10)
    F = svd(Matrix{Float64}(A); full=true)
    smax = isempty(F.S) ? 0.0 : maximum(F.S)
    cutoff = tol * max(smax, 1.0)
    r = count(>(cutoff), F.S)
    if r == size(A, 2)
        return zeros(Float64, size(A, 2), 0), F.S, r, cutoff
    end
    return Matrix(F.V[:, r+1:end]), F.S, r, cutoff
end

function _normalize_direction_columns(D::AbstractMatrix{<:Real})
    X = Matrix{Float64}(D)
    for j in axes(X, 2)
        nrm = LinearAlgebra.norm(@view X[:, j])
        if nrm > 0.0
            X[:, j] ./= nrm
        end
    end
    return X
end

"""
    objective_kernel_diagnostic(result, H; kernel_tol=1e-10, max_report=12)

Test 1. Find coefficient-space directions Δ satisfying

    Tr(Δ) ≈ 0,
    <Δ,H> ≈ 0.

These are the energy-invisible directions. The returned `directions` field is a
`d × q` matrix whose columns are an orthonormal basis for that nullspace.
"""
function objective_kernel_diagnostic(result::QBootResult{O}, H::O;
                                     kernel_tol::Float64=1e-10,
                                     max_report::Int=12) where {O<:Operator}
    space = result.space
    d = space.full_dim
    tcoeff, hcoeff = _trace_energy_coeffs(space, H)

    C = zeros(Float64, 2, d)
    C[1, :] .= tcoeff
    C[2, :] .= hcoeff

    directions, singular_values, rank_C, cutoff = _right_nullspace(C; tol=kernel_tol)
    directions = _normalize_direction_columns(directions)

    q = size(directions, 2)
    nrep = min(max_report, q)
    report = Vector{NamedTuple}(undef, nrep)
    for a in 1:nrep
        delta = @view directions[:, a]
        Mdelta = Matrix(_moment_matrix_from_coeffs(space, delta))
        evals = eigvals(Symmetric(Mdelta))
        report[a] = (
            direction_index = a,
            trace_dot = dot(tcoeff, delta),
            energy_dot = dot(hcoeff, delta),
            psd_map_fro_norm = LinearAlgebra.norm(Mdelta),
            psd_map_min_eig = minimum(evals),
            psd_map_max_eig = maximum(evals),
            largest_coeff_index = argmax(abs.(delta)),
            largest_coeff_abs = maximum(abs.(delta)),
        )
    end

    return (
        test = :objective_kernel,
        variable_dim = d,
        constraint_rank = rank_C,
        kernel_dim = q,
        cutoff = cutoff,
        singular_values = singular_values,
        tcoeff = tcoeff,
        hcoeff = hcoeff,
        directions = directions,
        report = report,
    )
end

function _max_psd_step(M0::Symmetric{Float64, Matrix{Float64}},
                       Md::Symmetric{Float64, Matrix{Float64}},
                       sgn::Float64;
                       eig_tol::Float64=1e-9,
                       initial_step::Float64=1.0,
                       max_step::Float64=1e8,
                       growth::Float64=2.0,
                       max_expand::Int=80,
                       bisect_iters::Int=80)
    f(step) = eigmin(Symmetric(Matrix(M0) .+ (sgn * step) .* Matrix(Md)))

    f0 = f(0.0)
    if f0 < -eig_tol
        return (
            step = 0.0,
            boundary_min_eig = f0,
            crossed = true,
            unbounded_to_max = false,
            start_infeasible = true,
        )
    end

    lo = 0.0
    hi = max(initial_step, eps(Float64))
    fhi = f(hi)
    expanded = 0
    while fhi >= -eig_tol && hi < max_step && expanded < max_expand
        lo = hi
        hi = min(max_step, growth * hi)
        fhi = f(hi)
        expanded += 1
    end

    if fhi >= -eig_tol
        return (
            step = Inf,
            boundary_min_eig = fhi,
            crossed = false,
            unbounded_to_max = true,
            start_infeasible = false,
        )
    end

    for _ in 1:bisect_iters
        mid = 0.5 * (lo + hi)
        if f(mid) >= -eig_tol
            lo = mid
        else
            hi = mid
        end
    end

    return (
        step = lo,
        boundary_min_eig = f(lo),
        crossed = true,
        unbounded_to_max = false,
        start_infeasible = false,
    )
end

"""
    feasible_line_test(result, H, directions; eig_tol=1e-9, ...)

Test 2. For each column direction Δ, line-search the interval of t such that

    M(result.coeffs + t Δ) ⪰ 0.

Use directions from `objective_kernel_diagnostic(...).directions` or from
`product_consistency_diagnostic(...).weak_directions`.
"""
function feasible_line_test(result::QBootResult{O}, H::O,
                            directions::AbstractMatrix{<:Real};
                            eig_tol::Float64=1e-9,
                            initial_step::Float64=1.0,
                            max_step::Float64=1e8,
                            growth::Float64=2.0,
                            max_expand::Int=80,
                            bisect_iters::Int=80,
                            max_report::Int=size(directions, 2)) where {O<:Operator}
    space = result.space
    D = _normalize_direction_columns(directions)
    d, q = size(D)
    d == space.full_dim || error("directions has $d rows, expected space.full_dim=$(space.full_dim)")

    tcoeff, hcoeff = _trace_energy_coeffs(space, H)
    M0 = _moment_matrix_from_coeffs(space, result.coeffs)
    min_eig_M0 = eigmin(M0)

    nrep = min(max_report, q)
    report = Vector{NamedTuple}(undef, nrep)
    for a in 1:nrep
        delta = @view D[:, a]
        Md = _moment_matrix_from_coeffs(space, delta)

        plus = _max_psd_step(M0, Md, +1.0;
            eig_tol=eig_tol,
            initial_step=initial_step,
            max_step=max_step,
            growth=growth,
            max_expand=max_expand,
            bisect_iters=bisect_iters,
        )
        minus = _max_psd_step(M0, Md, -1.0;
            eig_tol=eig_tol,
            initial_step=initial_step,
            max_step=max_step,
            growth=growth,
            max_expand=max_expand,
            bisect_iters=bisect_iters,
        )

        t_minus = isinf(minus.step) ? -Inf : -minus.step
        t_plus = plus.step
        width = (isinf(t_minus) || isinf(t_plus)) ? Inf : (t_plus - t_minus)

        report[a] = (
            direction_index = a,
            trace_dot = dot(tcoeff, delta),
            energy_dot = dot(hcoeff, delta),
            psd_map_fro_norm = LinearAlgebra.norm(Matrix(Md)),
            t_minus = t_minus,
            t_plus = t_plus,
            interval_width = width,
            plus_crossed = plus.crossed,
            minus_crossed = minus.crossed,
            plus_unbounded_to_max = plus.unbounded_to_max,
            minus_unbounded_to_max = minus.unbounded_to_max,
            plus_boundary_min_eig = plus.boundary_min_eig,
            minus_boundary_min_eig = minus.boundary_min_eig,
        )
    end

    return (
        test = :feasible_line,
        min_eig_M0 = min_eig_M0,
        eig_tol = eig_tol,
        max_step = max_step,
        directions_tested = nrep,
        report = report,
    )
end

"""
    product_consistency_diagnostic(result, H; kernel_tol=1e-10, map_tol=1e-10, max_report=12)

Test 3. Restrict the PSD moment map Δ ↦ M(Δ) to the zero-trace,
zero-energy subspace. If this restricted map has a large near-kernel, then the
current PSD block does not structurally control those energy-invisible mixed
product directions.

The returned `weak_directions` are coefficient-space directions satisfying
approximately

    Tr(Δ)=0,
    <Δ,H>=0,
    M(Δ)≈0.
"""
function product_consistency_diagnostic(result::QBootResult{O}, H::O;
                                        kernel_tol::Float64=1e-10,
                                        map_tol::Float64=1e-10,
                                        max_report::Int=12) where {O<:Operator}
    space = result.space
    d = space.full_dim
    tcoeff, hcoeff = _trace_energy_coeffs(space, H)

    C = zeros(Float64, 2, d)
    C[1, :] .= tcoeff
    C[2, :] .= hcoeff
    K, constraint_singular_values, constraint_rank, constraint_cutoff = _right_nullspace(C; tol=kernel_tol)
    K = _normalize_direction_columns(K)

    A = _moment_map_matrix(space)
    restricted_map = A * K
    F = svd(restricted_map; full=true)
    smax = isempty(F.S) ? 0.0 : maximum(F.S)
    map_cutoff = map_tol * max(smax, 1.0)
    map_rank = count(>(map_cutoff), F.S)

    if map_rank == size(restricted_map, 2)
        weak_directions = zeros(Float64, d, 0)
    else
        weak_directions = K * Matrix(F.V[:, map_rank+1:end])
        weak_directions = _normalize_direction_columns(weak_directions)
    end

    q = size(weak_directions, 2)
    nrep = min(max_report, q)
    report = Vector{NamedTuple}(undef, nrep)
    for a in 1:nrep
        delta = @view weak_directions[:, a]
        Mdelta = Matrix(_moment_matrix_from_coeffs(space, delta))
        report[a] = (
            direction_index = a,
            trace_dot = dot(tcoeff, delta),
            energy_dot = dot(hcoeff, delta),
            psd_map_fro_norm = LinearAlgebra.norm(Mdelta),
            psd_map_min_eig = eigmin(Symmetric(Mdelta)),
            largest_coeff_index = argmax(abs.(delta)),
            largest_coeff_abs = maximum(abs.(delta)),
        )
    end

    return (
        test = :product_consistency,
        variable_dim = d,
        objective_kernel_dim = size(K, 2),
        moment_map_rows = size(A, 1),
        restricted_map_rank = map_rank,
        weak_direction_dim = q,
        constraint_cutoff = constraint_cutoff,
        map_cutoff = map_cutoff,
        constraint_singular_values = constraint_singular_values,
        restricted_map_singular_values = F.S,
        weak_directions = weak_directions,
        report = report,
    )
end

"""
    dual_certificate_diagnostic(result, H; show_progress=false, ...)

Test 4. Re-solve the same SDP on `result.space` and extract the dual PSD
matrix. This checks whether the lower-bound certificate is using the PSD block
in a stable way.

This version intentionally uses the already-built space in `result`, so it also
applies to a mixed-product basis as long as `result.space.ope` gives the same
linear moment map used in the SDP.

Because JuMP/MOI sign conventions for set-constraint duals can differ by
formulation, the diagnostic reports both stationarity residuals

    h + λ t + A^*(Z),
    h + λ t - A^*(Z),

and marks the smaller one.
"""
function dual_certificate_diagnostic(result::QBootResult{O}, H::O;
                                     show_progress::Bool=false,
                                     max_iter::Int=1000,
                                     tol_gap_abs::Float64=1e-8,
                                     tol_gap_rel::Float64=1e-8,
                                     tol_feas::Float64=1e-8) where {O<:Operator}
    space = result.space
    d = space.full_dim
    p = space.pos_dim
    tcoeff, hcoeff = _trace_energy_coeffs(space, H)

    model = Model(Clarabel.Optimizer)
    !show_progress && set_silent(model)
    set_optimizer_attribute(model, "max_iter", max_iter)
    set_optimizer_attribute(model, "tol_gap_abs", tol_gap_abs)
    set_optimizer_attribute(model, "tol_gap_rel", tol_gap_rel)
    set_optimizer_attribute(model, "tol_feas", tol_feas)

    @variable(model, y[1:d])
    trace_con = @constraint(model, sum(tcoeff[k] * y[k] for k in 1:d) == 1.0)
    M = [sum(y[k] * 0.5 * (space.ope[i, j, k] + space.ope[j, i, k]) for k in 1:d)
         for i in 1:p, j in 1:p]
    psd_con = @constraint(model, M in PSDCone())
    @objective(model, Min, sum(hcoeff[k] * y[k] for k in 1:d))
    optimize!(model)

    term = termination_status(model)
    prim = primal_status(model)
    dualstat = dual_status(model)
    has_values(model) || error("No primal values returned; termination_status=$term, primal_status=$prim")

    yval = Float64.(value.(y))
    Mval = Symmetric(Matrix{Float64}(value.(M)))
    primal_obj = objective_value(model)
    primal_energy = dot(hcoeff, yval)

    lambda = try
        Float64(dual(trace_con))
    catch
        NaN
    end

    Zraw = try
        dual(psd_con)
    catch
        fill(NaN, p, p)
    end
    Z = Symmetric(Matrix{Float64}(Zraw))

    zcoeff = zeros(Float64, d)
    @inbounds for k in 1:d
        acc = 0.0
        for i in 1:p, j in 1:p
            Fijk = 0.5 * (space.ope[i, j, k] + space.ope[j, i, k])
            acc += Z[i, j] * Fijk
        end
        zcoeff[k] = acc
    end

    stationarity_plus = hcoeff .+ lambda .* tcoeff .+ zcoeff
    stationarity_minus = hcoeff .+ lambda .* tcoeff .- zcoeff
    plus_norm = LinearAlgebra.norm(stationarity_plus)
    minus_norm = LinearAlgebra.norm(stationarity_minus)
    selected_sign = plus_norm <= minus_norm ? :plus : :minus
    selected_stationarity_norm = min(plus_norm, minus_norm)

    comp = sum(Matrix(Z) .* Matrix(Mval))

    return (
        test = :dual_certificate,
        termination_status = term,
        primal_status = prim,
        dual_status = dualstat,
        primal_objective = primal_obj,
        primal_energy_from_coeffs = primal_energy,
        original_result_objective = result.objective_value,
        original_result_energy = result.energy,
        trace_value = dot(tcoeff, yval),
        min_eig_primal_M = eigmin(Mval),
        min_eig_dual_Z = eigmin(Z),
        complementarity_trace_ZM = comp,
        lambda_trace_dual = lambda,
        zcoeff = zcoeff,
        stationarity_plus_norm = plus_norm,
        stationarity_minus_norm = minus_norm,
        selected_sign = selected_sign,
        selected_stationarity_norm = selected_stationarity_norm,
        y = yval,
        M = Mval,
        Z = Z,
    )
end
Ham = TFIM(12; J=1.0, g=1.0, periodic=true)

result = qboot(Ham;
    pos_dim=8,
    full_dim=15,
    return_details=true,
    show_progress=true,
)

objtest = objective_kernel_diagnostic(result, Ham;
    kernel_tol=1e-10,
    max_report=10,
)
println(objtest.kernel_dim)
println(objtest.report)

linetest = feasible_line_test(result, Ham, objtest.directions;
    max_report=10,
    max_step=1e8,
)
println(linetest.report)

prodtest = product_consistency_diagnostic(result, Ham)
println(prodtest.weak_direction_dim)
println(prodtest.report)

dualtest = dual_certificate_diagnostic(result, Ham)
println(dualtest.selected_stationarity_norm)
println(dualtest.min_eig_primal_M)
println(dualtest.min_eig_dual_Z)
println(dualtest.complementarity_trace_ZM)
