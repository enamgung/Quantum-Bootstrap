using LinearAlgebra
using Printf
using JuMP
using Plots
import MathOptInterface as MOI
import Mosek
import MosekTools
include(joinpath(@__DIR__, "..", "..", "OperatorAlgebra.jl"))

const _number_op = Main.n

struct OperatorSpace{O<:Operator}
    basis::Vector{O}          # full basis K0,...,K_{full_dim-1}
    ope::Array{Float64,3}     # full_dim × full_dim × full_dim stack p_k(T)
    alphas::Vector{Float64}
    betas::Vector{Float64}
    T::Matrix{Float64}
end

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

function _default_bootstrap_optimizer()
    if isdefined(@__MODULE__, :Mosek) && isdefined(@__MODULE__, :MosekTools)
        return Mosek.Optimizer
    elseif isdefined(@__MODULE__, :Clarabel)
        return Clarabel.Optimizer
    elseif isdefined(@__MODULE__, :SCS)
        return SCS.Optimizer
    else
        error("No SDP optimizer found. Install MosekTools and a valid MOSEK license, or install Clarabel/SCS, or pass optimizer=YourOptimizer.Optimizer to qboot.")
    end
end

function _tridiagonal_from_lanczos(alphas::AbstractVector{<:Real}, betas::AbstractVector{<:Real})
    n = length(alphas)
    Ttri = diagm(0 => Float64.(alphas))
    if n > 1
        length(betas) >= n - 1 || error("Need at least n-1 beta values to build the Lanczos tridiagonal.")
        β = Float64.(betas[1:n - 1])
        Ttri .+= diagm(1 => β)
        Ttri .+= diagm(-1 => β)
    end
    return Ttri
end

function _ope_from_lanczos_recurrence(alphas::AbstractVector{<:Real}, betas::AbstractVector{<:Real})
    kdim = length(alphas)
    α = Float64.(alphas)
    β = kdim > 1 ? Float64.(betas[1:kdim - 1]) : Float64[]

    Ttri = _tridiagonal_from_lanczos(α, β)

    # p_0(T)=I, p_k(T) follows the same three-term Lanczos recurrence as the
    # operator Krylov basis.  Stored with Julia index k+1.
    p_prev = zeros(Float64, kdim, kdim)
    p_curr = Matrix{Float64}(I, kdim, kdim)

    ope_stack = Array{Float64,3}(undef, kdim, kdim, kdim)
    ope_stack[:, :, 1] .= p_curr

    for k in 2:kdim
        rhs = Ttri * p_curr - α[k - 1] * p_curr
        if k > 2
            rhs .-= β[k - 2] .* p_prev
        end
        if abs(β[k - 1]) < 1e-12
            for kk in k:kdim
                ope_stack[:, :, kk] .= 0.0
            end
            break
        end
        p_next = rhs / β[k - 1]
        ope_stack[:, :, k] .= p_next
        p_prev, p_curr = p_curr, p_next
    end

    return ope_stack, Ttri
end

function krylov(H::O;
    tol::Float64 = 1e-8,
    max_power::Union{Int,Nothing} = nothing,
    show_progress::Bool = true,
    full_reorthogonalize::Bool = false,
) where {O<:Operator}
    max_power === nothing && (max_power = typemax(Int))
    max_power >= 1 || error("max_power must be at least 1.")

    p0 = unit(H)
    basis = O[p0]             # K0 = I
    alphas = Float64[]
    betas = Float64[]

    if show_progress
        println("    k        terms      norm        weight")
        @printf("%2d: %10d   % .6e   % .6e\n", 0, length(p0.terms), norm(p0), weight(p0))
    end

    # Same convention as the MPO file: max_power is the requested number of
    # basis vectors, K0,...,K_{max_power-1}.
    while length(alphas) < max_power
        pk = basis[end]

        # v_new = H * p_k
        v_new = H * pk

        # alpha_k = <p_k, H p_k>
        αc = inner(pk, v_new)
        α = real(αc)
        if abs(imag(αc)) > 100 * tol
            @warn "Lanczos alpha has a non-negligible imaginary part" k=length(alphas) imag_alpha=imag(αc)
        end
        push!(alphas, α)

        # v_new <- v_new - alpha_k p_k - beta_{k-1} p_{k-1}
        v_new = v_new - αc * pk
        if !isempty(betas)
            v_new = v_new - betas[end] * basis[end - 1]
        end

        if full_reorthogonalize
            # MPO version reorthogonalizes against previous vectors, excluding pk
            # because pk was already removed by alpha_k.
            for j in 1:(length(basis) - 1)
                pj = basis[j]
                cj = inner(pj, v_new)
                v_new = v_new - cj * pj
            end
        end

        nrm = norm(v_new)

        if show_progress
            @printf("alpha=% .6e  beta/norm=% .6e  terms=%d\n", α, nrm, length(v_new.terms))
        end

        if nrm < tol
            show_progress && println("Lanczos converged at k=$(length(alphas)) (norm < tol).")
            break
        end

        push!(betas, nrm)
        push!(basis, v_new / nrm)

        if show_progress
            @printf("%2d: %10d   % .6e   % .6e\n", length(basis) - 1, length(basis[end].terms), nrm, weight(basis[end]))
        end
    end

    # Match MPO convention: basis length == length(alphas).
    if length(basis) > length(alphas)
        pop!(basis)
    end

    kdim = length(alphas)
    ope_stack, Ttri = _ope_from_lanczos_recurrence(alphas, betas)

    return OperatorSpace{O}(basis, ope_stack, alphas, betas, Ttri)
end

# ------------------------- Moment-only Krylov Bootstrap -------------------------
struct MomentKrylovSpace
    moments::Vector{Float64}
    polys::Vector{Vector{Float64}}
    ope::Array{Float64,3}
    alphas::Vector{Float64}
    betas::Vector{Float64}
    T::Matrix{Float64}
end

struct MomentQBootResult
    energy::Float64
    objective_value::Float64
    x::Vector{Float64}
    coeffs_krylov::Vector{Float64}
    coeffs_monomial::Vector{Float64}
    space::MomentKrylovSpace
    termination_status
    primal_status
end

function trace_power_moments(H::O, max_degree::Int;
    normalize::Bool = true,
    show_progress::Bool = true,
) where {O<:Operator}
    max_degree >= 0 || throw(ArgumentError("max_degree must be nonnegative."))

    Hnorm = norm(H)
    Hnorm > 0 || error("Cannot build normalized trace moments for a zero Hamiltonian.")

    # The moment bootstrap uses powers of the normalized Hamiltonian H / norm(H).
    # This is the only new moment-bootstrap function that multiplies expanded
    # Operator objects.  After this function returns, moment_lanczos and
    # qboot_from_moments use only scalar moments and polynomial coefficients.
    Hscaled = H / Hnorm

    Iop = unit(H)
    trI = trace(Iop)
    if abs(trI) == 0
        error("trace(unit(H)) is zero, so normalized trace moments are undefined.")
    end

    moments = Vector{Float64}(undef, max_degree + 1)
    P = Iop

    if show_progress
        println("Hamiltonian normalization scale norm(H) = ", Hnorm)
        println("trace(unit(H)) = ", trI)
    end

    for k in 0:max_degree
        mk = trace(P)
        val = normalize ? mk / trI : mk

        if abs(imag(val)) > 1e-10 * max(1.0, abs(real(val)))
            @warn "Trace moment has a non-negligible imaginary part" degree=k moment=val
        end
        moments[k + 1] = Float64(real(val))

        if show_progress
            @printf("k = %d, moment = %.16e, terms = %d\n", k, moments[k + 1], length(P.terms))
        end

        if k < max_degree
            P = P * Hscaled
        end
    end

    return moments
end

function poly_inner(f::AbstractVector, g::AbstractVector, moments::AbstractVector)
    max_degree = (length(f) - 1) + (length(g) - 1)
    length(moments) >= max_degree + 1 || error(
        "Moment vector is too short: need moments through degree $max_degree, " *
        "so length(moments) must be at least $(max_degree + 1).",
    )

    acc = ComplexF64(0.0)
    @inbounds for a in 0:(length(f) - 1)
        fa = f[a + 1]
        if fa != 0
            for b in 0:(length(g) - 1)
                gb = g[b + 1]
                if gb != 0
                    acc += fa * gb * moments[a + b + 1]
                end
            end
        end
    end

    if abs(imag(acc)) > 1e-10 * max(1.0, abs(real(acc)))
        @warn "Polynomial moment inner product has a non-negligible imaginary part" value=acc
    end

    return Float64(real(acc))
end

function moment_lanczos(moments::AbstractVector; kdim::Int, tol::Float64 = 1e-12)
    kdim >= 1 || throw(ArgumentError("kdim must be at least 1."))

    # To construct kdim orthonormal polynomials p_0,...,p_{kdim-1}, the last
    # required alpha is <p_{kdim-1}, λ p_{kdim-1}>, which uses moments through
    # degree 2*kdim - 1.  Since moments[d+1] = τ(H^d), length must be >= 2*kdim.
    required_len = 2 * kdim
    length(moments) >= required_len || error(
        "Need moments up to degree $(2 * kdim - 1) for kdim=$kdim, " *
        "so length(moments) must be at least $required_len.",
    )

    for (idx, mk) in enumerate(moments)
        if abs(imag(mk)) > 1e-10 * max(1.0, abs(real(mk)))
            @warn "Input moment has a non-negligible imaginary part" index=idx degree=idx-1 moment=mk
        end
    end
    moments_f = Float64.(real.(moments))
    polys = Vector{Vector{Float64}}()
    sizehint!(polys, kdim)
    alphas = Float64[]
    betas = Float64[]

    p_prev = Float64[]          # p_{-1} = 0
    p_curr = [1.0]              # p_0 = 1
    push!(polys, copy(p_curr))

    for j in 0:(kdim - 1)
        lambda_p = zeros(Float64, length(p_curr) + 1)
        lambda_p[2:end] .= p_curr

        α = poly_inner(p_curr, lambda_p, moments_f)
        push!(alphas, α)

        if j == kdim - 1
            break
        end

        r_len = max(length(lambda_p), length(p_curr), length(p_prev))
        r = zeros(Float64, r_len)
        r[1:length(lambda_p)] .+= lambda_p
        r[1:length(p_curr)] .-= α .* p_curr
        if j > 0
            r[1:length(p_prev)] .-= betas[end] .* p_prev
        end

        β2 = poly_inner(r, r, moments_f)
        if β2 < -tol
            error("Moment Lanczos produced negative residual norm squared β²=$β2 at j=$j.")
        end

        β = sqrt(max(β2, 0.0))
        if β < tol
            error("Moment Lanczos terminated early at j=$j with β=$β < tol=$tol; cannot build kdim=$kdim.")
        end

        push!(betas, β)
        p_next = r / β
        push!(polys, p_next)
        p_prev, p_curr = p_curr, p_next
    end

    ope_stack, Ttri = _ope_from_lanczos_recurrence(alphas, betas)

    return MomentKrylovSpace(
        moments_f,
        polys,
        ope_stack,
        alphas,
        betas,
        Ttri,
    )
end

function krylov_to_monomial_coeffs(polys::Vector{Vector{Float64}}, coeffs_krylov::AbstractVector)
    length(coeffs_krylov) <= length(polys) || error(
        "Need at least length(coeffs_krylov) polynomial basis vectors.",
    )

    max_len = 0
    for t in 1:length(coeffs_krylov)
        if coeffs_krylov[t] != 0
            max_len = max(max_len, length(polys[t]))
        end
    end
    max_len == 0 && return Float64[]

    coeffs_monomial = zeros(Float64, max_len)
    @inbounds for t in 1:length(coeffs_krylov)
        ct = Float64(coeffs_krylov[t])
        if ct != 0
            coeffs_monomial[1:length(polys[t])] .+= ct .* polys[t]
        end
    end

    return coeffs_monomial
end

function qboot_from_moments(moments::AbstractVector;
    n::Int = 10,
    tol::Float64 = 1e-12,
    optimizer = nothing,
    solver_attributes = Dict{String,Any}(),
    show_progress::Bool = false,
    return_details::Bool = true,
)
    n >= 1 || error("n must be at least 1.")

    # Everything below is pure scalar polynomial algebra.  No Operator objects are
    # reconstructed and no Operator products are formed here.
    work_dim = 2n
    moment_dim = 2n - 1

    space = moment_lanczos(moments; kdim = work_dim, tol = tol)

    # Positivity basis p_0,...,p_{n-1}; rho/moment basis p_0,...,p_{2n-2}.
    ope_cut = space.ope[1:n, 1:n, 1:moment_dim]

    h = zeros(Float64, moment_dim)
    λ = [0.0, 1.0]
    for μ in 1:moment_dim
        h[μ] = poly_inner(space.polys[μ], λ, space.moments)
    end

    Econst = h[1]
    c = h[2:end]

    F0 = ope_cut[:, :, 1]
    Fks = [ope_cut[:, :, t] for t in 2:moment_dim]

    opt = optimizer === nothing ? _default_bootstrap_optimizer() : optimizer
    model = Model(opt)
    if !show_progress
        set_silent(model)
    end
    for (name, value) in solver_attributes
        set_optimizer_attribute(model, String(name), value)
    end

    @variable(model, x[1:(moment_dim - 1)])

    @expression(
        model,
        moment_matrix,
        F0 + sum(x[t] * Fks[t] for t in 1:(moment_dim - 1))
    )

    @constraint(model, moment_matrix in PSDCone())

    @objective(
        model,
        Min,
        Econst + sum(c[t] * x[t] for t in 1:(moment_dim - 1))
    )

    optimize!(model)

    if !has_values(model)
        error("SDP returned no primal solution values. termination_status=$(termination_status(model)), primal_status=$(primal_status(model))")
    end

    xval = Float64.(value.(x))
    coeffs_krylov = vcat(1.0, xval)
    coeffs_monomial = krylov_to_monomial_coeffs(space.polys[1:moment_dim], coeffs_krylov)
    obj = Float64(objective_value(model))

    result = MomentQBootResult(
        obj,
        obj,
        xval,
        coeffs_krylov,
        coeffs_monomial,
        space,
        termination_status(model),
        primal_status(model),
    )

    if return_details
        return result
    else
        return coeffs_monomial
    end
end


# ------------------------- Projection / reconstruction -------------------------
function represent(space::OperatorSpace{O}, X::O)::Vector{ComplexF64} where {O<:Operator}
    y = ComplexF64[]
    sizehint!(y, length(space.basis))
    @inbounds for p in space.basis
        push!(y, inner(p, X))
    end
    return y
end

function reconstruct(space::OperatorSpace{O}, coeffs::AbstractVector{<:Real})::O where {O<:Operator}
    @assert length(coeffs) == length(space.basis)
    acc = zero(space.basis[1])
    @inbounds for (c, p) in zip(coeffs, space.basis)
        if abs(c) > 0
            acc = acc + c * p
        end
    end
    return acc
end

# ------------------------- SDP Bootstrap (binary operators) -------------------------
"""
    qboot(H; n=10, ...)

Binary-operator version of the MPO qboot:

- positivity set: K0,...,K_{n-1}; PSD block size n × n
- rho ansatz set: K0,...,K_{2n-1}
- OPE is first built as 2n × 2n × 2n from the Lanczos tridiagonal, then cut to
  n × n × 2n for the SDP moment matrix.

The first coefficient is fixed to 1, so the normalized trace constraint
`trace(rho) = 1` is enforced in the same way as the MPO code.
"""
function qboot(H::O;
    n::Int = 10,
    show_progress::Bool = false,
    tol::Float64 = 1e-8,
    full_reorthogonalize::Bool = false,
    optimizer = nothing,
    solver_attributes = Dict{String,Any}(),
    return_details::Bool = false,
) where {O<:Operator}
    n >= 1 || error("n must be at least 1.")

    # Work dimension for the tridiagonal/OPE construction.
    # Moment dimension is only K0,...,K_{2n-2}.
    work_dim = 2n
    moment_dim = 2n - 1

    space = krylov(H;
        tol = tol,
        max_power = work_dim,
        show_progress = show_progress,
        full_reorthogonalize = full_reorthogonalize,
    )

    if length(space.basis) < work_dim
        error("Lanczos/Krylov terminated early (got kdim=$(length(space.basis)) < work_dim=$work_dim).")
    end

    # Correct closure cut:
    # positivity basis K0,...,K_{n-1}
    # rho/moment basis K0,...,K_{2n-2}
    ope_cut = space.ope[1:n, 1:n, 1:moment_dim]

    h = real.(represent(space, H)[1:moment_dim])
    Econst = h[1]
    c = h[2:end]

    F0 = ope_cut[:, :, 1]
    Fks = [ope_cut[:, :, t] for t in 2:moment_dim]

    opt = optimizer === nothing ? _default_bootstrap_optimizer() : optimizer
    model = Model(opt)
    if !show_progress
        set_silent(model)
    end
    for (name, value) in solver_attributes
        set_optimizer_attribute(model, String(name), value)
    end

    @variable(model, x[1:(moment_dim - 1)])

    # Optional diagnostic only. This is not an SDP constraint.
    tr_basis = real.([trace(space.basis[t]) for t in 1:moment_dim])
    tr_tail_max = moment_dim > 1 ? maximum(abs.(tr_basis[2:end])) : 0.0

    if show_progress
        @printf(
            "normalization convention: coeff(K0)=1, trace(K0)=%.16e, max |trace(Kt>0)|=%.3e\n",
            tr_basis[1],
            tr_tail_max,
        )
    end

    @expression(
        model,
        moment_matrix,
        F0 + sum(x[t] * Fks[t] for t in 1:(moment_dim - 1))
    )

    @constraint(model, moment_matrix in PSDCone())

    @objective(
        model,
        Min,
        Econst + sum(c[t] * x[t] for t in 1:(moment_dim - 1))
    )

    optimize!(model)

    if !has_values(model)
        error("SDP returned no primal solution values. termination_status=$(termination_status(model)), primal_status=$(primal_status(model))")
    end

    xval = Float64.(value.(x))

    # Reconstruct in the full work space, padding the unused K_{2n-1} coefficient by zero.
    coeffs = vcat(1.0, xval, zeros(work_dim - moment_dim))
    rho = reconstruct(space, coeffs)
    energy = inner(rho, H)

    if return_details
        return QBootResult{O}(
            rho,
            energy,
            objective_value(model),
            xval,
            coeffs,
            space,
            termination_status(model),
            primal_status(model),
        )
    else
        return rho
    end
end



# ------------------------- Optional binary Hamiltonian helpers -------------------------
# Fermion convention: site i=0,...,L-1 has spin orbitals up=2i, down=2i+1.
function Hubbard( L::Int, t::Real = 1.0, U::Real = 1.0, periodic::Bool = false) 
    L >= 1 || error("L must be at least 1.")
    Hh = zero(FermionOperator)
    up(i) = 2 * i
    dn(i) = 2 * i + 1

    for i in 0:(L - 2)
        j = i + 1
        Hh = Hh + (-t) * (cdag(up(i)) * c(up(j)) + cdag(up(j)) * c(up(i)))
        Hh = Hh + (-t) * (cdag(dn(i)) * c(dn(j)) + cdag(dn(j)) * c(dn(i)))
    end
    if periodic && L > 2
        Hh = Hh + (-t) * (cdag(up(L - 1)) * c(up(0)) + cdag(up(0)) * c(up(L - 1)))
        Hh = Hh + (-t) * (cdag(dn(L - 1)) * c(dn(0)) + cdag(dn(0)) * c(dn(L - 1)))
    end
    for i in 0:(L - 1)
        Hh = Hh + U * (_number_op(up(i)) * _number_op(dn(i)))
    end
    return Hh
end

function TFIM(L::Int; J::Real = 1.0, g::Real = 1.0, periodic::Bool = false) 
    L >= 1 || error("L must be at least 1.")
    Ht = zero(PauliOperator)
    for i in 0:(L - 2)
        Ht = Ht + (-J) * (pz(i) * pz(i + 1))
    end
    if periodic && L > 2
        Ht = Ht + (-J) * (pz(L - 1) * pz(0))
    end
    for i in 0:(L - 1)
        Ht = Ht + (-g) * px(i)
    end
    return Ht
end


function compare_manual_ope(
    space::OperatorSpace{O};
    pos_dim::Int,
    moment_dim::Int = 2pos_dim - 1,
    imag_tol::Float64 = 1e-10,
    print_report::Bool = true,
) where {O<:Operator}

    kdim = length(space.basis)

    pos_dim <= kdim || error("pos_dim=$pos_dim exceeds basis size kdim=$kdim.")
    moment_dim <= kdim || error("moment_dim=$moment_dim exceeds basis size kdim=$kdim.")
    size(space.ope, 1) >= pos_dim || error("space.ope first dimension too small.")
    size(space.ope, 2) >= pos_dim || error("space.ope second dimension too small.")
    size(space.ope, 3) >= moment_dim || error("space.ope third dimension too small.")

    ope_manual = zeros(Float64, pos_dim, pos_dim, moment_dim)

    max_imag_coeff = 0.0
    max_projection_residual = 0.0

    for i in 1:pos_dim
        Ki = space.basis[i]

        for j in 1:pos_dim
            Kj = space.basis[j]

            prod = Ki * Kj

            coeffs = represent(space, prod)

            for μ in 1:moment_dim
                max_imag_coeff = max(max_imag_coeff, abs(imag(coeffs[μ])))
                ope_manual[i, j, μ] = real(coeffs[μ])
            end

            coeffs_pad = zeros(Float64, kdim)
            coeffs_pad[1:moment_dim] .= real.(coeffs[1:moment_dim])

            proj = reconstruct(space, coeffs_pad)

            residual_op = prod - proj

            residual_norm_sq = real(inner(residual_op, residual_op))
            resid = sqrt(max(residual_norm_sq, 0.0))

            max_projection_residual = max(max_projection_residual, resid)
        end
    end

    ope_recurrence = space.ope[1:pos_dim, 1:pos_dim, 1:moment_dim]
    diff = ope_manual - ope_recurrence

    max_abs_diff = maximum(abs.(diff))
    frob_diff = LinearAlgebra.norm(vec(diff))

    if print_report
        println("Manual OPE vs recurrence OPE")
        println("    pos_dim                 = ", pos_dim)
        println("    moment_dim              = ", moment_dim)
        println("    max |manual - recur|    = ", max_abs_diff)
        println("    Frobenius difference    = ", frob_diff)
        println("    max imaginary coeff     = ", max_imag_coeff)
        println("    max projection residual = ", max_projection_residual)

        if max_imag_coeff > imag_tol
            @warn "Manual OPE coefficients have non-negligible imaginary parts" max_imag_coeff imag_tol
        end
    end

    return (
        ope_manual = ope_manual,
        ope_recurrence = ope_recurrence,
        diff = diff,
        max_abs_diff = max_abs_diff,
        frob_diff = frob_diff,
        max_imag_coeff = max_imag_coeff,
        max_projection_residual = max_projection_residual,
    )
end



H2=TFIM(10, J=1.0, g=1.0, periodic=true)
start=time()
# rho=qboot(H2, show_progress=true, n=10, tol=1e-12)
# println("GS Energy:", inner(rho,H2))
ns = 10:30
energies = []
for n_val in ns
    rho = qboot(H2, show_progress=true, n=n_val, tol=1e-12)
    push!(energies, inner(rho, H2))
end

plot(ns, energies, xlabel="n", ylabel="Energy", legend=false, marker=:circle)
display(plot(ns, energies, xlabel="n", ylabel="Energy", legend=false, marker=:circle))

nd=time()
print("Energies:", energies)
print("Time:", nd-start)


