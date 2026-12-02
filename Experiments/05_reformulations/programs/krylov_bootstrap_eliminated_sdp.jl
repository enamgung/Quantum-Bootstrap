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
    qboot(H; n=10, operator_space=nothing, ...)

Binary-operator version of the MPO qboot:

- positivity set: K0,...,K_{n-1}; PSD block size n × n
- rho ansatz set: K0,...,K_{2n-2}
- the Krylov/OPE work space has at least 2n vectors and is cut to
  n × n × (2n-1) for the SDP moment matrix.

The first coefficient is fixed to 1, so the normalized trace constraint
`trace(rho) = 1` is enforced in the same way as the MPO code.

Pass a precomputed `operator_space` to reuse one sufficiently large Krylov/OPE
construction across several values of `n`.  The space must contain at least
`2n` basis vectors.
"""
function qboot(H::O;
    n::Int = 10,
    D::Union{Nothing,Real} = nothing,
    Iminusrho::Bool = false,
    operator_space::Union{Nothing,OperatorSpace{O}} = nothing,
    show_progress::Bool = false,
    tol::Float64 = 1e-8,
    full_reorthogonalize::Bool = false,
    optimizer = nothing,
    solver_attributes = Dict{String,Any}(),
    return_details::Bool = false,
) where {O<:Operator}
    n >= 1 || error("n must be at least 1.")
    D === nothing || D >= 1 || error("D must be at least 1.")

    if Iminusrho && D === nothing
        error(
            "Iminusrho=true requires D to be specified. " *
            "In this normalized-trace convention, rho_code = D * rho_physical, " *
            "so I - rho_physical >= 0 becomes D*I - rho_code >= 0."
        )
    end
    n >= 1 || error("n must be at least 1.")
    D === nothing || D >= 1 || error("D must be at least 1.")

    # Work dimension for the tridiagonal/OPE construction.
    # Moment dimension is only K0,...,K_{2n-2}.
    work_dim = 2n
    moment_dim = 2n - 1

    space = if operator_space === nothing
        krylov(H;
            tol = tol,
            max_power = work_dim,
            show_progress = show_progress,
            full_reorthogonalize = full_reorthogonalize,
        )
    else
        operator_space
    end

    if length(space.basis) < work_dim
        error("Lanczos/Krylov terminated early (got kdim=$(length(space.basis)) < work_dim=$work_dim).")
    end
    if any(size(space.ope) .< (n, n, moment_dim))
        error("Precomputed OPE is too small for n=$n; need at least ($n, $n, $moment_dim), got $(size(space.ope)).")
    end

    # Correct closure cut:
    # positivity basis K0,...,K_{n-1}
    # rho/moment basis K0,...,K_{2n-2}
    ope_cut = space.ope[1:n, 1:n, 1:moment_dim]

    h = real.([inner(space.basis[t], H) for t in 1:moment_dim])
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
    D !== nothing && @constraint(model, 1.0 + sum(x[t]^2 for t in 1:(moment_dim - 1)) <= D)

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

    # Standard Krylov/bootstrap positivity:
    #
    #     F(rho) >= 0
    #
    @constraint(model, moment_matrix in PSDCone())

    # Optional upper-bound constraint coming from physical density-matrix
    # positivity:
    #
    #     0 <= rho_physical <= I
    #
    # In the normalized-trace convention used here,
    #
    #     rho_code = D * rho_physical,
    #
    # because coeff(K0) = 1 while K0 = I. Therefore
    #
    #     I - rho_physical >= 0
    #
    # is equivalent to
    #
    #     D*I - rho_code >= 0.
    #
    # Projecting this onto the same positivity/Krylov space gives
    #
    #     D*F(I) - F(rho_code) >= 0.
    #
    # Since F(I) = F0 in this basis, impose
    #
    #     D*F0 - moment_matrix >= 0.
    #
    if Iminusrho
        @expression(
            model,
            I_minus_rho_moment_matrix,
            D * F0 - moment_matrix
        )

        @constraint(
            model,
            I_minus_rho_moment_matrix in PSDCone()
        )
    end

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

    # Pad unused coefficients when a larger shared Krylov space was supplied.
    coeffs = vcat(1.0, xval, zeros(length(space.basis) - moment_dim))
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



# ------------------------- qboot flat-direction / relaxation diagnostics -------------------------
# Paste below qboot(...).
#
# Main call:
#
#     diag = qboot_flat_direction_tests(H2; n=10, tol=1e-12, show_progress=true)
#
# Optional Hermitian extra candidates Q:
#
#     diag = qboot_flat_direction_tests(H2; n=10, extra_hermitian_Qs=candidates)
#
# Important:
# - This assumes the same qboot convention:
#       rho = K0 + x1 K1 + ... + x_{2n-2} K_{2n-2}
# - The objective-kernel directions Δ are searched only in the active x-space,
#   so Δ has no K0 component and no K_{2n-1} component.
# - Uses LinearAlgebra.norm explicitly to avoid conflict with Operator norm.

function _qboot_sym(A::AbstractMatrix)
    B = Matrix(A)
    return 0.5 .* (B + B')
end

function _qboot_min_eig(A::AbstractMatrix)
    return minimum(LinearAlgebra.eigvals(LinearAlgebra.Symmetric(_qboot_sym(A))))
end

function _qboot_mat_inner(A::AbstractMatrix, B::AbstractMatrix)
    return sum(A .* B)
end

function _qboot_is_psd(A::AbstractMatrix; eig_tol::Float64=1e-8)
    return _qboot_min_eig(A) >= -eig_tol
end

function _qboot_max_psd_step(
    M0::AbstractMatrix,
    D::AbstractMatrix,
    sgn::Float64;
    eig_tol::Float64 = 1e-8,
    t_large::Float64 = 1e8,
    max_expand::Int = 80,
    bisect_iters::Int = 80,
)
    _qboot_is_psd(M0; eig_tol=eig_tol) || @warn "Starting moment matrix is not PSD within tolerance" min_eig=_qboot_min_eig(M0)

    lo = 0.0
    hi = 1.0

    for _ in 1:max_expand
        if _qboot_is_psd(M0 + (sgn * hi) .* D; eig_tol=eig_tol)
            lo = hi
            hi *= 2.0

            if lo >= t_large
                return Inf
            end
        else
            break
        end
    end

    if lo >= t_large
        return Inf
    end

    for _ in 1:bisect_iters
        mid = 0.5 * (lo + hi)

        if _qboot_is_psd(M0 + (sgn * mid) .* D; eig_tol=eig_tol)
            lo = mid
        else
            hi = mid
        end
    end

    return lo
end

function _qboot_operator_residual_norm(X)
    val = real(inner(X, X))
    return sqrt(max(val, 0.0))
end

function qboot_flat_direction_tests(
    H::O;
    n::Int = 10,
    show_progress::Bool = false,
    tol::Float64 = 1e-8,
    full_reorthogonalize::Bool = false,
    optimizer = nothing,
    solver_attributes = Dict{String,Any}(),
    null_atol::Float64 = 1e-10,
    null_rtol::Float64 = 1e-10,
    eig_tol::Float64 = 1e-8,
    t_large::Float64 = 1e8,
    max_report::Int = 12,
    extra_hermitian_Qs::Union{Nothing,Vector{O}} = nothing,
) where {O<:Operator}

    n >= 2 || error("Use n >= 2 for flat-direction diagnostics.")

    # Same qboot dimensions.
    work_dim = 2n
    moment_dim = 2n - 1
    dvar = moment_dim - 1

    space = krylov(H;
        tol = tol,
        max_power = work_dim,
        show_progress = show_progress,
        full_reorthogonalize = full_reorthogonalize,
    )

    if length(space.basis) < work_dim
        error("Lanczos/Krylov terminated early: got kdim=$(length(space.basis)) < work_dim=$work_dim.")
    end

    pos_dim = n

    ope_cut = space.ope[1:pos_dim, 1:pos_dim, 1:moment_dim]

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

    @variable(model, x[1:dvar])

    @expression(
        model,
        moment_matrix,
        F0 + sum(x[t] * Fks[t] for t in 1:dvar)
    )

    psd_con = @constraint(model, moment_matrix in PSDCone())

    @objective(
        model,
        Min,
        Econst + sum(c[t] * x[t] for t in 1:dvar)
    )

    optimize!(model)

    if !has_values(model)
        error("SDP returned no primal solution. termination_status=$(termination_status(model)), primal_status=$(primal_status(model))")
    end

    xval = Float64.(value.(x))
    Mstar = Float64.(value.(moment_matrix))
    Mstar = _qboot_sym(Mstar)

    coeffs = vcat(1.0, xval, zeros(work_dim - moment_dim))
    rho = reconstruct(space, coeffs)
    energy = inner(rho, H)

    result = QBootResult{O}(
        rho,
        energy,
        objective_value(model),
        xval,
        coeffs,
        space,
        termination_status(model),
        primal_status(model),
    )

    println()
    println("============================================================")
    println("qboot flat-direction diagnostics")
    println("============================================================")
    println("n                         = ", n)
    println("work_dim                  = ", work_dim, "   # K0,...,K_$(work_dim - 1)")
    println("moment_dim                = ", moment_dim, "   # K0,...,K_$(moment_dim - 1)")
    println("active x variables         = ", dvar, "   # K1,...,K_$(moment_dim - 1)")
    println("objective value            = ", objective_value(model))
    println("reconstructed <rho,H>      = ", energy)
    println("min eig M(rho*)            = ", _qboot_min_eig(Mstar))

    # ------------------------------------------------------------
    # 1. Objective-kernel diagnostic:
    #
    # Find y in active x-space such that
    #
    #     sum_t y_t Tr(K_t) = 0,
    #     sum_t y_t <K_t,H> = 0,
    #
    # with t = 1,...,2n-2 in mathematical indexing.
    # In Julia active variable index t means K_t.
    # ------------------------------------------------------------

    tr_basis = real.([trace(space.basis[t]) for t in 1:moment_dim])
    tr_tail = tr_basis[2:end]

    Aker = zeros(Float64, 2, dvar)
    Aker[1, :] .= tr_tail
    Aker[2, :] .= c

    Nker = LinearAlgebra.nullspace(Aker; atol=null_atol, rtol=null_rtol)

    kernel_reports = NamedTuple[]

    for a in 1:size(Nker, 2)
        y = Float64.(Nker[:, a])
        ynrm = LinearAlgebra.norm(y)

        if ynrm <= 0
            continue
        end

        y ./= ynrm

        D = zeros(Float64, pos_dim, pos_dim)

        for t in 1:dvar
            D .+= y[t] .* Fks[t]
        end

        D = _qboot_sym(D)

        ev = LinearAlgebra.eigvals(LinearAlgebra.Symmetric(D))

        pos_norm = LinearAlgebra.norm(max.(ev, 0.0))
        neg_norm = LinearAlgebra.norm(min.(ev, 0.0))
        frob_norm = LinearAlgebra.norm(vec(D))

        t_plus = _qboot_max_psd_step(
            Mstar,
            D,
            +1.0;
            eig_tol = eig_tol,
            t_large = t_large,
        )

        t_minus = _qboot_max_psd_step(
            Mstar,
            D,
            -1.0;
            eig_tol = eig_tol,
            t_large = t_large,
        )

        push!(
            kernel_reports,
            (
                index = a,
                y = y,
                delta_coeffs_active = y,
                trace_overlap = dot(tr_tail, y),
                objective_overlap = dot(c, y),
                moment_matrix = D,
                frobenius_norm = frob_norm,
                eig_min = minimum(ev),
                eig_max = maximum(ev),
                positive_eig_norm = pos_norm,
                negative_eig_norm = neg_norm,
                psd_effect = max(pos_norm, neg_norm),
                t_plus = t_plus,
                t_minus = t_minus,
            )
        )
    end

    if !isempty(kernel_reports)
        perm = sortperm(
            collect(eachindex(kernel_reports));
            by = i -> kernel_reports[i].psd_effect,
            rev = true,
        )
        kernel_reports = kernel_reports[perm]
    end

    println()
    println("------------------------------------------------------------")
    println("1. Objective-kernel diagnostic")
    println("------------------------------------------------------------")
    println("dim active x-space          = ", dvar)
    println("rank [trace; objective]     = ", LinearAlgebra.rank(Aker; atol=null_atol, rtol=null_rtol))
    println("objective-kernel dimension  = ", size(Nker, 2))
    println("max |trace(K_t), t>0|       = ", maximum(abs.(tr_tail)))
    println("max |objective coeff c_t|   = ", maximum(abs.(c)))

    if isempty(kernel_reports)
        println("No nonzero objective-kernel directions found.")
    else
        println()
        println("Top objective-kernel directions by PSD effect:")
        println("idx    ||M(Δ)||F        pos-eig-norm     neg-eig-norm     λmin(MΔ)        λmax(MΔ)        t+              t-")

        for r in kernel_reports[1:min(max_report, length(kernel_reports))]
            tps = isinf(r.t_plus) ? "Inf" : @sprintf("%.3e", r.t_plus)
            tms = isinf(r.t_minus) ? "Inf" : @sprintf("%.3e", r.t_minus)

            @printf(
                "%3d   % .6e   % .6e   % .6e   % .6e   % .6e   %10s   %10s\n",
                r.index,
                r.frobenius_norm,
                r.positive_eig_norm,
                r.negative_eig_norm,
                r.eig_min,
                r.eig_max,
                tps,
                tms,
            )
        end
    end

    # ------------------------------------------------------------
    # 2. Feasible-line test:
    #
    # Already included above as t_plus and t_minus.
    # Large or infinite t means rho* + t Δ can move far while objective is fixed.
    # ------------------------------------------------------------

    println()
    println("------------------------------------------------------------")
    println("2. Feasible-line test")
    println("------------------------------------------------------------")
    println("For each objective-kernel Δ above:")
    println("  t+ = max t >= 0 with M(rho* + t Δ) >= 0")
    println("  t- = max t >= 0 with M(rho* - t Δ) >= 0")
    println("If t+ or t- is Inf, the line stayed PSD up to t_large = ", t_large)

    # ------------------------------------------------------------
    # 3. Product-consistency / closure test:
    #
    # Check whether products K_i K_j for i,j <= n close into K_0,...,K_{2n-2}.
    # If residual is large, the current moment_dim is missing product directions.
    # ------------------------------------------------------------

    max_imag_coeff = 0.0
    max_projection_residual = 0.0
    worst_pair = (0, 0)

    for i in 1:pos_dim
        Ki = space.basis[i]

        for j in 1:pos_dim
            Kj = space.basis[j]

            prod = Ki * Kj
            coeff_prod = represent(space, prod)

            for μ in 1:moment_dim
                max_imag_coeff = max(max_imag_coeff, abs(imag(coeff_prod[μ])))
            end

            coeff_pad = zeros(Float64, length(space.basis))
            coeff_pad[1:moment_dim] .= real.(coeff_prod[1:moment_dim])

            proj = reconstruct(space, coeff_pad)
            resid = prod - proj
            resid_norm = _qboot_operator_residual_norm(resid)

            if resid_norm > max_projection_residual
                max_projection_residual = resid_norm
                worst_pair = (i, j)
            end
        end
    end

    product_closure_report = (
        pos_dim = pos_dim,
        moment_dim = moment_dim,
        max_imag_coeff = max_imag_coeff,
        max_projection_residual = max_projection_residual,
        worst_pair_julia_index = worst_pair,
        worst_pair_math_index = (worst_pair[1] - 1, worst_pair[2] - 1),
    )

    println()
    println("------------------------------------------------------------")
    println("3. Product-consistency / closure test")
    println("------------------------------------------------------------")
    println("Products checked             = K_i K_j with i,j = 0,...,$(pos_dim - 1)")
    println("Projected into               = K_0,...,K_$(moment_dim - 1)")
    println("max imaginary coeff          = ", max_imag_coeff)
    println("max projection residual      = ", max_projection_residual)
    println("worst pair, Julia index      = ", worst_pair)
    println("worst pair, math index       = ", (worst_pair[1] - 1, worst_pair[2] - 1))

    # Optional extra Hermitian Q checks.
    #
    # Assumes Q is Hermitian.
    # For Hermitian H,Q:
    #
    #     Q†Q = Q^2,
    #     [H,Q]†[H,Q] = -[H,Q]^2,
    #
    # because [H,Q] is anti-Hermitian.
    #
    # These are exact expectation values against the reconstructed rho.
    # They are not automatically constraints unless you explicitly include them
    # in the SDP.
    q_reports = NamedTuple[]

    if extra_hermitian_Qs !== nothing
        println()
        println("Extra Hermitian-Q product checks")

        for (qidx, Q) in enumerate(extra_hermitian_Qs)
            QQ = Q * Q
            ell_QQ = real(inner(rho, QQ))

            comm = H * Q - Q * H
            comm_pos = (-1.0) * (comm * comm)
            ell_comm = real(inner(rho, comm_pos))

            max_AAQ = 0.0

            for i in 1:pos_dim
                Ki = space.basis[i]

                for j in 1:pos_dim
                    Kj = space.basis[j]

                    val = real(inner(rho, Ki * Kj * Q))
                    max_AAQ = max(max_AAQ, abs(val))
                end
            end

            repQ = represent(space, Q)
            repQ_moment_norm = LinearAlgebra.norm(real.(repQ[1:moment_dim]))
            repQ_tail_norm = LinearAlgebra.norm(real.(repQ[(moment_dim + 1):end]))

            qrep = (
                q_index = qidx,
                ell_QQ = ell_QQ,
                ell_commutator_square = ell_comm,
                max_abs_ell_KiKjQ = max_AAQ,
                represent_Q_moment_norm = repQ_moment_norm,
                represent_Q_tail_norm = repQ_tail_norm,
            )

            push!(q_reports, qrep)

            @printf(
                "Q[%3d]: ell(Q^2)=% .6e   ell([H,Q]^†[H,Q])=% .6e   max |ell(Ki Kj Q)|=% .6e   rep_tail_norm=% .6e\n",
                qidx,
                ell_QQ,
                ell_comm,
                max_AAQ,
                repQ_tail_norm,
            )
        end
    end

    # ------------------------------------------------------------
    # 4. Dual certificate check:
    #
    # We want a PSD Z such that approximately
    #
    #     H - E I  ==  sum_{i,j} Z_ij K_i K_j
    #
    # in coefficient space.
    #
    # Since F_mu[i,j] is the coefficient of K_mu in K_i K_j,
    # the certificate coefficients are
    #
    #     cert_mu = <Z, F_mu>.
    #
    # Target:
    #
    #     cert_0 = h_0 - E,
    #     cert_mu = h_mu,   mu >= 1.
    #
    # JuMP/MOI dual sign conventions can differ by cone representation,
    # so this tests both +dual and -dual and reports the better one.
    # ------------------------------------------------------------

    dual_report = nothing

    println()
    println("------------------------------------------------------------")
    println("4. Dual certificate check")
    println("------------------------------------------------------------")

    try
        Zraw = Matrix(dual(psd_con))
        Zraw = _qboot_sym(Zraw)

        target = vcat(Econst - objective_value(model), c)

        dual_candidates = NamedTuple[]

        for sgn in (+1.0, -1.0)
            Z = sgn .* Zraw
            Z = _qboot_sym(Z)

            cert = zeros(Float64, moment_dim)
            cert[1] = _qboot_mat_inner(Z, F0)

            for t in 1:dvar
                cert[t + 1] = _qboot_mat_inner(Z, Fks[t])
            end

            residual = cert - target

            push!(
                dual_candidates,
                (
                    sign = sgn,
                    Z = Z,
                    min_eig_Z = _qboot_min_eig(Z),
                    certificate_coeffs = cert,
                    target_coeffs = target,
                    residual = residual,
                    residual_norm = LinearAlgebra.norm(residual),
                    residual_max_abs = maximum(abs.(residual)),
                    dual_objective_from_Z = Econst - cert[1],
                )
            )
        end

        perm_dual = sortperm(
            collect(eachindex(dual_candidates));
            by = i -> dual_candidates[i].residual_norm,
        )

        dual_report = dual_candidates[perm_dual[1]]

        println("chosen dual sign             = ", dual_report.sign)
        println("min eig Z                    = ", dual_report.min_eig_Z)
        println("||certificate residual||     = ", dual_report.residual_norm)
        println("max |certificate residual|   = ", dual_report.residual_max_abs)
        println("dual objective from Z        = ", dual_report.dual_objective_from_Z)
        println("primal objective             = ", objective_value(model))
        println("duality gap estimate         = ", objective_value(model) - dual_report.dual_objective_from_Z)

        if !isempty(kernel_reports)
            max_dual_overlap = 0.0

            for r in kernel_reports
                overlap = abs(_qboot_mat_inner(dual_report.Z, r.moment_matrix))
                max_dual_overlap = max(max_dual_overlap, overlap)
            end

            println("max |<Z,M(Δ)>| over kernel   = ", max_dual_overlap)
            println("For exact objective-kernel directions, this should be near zero.")
        end

    catch err
        println("Could not read dual PSD certificate from solver.")
        println("Error type           = ", typeof(err))
        println("Error message        = ", sprint(showerror, err))
    end

    return (
        result = result,
        model = model,
        psd_constraint = psd_con,
        moment_matrix_value = Mstar,
        objective_kernel = kernel_reports,
        product_closure = product_closure_report,
        extra_Q_reports = q_reports,
        dual_certificate = dual_report,
    )
end




# ============================================================
# Scalar-evaluation escape diagnostic
#
# This directly tests the proposed cause of the Krylov-bootstrap stall:
#
#     x_mu(e) = p_mu(e)
#
# should produce
#
#     M_ij(e) = sum_mu C_ij^mu p_mu(e)
#             = p_i(e) p_j(e),
#
# so M(e) is PSD for arbitrary real e, while the SDP objective is e.
#
# If this remains true for several e below the objective returned by
# qboot, then the returned finite objective is not an SDP optimum.
# The exact finite-order relaxation is admitting the off-spectrum
# scalar-evaluation pseudo-state.
# ============================================================
function verify_qboot_scalar_evaluation_escape(
    H::O;
    n::Int = 6,
    test_energies::Union{Nothing,AbstractVector{<:Real}} = nothing,
    test_offsets::AbstractVector{<:Real} = [1.0, 5.0, 10.0],
    tol::Float64 = 1e-12,
    full_reorthogonalize::Bool = false,
    optimizer = nothing,
    solver_attributes = Dict{String,Any}(),
    precision_bits::Int = 256,
    factor_tol::Float64 = 1e-9,
    objective_tol::Float64 = 1e-10,
    normalization_tol::Float64 = 1e-10,
    psd_tol::Float64 = 1e-10,
    show_progress::Bool = false,
) where {O<:Operator}

    n >= 2 || error("Use n >= 2.")
    precision_bits >= 128 || error("Use precision_bits >= 128.")

    # --------------------------------------------------------
    # 1. Run the original qboot exactly as currently defined.
    # --------------------------------------------------------
    result = qboot(
        H;
        n = n,
        tol = tol,
        full_reorthogonalize = full_reorthogonalize,
        optimizer = optimizer,
        solver_attributes = solver_attributes,
        return_details = true,
        show_progress = show_progress,
    )

    solver_energy = result.objective_value
    space = result.space

    pos_dim = n
    work_dim = 2n
    moment_dim = 2n - 1

    length(space.basis) >= work_dim ||
        error("Krylov space is smaller than the qboot work dimension.")

    length(space.alphas) >= moment_dim - 1 ||
        error("Not enough Lanczos alpha coefficients.")

    length(space.betas) >= moment_dim - 1 ||
        error("Not enough Lanczos beta coefficients.")

    # This is exactly the affine map used by qboot.
    ope_cut = space.ope[1:pos_dim, 1:pos_dim, 1:moment_dim]

    # Objective coefficients:
    #
    #     ell(H) = sum_mu h_mu x_mu.
    h = real.(represent(space, H)[1:moment_dim])

    # Trace coefficients, used only to verify normalization.
    tr_basis = real.([
        trace(space.basis[μ])
        for μ in 1:moment_dim
    ])

    # --------------------------------------------------------
    # 2. Choose test energies.
    #
    # By default, test explicit energies below the finite value
    # returned by qboot. Users may instead pass energies below
    # a known exact ground-state energy.
    # --------------------------------------------------------
    energies = if test_energies === nothing
        offsets = Float64.(collect(test_offsets))

        isempty(offsets) &&
            error("test_offsets cannot be empty.")

        all(δ -> δ > 0.0, offsets) ||
            error("Every test offset must be positive.")

        solver_energy .- offsets
    else
        vals = Float64.(collect(test_energies))

        isempty(vals) &&
            error("test_energies cannot be empty.")

        vals
    end

    # Test from the least negative to the most negative value.
    energies = sort(energies; rev = true)

    println()
    println("============================================================")
    println("Scalar-evaluation escape diagnostic")
    println("============================================================")
    println("n                         = ", n)
    println("positivity basis          = K0,...,K_$(n - 1)")
    println("moment basis              = K0,...,K_$(moment_dim - 1)")
    println("qboot objective returned  = ", solver_energy)
    println("qboot reconstructed value = ", result.energy)
    println("qboot termination status  = ", result.termination_status)
    println("qboot primal status       = ", result.primal_status)
    println()

    reports = NamedTuple[]

    for e in energies
        report = setprecision(BigFloat, precision_bits) do
            e_big = BigFloat(e)

            alpha_big = BigFloat.(
                space.alphas[1:(moment_dim - 1)]
            )

            beta_big = BigFloat.(
                space.betas[1:(moment_dim - 1)]
            )

            # ------------------------------------------------
            # Evaluate the Lanczos orthogonal polynomials at e.
            #
            # Julia index μ corresponds to p_{μ-1}.
            #
            # p_0(e) = 1
            #
            # beta_{k-1} p_k(e)
            #     = (e-alpha_{k-1}) p_{k-1}(e)
            #       - beta_{k-2} p_{k-2}(e).
            # ------------------------------------------------
            p = zeros(BigFloat, moment_dim)
            p[1] = one(BigFloat)

            for k in 2:moment_dim
                denominator = beta_big[k - 1]

                iszero(denominator) &&
                    error(
                        "Encountered beta_$(k - 1)=0 while evaluating " *
                        "the scalar polynomials. The Krylov chain has " *
                        "already terminated."
                    )

                value =
                    (e_big - alpha_big[k - 1]) * p[k - 1]

                if k > 2
                    value -= beta_big[k - 2] * p[k - 2]
                end

                p[k] = value / denominator
            end

            # v(e) contains p_0(e),...,p_{n-1}(e).
            #
            # ||v v'||_F = ||v||_2^2, which is a useful scale
            # for avoiding overflow when e lies far below the
            # physical spectrum.
            matrix_scale = zero(BigFloat)

            for i in 1:pos_dim
                matrix_scale += p[i]^2
            end

            matrix_scale = max(matrix_scale, one(BigFloat))

            M_affine_scaled = zeros(Float64, pos_dim, pos_dim)
            M_outer_scaled = zeros(Float64, pos_dim, pos_dim)

            # ------------------------------------------------
            # Directly test the identity
            #
            #   sum_mu OPE[i,j,mu] p_mu(e)
            #       = p_i(e) p_j(e).
            #
            # The left side is the actual qboot affine matrix.
            # The right side is manifestly rank-one PSD.
            # ------------------------------------------------
            for i in 1:pos_dim
                for j in 1:pos_dim
                    affine_entry = zero(BigFloat)

                    for μ in 1:moment_dim
                        affine_entry +=
                            BigFloat(ope_cut[i, j, μ]) * p[μ]
                    end

                    outer_entry = p[i] * p[j]

                    M_affine_scaled[i, j] =
                        Float64(affine_entry / matrix_scale)

                    M_outer_scaled[i, j] =
                        Float64(outer_entry / matrix_scale)
                end
            end

            M_affine_scaled = _qboot_sym(M_affine_scaled)
            M_outer_scaled = _qboot_sym(M_outer_scaled)

            factorization_error =
                M_affine_scaled - M_outer_scaled

            factorization_frobenius_relative =
                LinearAlgebra.norm(vec(factorization_error))

            factorization_operator_relative =
                LinearAlgebra.opnorm(factorization_error, 2)

            scaled_min_eigenvalue =
                LinearAlgebra.eigmin(
                    LinearAlgebra.Symmetric(M_affine_scaled)
                )

            # ------------------------------------------------
            # Evaluate the actual qboot objective at x_mu=p_mu(e).
            # ------------------------------------------------
            evaluated_objective = zero(BigFloat)

            for μ in 1:moment_dim
                evaluated_objective += BigFloat(h[μ]) * p[μ]
            end

            objective_relative_error =
                Float64(
                    abs(evaluated_objective - e_big) /
                    max(abs(e_big), one(BigFloat))
                )

            # ------------------------------------------------
            # Verify the same normalization convention as qboot.
            # ------------------------------------------------
            evaluated_trace = zero(BigFloat)

            for μ in 1:moment_dim
                evaluated_trace += BigFloat(tr_basis[μ]) * p[μ]
            end

            expected_trace = BigFloat(tr_basis[1])

            normalization_relative_error =
                Float64(
                    abs(evaluated_trace - expected_trace) /
                    max(abs(expected_trace), one(BigFloat))
                )

            max_abs_coefficient = zero(BigFloat)

            for μ in 1:moment_dim
                max_abs_coefficient =
                    max(max_abs_coefficient, abs(p[μ]))
            end

            log10_max_abs_coefficient =
                iszero(max_abs_coefficient) ?
                -Inf :
                Float64(log10(max_abs_coefficient))

            # Record how the evaluation coefficients grow as the
            # Krylov cutoff is increased through prefixes of this
            # same Krylov chain.
            prefix_growth = NamedTuple[]

            for prefix_n in 2:n
                prefix_moment_dim = 2prefix_n - 1

                prefix_max = zero(BigFloat)

                for μ in 1:prefix_moment_dim
                    prefix_max = max(prefix_max, abs(p[μ]))
                end

                prefix_log10 =
                    iszero(prefix_max) ?
                    -Inf :
                    Float64(log10(prefix_max))

                push!(
                    prefix_growth,
                    (
                        n = prefix_n,
                        highest_polynomial_degree = 2prefix_n - 2,
                        log10_max_abs_coefficient = prefix_log10,
                    )
                )
            end

            # The affine matrix may acquire a tiny negative eigenvalue
            # from the Float64 OPE coefficients. Weyl's inequality says
            # that a negative eigenvalue no larger than the matrix
            # factorization error is consistent with the exact PSD
            # outer product.
            psd_consistent_with_outer_product =
                scaled_min_eigenvalue >=
                -(factorization_operator_relative + psd_tol)

            return (
                target_energy = Float64(e_big),
                evaluated_objective = Float64(evaluated_objective),
                evaluated_trace = Float64(evaluated_trace),
                objective_relative_error = objective_relative_error,
                normalization_relative_error =
                    normalization_relative_error,
                factorization_frobenius_relative =
                    factorization_frobenius_relative,
                factorization_operator_relative =
                    factorization_operator_relative,
                scaled_min_eigenvalue = scaled_min_eigenvalue,
                log10_max_abs_coefficient =
                    log10_max_abs_coefficient,
                below_solver_value =
                    Float64(e_big) < solver_energy,
                factorization_ok =
                    factorization_frobenius_relative <= factor_tol,
                objective_ok =
                    objective_relative_error <= objective_tol,
                normalization_ok =
                    normalization_relative_error <= normalization_tol,
                psd_consistent =
                    psd_consistent_with_outer_product,
                prefix_growth = prefix_growth,
                moments = p,
            )
        end

        push!(reports, report)
    end

    println(
        " target e       evaluated obj    rel(obj-e)   " *
        "rel(M-vv')    lambda_min(M/scale)   log10 max|p|   below solver"
    )

    for report in reports
        @printf(
            "% .7e   % .7e   %.3e   %.3e   % .3e          %8.3f       %s\n",
            report.target_energy,
            report.evaluated_objective,
            report.objective_relative_error,
            report.factorization_frobenius_relative,
            report.scaled_min_eigenvalue,
            report.log10_max_abs_coefficient,
            string(report.below_solver_value),
        )
    end

    println()
    println("Normalization errors:")

    for report in reports
        @printf(
            "  e=% .7e   relative trace error=%.3e\n",
            report.target_energy,
            report.normalization_relative_error,
        )
    end

    identity_verified = all(
        report ->
            report.factorization_ok &&
            report.objective_ok &&
            report.normalization_ok &&
            report.psd_consistent,
        reports,
    )

    lower_points_verified = all(
        report -> report.below_solver_value,
        reports,
    )

    diagnosis_verified =
        identity_verified && lower_points_verified

    println()
    println("------------------------------------------------------------")
    println("Coefficient-growth audit")
    println("------------------------------------------------------------")

    most_negative_index =
        argmin([report.target_energy for report in reports])

    growth_report = reports[most_negative_index]

    println(
        "Fixed test energy e = ",
        growth_report.target_energy,
    )

    println(
        " n    highest degree    log10(max |p_mu(e)|)"
    )

    for row in growth_report.prefix_growth
        @printf(
            "%2d         %3d                %10.4f\n",
            row.n,
            row.highest_polynomial_degree,
            row.log10_max_abs_coefficient,
        )
    end

    println()
    println("------------------------------------------------------------")
    println("Diagnostic verdict")
    println("------------------------------------------------------------")

    if diagnosis_verified
        println(
            "VERIFIED: every tested energy below the finite qboot " *
            "answer satisfies the same affine PSD constraint."
        )

        println(
            "For every tested e, the qboot matrix agrees with " *
            "v(e)v(e)' and the qboot objective agrees with e."
        )

        println(
            "The finite returned objective is therefore not an " *
            "optimum of the mathematical SDP."
        )

        println(
            "The observed finite stall is caused by numerical " *
            "failure to continue along the scalar-evaluation escape."
        )
    elseif identity_verified
        println(
            "The scalar-evaluation identity was verified, but not " *
            "every supplied test energy was below the solver value."
        )

        println(
            "Supply more negative test_energies or larger positive " *
            "test_offsets."
        )
    else
        println(
            "NOT VERIFIED at the requested tolerances."
        )

        println(
            "Inspect factorization, objective, normalization, and " *
            "scaled PSD errors above."
        )

        println(
            "For extremely negative e, failure may indicate Float64 " *
            "OPE cancellation; first retry with moderate offsets."
        )
    end

    # Do not return `result`, because QBootResult contains `rho`,
    # and interactive Julia environments may print the full operator.
    return (
        solver_energy = solver_energy,
        reconstructed_energy = result.energy,
        termination_status = result.termination_status,
        primal_status = result.primal_status,
        reports = reports,
        identity_verified = identity_verified,
        lower_points_verified = lower_points_verified,
        diagnosis_verified = diagnosis_verified,
    )
end




E_exact = -12.784906442996004

L = 10
D = 2^L

H2 = TFIM(
    L,
    J = 1.0,
    g = 1.0,
    periodic = true,
)

ns = collect(3:8)
max_n = maximum(ns)

# Build one sufficiently large Krylov space and reuse it for
# both versions of the SDP.
shared_space = krylov(
    H2;
    max_power = 2max_n,
    show_progress = true,
)

# ------------------------------------------------------------
# Compare:
#
#   1. Original qboot:
#          F(rho) >= 0
#
#   2. qboot with density-matrix upper bound:
#          0 <= F(rho) <= D F(I)
#
#      corresponding to
#
#          0 <= rho_physical <= I.
# ------------------------------------------------------------

energy_without_Iminusrho = Float64[]
energy_with_Iminusrho = Float64[]

for n in ns
    println()
    println("============================================================")
    println("n = ", n)
    println("============================================================")

    # --------------------------------------------------------
    # Original bootstrap
    # --------------------------------------------------------
    result_without = qboot(
        H2;
        n = n,
        D = D,
        Iminusrho = false,
        operator_space = shared_space,
        return_details = true,
        show_progress = false,
    )

    push!(
        energy_without_Iminusrho,
        result_without.objective_value,
    )

    println(
        "without I-rho constraint: ",
        result_without.objective_value,
    )

    # --------------------------------------------------------
    # Bootstrap with I - rho_physical >= 0
    #
    # Internally this is implemented as
    #
    #     D*F0 - F(rho_code) >= 0.
    # --------------------------------------------------------
    result_with = qboot(
        H2;
        n = n,
        D = D,
        Iminusrho = true,
        operator_space = shared_space,
        return_details = true,
        show_progress = false,
    )

    push!(
        energy_with_Iminusrho,
        result_with.objective_value,
    )

    println(
        "with I-rho constraint:    ",
        result_with.objective_value,
    )
end


# ------------------------------------------------------------
# Plot comparison
# ------------------------------------------------------------

plt = plot(
    ns,
    energy_without_Iminusrho;
    marker = :circle,
    label = "Without I - rho constraint",
    xlabel = "Krylov positivity dimension n",
    ylabel = "Ground-state energy lower bound",
    title = "Krylov Bootstrap: Effect of I - rho Constraint",
    legend = :best,
)

plot!(
    plt,
    ns,
    energy_with_Iminusrho;
    marker = :square,
    label = "With I - rho constraint",
)

hline!(
    plt,
    [E_exact];
    linestyle = :dot,
    linewidth = 2,
    label = "Exact ground-state energy",
)

display(plt)
