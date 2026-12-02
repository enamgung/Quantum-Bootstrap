using LinearAlgebra
using JuMP
using Plots
import MathOptInterface as MOI
include(joinpath(@__DIR__, "..", "..", "OperatorAlgebra.jl"))

if Base.find_package("Clarabel") !== nothing
    @eval using Clarabel
end
if Base.find_package("SCS") !== nothing
    @eval using SCS
end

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
    if isdefined(@__MODULE__, :Clarabel)
        return Clarabel.Optimizer
    elseif isdefined(@__MODULE__, :SCS)
        return SCS.Optimizer
    else
        error("No SDP optimizer found. Install Clarabel or SCS, or pass optimizer=YourOptimizer.Optimizer to qboot.")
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

    tr_basis = real.([trace(space.basis[t]) for t in 1:moment_dim])

    @constraint(
        model,
        tr_basis[1] + sum(tr_basis[t + 1] * x[t] for t in 1:(moment_dim - 1)) == 1.0
    )

    @constraint(
        model,
        F0 + sum(x[t] * Fks[t] for t in 1:(moment_dim - 1)) in PSDCone()
    )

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
        Hh = Hh + U * (n(up(i)) * n(dn(i)))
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
