using ITensors
using ITensorMPS
using LinearAlgebra
using Printf
using JuMP
using Clarabel
using Plots



# A "fermion operator string": coefficient × (op1(site1) op2(site2) ...)
struct Fermionic
  coef::ComplexF64
  ops::Vector{Tuple{String,Int}}  # (opname, site)
end

Fermionic() = Fermionic(1.0 + 0im, Tuple{String,Int}[])

cdag(is::Int...) = Fermionic(1.0 + 0im, [( "Cdag", i) for i in is])
c(is::Int...)    = Fermionic(1.0 + 0im, [( "C",    i) for i in is])

Base.:*(a::Fermionic, b::Fermionic) = Fermionic(a.coef*b.coef, vcat(a.ops, b.ops))
Base.:*(α::Number, a::Fermionic) = Fermionic(ComplexF64(α)*a.coef, a.ops)
Base.:*(a::Fermionic, α::Number) = Fermionic(a.coef*ComplexF64(α), a.ops)

# Infer number of sites jm the max index appearing in the string
infer_N(s::Fermionic) = isempty(s.ops) ? 0 : maximum(t[2] for t in s.ops)

# Convert a single string into an MPO (one-term OpSum)
function mpo(s::Fermionic; N::Union{Int,Nothing}=nothing, conserve_qns::Bool=false)
  N === nothing && (N = infer_N(s))
  sites = siteinds("Fermion", N; conserve_qns=conserve_qns)

  os = OpSum()
  args = Any[s.coef]
  for (name, i) in s.ops
    push!(args, name); push!(args, i)
  end
  os += args...  # same style as: os += -t,"Cdag",i,"C",i+1, ...

  return MPO(os, sites), sites
end


struct Pauli
  kind::UInt8          # 0=I, 1=X, 2=Y, 3=Z
  sites::Vector{Int}
end

const PI = UInt8(0)
const PX = UInt8(1)
const PY = UInt8(2)
const PZ = UInt8(3)

@inline function _mkpauli(kind::UInt8, is::Vararg{Int})
  v = collect(is)
  sort!(v)
  unique!(v)
  return Pauli(kind, v)
end

ID(is::Vararg{Int}) = _mkpauli(PI, is...)
X(is::Vararg{Int}) = _mkpauli(PX, is...)
Y(is::Vararg{Int}) = _mkpauli(PY, is...)
Z(is::Vararg{Int}) = _mkpauli(PZ, is...)

@inline function _opname_qubit(kind::UInt8)
  kind == PI && return "Id"
  kind == PX && return "X"
  kind == PY && return "Y"
  kind == PZ && return "Z"
  error("invalid Pauli kind: $kind")
end

function pauli_mpo(N::Int, p::Pauli; sites=nothing)
  if sites === nothing
    sites = siteinds("Qubit", N)
  else
    length(sites) == N || throw(ArgumentError("length(sites) must be N=$N"))
  end


  mark = falses(N)
  @inbounds for i in p.sites
    1 ≤ i ≤ N || throw(ArgumentError("site $i out of range 1:$N"))
    mark[i] = true
  end

  if N == 1
    localop = op(sites, mark[1] ? _opname_qubit(p.kind) : "Id", 1)
    return MPO([localop])
  end

  links = [Index(1, "Link,$i") for i in 1:(N-1)]
  Wtensors = Vector{ITensor}(undef, N)

  @inbounds for i in 1:N
    localop = op(sites, mark[i] ? _opname_qubit(p.kind) : "Id", i)

    # construct links, with boundaries having one bond index
    if i == 1
      r = links[1]
      gate = ITensor(r); gate[r => 1] = 1
      Wtensors[i] = localop * gate
    elseif i == N
      l = links[N-1]
      gate = ITensor(l); gate[l => 1] = 1
      Wtensors[i] = localop * gate
    else
      l = links[i-1]; r = links[i]
      gate = ITensor(l, r); gate[l => 1, r => 1] = 1
      Wtensors[i] = localop * gate
    end
  end

  return MPO(Wtensors)
end



struct OperatorSpace{O}
    basis::Vector{O}        
    ope::Array{Float64, 3}
    alphas::Vector{Float64}
    betas::Vector{Float64}
end

# Get the unprimed site indices used to build the MPO (works for MPO built from `sites`)
function _sites(H::MPO)
  try
    return siteinds(only, H; plev=0)  # preferred
  catch
    return [siteind(H, j; plev=0) for j in 1:length(H)]  # fallback
  end
end
_mpo_like(H::MPO) = MPO(_sites(H), "Id")

# Safe scaling without mutating shared tensor data:
# uses `*=` on a single tensor (rebind), which is safe for shallow copies
function scale_mpo(A::MPO, c::Number)
    B = copy(A)
    B[1] *= c        
    return B
end
function _sites(H::MPO)
  try
    return siteinds(only, H; plev=0)
  catch
    return [siteind(H, j; plev=0) for j in 1:length(H)]  # fallback
  end
end

identity_mpo(H::MPO) = MPO(firstsiteinds(H; plev=0), "Id")

function zero_mpo_like(H::MPO)
    Z = identity_mpo(H)
    Z[1] *= 0.0
    return Z
end

# MPO linear combination without truncation.
function add_mpo(A::MPO, B::MPO)
    return +(A, B)
end

function sub_mpo(A::MPO, B::MPO; kwargs...)
    return add_mpo(A, scale_mpo(B, -1); kwargs...)
end


"Exact operator composition C = A ∘ B, no truncation keywords passed to contract."
function compose_mpo_exact(A::MPO, B::MPO)
    # Equivalent to apply(A,B) in the docs, but avoids the keyword/Algorithm path
    Ap = prime(A, "Site")                 # A'
    C  = contract(Ap, B)                  # no kwargs
    C  = replaceprime(C, 2 => 1)          # restore paired prime levels
    return C
end

"Compose and then truncate (recommended way if contract keywords are broken)."
function mul_mpo(A::MPO, B::MPO; cutoff=1e-12, maxdim=2000, truncate=true)
    C = compose_mpo_exact(A, B)
    if truncate
        truncate!(C; cutoff=cutoff, maxdim=maxdim)
    end
    return C
end

hs_sites(H::MPO) = firstsiteinds(H; plev=0)
hs_total_dim(H::MPO) = prod(dim, hs_sites(H))

hs_trace(A::MPO) = tr(A) / hs_total_dim(A)
hs_inner(A::MPO, B::MPO) = inner(A, B) / hs_total_dim(A)
hs_norm(A::MPO) = norm(A) / sqrt(hs_total_dim(A))

# ------------------------- MPO Krylov/Lanczos -------------------------
function krylov(H::MPO;
    tol::Float64 = 1e-8,
    max_power::Union{Int, Nothing} = nothing,
    show_progress::Bool = true,

    # Multiplication/compression controls (these replace your monomial closure machinery)
    mul_cutoff::Float64 = 1e-12,
    mul_maxdim::Int = 2000,
    mul_alg::String = "auto",
    mul_truncate::Bool = true,

    # Optional: full reorthogonalization (helps if truncation breaks orthogonality)
    full_reorthogonalize::Bool = false,
)
    max_power === nothing && (max_power = typemax(Int))

    p0 = identity_mpo(H)
    basis = MPO[p0]             # p₀
    alphas = Float64[]
    betas  = Float64[]

    if show_progress
        println("    k     maxlinkdim      norm")
        @printf("%2d: %10d   % .6e\n", 0, maxlinkdim(p0), hs_norm(p0))
    end

    while length(alphas) < max_power
        pk = basis[end]

        # v_new = H * p_k
        v_new = mul_mpo(H, pk; cutoff=mul_cutoff, maxdim=mul_maxdim, truncate=mul_truncate)

        # α_k = <p_k, v_new>
        αc = hs_inner(pk, v_new)
        α  = real(αc)
        push!(alphas, α)

        # v_new ← v_new − α_k p_k − β_{k−1} p_{k−1}
        v_new = add_mpo(v_new, scale_mpo(pk, -αc))

        if !isempty(betas)
            v_new = add_mpo(v_new, scale_mpo(basis[end - 1], -betas[end]))
        end

        if full_reorthogonalize
            for j in 1:length(basis)-1
                pj = basis[j]
                cj = hs_inner(pj, v_new)
                v_new = add_mpo(v_new, scale_mpo(pj, -cj))
            end
        end

        # β_k = ||v_new||
        nrm = hs_norm(v_new)

        if show_progress
            @printf("alpha=% .6e  norm=% .6e  maxlinkdim=%d\n", α, nrm, maxlinkdim(v_new))
        end

        if nrm < tol
            show_progress && println("Lanczos converged at k=$(length(alphas)) (norm < tol).")
            break
        end

        push!(betas, nrm)

        # Normalize: p_{k+1} = v_new / β_k
        v_new = scale_mpo(v_new, 1 / nrm)
        push!(basis, v_new)

        if show_progress
            @printf("%2d: %10d   % .6e\n", length(basis) - 1, maxlinkdim(v_new), nrm)
        end
    end

    # Match your convention: basis length == length(alphas)
    if length(basis) > length(alphas)
        pop!(basis)
    end

    # --- Build tridiagonal T and OPE stack (same math as your code) ---
    n = length(alphas)
    α = collect(alphas[1:n])
    β = (n > 1) ? collect(betas[1:n - 1]) : Float64[]

    Ttri = diagm(0 => α)
    if n > 1
        Ttri += diagm(1  => β)
        Ttri += diagm(-1 => β)
    end

    p_prev = zeros(Float64, n, n)
    p_curr = Matrix{Float64}(I, n, n)
    ope    = Vector{Matrix{Float64}}(undef, n)
    ope[1] = copy(p_curr)
    for k in 2:n
        rhs = Ttri * p_curr - α[k - 1] * p_curr
        if k > 2
            rhs .-= β[k - 2] .* p_prev
        end
        if abs(β[k - 1]) < 1e-12
            for kk in k:n
                ope[kk] = zeros(n, n)
            end
            break
        end
        p_next = rhs / β[k - 1]
        ope[k] = copy(p_next)
        p_prev, p_curr = p_curr, p_next
    end

    ope_stack = Array{Float64,3}(undef, n, n, n)
    for k in 1:n
        ope_stack[:, :, k] = ope[k]
    end

    return OperatorSpace{MPO}(basis, ope_stack, α, β)
end

# ------------------------- Projection/reconstruction -------------------------
function represent(space::OperatorSpace{MPO}, X::MPO)::Vector{ComplexF64}
    y = ComplexF64[]
    @inbounds for p in space.basis
        if hs_norm(p) < 1e-12
            push!(y, 0.0 + 0im)
        else
            push!(y, hs_inner(p, X))
        end
    end
    return y
end

function reconstruct(space::OperatorSpace{MPO}, coeffs::AbstractVector{<:Real}
)
    @assert length(coeffs) == length(space.basis)
    # start from 0 * I (keeps indices consistent)
    Hlike = space.basis[1]
    acc = zero_mpo_like(Hlike)
    @inbounds for (c, p) in zip(coeffs, space.basis)
        if c != 0
            acc = add_mpo(acc, scale_mpo(p, c))
        end
    end
    return acc
end

# Relaxed bootstrap:
#   - build Krylov/Lanczos basis to m = relax_factor * n (default 2n)
#   - build OPE stack of size m×m×m
#   - impose PSD constraint only on the top-left n×n block (K_j,K_k for j,k≤n)
#     while allowing ρ to live in the full span of size m.
function qboot(H::MPO;
    show_progress::Bool = false,
    tol::Float64 = 1e-8,
    max_power::Union{Int, Nothing} = nothing,  # interpreted as the *moment* size n
    relax_factor::Int = 2,

    mul_cutoff::Float64 = 1e-12,
    mul_maxdim::Int = 2000,
    mul_alg::String = "auto",
    mul_truncate::Bool = true,
    full_reorthogonalize::Bool = false,

    tol_gap_abs::Float64 = 1e-8,
    tol_gap_rel::Float64 = 1e-8,
    tol_feas::Float64    = 1e-8,
    max_iter::Int = 200_000,
)
    max_power === nothing && (max_power = 10)

    n_moment = max_power
    @assert n_moment >= 1
    @assert relax_factor >= 1

    m_basis = relax_factor * n_moment

    space = krylov(H;
        tol=tol, max_power=m_basis, show_progress=show_progress,
        mul_cutoff=mul_cutoff, mul_maxdim=mul_maxdim, mul_alg=mul_alg, mul_truncate=mul_truncate,
        full_reorthogonalize=full_reorthogonalize,
    )

    m = length(space.basis)
    if m < m_basis && show_progress
        @printf("Warning: Krylov converged early (built m=%d < requested %d). Relaxation uses m=%d.\n", m, m_basis, m)
    end

    # Clamp n_moment if Krylov is shorter than requested
    n = min(n_moment, m)

    # Energy objective coefficients for ρ expansion in the full m-dimensional Krylov span
    cfull = real.(represent(space, H))
    cvec  = cfull[2:m]  # length m-1

    # Normalized trace coefficients:
    #   if ρ = K₀ + Σ_{k=1}^{m-1} x[k] K_k,
    #   then Tr(ρ)/d = t₀ + Σ_{k=1}^{m-1} x[k] t_k,
    #   where t_j = Tr(K_j)/d.
    #
    # In exact Lanczos arithmetic we expect t₀ = 1 and t_k = 0 for k ≥ 1,
    # but imposing the equality explicitly stabilizes the SDP when the basis
    # is only approximately orthogonal.
    tfull = Vector{Float64}(undef, m)
    @inbounds for k in 1:m
        tfull[k] = real(hs_trace(space.basis[k]))
    end
    tconst = tfull[1]
    tvec   = tfull[2:m]

    # Build the relaxed OPE tensor by slicing the top-left n×n block
    #   ope_relaxed is n×n×m, where the last index spans the full ρ expansion.
    ope_relaxed = space.ope[1:n, 1:n, 1:m]
    F0  = ope_relaxed[:, :, 1]
    Fks = [ope_relaxed[:, :, k] for k in 2:m]

    model = Model(Clarabel.Optimizer)
    if !show_progress
        set_silent(model)
    end

    set_optimizer_attribute(model, "max_iter",    max_iter)
    set_optimizer_attribute(model, "tol_gap_abs", tol_gap_abs)
    set_optimizer_attribute(model, "tol_gap_rel", tol_gap_rel)
    set_optimizer_attribute(model, "tol_feas",    tol_feas)

    @variable(model, x[1:m-1])
    @constraint(model, F0 + sum(x[k] * Fks[k] for k in 1:m-1) in PSDCone())
    @constraint(model, tconst + sum(tvec[k] * x[k] for k in 1:m-1) == 1.0)
    @objective(model, Min, sum(cvec[k] * x[k] for k in 1:m-1))
    optimize!(model)

    xval = value.(x)
    coeffs = vcat(1.0, xval)  # ρ in span{K_1..K_m}
    rho = reconstruct(space, coeffs)

    return rho
end


Fermionic() = Fermionic(1.0 + 0im, Tuple{String,Int}[])

cdagup(is::Int...) = Fermionic(1.0 + 0im, [("Cdagup", i) for i in is])
cup(is::Int...)    = Fermionic(1.0 + 0im, [("Cup",    i) for i in is])
cdagdn(is::Int...) = Fermionic(1.0 + 0im, [("Cdagdn", i) for i in is])
cdn(is::Int...)    = Fermionic(1.0 + 0im, [("Cdn",    i) for i in is])

nup(i::Int) = Fermionic(1.0 + 0im, [("Nup", i)])
ndn(i::Int) = Fermionic(1.0 + 0im, [("Ndn", i)])

Base.:*(a::Fermionic, b::Fermionic) = Fermionic(a.coef*b.coef, vcat(a.ops, b.ops))
Base.:*(α::Number, a::Fermionic) = Fermionic(ComplexF64(α)*a.coef, a.ops)
Base.:*(a::Fermionic, α::Number) = Fermionic(a.coef*ComplexF64(α), a.ops)

# Convert a list of strings into an MPO
function mpo_from_terms(terms::Vector{Fermionic}, sites::Vector{<:Index};
                        splitblocks::Bool=true,
                        out_eltype::Type{<:Number}=ComplexF64)
  os = OpSum()

  for s in terms
    # Build a single tuple (Number,String,Int,String,Int,...)
    args = Any[s.coef]
    for (name, i) in s.ops
      push!(args, name)
      push!(args, i)
    end
    os += Tuple(args)
  end

  return MPO(out_eltype, os, sites; splitblocks=splitblocks)
end


# total number operator N = Σ_i (Nup_i + Ndn_i)
function number_mpo(sites)
  N = length(sites)
  os = OpSum()
  for i in 1:N
    os += 1.0, "Nup", i
    os += 1.0, "Ndn", i
  end
  return MPO(os, sites)
end



function hubbard(N::Int; t::Real=1.0, U::Real=1.0, periodic::Bool=false)
  up(i) = i
  dn(i) = N + i
  os = OpSum()

  add_hop!(a,b,amp) = begin
    os += amp, "Cdag", a, "C", b
    os += amp, "Cdag", b, "C", a
    nothing
  end
  for i in 1:(N-1)
    j = i+1
    add_hop!(up(i), up(j), -t)
    add_hop!(dn(i), dn(j), -t)
  end
  if periodic && N > 2
    add_hop!(up(N), up(1), -t)
    add_hop!(dn(N), dn(1), -t)
  end
  for i in 1:N
    os += U, "N", up(i), "N", dn(i)
  end
  return os
end

function TFIM(L::Integer; J::Real=1.0, g::Real=1.0, periodic::Bool=true, sites=nothing)
  L = Int(L)
  sites === nothing && (sites = siteinds("Qubit", L))

  os = OpSum()

  for i in 1:L
    j = i == L ? 1 : i + 1
    if periodic || i < L
      os += (-J), "Z", i, "Z", j
    end
  end

  for i in 1:L
    os += (-g), "X", i
  end

  return MPO(os, sites)
end

function tfim_exact_ground_energy(L::Int; J::Real=1.0, g::Real=1.0, periodic::Bool=true)
    dimH = 1 << L
    Hmat = zeros(Float64, dimH, dimH)

    for state in 0:(dimH - 1)
        row = state + 1
        diag_term = 0.0

        for i in 1:L
            j = (i == L) ? 1 : (i + 1)
            if periodic || i < L
                si = ((state >> (i - 1)) & 0x1) == 0 ? 1.0 : -1.0
                sj = ((state >> (j - 1)) & 0x1) == 0 ? 1.0 : -1.0
                diag_term += -J * si * sj
            end
        end
        Hmat[row, row] = diag_term

        for i in 1:L
            flipped = state ⊻ (1 << (i - 1))
            Hmat[row, flipped + 1] += -g
        end
    end

    return eigmin(Hermitian(Hmat))
end


function sweep_example(L::Int; J::Real=1.0, g::Real=1.0, depths=1:10)
  H1 = TFIM(L; J=J, g=g, periodic=true)
  exact_energy = tfim_exact_ground_energy(L; J=J, g=g, periodic=true)
  depth_list = collect(depths)
  energies = Float64[]

  for depth in depth_list
    rho = qboot(H1;
      show_progress=false,
      tol=1e-8,
      max_power=depth,
      mul_cutoff=1e-12,
      mul_maxdim=2000,
      mul_alg="auto",
      mul_truncate=true,
      tol_gap_abs=1e-8,
      tol_gap_rel=1e-8,
      tol_feas=1e-8,
      max_iter=200_000,
    )
    push!(energies, real(hs_inner(rho, H1)))
  end

  p = plot(
    depth_list,
    energies;
    marker=:circle,
    linewidth=2,
    label="Qboot energy",
    xlabel="Krylov depth",
    ylabel="Energy",
    ylims=(-20, 0),
    legend=:bottomright,
    title="Qboot sweep vs exact ground energy",
  )
  if exact_energy !== nothing
    hline!(p, [exact_energy]; linestyle=:dash, linewidth=2, label="Exact ground energy")
  end
  display(p)
  return p
end


sweep_example(7; J=1.0, g=1.0, depths=1:14)