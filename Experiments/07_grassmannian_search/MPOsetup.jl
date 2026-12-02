using ITensors
using ITensorMPS
using LinearAlgebra


struct Pauli
  kind::UInt8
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

I(is::Vararg{Int}) = _mkpauli(PI, is...)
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




identity_mpo(H::MPO) = MPO(firstsiteinds(H; plev=0), "Id")

function zero_mpo(H::MPO)
  Z = identity_mpo(H)
  Z[1] *= 0.0
  return Z
end

function compose_mpo_exact(A::MPO, B::MPO)
  Ap = prime(A, "Site")
  C  = contract(Ap, B)       
  C  = replaceprime(C, 2 => 1)
  return C
end

function mul_mpo(A::MPO, B::MPO; cutoff=1e-12, maxdim=2000, truncate=true)
  C = compose_mpo_exact(A, B)
  if truncate
    truncate!(C; cutoff=cutoff, maxdim=maxdim)
  end
  return C
end

@inline function mpo_maxbond(A::MPO)
  ls = linkinds(A)
  return isempty(ls) ? 1 : maximum(dim.(ls))
end

@inline function hilbert_dim(Id::MPO)
  d = real(inner(Id, Id))
  d > 0 || error("Invalid Hilbert-space dimension from Tr(Id): d=$d")
  return d
end


# Normalized trace and inner

@inline function mpo_trace(A::MPO, Id::MPO, d::Real)
  return tr(A) / d
end

@inline function mpo_inner(A::MPO, B::MPO, d::Real)
  return inner(A, B) / d
end

@inline function mpo_norm(A::MPO, d::Real)
  return sqrt(real(mpo_inner(A, A, d)))
end

@inline function normalize_mpo!(A::MPO, d::Real)
  norm = mpo_norm(A, d)
  norm > 0 || error("Zero norm encountered while normalizing an MPO.")
  A[1] *= (1 / norm)
  return norm
end
