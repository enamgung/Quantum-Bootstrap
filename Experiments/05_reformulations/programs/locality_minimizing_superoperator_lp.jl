# =========================
#  Locality-minimizing superoperator via LP
#  Requires: JuMP + HiGHS
# =========================
using LinearAlgebra
using JuMP
using HiGHS

# --- Pauli matrices ---
const σI = ComplexF64[1 0; 0 1]
const σX = ComplexF64[0 1; 1 0]
const σY = ComplexF64[0 -im; im 0]
const σZ = ComplexF64[1 0; 0 -1]

const P_I = ComplexF64[1 0; 0 1]
const P_X = ComplexF64[0 1; 1 0]
const P_Y = ComplexF64[0 -im; im 0]
const P_Z = ComplexF64[1 0; 0 -1]

pauli(c::Char) = c=='I' ? P_I :
                 c=='X' ? P_X :
                 c=='Y' ? P_Y :
                 c=='Z' ? P_Z :
                 error("bad pauli char: $c")


# Kronecker product of a list of single-site ops
function kron_list(mats::Vector{Matrix{ComplexF64}})
    K = mats[1]
    for j in 2:length(mats)
        K = kron(K, mats[j])
    end
    return K
end

# Build an N-qubit Pauli string operator from sites->chars dict
function pauli_string_op(N::Int, dict::Dict{Int,Char})
    mats = Vector{Matrix{ComplexF64}}(undef, N)
    for i in 1:N
        mats[i] = pauli(get(dict, i, 'I'))
    end
    return kron_list(mats)
end

# Support size of a Pauli string encoded as Dict{Int,Char}
support_size(dict::Dict{Int,Char}) = count(!=('I'), values(dict))

# Enumerate Pauli strings up to support ≤ R (excluding identity optional)
function enumerate_pauli_strings(N::Int, R::Int; include_identity::Bool=false)
    strings = Dict{Int,Char}[]
    if include_identity
        push!(strings, Dict{Int,Char}())  # empty dict => all I
    end

    ops = ['X','Y','Z']
    # choose r sites and assign X/Y/Z
    for r in 1:R
        # generate site subsets of size r
        # simple combinatorics via recursive helper
        function choose_sites(start::Int, chosen::Vector{Int})
            if length(chosen) == r
                # assign ops to those sites (3^r)
                function assign_ops(idx::Int, dict::Dict{Int,Char})
                    if idx > r
                        push!(strings, copy(dict))
                        return
                    end
                    site = chosen[idx]
                    for c in ops
                        dict[site] = c
                        assign_ops(idx+1, dict)
                    end
                    delete!(dict, site)
                end
                assign_ops(1, Dict{Int,Char}())
                return
            end
            for s in start:(N - (r - length(chosen)) + 1)
                push!(chosen, s)
                choose_sites(s+1, chosen)
                pop!(chosen)
            end
        end
        choose_sites(1, Int[])
    end
    return strings
end

# Example Hamiltonian: TFIM (open chain)
function tfim_hamiltonian(N::Int; J::Float64=1.0, g::Float64=0.7)
    d = 2^N
    H = zeros(ComplexF64, d, d)

    # -J Σ Z_i Z_{i+1}
    for i in 1:(N-1)
        H += -J * pauli_string_op(N, Dict(i=>'Z', i+1=>'Z'))
    end
    # -g Σ X_i
    for i in 1:N
        H += -g * pauli_string_op(N, Dict(i=>'X'))
    end
    return H
end

# Main LP:
#   L(X) = Σ_s a_s (S_s X) + Σ_s b_s (X S_s)
# subject to shift constraints L(H^k) = H^{k+1} for k=0..n-1
# objective: minimize Σ w(|supp(s)|) (|a_s| + |b_s|)
function optimize_local_superoperator(H::Matrix{ComplexF64}, N::Int;
    R::Int=2, n::Int=3, weight_fn = r->r, include_identity_basis::Bool=false)

    # Basis strings S_s
    strdicts = enumerate_pauli_strings(N, R; include_identity=include_identity_basis)
    S = [pauli_string_op(N, d) for d in strdicts]
    supp = [support_size(d) for d in strdicts]
    w = [weight_fn(s) for s in supp]
    m = length(S)

    # Powers of H up to n+1
    Hp = Vector{Matrix{ComplexF64}}(undef, n+1)
    Hp[1] = I(size(H,1)) |> Matrix{ComplexF64}    # H^0
    for k in 2:(n+1)
        Hp[k] = Hp[k-1] * H
    end

    d = size(H,1)
    model = Model(HiGHS.Optimizer)
    set_silent(model)

    @variable(model, a[1:m])      # real coeffs
    @variable(model, b[1:m])      # real coeffs
    @variable(model, ua[1:m] >= 0)
    @variable(model, ub[1:m] >= 0)

    # |a_s|, |b_s| linearization
    @constraint(model, [i=1:m], ua[i] >=  a[i])
    @constraint(model, [i=1:m], ua[i] >= -a[i])
    @constraint(model, [i=1:m], ub[i] >=  b[i])
    @constraint(model, [i=1:m], ub[i] >= -b[i])

    # Shift constraints: L(H^k) == H^{k+1}
    # Enforce entrywise (real and imag parts) -> linear constraints in a,b
    for k in 0:(n-1)
        Hk   = Hp[k+1]
        Hk1  = Hp[k+2]

        # Precompute S_s*Hk and Hk*S_s to avoid redoing inside p,q loops
        LH = [S[i] * Hk for i in 1:m]
        RH = [Hk * S[i] for i in 1:m]

        for p in 1:d, q in 1:d
            # real part constraint
            @constraint(model,
                sum(a[i] * real(LH[i][p,q]) + b[i] * real(RH[i][p,q]) for i in 1:m)
                == real(Hk1[p,q])
            )
            # imag part constraint
            @constraint(model,
                sum(a[i] * imag(LH[i][p,q]) + b[i] * imag(RH[i][p,q]) for i in 1:m)
                == imag(Hk1[p,q])
            )
        end
    end

    @objective(model, Min, sum(w[i] * (ua[i] + ub[i]) for i in 1:m))
    optimize!(model)

    status = termination_status(model)
    if status != MOI.OPTIMAL
        error("LP did not solve optimally. status = $status")
    end

    aval = value.(a)
    bval = value.(b)

    # Build a callable superoperator
    function L(X::Matrix{ComplexF64})
        Y = zeros(ComplexF64, size(X)...)
        for i in 1:m
            if aval[i] != 0.0
                Y .+= aval[i] .* (S[i] * X)
            end
            if bval[i] != 0.0
                Y .+= bval[i] .* (X * S[i])
            end
        end
        return Y
    end

    return (; L, aval, bval, strdicts, supp, w)
end

# ---------- Demo ----------
N = 4
H = tfim_hamiltonian(N; J=1.0, g=0.7)

sol = optimize_local_superoperator(H, N; R=2, n=2, weight_fn=r->r)

# Verify: L(H^k) ≈ H^{k+1}
function verify_shift(sol, H; ncheck=2)
    Hp = [Matrix{ComplexF64}(I, size(H,1), size(H,2))]
    for k in 1:(ncheck+1)
        push!(Hp, Hp[end]*H)
    end
    for k in 0:(ncheck-1)
        err = norm(sol.L(Hp[k+1]) - Hp[k+2]) / max(norm(Hp[k+2]), 1e-12)
        println("k=$k  relative error = $err")
    end
end
verify_shift(sol, H; ncheck=2)

# Print largest-coefficient strings with their support size
function show_top_terms(sol; topk=10, thresh=1e-6)
    items = []
    for i in eachindex(sol.aval)
        cL = sol.aval[i]
        cR = sol.bval[i]
        if abs(cL) > thresh || abs(cR) > thresh
            push!(items, (i=i, supp=sol.supp[i], a=cL, b=cR, dict=sol.strdicts[i]))
        end
    end
    sort!(items, by = x -> -(abs(x.a)+abs(x.b)))
    println("Top terms (by |a|+|b|):")
    for x in items[1:min(topk, length(items))]
        println("supp=$(x.supp)  a=$(x.a)  b=$(x.b)  string=$(x.dict)")
    end
end
show_top_terms(sol)
