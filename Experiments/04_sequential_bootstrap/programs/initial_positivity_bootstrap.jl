using LinearAlgebra
using JuMP
using MosekTools
import MathOptInterface as MOI

include(joinpath(@__DIR__, "..", "..", "OperatorAlgebra.jl"))

const SDP_OPTIMIZER = MosekTools.Optimizer


"""
    build_product_closure(operator_set; seed_operators=[], tol=1e-10,
                          show_progress=false)

Build the exact products Pᵢ†Pⱼ and an orthonormal Hermitian basis spanning
`seed_operators` together with every product.

Returns only:

    rho_basis, products
"""
function build_product_closure(
    operator_set::AbstractVector{O};
    seed_operators::AbstractVector{O}=O[],
    tol::Float64=1e-10,
    show_progress::Bool=false,
) where {O<:Operator}
    isempty(operator_set) && throw(ArgumentError("operator_set must be nonempty"))

    p = length(operator_set)
    products = Matrix{O}(undef, p, p)
    rho_basis = O[]

    function add_direction!(A::O)
        w = A
        for _ in 1:2, q in rho_basis
            w -= real(inner(q, w)) * q
        end
        nrm = norm(w)
        nrm < tol && return
        push!(rho_basis, w / nrm)
    end

    for A in seed_operators
        add_direction!(hermitian_part(A))
        add_direction!(antihermitian_part_as_hermitian(A))
    end

    adjoints = O[H(P) for P in operator_set]
    @inbounds for i in 1:p
        for j in i:p
            A = adjoints[i] * operator_set[j]
            products[i, j] = A
            products[j, i] = i == j ? A : H(A)

            add_direction!(hermitian_part(A))
            i != j && add_direction!(antihermitian_part_as_hermitian(A))
        end
    end

    if show_progress
        println("product closure: positivity=$p, moments=$(length(rho_basis))")
    end

    return rho_basis, products
end

"""
    build_ope(rho_basis, products; show_progress=false)

Construct coefficients C[i,j,μ] satisfying

    Pᵢ†Pⱼ = Σμ C[i,j,μ] Qμ,

where `Qμ = rho_basis[μ]`.

Returns only the OPE tensor.
"""
function build_ope(
    rho_basis::AbstractVector{O},
    products::AbstractMatrix{O};
    show_progress::Bool=false,
) where {O<:Operator}
    isempty(rho_basis) && throw(ArgumentError("rho_basis must be nonempty"))
    size(products, 1) == size(products, 2) ||
        throw(DimensionMismatch("products must be square"))

    p = size(products, 1)
    m = length(rho_basis)
    ope = zeros(ComplexF64, p, p, m)

    @inbounds for i in 1:p
        for j in i:p
            for μ in 1:m
                c = inner(rho_basis[μ], products[i, j])
                if i == j
                    ope[i, j, μ] = real(c)
                else
                    ope[i, j, μ] = c
                    ope[j, i, μ] = conj(c)
                end
            end
        end
    end

    if show_progress
        max_residual = 0.0
        @inbounds for i in 1:p, j in i:p
            reconstructed = zero(products[i, j])
            for μ in 1:m
                !iszero(ope[i, j, μ]) &&
                    (reconstructed += ope[i, j, μ] * rho_basis[μ])
            end
            residual = norm(products[i, j] - reconstructed) /
                       max(norm(products[i, j]), eps(Float64))
            max_residual = max(max_residual, residual)
        end
        println("OPE: size=$(size(ope)), max relative residual=$max_residual")
    end

    return ope
end

"""
    solve_initial_sdp(H, rho_basis, ope; ...)

Solve only

    minimize   L(H)
    subject to [L(Pᵢ†Pⱼ)] ⪰ 0,
               L(I) = 1.

Returns only the objects needed by the next bootstrap step:

    rho, energy, coeffs, moment_matrix
"""
function solve_initial_sdp(
    Hop::O,
    rho_basis::AbstractVector{O},
    ope::Array{ComplexF64,3};
    show_progress::Bool=false,
    sdp_silent::Bool=false,
    tol_gap_rel::Float64=1e-8,
    tol_feas::Float64=1e-8,
    max_iter::Int=200_000,
    optimizer=SDP_OPTIMIZER,
) where {O<:Operator}
    m = length(rho_basis)
    p = size(ope, 1)
    size(ope) == (p, p, m) || throw(DimensionMismatch(
        "ope must have size (p,p,length(rho_basis))"
    ))

    real_ope = Vector{Matrix{Float64}}(undef, m)
    for μ in 1:m
        F = ope[:, :, μ]
        R = [real.(F) -imag.(F); imag.(F) real.(F)]
        real_ope[μ] = Matrix(Symmetric((R + transpose(R)) / 2))
    end

    trace_coeffs = Float64[normalized_trace(Q) for Q in rho_basis]
    energy_coeffs = Float64[real(inner(Q, Hop)) for Q in rho_basis]

    model = Model(optimizer)
    (sdp_silent || !show_progress) && set_silent(model)
    set_optimizer_attribute(model, "MSK_IPAR_INTPNT_MAX_ITERATIONS", max_iter)
    set_optimizer_attribute(model, "MSK_DPAR_INTPNT_CO_TOL_PFEAS", tol_feas)
    set_optimizer_attribute(model, "MSK_DPAR_INTPNT_CO_TOL_DFEAS", tol_feas)
    set_optimizer_attribute(model, "MSK_DPAR_INTPNT_CO_TOL_REL_GAP", tol_gap_rel)

    @variable(model, y[1:m])
    @expression(model, gram[a=1:2p, b=1:2p],
        sum(real_ope[μ][a, b] * y[μ] for μ in 1:m)
    )
    @constraint(model, gram in PSDCone())
    @constraint(model, dot(trace_coeffs, y) == 1.0)
    @objective(model, Min, dot(energy_coeffs, y))

    optimize!(model)

    pstat = primal_status(model)
    feasible = (pstat == MOI.FEASIBLE_POINT ||
                pstat == MOI.NEARLY_FEASIBLE_POINT) && has_values(model)
    feasible || return nothing

    coeffs = Float64.(value.(y))
    energy = try
        objective_bound(model)
    catch
        objective_value(model)
    end

    rho = zero(rho_basis[1])
    moment_matrix = zeros(ComplexF64, p, p)
    @inbounds for μ in 1:m
        !iszero(coeffs[μ]) && begin
            rho += coeffs[μ] * rho_basis[μ]
            moment_matrix .+= coeffs[μ] .* ope[:, :, μ]
        end
    end
    moment_matrix = (moment_matrix + adjoint(moment_matrix)) / 2

    if show_progress
        println("initial SDP: status=$(termination_status(model)), energy=$energy")
        println("             trace=$(dot(trace_coeffs, coeffs)), min eig=$(eigmin(Hermitian(moment_matrix)))")
    end

    return (
        rho=rho,
        energy=energy,
        coeffs=coeffs,
        moment_matrix=moment_matrix,
    )
end




# -----------------------------------------------------------------------------
# Example: initial bootstrap for the periodic TFIM
# -----------------------------------------------------------------------------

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

L = 20
H2 = TFIM(L, 1.0, 1.0; periodic=true)

initial_operators_test = PauliOperator{UInt64}[]
Iop = unit(PauliOperator{UInt64})
max_local_range = 1
periodic_local = true

for r in 1:max_local_range
    for code0 in 0:(4^r - 1)
        code = code0
        word = Vector{Int}(undef, r)
        for a in 1:r
            word[a] = code % 4
            code ÷= 4
        end

        all(iszero, word) && continue
        r > 1 && (word[1] == 0 || word[end] == 0) && continue

        nstarts = periodic_local ? L : L - r + 1
        nstarts <= 0 && continue

        for start in 0:nstarts-1
            A = Iop
            for a in 1:r
                site = periodic_local ? (start + a - 1) % L : start + a - 1
                word[a] == 1 && (A *= px(site))
                word[a] == 2 && (A *= py(site))
                word[a] == 3 && (A *= pz(site))
            end
            push!(initial_operators_test, hermitian_part(A))
        end
    end
end

println("================ INITIAL BOOTSTRAP ================")
rho_basis, products = build_product_closure(
    initial_operators_test;
    seed_operators=PauliOperator{UInt64}[unit(H2), H2],
    tol=1e-12,
    show_progress=true,
)

ope = build_ope(rho_basis, products; show_progress=true)

initial_solution = solve_initial_sdp(
    H2,
    rho_basis,
    ope;
    show_progress=true,
    sdp_silent=false,
    tol_gap_rel=1e-8,
    tol_feas=1e-8,
    max_iter=2_000_000,
)

println("solution returned = ", initial_solution !== nothing)
println("===================================================")
