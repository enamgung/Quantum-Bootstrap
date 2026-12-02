using ITensors
using ITensorMPS
using LinearAlgebra

function build_tfim_mpo(
    sites;
    J::Real = 1.0,
    g::Real = 1.0,
    periodic::Bool = true,
)
    L = length(sites)
    L >= 1 || throw(ArgumentError("TFIM requires at least one site."))

    os = OpSum()
    for i in 1:(L - 1)
        os += -J, "Z", i, "Z", i + 1
    end
    if periodic && L > 2
        os += -J, "Z", L, "Z", 1
    end
    for i in 1:L
        os += -g, "X", i
    end

    return MPO(os, sites)
end

function build_hubbard_mpo(
    sites;
    t::Real = 1.0,
    U::Real = 1.0,
    periodic::Bool = false,
)
    L = length(sites)
    L >= 1 || throw(ArgumentError("Hubbard model requires at least one site."))

    os = OpSum()
    for i in 1:(L - 1)
        os += -t, "Cdagup", i, "Cup", i + 1
        os += -t, "Cdagup", i + 1, "Cup", i
        os += -t, "Cdagdn", i, "Cdn", i + 1
        os += -t, "Cdagdn", i + 1, "Cdn", i
    end
    if periodic && L > 2
        os += -t, "Cdagup", L, "Cup", 1
        os += -t, "Cdagup", 1, "Cup", L
        os += -t, "Cdagdn", L, "Cdn", 1
        os += -t, "Cdagdn", 1, "Cdn", L
    end
    for i in 1:L
        os += U, "Nupdn", i
    end

    return MPO(os, sites)
end


function benchmark_dmrg_tfim(L::Int, j::Real, g::Real; periodic::Bool = true)
    sites = siteinds("Qubit", L)
    H1 = build_tfim_mpo(sites; J = j, g = g, periodic = periodic)
    psi0 = random_mps(sites; linkdims = 2)
    energy, psi = dmrg(H1, psi0; nsweeps = 8, cutoff = 1e-12)   
    return energy, psi
end




function benchmark_dmrg_hubbard(L::Int, t::Real, U::Real; periodic::Bool = true)
    sites = siteinds("Electron", L)
    H1 = build_hubbard_mpo(sites; t = t, U = U, periodic = periodic)
    psi0 = random_mps(sites; linkdims = 2)
    energy, psi = dmrg(H1, psi0; nsweeps = 8, cutoff = 1e-12)   
    return energy, psi
end