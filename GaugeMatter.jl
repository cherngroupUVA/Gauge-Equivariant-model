using CUDA
using LinearAlgebra
using Printf
using NPZ

const Nx = 20
const Ny = 20
const N  = Nx * Ny
const K = 1.0
const T = 0.1
const d = 3

const Ne = div(d * N, 2)

σx = CuArray([0.0 1.0; 1.0 0.0])
σy = CuArray([0.0 -im; im 0.0])
σz = CuArray([1.0 0.0; 0.0 -1.0])
#I2 = CuArray([1.0 0.0; 0.0 1.0])

σ = [σx, σy, σz]

function SU2(N)
    nhat = CUDA.randn(N, 4)
    nhat ./= sqrt.(sum(abs2, nhat; dims=2))

    Imat = CuArray(Matrix{ComplexF64}(I, 2, 2))

    g = reshape(nhat[:, 1], :, 1, 1) .* reshape(Imat, 1, 2, 2) .+
        im .* (reshape(nhat[:, 2], :, 1, 1) .* reshape(σx, 1, 2, 2) .+
        reshape(nhat[:, 3], :, 1, 1) .* reshape(σy, 1, 2, 2) .+
        reshape(nhat[:, 4], :, 1, 1) .* reshape(σz, 1, 2, 2))

    return g
end



function SU3(N::Int)
    U = Array{ComplexF64}(undef, N, 3, 3)

    for i in 1:N
        Z = randn(ComplexF64, 3, 3)
        Q, R = qr(Z)
        Q = Matrix(Q)

        # Fix determinant to be exactly 1
        Q ./= det(Q)^(1/3)

        U[i, :, :] = Q
    end

    return U
end

function SU(d, N)
    if d == 2
        return SU2(N)
    elseif d == 3
        return SU3(N)
    else
        error("SU($d) not implemented")
    end
end

src = Int64[]
dst = Int64[]

lin(ix, iy) = (mod1(iy , Ny)-1) * Nx + mod1(ix, Nx)

for iy in 1:Ny
    for ix in 1:Nx
        i = (iy - 1) * Nx + ix
        # right, left, up, down (Ny is second axis)
        push!(src, i); push!(dst, lin(ix + 1, iy))
        push!(src, i); push!(dst, lin(ix - 1, iy))
        push!(src, i); push!(dst, lin(ix, iy + 1))
        push!(src, i); push!(dst, lin(ix, iy - 1))
    end
end



edges = [(min(i, j), max(i, j)) for (i, j) in zip(src, dst)]
# Remove duplicates
unique_edges = unique(edges)

global src = Int64.(first.(unique_edges))
global dst = Int64.(last.(unique_edges))

#U_f = SU(d, 2*N)
#U_b = permutedims(conj(U_f), (1,3,2))

Src = vcat(src, dst)
Dst = vcat(dst, src)
#U_set = vcat(U_f, U_b)
#println(size(U_set))



Plaquette_indices = Vector{Vector{Tuple{Int64,Int64}}}(undef, N)

for iy in 1:Ny
    for ix in 1:Nx
        a = lin(ix, iy)
        b = lin(ix, iy + 1)
        c = lin(ix + 1, iy + 1)
        d = lin(ix + 1, iy)
        Plaquette_indices[a] = [(a, b), (b, c), (c, d), (d, a)]

    end
end


Src = CuArray(Src)
Dst = CuArray(Dst)
#U_set = CuArray(U_set)

#------------------ GPU Kernel for counting particles -------------------------------
function kernel_number!(counts, E, WF, mu, T, N)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x

    if i <= N
        val1 = 0.0
        val2 = 0.0
        val3 = 0.0
        for j in 1:length(E)
            occ = T == 0.0 ? (E[j] < mu ? 1.0 : 0.0) : 1.0 / (exp((E[j] - mu)/T) + 1)

            val1 += abs2(WF[3*i-2,j]) * occ
            val2 += abs2(WF[3*i-1,j]) * occ
            val3 += abs2(WF[3*i,j]) * occ
        end

        counts[i] = val1 + val2 + val3
    end
    return
end

function Counter(E, WF, mu, T)
    threads = 256
    blocks = cld(N, threads)
    counts = CUDA.zeros(Float64, N)

    @cuda threads=threads blocks=blocks kernel_number!(counts, E, WF, mu, T, N)

    return counts
end
#-------------------- Chemical potential bisection ----------------------------
function N_diff(E, WF, T, mu)

    TN = sum(Counter(E, WF, mu, T))

    return TN - Ne
    
end

function bisection_kernel(E, WF, T, a, b, tol, maxiter)
    fa = N_diff(E, WF, T, a)
    fb = N_diff(E, WF, T, b)

    for i in 1:maxiter
        c = (a + b) / 2
        fc = N_diff(E, WF, T, c)
        if abs(fc) < tol
            return c
        end

        if fa * fc < 0
            b = c
            fb = fc
        else
            a = c
            fa = fc
        end
    end

    out = (a + b) / 2
    return out
end

#-------------------- Hamiltonian construction ----------------------------
function kernel_H!(Hamiltonian, U_set, Src, Dst, N, d)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if i <= 4 * N
       src = Src[i]
       dst = Dst[i]

       @views U = U_set[i, :, :]

         for α in 1:d
              for β in 1:d
                Hamiltonian[(src-1)*d + α, (dst-1)*d + β] += U[α, β]
              end
         end
        
        
    end
    return
end

function H(U_set, Src, Dst)
    Hamiltonian = CUDA.zeros(ComplexF64, N*d, N*d)

    threads = 256
    blocks = cld(4*N, threads)

    @cuda threads=threads blocks=blocks kernel_H!(Hamiltonian, U_set, Src, Dst, N, d)
    return Hamiltonian
end

#-------------------- Energy calculation ----------------------------

function kernel_energy!(AE, E, WF, mu, T, N)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x

    if i <= d*N
        occ = T == 0.0 ? (E[i] < mu ? 1.0 : 0.0) : 1.0 / (exp((E[i] - mu)/T) + 1)
        
        AE[i] = E[i] * occ
    end
    return
end

function Energy(E, WF, mu, T)
    threads = 256
    blocks = cld(d*N, threads)
    AE = CUDA.zeros(Float64, d*N)

    @cuda threads=threads blocks=blocks kernel_energy!(AE, E, WF, mu, T, N)

    return sum(AE)
end


#-------------------- Internal energy calculation ----------------------------
function Internal_energy(U)
    Hamiltonian = H(U, Src, Dst)
    Hamitonian = Hermitian(Hamiltonian)
    decomp = CUDA.CUSOLVER.eigen(Hamitonian)

    E  = decomp.values
    WF = decomp.vectors

    mu = bisection_kernel(E, WF, T, minimum(E), maximum(E), 1e-6, 500)
    n = Counter(E, WF, mu, T)
    AverageEnergy = Energy(E, WF, mu, T)

    return AverageEnergy, n
end


bonds = Tuple(zip(Array(Src), Array(Dst)))
ind = collect(1:length(bonds))
comp = Dict(zip(bonds, ind))

function V(U)
    V = Array{ComplexF64}(undef, N, 4, d, d)

    for iy in 1:Ny
        for ix in 1:Nx
            A = @views U[comp[(lin(ix, iy), lin(ix+1, iy))], :, :]
            B = @views U[comp[(lin(ix+1, iy), lin(ix+1, iy-1))], :, :]
            C = @views U[comp[(lin(ix+1, iy-1), lin(ix, iy-1))], :, :]
            D = @views U[comp[(lin(ix, iy-1), lin(ix, iy))], :, :]

            V[lin(ix, iy), 1, :, :] = A * B * C * D

            A = @views U[comp[(lin(ix, iy), lin(ix, iy+1))], :, :]
            B = @views U[comp[(lin(ix, iy+1), lin(ix+1, iy+1))], :, :]
            C = @views U[comp[(lin(ix+1, iy+1), lin(ix+1, iy))], :, :]
            D = @views U[comp[(lin(ix+1, iy), lin(ix, iy))], :, :]

            V[lin(ix, iy), 2, :, :] = A * B * C * D

            A = @views U[comp[(lin(ix, iy), lin(ix-1, iy))], :, :]
            B = @views U[comp[(lin(ix-1, iy), lin(ix-1, iy+1))], :, :]
            C = @views U[comp[(lin(ix-1, iy+1), lin(ix, iy+1))], :, :]
            D = @views U[comp[(lin(ix, iy+1), lin(ix, iy))], :, :]

            V[lin(ix, iy), 3, :, :] = A * B * C * D

            A = @views U[comp[(lin(ix, iy), lin(ix, iy-1))], :, :]
            B = @views U[comp[(lin(ix, iy-1), lin(ix-1, iy-1))], :, :]
            C = @views U[comp[(lin(ix-1, iy-1), lin(ix-1, iy))], :, :]
            D = @views U[comp[(lin(ix-1, iy), lin(ix, iy))], :, :]

            V[lin(ix, iy), 4, :, :] = A * B * C * D


        end
    end
    
    return V
    
end



samples = 20000

V_list = []
U_list = []
n_list = []
Energies = []

for sample in 1:samples
    
    U_f = SU(d, 2*N)
    U_b = permutedims(conj(U_f), (1,3,2))
    
    U_set = vcat(U_f, U_b)
    
    E, n = Internal_energy(CuArray(U_set))
    
    
    v = V(Array(U_set))
    
    push!(V_list, ComplexF64.(v))
    push!(U_list, ComplexF64.(Array(U_set)))
    push!(Energies, E)
    push!(n_list, Array(n))
    
    
end

#=
base = Dict(
    "V" => stack(V_list; dims=1),
    "U" => stack(U_list; dims=1),
    "E" => Float64.(Array(Energies)),
    "n" => stack(n_list; dims=1),
    "edge_index" => stack([Array(Src), Array(Dst)], dims=1),
)

NPZ.npzwrite("SU3.npz", base)
=#
npysave("V.npy", stack(V_list; dims=1))
npysave("U.npy", stack(U_list; dims=1))
npysave("E.npy", (ArrayEnergies))
npysave("n.npy", stack(n_list; dims=1))
npysave("edge_index.npy", stack([Array(Src), Array(Dst)], dims=1))