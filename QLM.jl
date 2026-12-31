using CUDA
using LinearAlgebra
using Random
using NPZ
using Statistics

Nx = 10
Ny = 10
N = Nx * Ny
Ne = div(N * 2, 2)
T = 0.1
ε = 0.007
iterations = 1
ensembles = 1

lin(ix, iy) = (mod1(iy, Ny)-1) * Nx + mod1(ix, Nx)

src = []
dst = []

for iy in 1:Ny
    for ix in 1:Nx
        index = lin(ix, iy)
        push!(src, index); push!(dst, lin(ix+1, iy))
        push!(src, index); push!(dst, lin(ix-1, iy))
        push!(src, index); push!(dst, lin(ix, iy+1))
        push!(src, index); push!(dst, lin(ix, iy-1))
    end
end

edges = [(min(i, j), max(i, j)) for (i, j) in zip(src, dst)]
# Remove duplicates
unique_edges = unique(edges)

global src = CuArray(Int64.(first.(unique_edges)))
global dst = CuArray(Int64.(last.(unique_edges)))

σx = CuArray([0.0 1.0; 1.0 0.0])
σy = CuArray([0.0 -im; im 0.0])
σz = CuArray([1.0 0.0; 0.0 -1.0])
#I2 = CuArray([1.0 0.0; 0.0 1.0])



function SU2(N, σx, σy, σz)
    θ = π .* CUDA.rand(Float32, 2N)
    θ = θ .% (2π)  # Ensure θ is in [0, 2π)
    n = CUDA.randn(Float32, 2N, 3)
    n ./= sqrt.(sum(abs2, n; dims=2))   # (2N,3) normalized rows

    # Ensure Pauli matrices live on GPU and are concrete arrays
    σx = cu(ComplexF32.(σx))
    σy = cu(ComplexF32.(σy))
    σz = cu(ComplexF32.(σz))

    # s = n·σ   has shape (2N,2,2)
    s =
        reshape(n[:, 1], :, 1, 1) .* reshape(σx, 1, 2, 2) .+
        reshape(n[:, 2], :, 1, 1) .* reshape(σy, 1, 2, 2) .+
        reshape(n[:, 3], :, 1, 1) .* reshape(σz, 1, 2, 2)

    θ3 = reshape(θ, :, 1, 1)
    c  = cos.(θ3)
    si = sin.(θ3)

    # Concrete identity on GPU (NOT I(2))
    I3 = reshape(cu(ComplexF32[1 0; 0 1]), 1, 2, 2)

    # exp(iθ n·σ) = cos(θ) I + i sin(θ) (n·σ)
    U = c .* I3 .+ (ComplexF32(0,1) .* si) .* s

    return U
end


# ------------------ Hamiltonian construction ------------------
function kernel_H!(Hamiltonian, U_set, Src, Dst, N, d)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if i <= 2 * N
       src = Src[i]
       dst = Dst[i]

       @views U = U_set[i, :, :]

         for α in 1:d
              for β in 1:d
                Hamiltonian[(src-1)*d + α, (dst-1)*d + β] += U[α, β]
                Hamiltonian[(dst-1)*d + β, (src-1)*d + α] += conj(U[α, β])
              end
         end
        
        
    end
    return
end

function H(U_set, Src, Dst)
    d = size(U_set, 2)
    Hamiltonian = CUDA.zeros(ComplexF32, N*2, N*2)

    threads = 256
    blocks = cld(2*N, threads)

    @cuda threads=threads blocks=blocks kernel_H!(Hamiltonian, U_set, Src, Dst, N, 2)
    return Hamiltonian
end
#--------------------- Energy calculation ---------------------
function kernel_energy!(AE, E, WF, mu, T, N)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x

    if i <= 2*N
        occ = T == 0.0 ? (E[i] < mu ? 1.0 : 0.0) : 1.0 / (exp((E[i] - mu)/T) + 1)
        
        AE[i] = E[i] * occ
    end
    return
end

function Energy(E, WF, mu, T)
    threads = 256
    blocks = cld(2N, threads)
    AE = CUDA.zeros(Float32, 2N)

    @cuda threads=threads blocks=blocks kernel_energy!(AE, E, WF, mu, T, N)

    return sum(AE)
end


#------------------ GPU Kernel for counting particles -------------------------------
function kernel_number!(counts, E, WF, mu, T, N)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x

    if i <= N
        val1 = 0.0
        val2 = 0.0
        
        for j in 1:length(E)
            occ = T == 0.0 ? (E[j] < mu ? 1.0 : 0.0) : 1.0 / (exp((E[j] - mu)/T) + 1)

            val1 += abs2(WF[2*i-1,j]) * occ
            val2 += abs2(WF[2*i,j]) * occ
        end

        counts[i] = val1 + val2
    end
    return
end


function Counter(E, WF, mu, T)
    threads = 256
    blocks = cld(N, threads)
    counts = CUDA.zeros(Float32, N)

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

#-------------------- Force calculation ---------------------------------------

function Force(E, WF, mu, T, U_set, src, dst)
    threads = 256
    blocks = cld(2N, threads)
    F = CUDA.zeros(Float32, 2N, 3)

    @cuda threads=threads blocks=blocks kernel_Force!(F, U_set, E, WF, mu, T, N, src, dst)

    return F
end

function kernel_Force!(F, U_set, E, WF, mu, T, N, src, dst)

    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x

    if i <= 2N
        SRC = src[i]
        DST = dst[i]
        val1 = ComplexF32(0,0)
        val2 = ComplexF32(0,0)
        val3 = ComplexF32(0,0)
        # Load U elements
        U11 = U_set[i,1,1]
        U12 = U_set[i,1,2]
        U21 = U_set[i,2,1]
        U22 = U_set[i,2,2]

        for α in 1:length(E)
            ψiu = WF[2*SRC-1, α]
            ψid = WF[2*SRC, α]
            ψju = WF[2*DST-1, α]
            ψjd = WF[2*DST, α]

            occ = T == 0.0 ? (E[α] < mu ? 1.0 : 0.0) : 1.0 / (exp((E[α] - mu)/T) + 1)

            X = conj(ψiu) * U21 * ψju + conj(ψiu) * U22 * ψjd + conj(ψid) * U11 * ψju + conj(ψid) * U12 * ψjd 
            Y = -im * conj(ψiu) * U21 * ψju - im * conj(ψiu) * U22 * ψjd + im *conj(ψid) * U11 * ψju + im * conj(ψid) * U12 * ψjd
            Z = conj(ψiu) * U11 * ψju + conj(ψiu) * U12 * ψjd - conj(ψid) * U21 * ψju - conj(ψid) * U22 * ψjd

            val1 += X * occ
            val2 += Y * occ
            val3 += Z * occ
        end

        F[i,1] = -imag(val1)
        F[i,2] = -imag(val2)
        F[i,3] = -imag(val3)
        
    end

    return
end

Src = vcat(src, dst)
Dst = vcat(dst, src)

bonds = Tuple(zip(Array(Src), Array(Dst)))
ind = collect(1:length(bonds))
comp = Dict(zip(bonds, ind))

function V(U)
    V = Array{ComplexF32}(undef, N, 4, 2, 2)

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


function STU(S::CuArray{<:Real,2})

    # row-wise theta
    theta = sqrt.(sum(abs2, S; dims=2))        # (M,1)

    nhat = S ./ theta                          # (M,3)

    c = cos.(theta)                            # (M,1)
    s = sin.(theta)                            # (M,1)

    M = size(S,1)
    U = CUDA.zeros(ComplexF32, M, 2, 2)

    @. U[:,1,1] = c[:,1] + im * nhat[:,3] * s[:,1]
    @. U[:,2,2] = c[:,1] - im * nhat[:,3] * s[:,1]

    @. U[:,1,2] = im * s[:,1] * (nhat[:,1] - im * nhat[:,2])
    @. U[:,2,1] = im * s[:,1] * (nhat[:,1] + im * nhat[:,2])

    return U
end

function Update(U, L, Δt)
    res = CUDA.zeros(ComplexF32, 2N, 2, 2)
    B   = CUDA.zeros(ComplexF32, 2N, 2, 2)

    Lmag = sqrt.(sum(abs2, L; dims=2))        # (M,1)
    nhat = L ./ (Lmag .+ 1.0f-8)

    c = cos.(0.5f0 * Δt * Lmag)                            # (M,1)
    s = sin.(0.5f0 * Δt * Lmag)                            # (M,1)

    @. B[:,1,1] = c[:,1] - im * nhat[:,3] * s[:,1]
    @. B[:,2,2] = c[:,1] + im * nhat[:,3] * s[:,1]

    @. B[:,1,2] = -im * s[:,1] * (nhat[:,1] - im * nhat[:,2])
    @. B[:,2,1] = -im * s[:,1] * (nhat[:,1] + im * nhat[:,2])



    @. res[:, 1, 1] = B[:, 1, 1] * U[:, 1, 1] + B[:, 1, 2] * U[:, 2, 1]
    @. res[:, 1, 2] = B[:, 1, 1] * U[:, 1, 2] + B[:, 1, 2] * U[:, 2, 2]
    @. res[:, 2, 1] = B[:, 2, 1] * U[:, 1, 1] + B[:, 2, 2] * U[:, 2, 1]
    @. res[:, 2, 2] = B[:, 2, 1] * U[:, 1, 2] + B[:, 2, 2] * U[:, 2, 2]

    C = cos.(3 * Δt / 8) - im * sin.(3 * Δt / 8)                           # (M,1)

    return res #C .* res
end

function G(U, L, Δt)
    L = L[1:2N, :]
    res = Update(U, L, Δt)

    Hamiltonian = H(res, src, dst)
    Hamiltonian = Hermitian(Hamiltonian)
    E, WF = CUDA.CUSOLVER.eigen(Hamiltonian)
    mu = bisection_kernel(E, WF, T, minimum(E), maximum(E), 1e-6, 500)

    F = Force(E, WF, mu, T, res, src, dst)
    Fd = Force(E, WF, mu, T, permutedims(conj(res), (1, 3, 2)), dst, src)

    return vcat(F, Fd)
end



function RK4(L, U, Δt)
    k1 = G(U, L, 0.0f0)
    u = Update(U, L[1:2N, :], 0.5f0 * Δt)
    l1 = L .+ 0.5f0 * Δt .* k1
    k2 = G(u, l1, Δt/2)
    l2 = L .+ 0.5f0 * Δt .* k2
    k3 = G(u, l2, Δt/2)
    k4 = G(Update(U, L[1:2N, :], Δt), L .+ Δt .* k3, Δt)
    #println(maximum(abs.(k1)))

    return L .+ Δt .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4) ./ 6
end


#--------------------- Main simulation loop ---------------------
U_set = SU2(N, σx, σy, σz)
L = CUDA.randn(Float32, 4N, 3)
ϵ = 1f-5

E_list = []

for iter in 1:50000
    #LL = copy(L[1:2N,:])
    #L_new = RK4(L, U_set, ϵ)

    Hamiltonian = H(U_set, src, dst)
    Hamiltonian = Hermitian(Hamiltonian)
    E, WF = CUDA.CUSOLVER.eigen(Hamiltonian)
    
    mu = bisection_kernel(E, WF, T, minimum(E), maximum(E), 1e-6, 500)
    AE = Energy(E, WF, mu, T) + sum(abs2.(L)) .* 0.5f0

    F1 = Force(E, WF, mu, T, U_set, src, dst)
    F2 = Force(E, WF, mu, T, permutedims(conj(U_set), (1, 3, 2)), dst, src)
    F = vcat(F1, F2)
    L_new = L .+ ϵ .* F
    U_new = Update(U_set, L[1:2N, :], ϵ)
    
    #println(maximum(abs.(L)))
    #println(size(L))
    #println(size(U_set))
    #U_set_new = Update(U_set, L[1:2N, :], ϵ)

    L .= L_new
    #Mag = sqrt.(sum(abs2, L; dims=2))
    #Lhat = L ./ Mag
    #Mag = Mag .% π
    #L .= Lhat .* Mag
    U_set .= U_new

    #Hamiltonian = H(U_set, src, dst)
    #Hamiltonian = Hermitian(Hamiltonian)
    #E, WF = CUDA.CUSOLVER.eigen(Hamiltonian)
    
    #mu = bisection_kernel(E, WF, T, minimum(E), maximum(E), 1e-6, 500)
    #AE = Energy(E, WF, mu, T) + sum(abs2.(L)) .* 0.5f0

    push!(E_list, AE)
    if iter % 1000 == 0 || iter == 1
        println("Iteration: $iter, Energy: $AE")
    end
end




npzwrite("trend.npy", Float32.(Array(E_list)))

U_list = []
V_list = []
S_list = []
F_list = []
#=
let 
    for ensemble in 1:ensembles
        U_set, S = SU2(N, σx, σy, σz)
        println("Ensemble: $ensemble") 
        for it in 1:iterations
            H_matrix = H(U_set, src, dst)
            E, WF = CUDA.CUSOLVER.eigen(H_matrix)
            mu = bisection_kernel(E, WF, T, minimum(E), maximum(E), 1e-6, 500)
            AE = Energy(E, WF, mu, T)
            #push!(E_list, AE)
            

            F = Force(E, WF, mu, T, U_set, src, dst)
            
            if it % 1000 == 0 || it == 1
                println("Iteration: $it, Energy: $AE")
            end

            if it % 200 == 0 #|| it == 1
                #println("Iteration: $it, Energy: $AE")
                F2 = Force(E, WF, mu, T, permutedims(conj(U_set), (1, 3, 2)), dst, src)
                F = vcat(F, F2)
                Uf = Array(U_set)
                Ub = Array(permutedims(conj(Uf), (1, 3, 2)))
                U = vcat(Uf, Ub)
                V_final = V(U)
                push!(U_list, U)
                push!(V_list, V_final)
                push!(S_list, Array(S))
                push!(F_list, Array(F))
            end

            S .+= -ε .* F
            U_set .= STU(S)



        end
    end
    base = Dict(
    "V" => ComplexF32.(stack((V_list); dims=1)),
    "U" => ComplexF32.(stack(U_list; dims=1)),
    "F" => Float32.(stack(F_list; dims=1)),
    "S" => Float32.(stack(S_list; dims=1)),
    "edge_index" => stack([Array(Src), Array(Dst)], dims=1),
    )

    NPZ.npzwrite("Graphs.npz", base)
end
=#

