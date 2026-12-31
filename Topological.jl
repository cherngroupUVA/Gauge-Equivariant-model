using CUDA
using LinearAlgebra
using NPZ

const Nx = 5
const Ny = 5
const Nz = 5
const Nt = 4
const N  = Nx * Ny * Nz * Nt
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

lin(ix, iy, iz, it) =   + (mod1(it, Nt)-1) * Nx * Ny * Nz + (mod1(iz, Nz)-1) * Nx * Ny + (mod1(iy , Ny)-1) * Nx + mod1(ix, Nx)

for it in 1:Nt
    for iz in 1:Nz
        for iy in 1:Ny
            for ix in 1:Nx
                i = (it - 1) * Nx * Ny * Nz + (iz - 1) * Nx * Ny + (iy - 1) * Nx + ix
                # right, left, up, down, forward, backward (Ny is second axis)
                push!(src, i); push!(dst, lin(ix + 1, iy, iz, it))
                push!(src, i); push!(dst, lin(ix - 1, iy, iz, it))
                push!(src, i); push!(dst, lin(ix, iy + 1, iz, it))
                push!(src, i); push!(dst, lin(ix, iy - 1, iz, it))
                push!(src, i); push!(dst, lin(ix, iy, iz + 1, it))
                push!(src, i); push!(dst, lin(ix, iy, iz - 1, it))
                push!(src, i); push!(dst, lin(ix, iy, iz, it + 1))
                push!(src, i); push!(dst, lin(ix, iy, iz, it - 1))
            end
        end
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

Links = Tuple.(zip(Src, Dst))

link_indices = Dict(link => idx for (idx, link) in enumerate(Links))

#println(link_indices)
#U_set = vcat(U_f, U_b)
#println(size(U_set))



Plaquettes = Vector{NTuple{4,Int}}()

for it in 1:Nt
    for iz in 1:Nz
        for iy in 1:Ny
            for ix in 1:Nx

                ixp = ix+1
                iyp = iy+1
                izp = iz+1
                itp = it+1

                # xy
                push!(Plaquettes,
                    (lin(ix,iy,iz,it),
                     lin(ix,iyp,iz,it),
                     lin(ixp,iyp,iz,it),
                     lin(ixp,iy,iz,it))
                )

                # xz
                push!(Plaquettes,
                    (lin(ix,iy,iz,it),
                     lin(ix,iy,izp,it),
                     lin(ixp,iy,izp,it),
                     lin(ixp,iy,iz,it))
                )

                # xt
                push!(Plaquettes,
                    (lin(ix,iy,iz,it),
                     lin(ix,iy,iz,itp),
                     lin(ixp,iy,iz,itp),
                     lin(ixp,iy,iz,it))
                )

                # yz
                push!(Plaquettes,
                    (lin(ix,iy,iz,it),
                     lin(ix,iyp,iz,it),
                     lin(ix,iyp,izp,it),
                     lin(ix,iy,izp,it))
                )

                # yt
                push!(Plaquettes,
                    (lin(ix,iy,iz,it),
                     lin(ix,iy,iz,itp),
                     lin(ix,iyp,iz,itp),
                     lin(ix,iyp,iz,it))
                )

                # zt
                push!(Plaquettes,
                    (lin(ix,iy,iz,it),
                     lin(ix,iy,iz,itp),
                     lin(ix,iy,izp,itp),
                     lin(ix,iy,izp,it))
                )

            end
        end
    end
end

#println("Number of plaquettes = ", length(Plaquettes))
#println("max plaquette index = ", maximum(vcat(Plaquettes...)))






function E(U_set)
    E = 0.0

    for p in Plaquettes
        a, b, c, d = p

        A = @views U_set[link_indices[(a, b)], :, :]
        B = @views U_set[link_indices[(b, c)], :, :]
        C = @views U_set[link_indices[(c, d)], :, :]
        D = @views U_set[link_indices[(d, a)], :, :]

        Box  = A * B * C * D
        E += real(tr(Box))
    end

    return -K * E 

end

function V(U_set)
    out = zeros(ComplexF64, N, 6, d, d)
    V = zeros(ComplexF64, N, d, d)
    i = ones(Int, N)

    for p in Plaquettes
        a, b, c, d = p
        index = a

        A = @views U_set[link_indices[(a, b)], :, :]
        B = @views U_set[link_indices[(b, c)], :, :]
        C = @views U_set[link_indices[(c, d)], :, :]
        D = @views U_set[link_indices[(d, a)], :, :]

        Box  = A * B * C * D

        out[index, i[a], :, :] = Box
        i[a] += 1
    end

    return out
end


function batch_matmul(A, B)
    B1, m1, n1 = size(A)
    B2, m2, n2 = size(B)

    @assert n1 == m2 "Inner dimensions must match for matrix multiplication"
    @assert B1 == B2 "Batch sizes must match for batch matrix multiplication"

    C = Array{ComplexF64}(undef, B1, m1, n2)

    for b in 1:B1
        @views C[b, :, :] = A[b, :, :] * B[b, :, :]
    end

    return C
end

function batch_trace(B)
    B1, m, _ = size(B)
    traces = zeros(ComplexF64, B1)

    for b in 1:B1
        for i in 1:m
            traces[b] += B[b, i, i]
        end
    end

    return traces
end



function q(V_set)
    Q = zeros(Float32, N)
    I3 = Matrix(I, d, d)
    
    Cxy = @views V_set[:, 1, :, :]
    Cxz = @views V_set[:, 2, :, :]
    Cxt = @views V_set[:, 3, :, :]
    Cyz = @views V_set[:, 4, :, :]
    Cyt = @views V_set[:, 5, :, :]
    Czt = @views V_set[:, 6, :, :]

    Axy = (Cxy - permutedims(conj(Cxy), (1, 3, 2))) / (2im)
    Axz = (Cxz - permutedims(conj(Cxz), (1, 3, 2))) / (2im)
    Axt = (Cxt - permutedims(conj(Cxt), (1, 3, 2))) / (2im)
    Ayz = (Cyz - permutedims(conj(Cyz), (1, 3, 2))) / (2im)
    Ayt = (Cyt - permutedims(conj(Cyt), (1, 3, 2))) / (2im)
    Azt = (Czt - permutedims(conj(Czt), (1, 3, 2))) / (2im)

    Axy .-= (1/3) * reshape(batch_trace(Axy), N, 1, 1) .* reshape(I3, 1, d, d)
    Axz .-= (1/3) * reshape(batch_trace(Axz), N, 1, 1) .* reshape(I3, 1, d, d)
    Axt .-= (1/3) * reshape(batch_trace(Axt), N, 1, 1) .* reshape(I3, 1, d, d)
    Ayz .-= (1/3) * reshape(batch_trace(Ayz), N, 1, 1) .* reshape(I3, 1, d, d)
    Ayt .-= (1/3) * reshape(batch_trace(Ayt), N, 1, 1) .* reshape(I3, 1, d, d)
    Azt .-= (1/3) * reshape(batch_trace(Azt), N, 1, 1) .* reshape(I3, 1, d, d)

    Q += (batch_trace(batch_matmul(Axy, Azt)) - batch_trace(batch_matmul(Axz, Ayt)) + batch_trace(batch_matmul(Axt, Ayz))) * (1/(8π^2))

    return real(Q)
end


        



samples = 12000
Energies = Float64[]
U_list = Vector{Array{ComplexF64, 3}}()
V_list = Vector{Array{ComplexF64, 4}}()
q_list = Vector{Array{Float32, 1}}()

global t0 = time()
for sample in 1:samples
    
    if sample % 200 == 0
        println("Sample ", sample, "/", samples)
        t = time() - t0
        println("Time elapsed: ", round(t, digits=2), " seconds")
        global t0 = time()
    end
    U_f = SU(d, 4*N)
    U_b = permutedims(conj(U_f), (1,3,2))

    U_set = vcat(U_f, U_b)
    Energy = E(U_set)
    V_set = V(U_set)
    q_val = q(V_set)

    push!(Energies, Energy)
    push!(U_list, ComplexF32.(Array(U_set)))
    push!(V_list, ComplexF32.(Array(V_set)))
    push!(q_list, Array(q_val))
end



NPZ.npzwrite("U.npy", stack((U_list); dims=1))
NPZ.npzwrite("E.npy", Float32.(Array(Energies)))
NPZ.npzwrite("edge_index.npy", stack([Array(Src), Array(Dst)], dims=1))
NPZ.npzwrite("V.npy", stack((V_list); dims=1))
NPZ.npzwrite("q.npy", stack(Array(q_list), dims=1))


