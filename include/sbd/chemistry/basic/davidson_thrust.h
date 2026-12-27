/**
@file sbd/chemistry/basic/davidson.h
@brief davidson for parallel task management for distributed basis
*/
#ifndef SBD_CHEMISTRY_DAVIDSON_THRUST_H
#define SBD_CHEMISTRY_DAVIDSON_THRUST_H

#ifdef SBD_USE_NCCL
#include <nccl.h>
#endif

#include "sbd/framework/nvtx.h"
#include "sbd/framework/cuda_utility.h"

#include "sbd/framework/jacobi.h"
#ifdef __CUDACC__
#include "sbd/framework/cuda_reduce.h"
#else
#include "sbd/framework/hip_reduce.h"
#endif

#include "sbd/framework/thrust_kernels.h"
#include "sbd/framework/dm_vector.h"
#include "sbd/chemistry/basic/subspace_thrust.h"

namespace sbd
{

template <typename ElemT, typename RealT>
struct Determine_kernel {
    RealT eps_reg;
    RealT e0;
    ElemT* C;
    ElemT* R;
    ElemT* dii;
    Determine_kernel(ElemT* VC, ElemT* VR, ElemT* Vd, RealT eps, RealT e)
        : eps_reg(eps), e0(e), C(VC), R(VR), dii(Vd) {}
    __host__ __device__ void operator()(int is)
    {
        // Use squared comparison to avoid std::abs(complex) which calls hypot
        // (not translatable to device code by nvc++).
        auto denom = e0 - dii[is];
        if (SquaredNorm(denom) > eps_reg * eps_reg) {
            C[is] = R[is] / denom;
        } else {
            C[is] = R[is] / (denom - eps_reg);
        }
    }
};


template <typename ElemT>
void GetTotalD_Thrust(const thrust::device_vector<ElemT> & hii,
        thrust::device_vector<ElemT>& dii,
        MPI_Comm h_comm) {
    SBD_NVTX_RANGE_COLOR("GetTotalD_Thrust", __LINE__);
    int h_size; MPI_Comm_size(h_comm, &h_size);
    int size_d = hii.size();
    dii.resize(hii.size());
    if (h_size == 1) {
        cudaMemcpy(thrust::raw_pointer_cast(dii.data()),
                   thrust::raw_pointer_cast(hii.data()),
                   size_d * sizeof(ElemT), cudaMemcpyDeviceToDevice);
    } else {
        MPI_Datatype DataT = GetMpiType<ElemT>::MpiT;
        {
            SBD_NVTX_RANGE_COLOR("MPI_Allreduce", 0);
            MPI_Allreduce((ElemT*)thrust::raw_pointer_cast(hii.data()),
                          (ElemT*)thrust::raw_pointer_cast(dii.data()),
                          size_d, DataT, MPI_SUM, h_comm);
        }
    }
}

// Total diagonal in the memory of the subspace (see subspace_thrust.h).
template <typename ElemT>
void GetTotalD(const thrust::device_vector<ElemT>& hii,
               thrust::device_vector<ElemT>& dii, MPI_Comm h_comm)
{
    GetTotalD_Thrust(hii, dii, h_comm);
}

template <typename ElemT>
void GetTotalD(const thrust::device_vector<ElemT>& hii,
               HostSubspace::vector<ElemT>& dii, MPI_Comm h_comm)
{
    SBD_NVTX_RANGE_COLOR("GetTotalD", __LINE__);
    int h_size; MPI_Comm_size(h_comm, &h_size);
    HostSubspace::allocate(dii, hii.size());  // pages first touched by all threads, then one copy
    if (h_size == 1) {
        cudaMemcpy(dii.data(), thrust::raw_pointer_cast(hii.data()), hii.size() * sizeof(ElemT),
                   cudaMemcpyDeviceToHost);
    } else {
        std::vector<ElemT> hii_host(hii.size());
        thrust::copy(hii.begin(), hii.end(), hii_host.begin());
        MPI_Datatype DataT = GetMpiType<ElemT>::MpiT;
        MPI_Allreduce(hii_host.data(), dii.data(), (int)dii.size(), DataT, MPI_SUM, h_comm);
    }
}

/**
     Davidson method for the direct multiplication using TaskHelpers, specialized for the SQD loop calculation.
    @tparam ElemT: Type of the Hamiltonian and wave functions
    @tparam RealT: Real type of ElemT
    @param[in] hii: Diagonal elements for the Hamiltonian matrix
    @param[in/out] W: Initialized wave function in input. Obtained ground state at output.
    @param[in] data: device storage for adets, bdets, helper, I0, I1 and I2
    @param[in] adet_comm_size: number of nodes used to split the alpha-dets
    @param[in] bdet_comm_size: number of nodes used to split the beta-dets
    @param[in] h_comm: Communicator used to cyclicly split the row-index when performing the multiplication of Hamiltonian
    @param[in] b_comm: Communicator to split the wave vector
    @param[in] t_comm: Communicator to split the tasks in column-index when performing the multiplication
    @param[in] max_iteration: Number of maximum interation of the Davidson iteration
    @param[in] num_block: Maximum size of Litz vector space
    @param[in] eps: error torelance (norm of the residual vector)
    @param[in] max_time: Maximum time allowed to perform the calculation
    */

// Davidson body shared by both subspace locations.  Space is DeviceSubspace
// (vectors in HBM) or HostSubspace (vectors in LPDDR5X, element-wise work on
// OpenMP threads, mult I/O staged through two HBM buffers).
template <typename Space, typename ElemT, typename RealT>
void DavidsonImpl(const thrust::device_vector<ElemT> &hii,
                std::vector<ElemT> &W,
                MultBase<ElemT>& mult,
                int max_iteration,
                int num_block,
                RealT eps,
                RealT max_time)
{
    SBD_NVTX_RANGE_COLOR("Davidson", __LINE__);
    using Vector = typename Space::template vector<ElemT>;
    Space::check(mult.b_comm());
    RealT eps_reg = 1.0e-12;

    // Allocated in order of use, so that with the subspace in host memory the vectors touched most
    // often get the local memory first: at 1e9 determinants the ~23 vectors of 8 GB exceed a GH200
    // superchip's 120 GB, and the later ones land on a neighbour's memory at half the bandwidth or
    // less. W, R and the diagonal are read or written every step, each C several times per step
    // (update of W, Gram-Schmidt, projection), each HC about once (update of R).
    Vector W_dev;
    Space::allocate(W_dev, W.size());
    thrust::copy_n(W.begin(), W.size(), W_dev.begin());
    Vector R;
    Space::allocate(R, W.size());
    Vector dii;
    GetTotalD(hii, dii, mult.h_comm());
    std::vector<Vector> C(num_block);
    std::vector<Vector> HC(num_block);
    for (int i = 0; i < num_block; i++) {
        SBD_NVTX_RANGE_COLOR("for (int i ...", __LINE__ + i);
        Space::allocate(C[i], W.size());
    }
    for (int i = 0; i < num_block; i++) Space::allocate(HC[i], W.size());
    SubspaceMult<Space, ElemT> smult(mult, hii, W.size());
    int mpi_rank_h;
    MPI_Comm_rank(mult.h_comm(), &mpi_rank_h);
    int mpi_size_h;
    MPI_Comm_size(mult.h_comm(), &mpi_size_h);
    int mpi_rank_b;
    MPI_Comm_rank(mult.b_comm(), &mpi_rank_b);
    int mpi_size_b;
    MPI_Comm_size(mult.b_comm(), &mpi_size_b);
    int mpi_rank_t;
    MPI_Comm_rank(mult.t_comm(), &mpi_rank_t);
    int mpi_size_t;
    MPI_Comm_size(mult.t_comm(), &mpi_size_t);
    int mpi_rank_a;
    MPI_Comm_rank(mult.a_comm(), &mpi_rank_a);
    int mpi_size_a;
    MPI_Comm_size(mult.a_comm(), &mpi_size_a);

    ElemT *H = (ElemT *)calloc(num_block * num_block, sizeof(ElemT));
    ElemT *U = (ElemT *)calloc(num_block * num_block, sizeof(ElemT));
    RealT *E = (RealT *)malloc(num_block * sizeof(RealT));
    char jobz = 'V';
    char uplo = 'U';
    int nb = num_block;
    MPI_Datatype DataE = GetMpiType<RealT>::MpiT;
    MPI_Datatype DataH = GetMpiType<ElemT>::MpiT;


#ifdef SBD_DEBUG_DAVIDSON
    std::cout << " diagonal term at mpi process (h,b,t) = ("
                << mpi_rank_h << "," << mpi_rank_b << ","
                << mpi_rank_t << "): ";
    for (size_t id = 0; id < std::min(W.size(), static_cast<size_t>(6)); id++)
    {
        std::cout << " " << dii[id];
    }
    std::cout << std::endl;
#endif

    bool do_continue = true;

    std::vector<double> onestep_times(num_block * max_iteration, 0.0);
    auto start_time = std::chrono::high_resolution_clock::now();

    auto policy = Space::policy();

    for (int it = 0; it < max_iteration; it++) {
        SBD_NVTX_RANGE_COLOR("for (int it ...", __LINE__ + it);
        thrust::copy(policy, W_dev.begin(), W_dev.end(), C[0].begin());

        for (int ib = 0; ib < nb; ib++) {
            SBD_NVTX_RANGE_COLOR("for (int ib ...", __LINE__ + ib);
            auto step_start = std::chrono::high_resolution_clock::now();

            smult.zero(C[ib], HC[ib]);

            for (int jb = 0; jb <= ib; jb++) {
                InnerProduct(C[jb], HC[ib], H[jb + nb * ib], mult.b_comm());
                H[ib + nb * jb] = Conjugate(H[jb + nb * ib]);
            }
            for (int jb = 0; jb <= ib; jb++) {
                for (int kb = 0; kb <= ib; kb++) {
                    U[jb + nb * kb] = H[jb + nb * kb];
                }
            }

#ifdef SBD_NO_LAPACK
            hp_numeric::JacobiHeev(ib + 1, U, nb, E);
#else
            hp_numeric::MatHeev(jobz, uplo, ib + 1, U, nb, E);
#endif

            {
                SBD_NVTX_RANGE_COLOR("thrust::transform", __LINE__);
                // ElemT x = U[0];
                // W[is] = C[0][is] * x;
                // thrust::transform(thrust::device, C[0].begin(), C[0].end(), thrust::constant_iterator<ElemT>(U[0]), W_dev.begin(), thrust::multiplies<ElemT>());
                thrust::transform(policy, C[0].begin(), C[0].end(), W_dev.begin(), AX_kernel<ElemT>(U[0]));
            }
            {
                SBD_NVTX_RANGE_COLOR("thrust::transform", __LINE__);
                // x = ElemT(-1.0) * U[0];
                // R[is] = HC[0][is] * x;
                // thrust::transform(thrust::device, HC[0].begin(), HC[0].end(), thrust::constant_iterator<ElemT>(-U[0]), R.begin(), thrust::multiplies<ElemT>());
                thrust::transform(policy, HC[0].begin(), HC[0].end(), R.begin(), AX_kernel<ElemT>(-U[0]));
            }
            for (int kb = 1; kb <= ib; kb++) {
                {
                    SBD_NVTX_RANGE_COLOR("thrust::transform", __LINE__);
                    // x = U[kb];
                    // W[is] += C[kb][is] * x;
                    thrust::transform(policy, C[kb].begin(), C[kb].end(), W_dev.begin(), W_dev.begin(), AXPY_kernel<ElemT>(U[kb]));
                }
                {
                    SBD_NVTX_RANGE_COLOR("thrust::transform", __LINE__);
                    // x = ElemT(-1.0) * U[kb];
                    // R[is] += HC[kb][is] * x;
                    thrust::transform(policy, HC[kb].begin(), HC[kb].end(), R.begin(), R.begin(), AXPY_kernel<ElemT>(-U[kb]));
                }
            }
            {
                SBD_NVTX_RANGE_COLOR("thrust::transform", __LINE__);
                // R[is] += E[0] * W[is];
                thrust::transform(policy, W_dev.begin(), W_dev.end(), R.begin(), R.begin(), AXPY_kernel<ElemT>(E[0]));
            }
            Space::sync();

            /**
                 Patch for stability on Fugaku
                */
            // #ifdef SBD_FUAGKUPATCH
#ifdef SBD_USE_NCCL
            if constexpr (Space::on_device) {
                if (mpi_size_a > 1) {
                    nccl_allreduce(W_dev, ncclSum, mult.a_nccl_comm());
                    nccl_allreduce(R, ncclSum, mult.a_nccl_comm());
                }
            } else
#endif
            {
                if (mpi_size_t > 1) {
                    MpiAllreduce(W_dev, MPI_SUM, mult.t_comm());
                    MpiAllreduce(R, MPI_SUM, mult.t_comm());
                }
                if (mpi_size_h > 1) {
                    MpiAllreduce(W_dev, MPI_SUM, mult.h_comm());
                    MpiAllreduce(R, MPI_SUM, mult.h_comm());
                }
            }
            if (mpi_size_h * mpi_size_t > 1) {
                ElemT volp(1.0 / (mpi_size_h * mpi_size_t));
                {
                    SBD_NVTX_RANGE_COLOR("thrust::transform", __LINE__);
                    // W[is] *= volp;
                    // thrust::transform(thrust::device, W_dev.begin(), W_dev.end(), thrust::constant_iterator<ElemT>(volp), W_dev.begin(), thrust::multiplies<ElemT>());
                    thrust::transform(policy, W_dev.begin(), W_dev.end(), W_dev.begin(), AX_kernel<ElemT>(volp));
                }
                {
                    SBD_NVTX_RANGE_COLOR("thrust::transform", __LINE__);
                    // R[is] *= volp;
                    // thrust::transform(thrust::device, R.begin(), R.end(), thrust::constant_iterator<ElemT>(volp), R.begin(), thrust::multiplies<ElemT>());
                    thrust::transform(policy, R.begin(), R.end(), R.begin(), AX_kernel<ElemT>(volp));
                }
                Space::sync();
            }
            // #endif

            RealT norm_W;
            RealT norm_R;
            Normalize(W_dev, norm_W, mult.b_comm(), mpi_size_b);
            Normalize(R, norm_R, mult.b_comm(), mpi_size_b);
            // std::cout << "  norm_W = " << norm_W << " , norm_R = " << norm_R << std::endl;

#ifdef SBD_DEBUG_DAVIDSON
            std::cout << " Davidson iteration " << it << "." << ib
                        << " at mpi (h,b,t) = ("
                        << mpi_rank_h << "," << mpi_rank_b << ","
                        << mpi_rank_t << "): (tol=" << norm_R << "):";
            for (int p = 0; p < std::min(ib + 1, 4); p++)
            {
                std::cout << " " << E[p];
            }
            std::cout << std::endl;
#else
            if (mpi_rank_h == 0) {
                if (mpi_rank_t == 0) {
                    if (mpi_rank_b == 0) {
                        std::cout << " Davidson iteration " << it << "." << ib
                                    << " (tol=" << norm_R << "):";
                        for (int p = 0; p < std::min(ib + 1, 4); p++) {
                            std::cout << " " << E[p];
                        }
                        std::cout << std::endl;
                    }
                }
            }
#endif
            if (norm_R < eps) {
                do_continue = false;
                break;
            }

            if (ib < nb - 1) {
                // Determine
                auto ci = thrust::counting_iterator<size_t>(0);
                {
                    SBD_NVTX_RANGE_COLOR("thrust::for_each_n", __LINE__);
                    thrust::for_each_n(policy, ci, W.size(), Determine_kernel<ElemT, RealT>(raw_ptr(C[ib + 1]), raw_ptr(R), raw_ptr(dii), eps_reg, E[0]));
                }

                // Gram-Schmidt orthogonalization
                for (int kb = 0; kb < ib + 1; kb++) {
                    ElemT olap;
                    InnerProduct(C[kb], C[ib+1], olap, mult.b_comm());
                    olap *= ElemT(-1.0);
                    {
                        SBD_NVTX_RANGE_COLOR("thrust::transform", __LINE__);
                        thrust::transform(policy, C[kb].begin(), C[kb].end(), C[ib + 1].begin(), C[ib + 1].begin(), AXPY_kernel<ElemT>(olap));
                    }
                }
                Space::sync();

                RealT norm_C;
                Normalize(C[ib + 1], norm_C, mult.b_comm(), mpi_size_b);
            }

            auto step_end = std::chrono::high_resolution_clock::now();
            onestep_times[it * nb + ib] = std::chrono::duration<double>(step_end - step_start).count();
            double ave_time_per_step = 0.0;
            for (int ks = 0; ks <= it * nb + ib; ks++) {
                ave_time_per_step += onestep_times[ks];
            }
            ave_time_per_step /= (it * nb + ib + 1);

            auto current_time = std::chrono::high_resolution_clock::now();
            double total_elapsed = std::chrono::duration<double>(current_time - start_time).count();
            double predicted_next_end = total_elapsed + ave_time_per_step;
            if (mpi_rank_h == 0) {
                if (mpi_rank_t == 0) {
                    MPI_Bcast(&predicted_next_end, 1, MPI_DOUBLE, 0, mult.b_comm());
                }
                MPI_Bcast(&predicted_next_end, 1, MPI_DOUBLE, 0, mult.t_comm());
            }
            MPI_Bcast(&predicted_next_end, 1, MPI_DOUBLE, 0, mult.h_comm());

            if (predicted_next_end > max_time) {
                do_continue = false;
                break;
            }

        } // end for(int ib=0; ib < nb; ib++)

        if (!do_continue) {
            break;
        }

        // Restart with C[0] = W;
        // C[0] = W_dev;
    } // end for(int it=0; it < max_iteration; it++)

    // copyout W
    thrust::copy_n(W_dev.begin(), W.size(), W.begin());

    free(H);
    free(U);
    free(E);
}

#ifdef SBD_USE_CUBLAS

// GPU-subspace Davidson with batched cuBLAS GEMV.
template <typename ElemT, typename RealT>
void DavidsonCublas(const thrust::device_vector<ElemT> &hii,
                std::vector<ElemT> &W,
                MultBase<ElemT>& mult,
                int max_iteration,
                int num_block,
                RealT eps,
                RealT max_time)
{
    SBD_NVTX_RANGE_COLOR("Davidson", __LINE__);
    RealT eps_reg = 1.0e-12;
    ElemT *C, *HC;
    SBD_CHECK_CUDA(cudaMalloc(&C, sizeof(ElemT)*num_block*W.size()));
    SBD_CHECK_CUDA(cudaMalloc(&HC, sizeof(ElemT)*num_block*W.size()));
    thrust::device_vector<ElemT> C_tmp(W.size());
    thrust::device_vector<ElemT> HC_tmp(W.size());
    thrust::device_vector<ElemT> R(W.size());
    thrust::device_vector<ElemT> dii;
    int mpi_rank_h;
    MPI_Comm_rank(mult.h_comm(), &mpi_rank_h);
    int mpi_size_h;
    MPI_Comm_size(mult.h_comm(), &mpi_size_h);
    int mpi_rank_b;
    MPI_Comm_rank(mult.b_comm(), &mpi_rank_b);
    int mpi_size_b;
    MPI_Comm_size(mult.b_comm(), &mpi_size_b);
    int mpi_rank_t;
    MPI_Comm_rank(mult.t_comm(), &mpi_rank_t);
    int mpi_size_t;
    MPI_Comm_size(mult.t_comm(), &mpi_size_t);
    int mpi_rank_a;
    MPI_Comm_rank(mult.a_comm(), &mpi_rank_a);
    int mpi_size_a;
    MPI_Comm_size(mult.a_comm(), &mpi_size_a);

    ElemT *H = (ElemT *)calloc(num_block * num_block, sizeof(ElemT));
    ElemT *U = (ElemT *)calloc(num_block * num_block, sizeof(ElemT));
    RealT *E = (RealT *)malloc(num_block * sizeof(RealT));
    char jobz = 'V';
    char uplo = 'U';
    int nb = num_block;
    MPI_Datatype DataE = GetMpiType<RealT>::MpiT;
    MPI_Datatype DataH = GetMpiType<ElemT>::MpiT;

    GetTotalD_Thrust(hii, dii, mult.h_comm());

#ifdef SBD_DEBUG_DAVIDSON
    std::cout << " diagonal term at mpi process (h,b,t) = ("
                << mpi_rank_h << "," << mpi_rank_b << ","
                << mpi_rank_t << "): ";
    for (size_t id = 0; id < std::min(W.size(), static_cast<size_t>(6)); id++)
    {
        std::cout << " " << dii[id];
    }
    std::cout << std::endl;
#endif

    bool do_continue = true;

    std::vector<double> onestep_times(num_block * max_iteration, 0.0);
    auto start_time = std::chrono::high_resolution_clock::now();

    // Workspace for BatchedInnerProduct_GEMV, BatchedAXPY_GEMV, Normalize2,
    // and nccl_allreduce2.
    size_t ws_size = std::max((size_t)nb, 2 * W.size());
    thrust::device_vector<ElemT> workspace(ws_size);

    cudaStream_t stream = 0;
    auto policy_nosync = thrust::cuda::par_nosync.on(stream);
    auto policy_sync = thrust::cuda::par.on(stream);
    // auto policy_sync = thrust::device;
#ifdef SBD_USE_THRUST_NOSYNC
    auto policy = policy_nosync;
#else
    auto policy = policy_sync;
#endif

    // copyin W
    thrust::device_vector<ElemT> W_dev(W.size());
    thrust::copy_n(W.begin(), W.size(), W_dev.begin());

    for (int it = 0; it < max_iteration; it++) {
        SBD_NVTX_RANGE_COLOR("for (int it ...", __LINE__ + it);

        C_tmp = W_dev;

        for (int ib = 0; ib < nb; ib++) {
            SBD_NVTX_RANGE_COLOR("for (int ib ...", __LINE__ + ib);
            auto step_start = std::chrono::high_resolution_clock::now();

            // Copy C_tmp back to C[ib]
            SBD_CHECK_CUDA(cudaMemcpyAsync(C + (W.size() * ib),
                                           thrust::raw_pointer_cast(C_tmp.data()),
                                           sizeof(ElemT) * W.size(),
                                           cudaMemcpyDeviceToDevice, stream));

            // Zero(HC[ib]);
            thrust::fill(policy_nosync, HC_tmp.begin(), HC_tmp.end(), 0);
            SBD_CHECK_CUDA(cudaStreamSynchronize(stream));

            {
                SBD_NVTX_RANGE_COLOR("mult.run", __LINE__);
                mult.run(hii, C_tmp, HC_tmp);
            }

            // Use GEMV to compute multiple inner products in a batched manner,
            // reducing GPU kernel launches and improving memory access
            // efficiency compared to individual dot product evaluations.
            std::vector<ElemT> res(ib+1);
            BatchedInnerProduct_GEMV(C, ib+1, HC_tmp, res, mult.b_comm(),
                                     thrust::raw_pointer_cast(workspace.data()), stream);

            // Copy HC_tmp back to HC[ib]
            SBD_CHECK_CUDA(cudaMemcpyAsync(HC + (W.size() * ib),
                                           thrust::raw_pointer_cast(HC_tmp.data()),
                                           sizeof(ElemT) * W.size(),
                                           cudaMemcpyDeviceToDevice, stream));

            for (int jb = 0; jb <= ib; jb++) {
                H[jb + nb * ib] = res[jb];
                H[ib + nb * jb] = Conjugate(res[jb]);
            }
            for (int jb = 0; jb <= ib; jb++) {
                for (int kb = 0; kb <= ib; kb++) {
                    U[jb + nb * kb] = H[jb + nb * kb];
                }
            }

#ifdef SBD_NO_LAPACK
            hp_numeric::JacobiHeev(ib + 1, U, nb, E);
#else
            hp_numeric::MatHeev(jobz, uplo, ib + 1, U, nb, E);
#endif

            std::vector<ElemT> alpha_W(ib+1);
            std::vector<ElemT> alpha_R(ib+1);
            for (int kb = 0; kb <= ib; kb++) {
                alpha_W[kb] = U[kb];
                alpha_R[kb] = -U[kb];
            }
            // W_dev = C * alpha_W
            BatchedAXPY_GEMV(C, ib + 1, alpha_W, W_dev, ElemT(0),
                             thrust::raw_pointer_cast(workspace.data()), stream);
            // R = HC * alpha_R
            BatchedAXPY_GEMV(HC, ib + 1, alpha_R, R, ElemT(0),
                             thrust::raw_pointer_cast(workspace.data()), stream);
            {
                SBD_NVTX_RANGE_COLOR("thrust::transform", __LINE__);
                // R += E[0] * W
                thrust::transform(policy_nosync,
                                  W_dev.begin(), W_dev.end(), R.begin(), R.begin(),
                                  AXPY_kernel<ElemT>(E[0]));
            }

#ifdef SBD_USE_NCCL
            if (mpi_size_a > 1) {
                // Fuse two AllReduce operations by packing W_dev and R into
                // a single buffer, reducing NCCL collective launch overhead
                // (2 calls -> 1 call).
                nccl_allreduce2(W_dev, R, ncclSum, mult.a_nccl_comm(),
                                thrust::raw_pointer_cast(workspace.data()), stream);
            }
#else // #ifdef SBD_USE_NCCL
            SBD_CHECK_CUDA(cudaStreamSynchronize(stream));
            if (mpi_size_t > 1) {
                MpiAllreduce(W_dev, MPI_SUM, mult.t_comm());
                MpiAllreduce(R, MPI_SUM, mult.t_comm());
            }
            if (mpi_size_h > 1) {
                MpiAllreduce(W_dev, MPI_SUM, mult.h_comm());
                MpiAllreduce(R, MPI_SUM, mult.h_comm());
            }
#endif // #ifdef SBD_USE_NCCL

            RealT norm_W;
            RealT norm_R;
            // The explicit scaling of W_dev and R used in the original code is omitted here.
            // Both vectors are normalized immediately afterwards by Normalize2(), so scaling
            // the vectors themselves is redundant. To preserve norm values consistent with
            // the original behavior, norm_W and norm_R are scaled after Normalize2().
            Normalize2(W_dev, R, norm_W, norm_R, mult.b_comm(), mpi_size_b,
                       thrust::raw_pointer_cast(workspace.data()), stream);
            if (mpi_size_h * mpi_size_t > 1) {
                RealT volp(1.0 / (mpi_size_h * mpi_size_t));
                norm_W *= volp;
                norm_R *= volp;
            }
            // std::cout << "  norm_W = " << norm_W << " , norm_R = " << norm_R << std::endl;

#ifdef SBD_DEBUG_DAVIDSON
            std::cout << " Davidson iteration " << it << "." << ib
                        << " at mpi (h,b,t) = ("
                        << mpi_rank_h << "," << mpi_rank_b << ","
                        << mpi_rank_t << "): (tol=" << norm_R << "):";
            for (int p = 0; p < std::min(ib + 1, 4); p++)
            {
                std::cout << " " << E[p];
            }
            std::cout << std::endl;
#else
            if (mpi_rank_h == 0) {
                if (mpi_rank_t == 0) {
                    if (mpi_rank_b == 0) {
                        std::cout << " Davidson iteration " << it << "." << ib
                                    << " (tol=" << norm_R << "):";
                        for (int p = 0; p < std::min(ib + 1, 4); p++) {
                            std::cout << " " << E[p];
                        }
                        std::cout << std::endl;
                    }
                }
            }
#endif
            if (norm_R < eps) {
                do_continue = false;
                break;
            }

            if (ib < nb - 1) {
                // Determine
                // Initialize C[ib+1]
                {
                    SBD_NVTX_RANGE_COLOR("thrust::for_each_n", __LINE__);
                    auto ci = thrust::counting_iterator<size_t>(0);
                    thrust::for_each_n(policy_nosync, ci, W.size(),
                                       Determine_kernel<ElemT, RealT>(raw_ptr(C_tmp), raw_ptr(R), raw_ptr(dii), eps_reg, E[0]));
                }

                // Gram-Schmidt orthogonalization
#ifdef SBD_USE_NCCL
                GramSchmidtOrthogonalize_GEMV(
                    C, ib + 1, C_tmp, mult.b_nccl_comm(), mpi_size_b,
                    thrust::raw_pointer_cast(workspace.data()), stream);
#else
                GramSchmidtOrthogonalize_GEMV(
                    C, ib + 1, C_tmp, mult.b_comm(), mpi_size_b, 
                    thrust::raw_pointer_cast(workspace.data()), stream);
#endif
                RealT norm_C;
                Normalize(C_tmp, norm_C, mult.b_comm(), mpi_size_b, stream);
            }

            auto step_end = std::chrono::high_resolution_clock::now();
            onestep_times[it * nb + ib] = std::chrono::duration<double>(step_end - step_start).count();
            double ave_time_per_step = 0.0;
            for (int ks = 0; ks <= it * nb + ib; ks++) {
                ave_time_per_step += onestep_times[ks];
            }
            ave_time_per_step /= (it * nb + ib + 1);

            auto current_time = std::chrono::high_resolution_clock::now();
            double total_elapsed = std::chrono::duration<double>(current_time - start_time).count();
            double predicted_next_end = total_elapsed + ave_time_per_step;
            if (mpi_rank_h == 0) {
                if (mpi_rank_t == 0) {
                    MPI_Bcast(&predicted_next_end, 1, MPI_DOUBLE, 0, mult.b_comm());
                }
                MPI_Bcast(&predicted_next_end, 1, MPI_DOUBLE, 0, mult.t_comm());
            }
            MPI_Bcast(&predicted_next_end, 1, MPI_DOUBLE, 0, mult.h_comm());

            if (predicted_next_end > max_time) {
                do_continue = false;
                break;
            }

        } // end for(int ib=0; ib < nb; ib++)
        SBD_CHECK_CUDA(cudaStreamSynchronize(stream));

        if (!do_continue) {
            break;
        }

        // Restart with C[0] = W;
        // C[0] = W_dev;
    } // end for(int it=0; it < max_iteration; it++)

    // copyout W
    thrust::copy_n(W_dev.begin(), W.size(), W.begin());

    free(H);
    free(U);
    free(E);

    SBD_CHECK_CUDA(cudaFree(C));
    SBD_CHECK_CUDA(cudaFree(HC));
}

#endif // #ifdef SBD_USE_CUBLAS

// ---------------------------------------------------------------------------
// Multi-root block Davidson (MIQuLab).  Placed after the single-root bodies so
// DavidsonImpl and DavidsonCublas are both already declared.
// ---------------------------------------------------------------------------

/**
   Block Davidson on the device: the lowest `nroots` eigenpairs together.

   Operation-for-operation mirror of sbd::BlockDavidson in
   chemistry/tpb/davidson.h, which is validated against PySCF on ethylene and
   N2.  The algorithm is therefore known correct; only the thrust translation is
   new here.  tests/functionality/test_block_davidson.cc covers the host block
   path.

   Defined for BOTH the plain-thrust and the cuBLAS (SBD_USE_CUBLAS) builds.
   Under cuBLAS the subspace inner products use the batched GEMV kernel and
   the multi-root back-transformation uses GEMM; that path has NOT been
   compiled or run (no CUDA toolchain where it was written).

   Plain thrust, validated against the CPU build on NVIDIA A100-SXM4-40GB
   (nvc++ 25.9, CUDA 12.9, cc80, separate memory, non-CUDA-aware MPI):
   ethylene 1e-3 with 3 roots at one rank, worst relative error 1.5e-15; and
   water 1e-3 (24 orbitals, 5+5 electrons, 7.56e4 determinants) with 4 roots
   at one rank, agreeing with the CPU build to 1.8e-13 on every root, at two
   ranks (alpha split 2/1/1) to 2e-13, and at four ranks (2/2/1) to 3e-13.

   Same four numerical points as the host version, and they are not optional:
   per-root preconditioning with E[r]; Gram-Schmidt twice; dropping a collapsed
   correction rather than normalising it; and LOCKING converged roots, without
   which a converged root's round-off residual is fed back into the subspace and
   pushes the other roots' residuals up (measured on the host version: root 1
   drifted from 1.1e-6 to 4.5e-6 until locking was added).

   @param[in] hii: diagonal of H, on device
   @param[in/out] W: nroots host vectors in, eigenvectors out
   @param[out] evals: the nroots lowest eigenvalues, ascending
   @param[in] nroots: number of eigenpairs to converge
   @param[in] mult: the H*v operator
   @param[in] max_iteration: maximum restarts
   @param[in] num_block: subspace depth in BLOCKS (capacity num_block*nroots)
   @param[in] eps: tolerance on the LARGEST residual
   @param[in] max_time: wall-clock budget
 */
template <typename ElemT, typename RealT>
void BlockDavidson(const thrust::device_vector<ElemT> &hii,
                   std::vector<std::vector<ElemT>> &W,
                   std::vector<RealT> &evals,
                   const int nroots,
                   MultBase<ElemT>& mult,
                   int max_iteration,
                   int num_block,
                   RealT eps,
                   RealT max_time)
{
    SBD_NVTX_RANGE_COLOR("BlockDavidson", __LINE__);
    RealT eps_reg = 1.0e-12;
    RealT drop_tol = 1.0e-8;

    if (W.empty()) {
        throw std::runtime_error("BlockDavidson: W must contain at least one "
                                 "initialised vector to size the subspace.");
    }
    const int nr = std::max(1, nroots);
    const int nvec_max = std::max(num_block, 2) * nr;
    // Warm start: guard random vectors in the first subspace.  Mirror of the
    // host BlockDavidson, which documents the measured missed-root case
    // (loaded vectors converged root 2 onto a triplet and missed a singlet).
    const bool warm_start = W.size() > 1;
    const int n_guard = warm_start ? 1 : 0;
    if (static_cast<int>(W.size()) < nr) W.resize(nr, W[0]);
    evals.assign(nr, RealT(0));
    const size_t n = W[0].size();

    std::vector<thrust::device_vector<ElemT>> C(nvec_max);
    std::vector<thrust::device_vector<ElemT>> HC(nvec_max);
    for (int i = 0; i < nvec_max; i++) {
        C[i].resize(n);
        HC[i].resize(n);
    }
    std::vector<thrust::device_vector<ElemT>> W_dev(nr);
    std::vector<thrust::device_vector<ElemT>> R(nr);
    for (int r = 0; r < nr; r++) {
        W_dev[r].resize(n);
        R[r].resize(n);
        thrust::copy_n(W[r].begin(), n, W_dev[r].begin());
    }
    thrust::device_vector<ElemT> dii;
#ifdef SBD_USE_CUBLAS
    // Column-major mirrors of the subspace for the batched cuBLAS kernels.
    // Columns are copied in once, when they become final, so the GEMV inner
    // products and the GEMM back-transformation never repack the subspace.
    thrust::device_vector<ElemT> C_flat(static_cast<size_t>(nvec_max) * n);
    thrust::device_vector<ElemT> HC_flat(static_cast<size_t>(nvec_max) * n);
    thrust::device_vector<ElemT> W_flat(static_cast<size_t>(nr) * n);
    thrust::device_vector<ElemT> R_flat(static_cast<size_t>(nr) * n);
#endif

    int mpi_rank_h; MPI_Comm_rank(mult.h_comm(), &mpi_rank_h);
    int mpi_size_h; MPI_Comm_size(mult.h_comm(), &mpi_size_h);
    int mpi_rank_b; MPI_Comm_rank(mult.b_comm(), &mpi_rank_b);
    int mpi_size_b; MPI_Comm_size(mult.b_comm(), &mpi_size_b);
    int mpi_rank_t; MPI_Comm_rank(mult.t_comm(), &mpi_rank_t);
    int mpi_size_t; MPI_Comm_size(mult.t_comm(), &mpi_size_t);
    int mpi_rank_a; MPI_Comm_rank(mult.a_comm(), &mpi_rank_a);
    int mpi_size_a; MPI_Comm_size(mult.a_comm(), &mpi_size_a);

    ElemT *H = (ElemT *)calloc(nvec_max * nvec_max, sizeof(ElemT));
    ElemT *U = (ElemT *)calloc(nvec_max * nvec_max, sizeof(ElemT));
    RealT *E = (RealT *)malloc(nvec_max * sizeof(RealT));
    char jobz = 'V';
    char uplo = 'U';
    const int ld = nvec_max;

    GetTotalD_Thrust(hii, dii, mult.h_comm());

    cudaStream_t stream = 0;
    auto policy_nosync = thrust::cuda::par_nosync.on(stream);
    auto policy_sync = thrust::cuda::par.on(stream);
#ifdef SBD_USE_THRUST_NOSYNC
    auto policy = policy_nosync;
#else
    auto policy = policy_sync;
#endif

    // W and R are replicated over h_comm and t_comm; sum and average so every
    // replica agrees.  Same patch as the single-root routine.
    auto replicate = [&](thrust::device_vector<ElemT> &v) {
#ifdef SBD_USE_NCCL
        if (mpi_size_a > 1) nccl_allreduce(v, ncclSum, mult.a_nccl_comm());
#else
        if (mpi_size_t > 1) MpiAllreduce(v, MPI_SUM, mult.t_comm());
        if (mpi_size_h > 1) MpiAllreduce(v, MPI_SUM, mult.h_comm());
#endif
        if (mpi_size_h * mpi_size_t > 1) {
            ElemT volp(1.0 / (mpi_size_h * mpi_size_t));
            thrust::transform(policy, v.begin(), v.end(), v.begin(),
                              AX_kernel<ElemT>(volp));
        }
    };

    // Orthonormalise C[k] against C[0..k-1], twice, and return the norm it had
    // after orthogonalisation.  Computed explicitly rather than via Normalize
    // so a collapsed vector is rejected BEFORE dividing by it.
    auto orthonormalize = [&](int k) -> RealT {
        for (int pass = 0; pass < 2; pass++) {
            for (int j = 0; j < k; j++) {
                ElemT olap;
                InnerProduct(C[j], C[k], olap, mult.b_comm());
                olap *= ElemT(-1.0);
                thrust::transform(policy, C[j].begin(), C[j].end(),
                                  C[k].begin(), C[k].begin(),
                                  AXPY_kernel<ElemT>(olap));
            }
        }
        ElemT self;
        InnerProduct(C[k], C[k], self, mult.b_comm());
        RealT nrm = std::sqrt(std::abs(self));
        if (nrm < drop_tol) return nrm;
        thrust::transform(policy, C[k].begin(), C[k].end(), C[k].begin(),
                          AX_kernel<ElemT>(ElemT(1.0 / nrm)));
        return nrm;
    };

    // Deterministic pseudo-random top-up, built on the host and copied down:
    // the caller normally has one starting vector, and seeding the block with
    // copies of it would leave every root but the first to be dropped.
    std::vector<ElemT> host_tmp(n);
    auto random_fill = [&](int k, uint64_t tag) {
        uint64_t x = 88172645463325252ULL ^ tag;
        for (size_t is = 0; is < n; is++) {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            double u = static_cast<double>(x >> 11) / 9007199254740992.0;
            host_tmp[is] = ElemT(2.0 * u - 1.0);
        }
        thrust::copy_n(host_tmp.begin(), n, C[k].begin());
        replicate(C[k]);
    };

    bool converged = false;
    auto start_time = std::chrono::high_resolution_clock::now();

    for (int it = 0; it < max_iteration && !converged; it++) {
        SBD_NVTX_RANGE_COLOR("BlockDavidson restart", __LINE__ + it);

        int m = 0;
        for (int r = 0; r < nr; r++) {
            C[m] = W_dev[r];
            if (orthonormalize(m) >= drop_tol) m++;
        }
        const int m_target = nr + ((it == 0) ? n_guard : 0);
        for (int attempt = 0; m < m_target && attempt < 4 * m_target; attempt++) {
            random_fill(m, static_cast<uint64_t>(1 + attempt + 7 * m));
            if (orthonormalize(m) >= drop_tol) m++;
        }
        if (m == 0) break;

        int m_done = 0;

        while (m > m_done) {
            auto step_start = std::chrono::high_resolution_clock::now();

            for (int k = m_done; k < m; k++) {
                thrust::fill(HC[k].begin(), HC[k].end(), 0);
                SBD_NVTX_RANGE_COLOR("mult.run", __LINE__);
                mult.run(hii, C[k], HC[k]);
            }

#ifdef SBD_USE_CUBLAS
            // C[k] and HC[k] are final for the new columns: mirror them.
            for (int k = m_done; k < m; k++) {
                SBD_CHECK_CUDA(cudaMemcpyAsync(
                    thrust::raw_pointer_cast(C_flat.data()) + n * k,
                    thrust::raw_pointer_cast(C[k].data()),
                    sizeof(ElemT) * n, cudaMemcpyDeviceToDevice, stream));
                SBD_CHECK_CUDA(cudaMemcpyAsync(
                    thrust::raw_pointer_cast(HC_flat.data()) + n * k,
                    thrust::raw_pointer_cast(HC[k].data()),
                    sizeof(ElemT) * n, cudaMemcpyDeviceToDevice, stream));
            }
            // One GEMV per new column instead of k+1 dot products.
            for (int k = m_done; k < m; k++) {
                std::vector<ElemT> col(k + 1);
                BatchedInnerProduct_GEMV(thrust::raw_pointer_cast(C_flat.data()),
                                         k + 1, HC[k], col, mult.b_comm(),
                                         static_cast<ElemT*>(nullptr), stream);
                for (int j = 0; j <= k; j++) {
                    H[j + ld * k] = col[j];
                    H[k + ld * j] = Conjugate(col[j]);
                }
            }
#else
            for (int k = m_done; k < m; k++) {
                for (int j = 0; j <= k; j++) {
                    InnerProduct(C[j], HC[k], H[j + ld * k], mult.b_comm());
                    H[k + ld * j] = Conjugate(H[j + ld * k]);
                }
            }
#endif
            m_done = m;

            for (int j = 0; j < m; j++) {
                for (int k = 0; k < m; k++) {
                    U[j + ld * k] = H[j + ld * k];
                }
            }

#ifdef SBD_NO_LAPACK
            hp_numeric::JacobiHeev(m, U, ld, E);
#else
            hp_numeric::MatHeev(jobz, uplo, m, U, ld, E);
#endif

            const int nrr = std::min(nr, m);
            RealT max_res = RealT(0);
            std::vector<RealT> res_norm(nrr, RealT(0));

#ifdef SBD_USE_CUBLAS
            {
                // Every root's Ritz vector and residual basis in two GEMM calls:
                //   W_flat =  C_flat[:, :m] * U[:m, :nrr]
                //   R_flat = -HC_flat[:, :m] * U[:m, :nrr]
                // replacing 2*m*nrr separate AXPY launches.  This is the GEMM
                // step, measured to be worth at most ~1.2x overall.
                std::vector<ElemT> Um(static_cast<size_t>(m) * nrr);
                for (int r = 0; r < nrr; r++)
                    for (int k = 0; k < m; k++) Um[k + m * r] = U[k + ld * r];
                BatchedLinearCombination_GEMM(
                    thrust::raw_pointer_cast(C_flat.data()), n, m, Um, nrr,
                    ElemT(1.0), thrust::raw_pointer_cast(W_flat.data()), stream);
                BatchedLinearCombination_GEMM(
                    thrust::raw_pointer_cast(HC_flat.data()), n, m, Um, nrr,
                    ElemT(-1.0), thrust::raw_pointer_cast(R_flat.data()), stream);
            }
#endif
            for (int r = 0; r < nrr; r++) {
#ifdef SBD_USE_CUBLAS
                SBD_CHECK_CUDA(cudaMemcpyAsync(
                    thrust::raw_pointer_cast(W_dev[r].data()),
                    thrust::raw_pointer_cast(W_flat.data()) + n * r,
                    sizeof(ElemT) * n, cudaMemcpyDeviceToDevice, stream));
                SBD_CHECK_CUDA(cudaMemcpyAsync(
                    thrust::raw_pointer_cast(R[r].data()),
                    thrust::raw_pointer_cast(R_flat.data()) + n * r,
                    sizeof(ElemT) * n, cudaMemcpyDeviceToDevice, stream));
                SBD_CHECK_CUDA(cudaStreamSynchronize(stream));
#else
                thrust::transform(policy, C[0].begin(), C[0].end(),
                                  W_dev[r].begin(), AX_kernel<ElemT>(U[0 + ld * r]));
                thrust::transform(policy, HC[0].begin(), HC[0].end(),
                                  R[r].begin(), AX_kernel<ElemT>(-U[0 + ld * r]));
                for (int k = 1; k < m; k++) {
                    thrust::transform(policy, C[k].begin(), C[k].end(),
                                      W_dev[r].begin(), W_dev[r].begin(),
                                      AXPY_kernel<ElemT>(U[k + ld * r]));
                    thrust::transform(policy, HC[k].begin(), HC[k].end(),
                                      R[r].begin(), R[r].begin(),
                                      AXPY_kernel<ElemT>(-U[k + ld * r]));
                }
#endif
                thrust::transform(policy, W_dev[r].begin(), W_dev[r].end(),
                                  R[r].begin(), R[r].begin(),
                                  AXPY_kernel<ElemT>(E[r]));
#ifdef SBD_USE_THRUST_NOSYNC
                cudaStreamSynchronize(stream);
#endif
                replicate(W_dev[r]);
                replicate(R[r]);
#ifdef SBD_USE_THRUST_NOSYNC
                cudaStreamSynchronize(stream);
#endif
                RealT norm_W;
                RealT norm_R;
                Normalize(W_dev[r], norm_W, mult.b_comm(), mpi_size_b);
                Normalize(R[r], norm_R, mult.b_comm(), mpi_size_b);

                evals[r] = E[r];
                res_norm[r] = norm_R;
                if (norm_R > max_res) max_res = norm_R;
            }

            if (mpi_rank_h == 0 && mpi_rank_t == 0 && mpi_rank_b == 0) {
                std::cout << " BlockDavidson iteration " << it << "." << m
                          << " (nroots=" << nrr << ", max_res=" << max_res << "):";
                for (int r = 0; r < nrr; r++) std::cout << " " << E[r];
                std::cout << std::endl;
            }

            if (max_res < eps) {
                converged = true;
                break;
            }
            if (m >= nvec_max) break;

            int added = 0;
            auto ci = thrust::counting_iterator<size_t>(0);
            for (int r = 0; r < nrr && m < nvec_max; r++) {
                if (res_norm[r] < eps) continue;   // locked: see the header note
                // sbd::Determine_kernel is declared twice: tpb/davidson_thrust.h
                // takes device_vector&, this header takes raw ElemT*.  This code
                // was written against the tpb one and moved here, so pass raw
                // pointers and name the template arguments, exactly as the
                // single-root solvers above do at lines 342 and 631.
                thrust::for_each_n(policy, ci, n,
                                   Determine_kernel<ElemT, RealT>(
                                       raw_ptr(C[m]), raw_ptr(R[r]), raw_ptr(dii),
                                       eps_reg, E[r]));
#ifdef SBD_USE_THRUST_NOSYNC
                cudaStreamSynchronize(stream);
#endif
                if (orthonormalize(m) >= drop_tol) {
                    m++;
                    added++;
                }
            }
            if (added == 0) break;

            auto step_end = std::chrono::high_resolution_clock::now();
            double step_time =
                std::chrono::duration<double>(step_end - step_start).count();
            double total_elapsed =
                std::chrono::duration<double>(step_end - start_time).count();
            double predicted_next_end = total_elapsed + step_time;
            MPI_Bcast(&predicted_next_end, 1, MPI_DOUBLE, 0, mult.b_comm());
            MPI_Bcast(&predicted_next_end, 1, MPI_DOUBLE, 0, mult.t_comm());
            MPI_Bcast(&predicted_next_end, 1, MPI_DOUBLE, 0, mult.h_comm());
            if (predicted_next_end > max_time) {
                if (mpi_rank_h == 0 && mpi_rank_t == 0 && mpi_rank_b == 0) {
                    std::cout << " BlockDavidson stopped on the time budget after "
                              << total_elapsed << " sec." << std::endl;
                }
                converged = true;
                break;
            }
        }
    }

    for (int r = 0; r < nr; r++) {
        thrust::copy_n(W_dev[r].begin(), n, W[r].begin());
    }

    free(H);
    free(U);
    free(E);
}

// cpu_subspace: keep the subspace vectors in host memory (HostSubspace) instead of GPU memory.
template <typename ElemT, typename RealT>
void Davidson(const thrust::device_vector<ElemT> &hii,
                std::vector<ElemT> &W,
                MultBase<ElemT>& mult,
                int max_iteration,
                int num_block,
                RealT eps,
                RealT max_time,
                bool cpu_subspace = false)
{
    if (cpu_subspace) {
        DavidsonImpl<HostSubspace>(hii, W, mult, max_iteration, num_block, eps, max_time);
    } else {
#ifdef SBD_USE_CUBLAS
        DavidsonCublas(hii, W, mult, max_iteration, num_block, eps, max_time);
#else
        DavidsonImpl<DeviceSubspace>(hii, W, mult, max_iteration, num_block, eps, max_time);
#endif
    }
}

}

#endif
