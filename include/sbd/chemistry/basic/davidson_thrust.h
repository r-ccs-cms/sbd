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

// Thick restart, host side (shared by DavidsonImpl and DavidsonCublas). From the nb x nb projected matrix H
// and its eigenvectors U (both leading dimension nb), form the coefficients Y (column-major nb x m) of the
// vectors kept at a restart: the m_keep lowest Ritz vectors and, with keep_prev, the previous step's lowest
// Ritz vector uprev orthogonalized against them; and the projected matrix in that basis, Hn = Y^H H Y (m x m).
// Returns m.
template <typename ElemT, typename RealT>
int ThickRestartBasis(const ElemT* H, const ElemT* U, int nb, int m_keep, bool keep_prev,
                      const std::vector<ElemT>& uprev, std::vector<ElemT>& Y, std::vector<ElemT>& Hn)
{
    int m = m_keep;
    Y.assign(nb * (m_keep + 1), ElemT(0));
    for (int j = 0; j < m; j++)
        for (int kb = 0; kb < nb; kb++) Y[kb + nb * j] = U[kb + nb * j];
    if (keep_prev) {
        std::vector<ElemT> q(uprev);
        for (int pass = 0; pass < 2; pass++)   // Gram-Schmidt twice
            for (int j = 0; j < m; j++) {
                ElemT d(0);
                for (int kb = 0; kb < nb; kb++) d += Conjugate(Y[kb + nb * j]) * q[kb];
                for (int kb = 0; kb < nb; kb++) q[kb] -= d * Y[kb + nb * j];
            }
        RealT nq = 0;
        for (int kb = 0; kb < nb; kb++) nq += SquaredNorm(q[kb]);
        nq = std::sqrt(nq);
        if (nq > 1.0e-8) {   // skip it if it lies in the span of the kept Ritz vectors
            for (int kb = 0; kb < nb; kb++) Y[kb + nb * m] = q[kb] / ElemT(nq);
            m++;
        }
    }
    Hn.assign(m * m, ElemT(0));
    for (int a = 0; a < m; a++)
        for (int b = 0; b < m; b++) {
            ElemT acc(0);
            for (int i = 0; i < nb; i++)
                for (int j = 0; j < nb; j++) acc += Conjugate(Y[i + nb * a]) * H[i + nb * j] * Y[j + nb * b];
            Hn[a + m * b] = acc;
        }
    return m;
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
                RealT max_time,
                int restart_keep = 3,
                bool restart_prev = true)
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

    // Thick restart: at a restart keep the m_keep lowest Ritz vectors (restart_keep) and, with restart_prev,
    // the lowest Ritz vector of the step before as well (as PRIMME's GD+k). Their H*C follow from the
    // stored HC, so a restart applies no Hamiltonian. restart_keep = 0: restart from the lowest Ritz vector only.
    // At least one new direction per cycle; with restart_prev the cycle must also reach step nb - 2,
    // where the previous Ritz vector is recorded.
    const int m_keep = std::max(0, std::min(restart_keep, nb - (restart_prev ? 3 : 1)));
    const bool keep_prev = restart_prev && m_keep > 0;
    std::vector<ElemT> uprev(nb, ElemT(0));
    std::vector<Vector> Ct, HCt;
    int ib_start = 0;
    if (m_keep > 0 && mpi_rank_h == 0 && mpi_rank_t == 0 && mpi_rank_b == 0) {
        std::cout << " Davidson thick restart: keep " << m_keep << " Ritz vectors"
                  << (keep_prev ? " + previous direction" : "") << std::endl;
    }

    for (int it = 0; it < max_iteration; it++) {
        SBD_NVTX_RANGE_COLOR("for (int it ...", __LINE__ + it);
        if (ib_start == 0)   // otherwise C[0..ib_start-1] hold the kept vectors
            thrust::copy(policy, W_dev.begin(), W_dev.end(), C[0].begin());

        for (int ib = ib_start; ib < nb; ib++) {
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
            if (keep_prev && ib == nb - 2) {  // lowest Ritz coefficients one step before a restart
                for (int kb = 0; kb < nb; kb++) uprev[kb] = (kb <= ib) ? U[kb] : ElemT(0);
            }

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

        ib_start = 0;   // restart with C[0] = W at the top of the next iteration
        if (m_keep > 0) {
            // Thick restart. The last step diagonalized the full nb x nb projection (H, eigenvectors U);
            // R is the normalized residual of the lowest Ritz vector.
            std::vector<ElemT> Y, Hn;
            const int m = ThickRestartBasis<ElemT, RealT>(H, U, nb, m_keep, keep_prev, uprev, Y, Hn);
            // rotate the stored vectors: C <- C Y, HC <- HC Y (no Hamiltonian application)
            if (Ct.empty()) {
                Ct.resize(m_keep + 1);
                HCt.resize(m_keep + 1);
                for (int j = 0; j <= m_keep; j++) { Space::allocate(Ct[j], W.size()); Space::allocate(HCt[j], W.size()); }
            }
            for (int j = 0; j < m; j++) {
                thrust::transform(policy, C[0].begin(), C[0].end(), Ct[j].begin(), AX_kernel<ElemT>(Y[0 + nb * j]));
                thrust::transform(policy, HC[0].begin(), HC[0].end(), HCt[j].begin(), AX_kernel<ElemT>(Y[0 + nb * j]));
                for (int kb = 1; kb < nb; kb++) {
                    thrust::transform(policy, C[kb].begin(), C[kb].end(), Ct[j].begin(), Ct[j].begin(), AXPY_kernel<ElemT>(Y[kb + nb * j]));
                    thrust::transform(policy, HC[kb].begin(), HC[kb].end(), HCt[j].begin(), HCt[j].begin(), AXPY_kernel<ElemT>(Y[kb + nb * j]));
                }
            }
            Space::sync();
            for (int j = 0; j < m; j++) { std::swap(C[j], Ct[j]); std::swap(HC[j], HCt[j]); }
            for (int a = 0; a < m; a++)
                for (int b = 0; b < m; b++) H[a + nb * b] = Hn[a + m * b];
            // next search direction from the current residual, as at an ordinary step
            {
                auto ci = thrust::counting_iterator<size_t>(0);
                thrust::for_each_n(policy, ci, W.size(), Determine_kernel<ElemT, RealT>(raw_ptr(C[m]), raw_ptr(R), raw_ptr(dii), eps_reg, E[0]));
            }
            for (int pass = 0; pass < 2; pass++)
                for (int kb = 0; kb < m; kb++) {
                    ElemT olap;
                    InnerProduct(C[kb], C[m], olap, mult.b_comm());
                    olap *= ElemT(-1.0);
                    thrust::transform(policy, C[kb].begin(), C[kb].end(), C[m].begin(), C[m].begin(), AXPY_kernel<ElemT>(olap));
                }
            Space::sync();
            RealT norm_C;
            Normalize(C[m], norm_C, mult.b_comm(), mpi_size_b);
            ib_start = m;
        }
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
                RealT max_time,
                int restart_keep = 3,
                bool restart_prev = true)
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

    // Thick restart, as in DavidsonImpl.
    const int m_keep = std::max(0, std::min(restart_keep, nb - (restart_prev ? 3 : 1)));
    const bool keep_prev = restart_prev && m_keep > 0;
    std::vector<ElemT> uprev(nb, ElemT(0));
    std::vector<thrust::device_vector<ElemT>> Ct, HCt;
    int ib_start = 0;
    if (m_keep > 0 && mpi_rank_h == 0 && mpi_rank_t == 0 && mpi_rank_b == 0) {
        std::cout << " Davidson thick restart: keep " << m_keep << " Ritz vectors"
                  << (keep_prev ? " + previous direction" : "") << std::endl;
    }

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

        if (ib_start == 0) C_tmp = W_dev;   // otherwise C_tmp holds the direction formed at the thick restart

        for (int ib = ib_start; ib < nb; ib++) {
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
            if (keep_prev && ib == nb - 2) {  // lowest Ritz coefficients one step before a restart
                for (int kb = 0; kb < nb; kb++) uprev[kb] = (kb <= ib) ? U[kb] : ElemT(0);
            }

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

        ib_start = 0;   // restart with C[0] = W at the top of the next iteration
        if (m_keep > 0) {
            // Thick restart, as in DavidsonImpl: new basis C Y from the m lowest Ritz vectors (+ previous
            // direction), HC Y from the stored HC (no Hamiltonian application), projected matrix Y^H H Y.
            std::vector<ElemT> Y, Hn;
            const int m = ThickRestartBasis<ElemT, RealT>(H, U, nb, m_keep, keep_prev, uprev, Y, Hn);
            if (Ct.empty()) {
                Ct.resize(m_keep + 1);
                HCt.resize(m_keep + 1);
                for (int j = 0; j <= m_keep; j++) { Ct[j].resize(W.size()); HCt[j].resize(W.size()); }
            }
            for (int j = 0; j < m; j++) {
                std::vector<ElemT> y(Y.begin() + nb * j, Y.begin() + nb * (j + 1));
                BatchedAXPY_GEMV(C, nb, y, Ct[j], ElemT(0), thrust::raw_pointer_cast(workspace.data()), stream);
                BatchedAXPY_GEMV(HC, nb, y, HCt[j], ElemT(0), thrust::raw_pointer_cast(workspace.data()), stream);
            }
            for (int j = 0; j < m; j++) {
                SBD_CHECK_CUDA(cudaMemcpyAsync(C + W.size() * j, thrust::raw_pointer_cast(Ct[j].data()),
                                               sizeof(ElemT) * W.size(), cudaMemcpyDeviceToDevice, stream));
                SBD_CHECK_CUDA(cudaMemcpyAsync(HC + W.size() * j, thrust::raw_pointer_cast(HCt[j].data()),
                                               sizeof(ElemT) * W.size(), cudaMemcpyDeviceToDevice, stream));
            }
            for (int a = 0; a < m; a++)
                for (int b = 0; b < m; b++) H[a + nb * b] = Hn[a + m * b];
            // next search direction from the current residual into C_tmp; the loop copies it to C[m]
            {
                auto ci = thrust::counting_iterator<size_t>(0);
                thrust::for_each_n(policy_nosync, ci, W.size(),
                                   Determine_kernel<ElemT, RealT>(raw_ptr(C_tmp), raw_ptr(R), raw_ptr(dii), eps_reg, E[0]));
            }
            for (int pass = 0; pass < 2; pass++) {
#ifdef SBD_USE_NCCL
                GramSchmidtOrthogonalize_GEMV(C, m, C_tmp, mult.b_nccl_comm(), mpi_size_b,
                                              thrust::raw_pointer_cast(workspace.data()), stream);
#else
                GramSchmidtOrthogonalize_GEMV(C, m, C_tmp, mult.b_comm(), mpi_size_b,
                                              thrust::raw_pointer_cast(workspace.data()), stream);
#endif
            }
            RealT norm_C;
            Normalize(C_tmp, norm_C, mult.b_comm(), mpi_size_b, stream);
            SBD_CHECK_CUDA(cudaStreamSynchronize(stream));
            ib_start = m;
        }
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

// cpu_subspace: keep the subspace vectors in host memory (HostSubspace) instead of GPU memory.
template <typename ElemT, typename RealT>
void Davidson(const thrust::device_vector<ElemT> &hii,
                std::vector<ElemT> &W,
                MultBase<ElemT>& mult,
                int max_iteration,
                int num_block,
                RealT eps,
                RealT max_time,
                bool cpu_subspace = false,
                int restart_keep = 3,
                bool restart_prev = true)
{
    if (cpu_subspace) {
        DavidsonImpl<HostSubspace>(hii, W, mult, max_iteration, num_block, eps, max_time, restart_keep, restart_prev);
    } else {
#ifdef SBD_USE_CUBLAS
        DavidsonCublas(hii, W, mult, max_iteration, num_block, eps, max_time, restart_keep, restart_prev);
#else
        DavidsonImpl<DeviceSubspace>(hii, W, mult, max_iteration, num_block, eps, max_time, restart_keep, restart_prev);
#endif
    }
}

}

#endif
