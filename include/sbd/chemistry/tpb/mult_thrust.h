/**
@file sbd/chemistry/tpb/mult.h
@brief Function to perform Hamiltonian operation for twist-basis parallelization scheme
*/
#ifndef SBD_CHEMISTRY_TPB_MULT_THRUST_H
#define SBD_CHEMISTRY_TPB_MULT_THRUST_H

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

#ifdef SBD_USE_NCCL
#include <nccl.h>
#endif

#include <cuda.h>


#include "sbd/framework/cuda_utility.h"
#include "sbd/framework/nvtx.h"

// per thread DetI, DetJ storage size (1GB max)
#define MAX_DET_SIZE 134217728

// Maximum dynamic shared memory a kernel may request per block without opting
// in via cudaFuncSetAttribute(cudaFuncAttributeMaxDynamicSharedMemorySize).
#define SBD_MAX_DYNAMIC_SHARED_BYTES 49152

// TPB GPU kernel tuning (mirrors GDB's SBD_MULT_BLOCK_SIZE / SBD_MULT_MIN_BLOCKS_PER_SM).
// SBD_TPB_BLOCK_SIZE: threads per block for tpb_for_each_n_kernel.
// SBD_TPB_MIN_BLOCKS_PER_SM: minBlocksPerMultiprocessor hint to __launch_bounds__ —
//   controls the register budget.
//   threads/SM = SBD_TPB_BLOCK_SIZE × SBD_TPB_MIN_BLOCKS_PER_SM
//   regs/thread ≈ 65536 / threads/SM (H100: 65536 regs/SM, 2048 threads/SM max)
// Feasible combinations on H100 (BS × MBPSM ≤ 2048):
//   BS=64, mbpsm=32 → 2048 t/SM (100% occ); 32 regs/thread  ← default
//   BS=64, mbpsm=24 → 1536 t/SM (75% occ);  42 regs/thread
//   BS=128, mbpsm=16 → 2048 t/SM (100% occ); 32 regs/thread
// Sweep lbsweep3 (2026-09-17) found no occupancy breakpoint across all feasible
// cells — performance is flat, kernel is not register-limited.
#ifndef SBD_TPB_BLOCK_SIZE
  #define SBD_TPB_BLOCK_SIZE 64
#endif
static_assert(SBD_TPB_BLOCK_SIZE == 32 ||
              SBD_TPB_BLOCK_SIZE == 64 ||
              SBD_TPB_BLOCK_SIZE == 128,
              "SBD_TPB_BLOCK_SIZE must be 32, 64, or 128");

#ifndef SBD_TPB_MIN_BLOCKS_PER_SM
  #define SBD_TPB_MIN_BLOCKS_PER_SM 32
#endif
static_assert(SBD_TPB_MIN_BLOCKS_PER_SM >= 1 &&
              SBD_TPB_MIN_BLOCKS_PER_SM <= 32,
              "SBD_TPB_MIN_BLOCKS_PER_SM must be in [1, 32]");

// Beta-fast loop ordering for MultSingleAlpha and MultDoubleAlpha (default since
// 2026-08-20, track-ag Phase 2; validated −4.5% Davidson on GH200 at h2o 1em5 r=4).
//
// j = i / braBetaCount  [alpha excitation outer, SLOW]
// k = i mod braBetaCount [beta det index inner, FAST]
//
// Adjacent threads share the same alpha excitation pair (ia, ja) and have
// consecutive beta indices (ib, ib+1, …) → braIdx = ia*braBetaSize + k increments
// by 1 across the warp → fully coalesced writes to Wb, sequential det_I reads
// (same ia row, walking ib), coalesced T reads (same ja row, walking jb=ib).
// Index arrays (SinglesFromAlphaBraIndex[j] etc.) use j only → broadcast from L1.
//
// atomicAdd is retained: two different j values may produce the same ia
// (multiple ket alpha-dets connecting to the same bra alpha-det), causing
// cross-block braIdx collisions. Intra-block collisions are impossible.
//
// Original non-default ordering (k outer, j inner) was non-coalesced with stride
// ~braBetaSize between adjacent threads. Replaced unconditionally.

namespace sbd
{

// Custom blocksize-tunable launcher for TPB Mult kernels. Replaces
// thrust::for_each_n at run()-level call sites so that:
//   (a) __launch_bounds__ is applied to the __global__ entry point (the only
//       place the compiler honours it; on __device__ __host__ operator() it is
//       silently ignored by nvc++), and
//   (b) grid dimensions are computed in size_t, avoiding the 32-bit Thrust
//       overflow that causes cudaErrorInvalidConfiguration at ~10^9 det-pairs.
// Mirrors sbd::gdb::mult_for_each_n_kernel / launch_mult_for_each_n in
// include/sbd/chemistry/gdb/mult_thrust.h.
// BlockSize and MinBlocksPerSM are read from Functor::BlockSize /
// Functor::MinBlocksPerSM (static constexpr int members on MultKernelBase).
//
// rank / size_h / chunk: used only when SBD_USE_RANK_DISTRIBUTION is defined.
//   rank  — MPI rank index within the h communicator
//   size_h — total ranks in the h communicator
//   chunk  — per-rank work count (= n passed to launch_tpb_for_each_n)
//   offset — base index for this chunk (host iterates over chunks when n > INT_MAX*BS)
template <typename Functor>
__global__ __launch_bounds__(Functor::BlockSize, Functor::MinBlocksPerSM)
void tpb_for_each_n_kernel(size_t n, Functor functor,
    size_t rank, size_t size_h, size_t chunk, size_t offset)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * Functor::BlockSize + threadIdx.x + offset;
    if (i >= n) return;
#ifdef SBD_USE_RANK_DISTRIBUTION
#  ifdef SBD_USE_BLOCK_RANK_DISTRIBUTION
    // Contiguous block distribution
    functor(i + chunk * rank);
#  else
    // Cyclic (strided) distribution
    functor(rank + size_h * i);
#  endif
#else
    functor(i);
#endif
}

template <typename Functor>
inline void launch_tpb_for_each_n(size_t n, Functor functor,
    size_t rank = 0, size_t size_h = 1, size_t chunk = 0,
    cudaStream_t stream = 0)
{
    if (n == 0) return;
    constexpr size_t BS = Functor::BlockSize;
    // When n > INT_MAX*BS, split into sequential per-chunk kernel calls so each
    // launch fits within CUDA's 2^31-1 grid-x limit while keeping fully
    // sequential (non-strided) memory access within each chunk.
#if defined(__HIP_PLATFORM_AMD__)
    // HIP limits the total work-items per grid dimension (grid x block) to below 2^32, not just the block count.
    constexpr size_t MAX_GRID = (size_t)UINT32_MAX / BS;
#else
    constexpr size_t MAX_GRID = (size_t)INT_MAX;
#endif
    for (size_t offset = 0; offset < n; offset += MAX_GRID * BS) {
        const size_t this_n = std::min(n - offset, MAX_GRID * BS);
        const size_t grid = (this_n + BS - 1) / BS;
        tpb_for_each_n_kernel<Functor><<<grid, BS, 0, stream>>>(n, functor, rank, size_h, chunk, offset);
    }
    cudaStreamSynchronize(stream);
}

template <typename ElemT>
class MultTPBThrust : public MultBase<ElemT> {
public:
    thrust::device_vector<size_t> adets;
    thrust::device_vector<size_t> bdets;
    thrust::device_vector<size_t> dets;
    size_t adets_size;
    size_t bdets_size;
    size_t dets_size;
    size_t bra_adets_begin;
    size_t bra_adets_end;
    size_t bra_bdets_begin;
    size_t bra_bdets_end;
    size_t ket_adets_begin;
    size_t ket_adets_end;
    size_t ket_bdets_begin;
    size_t ket_bdets_end;
    ElemT I0;
    oneInt_Thrust<ElemT> I1;
    thrust::device_vector<ElemT> I1_store;
    twoInt_Thrust<ElemT> I2;
    thrust::device_vector<ElemT> I2_store;
    thrust::device_vector<ElemT> I2_dm;
    thrust::device_vector<ElemT> I2_em;
    std::vector<thrust::device_vector<size_t>> helper_storage;
    std::vector<thrust::device_vector<int>> CrAn_storage;
    size_t num_max_threads;
    std::vector<TaskHelpersThrust<ElemT>> helper;
    bool use_precalculated_dets = true;
    bool collapse_loop = true;
    int max_memory_gb_for_determinants;
    size_t adet_comm_size;
    size_t bdet_comm_size;
    // Persistent slide buffers: sized once per first run() call via MPI_Allreduce(MAX),
    // then reused across Davidson iterations so ExchangeAsync never calls cudaMalloc
    // inside the multiplication loop (mirrors GDB's twk[] pre-allocation pattern).
    // slide_buf_ready guards the collective pre-allocation (fires exactly once, collectively).
    // ExchangeAsync calls B.resize(recv_size) to set the logical size for downstream kernels;
    // with a pre-allocated buffer this is a cudaMalloc no-op (capacity >= global_max >= recv_size)
    // but it does shrink size() to recv_size.  Using size() < Wk.size() as the guard was
    // therefore not collectively safe: asymmetric recv_sizes caused the allreduce to fire on
    // different ranks in different Davidson iterations, producing an MPI type mismatch.
    bool slide_buf_ready = false;
    thrust::device_vector<ElemT> slide_buf[2];
    Mpi2dSlider<ElemT> slide_mpi2d;

    MultTPBThrust() {}

    void Init(
        const det_vector<size_t, det_kind::half> &adets_in,
        const det_vector<size_t, det_kind::half> &bdets_in,
        const uint32_t bit_length_in,
        const size_t norbs_in,
        const size_t adet_comm_size_in,
        const size_t bdet_comm_size_in,
        const std::vector<TaskHelpers> &helper_in,
        const ElemT &I0_in,
        const oneInt<ElemT> &I1_in,
        const twoInt<ElemT> &I2_in,
        MPI_Comm h_comm_in,
        MPI_Comm b_comm_in,
        MPI_Comm t_comm_in,
        MPI_Comm a_comm_in,
#ifdef SBD_USE_NCCL
        ncclComm_t h_nccl_comm,
        ncclComm_t b_nccl_comm,
        ncclComm_t t_nccl_comm,
        ncclComm_t a_nccl_comm,
#endif
        bool use_pre_dets,
        int max_gb_dets,
        bool collapse);

    void UpdateDet(size_t task);

    void run(const thrust::device_vector<ElemT> &hii,
                    const thrust::device_vector<ElemT> &Wk,
                    thrust::device_vector<ElemT> &Wb) override;

    void makeQChamDiagTerms(thrust::device_vector<ElemT> &hii);

    void correlation(const std::vector<ElemT> & w,
                     std::vector<std::vector<ElemT>> & onebody_out,
                     std::vector<std::vector<ElemT>> & twobody_out);
};



// contructor for Mult data
template <typename ElemT>
void MultTPBThrust<ElemT>::Init(
    const det_vector<size_t, det_kind::half> &adets_in,
    const det_vector<size_t, det_kind::half> &bdets_in,
    const uint32_t bit_length_in,
    const size_t norbs_in,
    const size_t adet_comm_size_in,
    const size_t bdet_comm_size_in,
    const std::vector<TaskHelpers> &helper_in,
    const ElemT &I0_in,
    const oneInt<ElemT> &I1_in,
    const twoInt<ElemT> &I2_in,
    MPI_Comm h_comm_in,
    MPI_Comm b_comm_in,
    MPI_Comm t_comm_in,
    MPI_Comm a_comm_in,
#ifdef SBD_USE_NCCL
    ncclComm_t h_nccl_comm,
    ncclComm_t b_nccl_comm,
    ncclComm_t t_nccl_comm,
    ncclComm_t a_nccl_comm,
#endif
    bool use_pre_dets,
    int max_gb_dets,
    bool collapse)
{
    SBD_NVTX_RANGE_COLOR("Init", __LINE__);

#ifdef SBD_USE_RANK_DISTRIBUTION
#ifdef SBD_USE_BLOCK_RANK_DISTRIBUTION
    printf("[%s,%d] Block rank distribution enabled\n", __FILE__, __LINE__);
#else
    printf("[%s,%d] Cyclic (strided) rank distribution enabled\n", __FILE__, __LINE__);
#endif
#ifdef SBD_USE_VECTORIZATION
    printf("[%s,%d] Vectorization enabled\n", __FILE__, __LINE__);
#endif
#endif

#ifdef SBD_USE_32BIT_PARITY
    printf("[%s,%d] 32-bit version of parity used (bit_length = %u)\n",
           __FILE__, __LINE__, bit_length_in);
    if (bit_length_in > 32) {
        fprintf(stderr, "[ERROR] bit_length is too large for 32-bit version\n");
        exit(-1);
    }
#endif

    this->bit_length_ = bit_length_in;
    this->norbs_ = norbs_in;
    this->D_size_ = (2 * norbs_in + bit_length_in - 1) / bit_length_in;
    this->D_half_size_ = (norbs_in + bit_length_in - 1) / bit_length_in;

    this->h_comm_ = h_comm_in;
    this->b_comm_ = b_comm_in;
    this->t_comm_ = t_comm_in;
    this->a_comm_ = a_comm_in;
#ifdef SBD_USE_NCCL
    this->h_nccl_comm_ = h_nccl_comm;
    this->b_nccl_comm_ = b_nccl_comm;
    this->t_nccl_comm_ = t_nccl_comm;
    this->a_nccl_comm_ = a_nccl_comm;
#endif

    adet_comm_size = adet_comm_size_in;
    bdet_comm_size = bdet_comm_size_in;

    I0 = I0_in;
    // copyin I1
    I1_store.resize(I1_in.store.size());
    thrust::copy_n(I1_in.store.begin(), I1_in.store.size(), I1_store.begin());
    I1 = oneInt_Thrust<ElemT>(I1_store, I1_in.norbs);

    // copyin I2
    I2_store.resize(I2_in.store.size());
    thrust::copy_n(I2_in.store.begin(), I2_in.store.size(), I2_store.begin());
    I2_dm.resize(I2_in.DirectMat.size());
    thrust::copy_n(I2_in.DirectMat.begin(), I2_in.DirectMat.size(), I2_dm.begin());
    I2_em.resize(I2_in.ExchangeMat.size());
    thrust::copy_n(I2_in.ExchangeMat.begin(), I2_in.ExchangeMat.size(), I2_em.begin());
    I2 = twoInt_Thrust<ElemT>(I2_store, I2_in.norbs, I2_dm, I2_em, I2_in.zero, I2_in.maxEntry);

    adets_size = 0;
    bdets_size = 0;
    bra_adets_begin = 0;
    bra_adets_end = 0;
    bra_bdets_begin = 0;
    bra_bdets_end = 0;
    ket_adets_begin = 0;
    ket_adets_end = 0;
    ket_bdets_begin = 0;
    ket_bdets_end = 0;

    use_precalculated_dets = use_pre_dets;
    max_memory_gb_for_determinants = max_gb_dets;
    collapse_loop = collapse;

    // copyin helpers
    helper.clear();
    helper_storage.resize(helper_in.size());
    CrAn_storage.resize(helper_in.size());
    for (size_t task = 0; task < helper_in.size(); task++) {
        helper.push_back(TaskHelpersThrust<ElemT>(helper_storage[task], CrAn_storage[task], helper_in[task], (!use_precalculated_dets) || (!collapse_loop)));

        adets_size = std::max(adets_size, helper[task].braAlphaEnd - helper[task].braAlphaStart);
        bdets_size = std::max(bdets_size, helper[task].braBetaEnd - helper[task].braBetaStart);
    }

    // copyin adets, bdets: det_vector is flat-packed, one H2D per array.
    adets.resize(this->D_half_size_ * adets_in.size());
    thrust::copy_n(adets_in.cflat().data(), adets.size(), adets.begin());
    bdets.resize(this->D_half_size_ * bdets_in.size());
    thrust::copy_n(bdets_in.cflat().data(), bdets.size(), bdets.begin());

    dets_size = 0;
    if (use_precalculated_dets) {
        // allocate pre-calculated DetI
        dets.resize(this->D_size_ * adets_size * bdets_size);

        num_max_threads = 0;

        // check overflow
        if (collapse_loop) {
            for (size_t task = 0; task < helper.size(); task++) {
                size_t braAlphaSize = helper[task].braAlphaEnd - helper[task].braAlphaStart;
                size_t braBetaSize = helper[task].braBetaEnd - helper[task].braBetaStart;
                if (helper[task].taskType == 2) {
                    size_t s = helper[task].size_single_alpha * braBetaSize;
                    if (s / helper[task].size_single_alpha != braBetaSize) {
                        collapse_loop = false;
                        break;
                    }
                    s = helper[task].size_double_alpha * braBetaSize;
                    if (s / helper[task].size_double_alpha != braBetaSize) {
                        collapse_loop = false;
                        break;
                    }
                } else if (helper[task].taskType == 1) {
                    size_t s = helper[task].size_single_beta * braAlphaSize;
                    if (s / helper[task].size_single_beta != braAlphaSize) {
                        collapse_loop = false;
                        break;
                    }
                    s = helper[task].size_double_beta * braAlphaSize;
                    if (s / helper[task].size_double_beta != braAlphaSize) {
                        collapse_loop = false;
                        break;
                    }
                } else {
                    size_t s = helper[task].size_single_alpha * helper[task].size_single_beta;
                    if (s / helper[task].size_single_alpha != helper[task].size_single_beta) {
                        collapse_loop = false;
                        break;
                    }
                }
            }
        }
    } else {
        for (size_t task = 0; task < helper.size(); task++) {
            size_t braAlphaSize = helper[task].braAlphaEnd - helper[task].braAlphaStart;
            size_t braBetaSize = helper[task].braBetaEnd - helper[task].braBetaStart;
            dets_size = std::max(dets_size, braAlphaSize * braBetaSize);
        }
        num_max_threads = dets_size;

        // number of max threads, this is enabled when per thread DetI and DetJ storage is used (non-pre calculate)
        if (max_memory_gb_for_determinants > 0) {
            if (dets_size * this->D_size_ * sizeof(size_t) > (size_t)max_memory_gb_for_determinants * 1024 * 1024 * 1024) {
                dets_size = ((size_t)max_memory_gb_for_determinants * 1024 * 1024 * 1024 / (this->D_size_ * sizeof(size_t))) & (~1023ULL);
                num_max_threads = dets_size;
            }
        }
        // allocate per thread storage for DetI
        dets.resize(this->D_size_ * dets_size);
    }
}


template <typename ElemT>
class MultKernelBase : public DeterminantKernels<ElemT> {
protected:
    ElemT *Wb;
    ElemT* T;
    size_t adets_size;
    size_t bdets_size;
    // Default to the single-rank case so that kernels which are instantiated
    // without an explicit set_mpi_size() never divide by zero.
    size_t mpi_rank_h = 0;
    size_t mpi_size_h = 1;
    size_t* adets;
    size_t* bdets;
    size_t* det_I;
public:
    // Read by tpb_for_each_n_kernel's __launch_bounds__ and grid calculation.
    static constexpr int BlockSize = SBD_TPB_BLOCK_SIZE;
    static constexpr int MinBlocksPerSM = SBD_TPB_MIN_BLOCKS_PER_SM;

    MultKernelBase() {}

    MultKernelBase( const thrust::device_vector<ElemT>& v_wb,
                const thrust::device_vector<ElemT>& v_t,
                const MultTPBThrust<ElemT>& data
                ) : DeterminantKernels<ElemT>(data.bit_length(), data.norbs(), data.I0, data.I1, data.I2)
    {
        Wb = (ElemT*)thrust::raw_pointer_cast(v_wb.data());
        T = (ElemT*)thrust::raw_pointer_cast(v_t.data());
        adets = (size_t*)thrust::raw_pointer_cast(data.adets.data());
        bdets = (size_t*)thrust::raw_pointer_cast(data.bdets.data());
        det_I = (size_t*)thrust::raw_pointer_cast(data.dets.data());

        adets_size = data.adets_size;
        bdets_size = data.bdets_size;
    }

    MultKernelBase(const MultTPBThrust<ElemT>& data)
                 : DeterminantKernels<ElemT>(data.bit_length(), data.norbs(), data.I0, data.I1, data.I2)
    {
        adets = (size_t*)thrust::raw_pointer_cast(data.adets.data());
        bdets = (size_t*)thrust::raw_pointer_cast(data.bdets.data());
        det_I = (size_t*)thrust::raw_pointer_cast(data.dets.data());

        adets_size = data.adets_size;
        bdets_size = data.bdets_size;
    }

    void set_mpi_size(size_t h_rank, size_t h_size)
    {
        mpi_rank_h = h_rank;
        mpi_size_h = h_size;
    }

    // reduce ElemT all threads in a block
    template <typename T>
    __device__ T reduce_sum_threads_in_block(T local_val)
    {
        __shared__ T shared_sum[32];
        int tid = threadIdx.x;
        int nid = blockDim.x;
        int wid = threadIdx.x & 31;

        if (sizeof(T) < 16) { // single element
            T sum = local_val;
            sum += __shfl_down_sync(0xffffffff, sum, 1);
            sum += __shfl_down_sync(0xffffffff, sum, 2);
            sum += __shfl_down_sync(0xffffffff, sum, 4);
            sum += __shfl_down_sync(0xffffffff, sum, 8);
            sum += __shfl_down_sync(0xffffffff, sum, 16);

            if (nid > 32) {
                if (wid == 0) {
                    shared_sum[tid / 32] = sum;
                }
                __syncthreads();
                if (wid < nid / 32)
                    sum = shared_sum[wid];
                else
                    sum = 0;
                sum += __shfl_down_sync(0xffffffff, sum, 1);
                sum += __shfl_down_sync(0xffffffff, sum, 2);
                sum += __shfl_down_sync(0xffffffff, sum, 4);
                sum += __shfl_down_sync(0xffffffff, sum, 8);
                sum += __shfl_down_sync(0xffffffff, sum, 16);
            }
            return sum;
        } else {    // double complex
            double sum_r = ((double*)&local_val)[0];
            double sum_i = ((double*)&local_val)[1];
            sum_r += __shfl_down_sync(0xffffffff, sum_r, 1);
            sum_r += __shfl_down_sync(0xffffffff, sum_r, 2);
            sum_r += __shfl_down_sync(0xffffffff, sum_r, 4);
            sum_r += __shfl_down_sync(0xffffffff, sum_r, 8);
            sum_r += __shfl_down_sync(0xffffffff, sum_r, 16);

            sum_i += __shfl_down_sync(0xffffffff, sum_i, 1);
            sum_i += __shfl_down_sync(0xffffffff, sum_i, 2);
            sum_i += __shfl_down_sync(0xffffffff, sum_i, 4);
            sum_i += __shfl_down_sync(0xffffffff, sum_i, 8);
            sum_i += __shfl_down_sync(0xffffffff, sum_i, 16);

            if (nid > 32) {
                if (wid == 0) {
                    ((double*)shared_sum)[(tid / 32) * 2] = sum_r;
                    ((double*)shared_sum)[(tid / 32) * 2 + 1] = sum_i;
                }
                __syncthreads();
                if (wid < nid / 32) {
                    sum_r = ((double*)shared_sum)[wid * 2];
                    sum_i = ((double*)shared_sum)[wid * 2 + 1];
                }
                else {
                    sum_r = 0.0;
                    sum_i = 0.0;
                }

                sum_r += __shfl_down_sync(0xffffffff, sum_r, 1);
                sum_r += __shfl_down_sync(0xffffffff, sum_r, 2);
                sum_r += __shfl_down_sync(0xffffffff, sum_r, 4);
                sum_r += __shfl_down_sync(0xffffffff, sum_r, 8);
                sum_r += __shfl_down_sync(0xffffffff, sum_r, 16);

                sum_i += __shfl_down_sync(0xffffffff, sum_i, 1);
                sum_i += __shfl_down_sync(0xffffffff, sum_i, 2);
                sum_i += __shfl_down_sync(0xffffffff, sum_i, 4);
                sum_i += __shfl_down_sync(0xffffffff, sum_i, 8);
                sum_i += __shfl_down_sync(0xffffffff, sum_i, 16);
            }
            T ret;
            ((double*)&ret)[0] = sum_r;
            ((double*)&ret)[1] = sum_i;
            return ret;
        }
    }
};

template <typename ElemT>
class DetFromAlphaBetaKernel : public MultKernelBase<ElemT>
{
protected:
    TaskHelpersThrust<ElemT> helper;
    bool update_I;
public:
    DetFromAlphaBetaKernel(const TaskHelpersThrust<ElemT>& h, const MultTPBThrust<ElemT>& data, bool i)
                        : MultKernelBase<ElemT>(data)
    {
        helper = h;
        update_I = i;
    }

    // kernel entry point
    __device__ __host__ void operator()(size_t i)
    {
        size_t a = i / this->bdets_size;
        size_t b = i - a * this->bdets_size;
        size_t* Det;
        if (update_I) {
            Det = this->det_I + i * this->D_size;
            size_t ia = a + helper.braAlphaStart;
            size_t ib = b + helper.braBetaStart;

            if (ia < helper.braAlphaEnd && ib < helper.braBetaEnd)
                this->DetFromAlphaBeta(Det, this->adets + ia * this->D_half_size, this->bdets + ib * this->D_half_size);
        }
    }
};


template <typename ElemT>
void MultTPBThrust<ElemT>::UpdateDet(size_t task)
{
    // precalculate DetI (if update needed)
    bool update_I =  bra_adets_begin != helper[task].braAlphaStart || bra_bdets_begin != helper[task].braBetaStart ||
                    bra_adets_end != helper[task].braAlphaEnd || bra_bdets_end != helper[task].braBetaEnd;
    if (update_I) {
        bra_adets_begin = helper[task].braAlphaStart;
        bra_bdets_begin = helper[task].braBetaStart;
        bra_adets_end = helper[task].braAlphaEnd;
        bra_bdets_end = helper[task].braBetaEnd;
        ket_adets_begin = helper[task].ketAlphaStart;
        ket_bdets_begin = helper[task].ketBetaStart;
        ket_adets_end = helper[task].ketAlphaEnd;
        ket_bdets_end = helper[task].ketBetaEnd;

        DetFromAlphaBetaKernel det_kernel(helper[task], *this, update_I);
        launch_tpb_for_each_n(adets_size * bdets_size, det_kernel);
    }
}

template <typename ElemT>
class MultAlphaBeta : public MultKernelBase<ElemT>
{
protected:
    TaskHelpersThrust<ElemT> helper;
public:
    MultAlphaBeta(const TaskHelpersThrust<ElemT>& h,
                const thrust::device_vector<ElemT>& v_wb,
                const thrust::device_vector<ElemT>& v_t,
                const MultTPBThrust<ElemT>& data
                ) : MultKernelBase<ElemT>(v_wb, v_t, data)
    {
        helper = h;
    }

    __device__ inline void loop_body(size_t i, int64_t& braIdx, ElemT& eij) {
        braIdx = -1;
        eij = 0;
        size_t j = i / helper.size_single_beta;  // 0 .. size_single_alpha-1
        size_t k = i % helper.size_single_beta;  // 0 .. size_single_beta-1
        if (j >= helper.size_single_alpha) return;
        size_t ia = helper.SinglesFromAlphaBraIndex[j];
        size_t ja = helper.SinglesFromAlphaKetIndex[j];
        size_t ib = helper.SinglesFromBetaBraIndex[k];
        size_t jb = helper.SinglesFromBetaKetIndex[k];
        braIdx = (ia - helper.braAlphaStart) * (helper.braBetaEnd - helper.braBetaStart) +
                  ib - helper.braBetaStart;
#ifndef SBD_USE_RANK_DISTRIBUTION
        if( (braIdx % this->mpi_size_h) != this->mpi_rank_h ) return;
#endif
        size_t* DetI = this->det_I + ((ia - helper.braAlphaStart) * this->bdets_size + ib - helper.braBetaStart) * this->D_size;
        eij = this->TwoExcite(
            DetI,
            helper.SinglesAlphaCrAnSM[j],
            helper.SinglesBetaCrAnSM[k],
            helper.SinglesAlphaCrAnSM[j + helper.size_single_alpha],
            helper.SinglesBetaCrAnSM[k + helper.size_single_beta]);
        if (eij != 0) {
            size_t ketIdx = (ja - helper.ketAlphaStart) * (helper.ketBetaEnd - helper.ketBetaStart)
                           + jb - helper.ketBetaStart;
            eij *= this->T[ketIdx];
        }
    }

    // kernel entry point
    __device__ __host__ void operator()(size_t i)
    {
        int64_t braIdx;
        ElemT eij;
        loop_body(i, braIdx, eij);
        if (braIdx < 0 || eij == 0) return;
        atomicAdd(this->Wb + braIdx, eij);
    }
};


// NOTE: "Vec" here refers to processing multiple elements per thread (thread
// coarsening), not SIMD vectorization. Memory accesses are not contiguous and
// no vector instructions are used. The main purpose is to increase work per
// thread and reduce the number of global atomic operations, as adjacent
// elements often update the same memory locations and can be accumulated within
// a thread before issuing a single atomic update.
template <typename ElemT, int VecLen = 2>
class MultAlphaBeta_Vec : public MultKernelBase<ElemT>
{
protected:
    TaskHelpersThrust<ElemT> helper;
public:
    MultAlphaBeta_Vec(const TaskHelpersThrust<ElemT>& h,
                      const thrust::device_vector<ElemT>& v_wb,
                      const thrust::device_vector<ElemT>& v_t,
                      const MultTPBThrust<ElemT>& data
        ) : MultKernelBase<ElemT>(v_wb, v_t, data)
    {
        helper = h;
    }

    // NOTE: loop_body is intentionally duplicated in both MultAlphaBeta and
    // MultAlphaBeta_Vec. While it would be cleaner to share the implementation
    // via inheritance, doing so resulted in noticeable performance degradation,
    // so the duplication is kept to preserve performance.
    __device__ inline void loop_body(size_t i, int64_t& braIdx, ElemT& eij) {
        braIdx = -1;
        eij = 0;
        size_t j = i / helper.size_single_beta;  // 0 .. size_single_alpha-1
        size_t k = i % helper.size_single_beta;  // 0 .. size_single_beta-1
        if (j >= helper.size_single_alpha) return;
        size_t ia = helper.SinglesFromAlphaBraIndex[j];
        size_t ja = helper.SinglesFromAlphaKetIndex[j];
        size_t ib = helper.SinglesFromBetaBraIndex[k];
        size_t jb = helper.SinglesFromBetaKetIndex[k];
        braIdx = (ia - helper.braAlphaStart) * (helper.braBetaEnd - helper.braBetaStart) +
                  ib - helper.braBetaStart;
#ifndef SBD_USE_RANK_DISTRIBUTION
        if( (braIdx % this->mpi_size_h) != this->mpi_rank_h ) return;
#endif
        size_t* DetI = this->det_I + ((ia - helper.braAlphaStart) * this->bdets_size + ib - helper.braBetaStart) * this->D_size;
        eij = this->TwoExcite(
            DetI,
            helper.SinglesAlphaCrAnSM[j],
            helper.SinglesBetaCrAnSM[k],
            helper.SinglesAlphaCrAnSM[j + helper.size_single_alpha],
            helper.SinglesBetaCrAnSM[k + helper.size_single_beta]);
        if (eij != 0) {
            size_t ketIdx = (ja - helper.ketAlphaStart) * (helper.ketBetaEnd - helper.ketBetaStart)
                           + jb - helper.ketBetaStart;
            eij *= this->T[ketIdx];
        }
    }

    // kernel entry point
    __device__ __host__ void operator()(size_t i0)
    {
        size_t i = (VecLen * i0);
        int64_t braIdx;
        ElemT eij;
        loop_body(i, braIdx, eij);
        for (size_t i1 = 1; i1 < VecLen; i1++) {
            i = (VecLen * i0) + i1;
            int64_t braIdx_new;
            ElemT eij_new;
            loop_body(i, braIdx_new, eij_new);
            if (braIdx == braIdx_new) {
                if (braIdx >= 0) {
                    eij += eij_new;
                }
                continue;
            }
            if ((braIdx >= 0) && (eij != 0)) {
                atomicAdd(this->Wb + braIdx, eij);
            }
            braIdx = braIdx_new;
            eij = eij_new;
        }
        if ((braIdx >= 0) && (eij != 0)) {
            atomicAdd(this->Wb + braIdx, eij);
        }
    }
};


template <typename ElemT>
class MultSingleAlpha : public MultKernelBase<ElemT>
{
protected:
    TaskHelpersThrust<ElemT> helper;
public:
    MultSingleAlpha(const TaskHelpersThrust<ElemT>& h,
                const thrust::device_vector<ElemT>& v_wb,
                const thrust::device_vector<ElemT>& v_t,
                const MultTPBThrust<ElemT>& data
                ) : MultKernelBase<ElemT>(v_wb, v_t, data)
    {
        helper = h;
    }

    // kernel entry point
    __device__ __host__ void operator()(size_t i)
    {
        // Beta-fast: j (alpha excitation) outer, k (beta det) inner.
        // Adjacent threads → consecutive braIdx → coalesced Wb writes and det_I reads.
        size_t braBetaCount = helper.braBetaEnd - helper.braBetaStart;
        size_t j = i / braBetaCount;
        size_t k = i - j * braBetaCount;

        size_t ia = helper.SinglesFromAlphaBraIndex[j];
        size_t ja = helper.SinglesFromAlphaKetIndex[j];
        size_t ib = k + helper.braBetaStart;
        size_t jb = ib;

        size_t braIdx = (ia - helper.braAlphaStart) * (helper.braBetaEnd - helper.braBetaStart) + ib - helper.braBetaStart;
#ifndef SBD_USE_RANK_DISTRIBUTION
        if( (braIdx % this->mpi_size_h) != this->mpi_rank_h ) return;
#endif

        size_t ketIdx = (ja - helper.ketAlphaStart) * (helper.ketBetaEnd - helper.ketBetaStart)
                       + jb - helper.ketBetaStart;

        size_t* DetI = this->det_I + ((ia - helper.braAlphaStart) * this->bdets_size + ib - helper.braBetaStart) * this->D_size;

        ElemT eij = this->OneExcite(DetI, helper.SinglesAlphaCrAnSM[j], helper.SinglesAlphaCrAnSM[j + helper.size_single_alpha]);
        if (eij == 0) return;

        atomicAdd(this->Wb + braIdx, eij * this->T[ketIdx]);
    }
};

template <typename ElemT>
class MultDoubleAlpha : public MultKernelBase<ElemT>
{
protected:
    TaskHelpersThrust<ElemT> helper;
public:
    MultDoubleAlpha(const TaskHelpersThrust<ElemT>& h,
                const thrust::device_vector<ElemT>& v_wb,
                const thrust::device_vector<ElemT>& v_t,
                const MultTPBThrust<ElemT>& data
                ) : MultKernelBase<ElemT>(v_wb, v_t, data)
    {
        helper = h;
    }

    // kernel entry point
    __device__ __host__ void operator()(size_t i)
    {
        // Beta-fast: j (alpha excitation pair) outer, k (beta det) inner.
        size_t braBetaCount = helper.braBetaEnd - helper.braBetaStart;
        size_t j = i / braBetaCount;
        size_t k = i - j * braBetaCount;

        size_t ia = helper.DoublesFromAlphaBraIndex[j];
        size_t ja = helper.DoublesFromAlphaKetIndex[j];
        size_t ib = k + helper.braBetaStart;
        size_t jb = ib;

        size_t braIdx = (ia - helper.braAlphaStart) * (helper.braBetaEnd - helper.braBetaStart) + ib - helper.braBetaStart;
#ifndef SBD_USE_RANK_DISTRIBUTION
        if( (braIdx % this->mpi_size_h) != this->mpi_rank_h ) return;
#endif

        size_t ketIdx = (ja - helper.ketAlphaStart) * (helper.ketBetaEnd - helper.ketBetaStart)
                       + jb - helper.ketBetaStart;

        size_t* DetI = this->det_I + ((ia - helper.braAlphaStart) * this->bdets_size + ib - helper.braBetaStart) * this->D_size;

        ElemT eij = this->TwoExcite(DetI,
                                    helper.DoublesAlphaCrAnSM[j], helper.DoublesAlphaCrAnSM[j + helper.size_double_alpha],
                                    helper.DoublesAlphaCrAnSM[j + 2 * helper.size_double_alpha], helper.DoublesAlphaCrAnSM[j + 3 * helper.size_double_alpha]);
        if (eij == 0) return;

        atomicAdd(this->Wb + braIdx, eij * this->T[ketIdx]);
    }
};

template <typename ElemT>
class MultSingleBeta : public MultKernelBase<ElemT>
{
protected:
    TaskHelpersThrust<ElemT> helper;
public:
    MultSingleBeta(const TaskHelpersThrust<ElemT>& h,
                const thrust::device_vector<ElemT>& v_wb,
                const thrust::device_vector<ElemT>& v_t,
                const MultTPBThrust<ElemT>& data
                ) : MultKernelBase<ElemT>(v_wb, v_t, data)
    {
        helper = h;
    }

    // kernel entry point
    __device__ __host__ void operator()(size_t i)
    {
        size_t j = i / helper.size_single_beta;
        size_t k = i - j * helper.size_single_beta;

        size_t ia = j + helper.braAlphaStart;
        size_t ja = ia;
        size_t ib = helper.SinglesFromBetaBraIndex[k];
        size_t jb = helper.SinglesFromBetaKetIndex[k];

        size_t braIdx = (ia - helper.braAlphaStart) * (helper.braBetaEnd - helper.braBetaStart) + ib - helper.braBetaStart;
#ifndef SBD_USE_RANK_DISTRIBUTION
        if( (braIdx % this->mpi_size_h) != this->mpi_rank_h ) return;
#endif

        size_t ketIdx = (ja - helper.ketAlphaStart) * (helper.ketBetaEnd - helper.ketBetaStart)
                       + jb - helper.ketBetaStart;

        size_t* DetI = this->det_I + ((ia - helper.braAlphaStart) * this->bdets_size + ib - helper.braBetaStart) * this->D_size;

        ElemT eij = this->OneExcite(DetI, helper.SinglesBetaCrAnSM[k], helper.SinglesBetaCrAnSM[k + helper.size_single_beta]);
        if (eij == 0) return;

        atomicAdd(this->Wb + braIdx, eij * this->T[ketIdx]);
    }
};

template <typename ElemT>
class MultDoubleBeta : public MultKernelBase<ElemT>
{
protected:
    TaskHelpersThrust<ElemT> helper;
public:
    MultDoubleBeta(const TaskHelpersThrust<ElemT>& h,
                const thrust::device_vector<ElemT>& v_wb,
                const thrust::device_vector<ElemT>& v_t,
                const MultTPBThrust<ElemT>& data
                ) : MultKernelBase<ElemT>(v_wb, v_t, data)
    {
        helper = h;
    }

    // kernel entry point
    __device__ __host__ void operator()(size_t i)
    {
        size_t j = i / helper.size_double_beta;
        size_t k = i - j * helper.size_double_beta;

        size_t ia = j + helper.braAlphaStart;
        size_t ja = ia;
        size_t ib = helper.DoublesFromBetaBraIndex[k];
        size_t jb = helper.DoublesFromBetaKetIndex[k];
        size_t braIdx = (ia - helper.braAlphaStart) * (helper.braBetaEnd - helper.braBetaStart) + ib - helper.braBetaStart;
#ifndef SBD_USE_RANK_DISTRIBUTION
        if( (braIdx % this->mpi_size_h) != this->mpi_rank_h ) return;
#endif

        size_t ketIdx = (ja - helper.ketAlphaStart) * (helper.ketBetaEnd - helper.ketBetaStart)
                       + jb - helper.ketBetaStart;

        size_t* DetI = this->det_I + ((ia - helper.braAlphaStart) * this->bdets_size + ib - helper.braBetaStart) * this->D_size;

        ElemT eij = this->TwoExcite(DetI,
                                    helper.DoublesBetaCrAnSM[k], helper.DoublesBetaCrAnSM[k + helper.size_double_beta],
                                    helper.DoublesBetaCrAnSM[k + 2 * helper.size_double_beta], helper.DoublesBetaCrAnSM[k + 3 * helper.size_double_beta]);
        if (eij == 0) return;

        atomicAdd(this->Wb + braIdx, eij * this->T[ketIdx]);
    }
};

#define SB_MULT_ALPHA 0
#define SB_MULT_BETA  1
#define SB_MULT_SINGLE 0
#define SB_MULT_DOUBLE 1

// MultUnified unifies multiple kernel variants into a single template-based
// implementation, allowing shared application of optimizations (e.g., thread
// coarsening) and avoiding code duplication across individual kernels.
template <typename ElemT, int AlphaOrBeta, int SingleOrDouble>
class MultUnified : public MultKernelBase<ElemT>
{
protected:
    TaskHelpersThrust<ElemT> helper;
public:
    MultUnified(const TaskHelpersThrust<ElemT>& h,
                const thrust::device_vector<ElemT>& v_wb,
                const thrust::device_vector<ElemT>& v_t,
                const MultTPBThrust<ElemT>& data
        ) : MultKernelBase<ElemT>(v_wb, v_t, data)
    {
        helper = h;
    }

    __device__ inline void loop_body(size_t i, int64_t& braIdx, ElemT& eij) {
        braIdx = -1;
        eij = 0;
        size_t k;
        size_t j;
        size_t ia;
        size_t ja;
        size_t ib;
        size_t jb;
        if (AlphaOrBeta == SB_MULT_ALPHA) {
            size_t braBetaSize = helper.braBetaEnd - helper.braBetaStart;
            if (SingleOrDouble == SB_MULT_SINGLE) {
                // SingleAlpha
                k = i / helper.size_single_alpha;
                j = i % helper.size_single_alpha;
                ia = helper.SinglesFromAlphaBraIndex[j];
                ja = helper.SinglesFromAlphaKetIndex[j];
            } else {
                // DoubleAlpha
                k = i / helper.size_double_alpha;
                j = i % helper.size_double_alpha;
                ia = helper.DoublesFromAlphaBraIndex[j];
                ja = helper.DoublesFromAlphaKetIndex[j];
            }
            ib = k + helper.braBetaStart;
            jb = ib;
            if (k >= braBetaSize) return;
        } else {
            size_t braAlphaSize = helper.braAlphaEnd - helper.braAlphaStart;
            if (SingleOrDouble == SB_MULT_SINGLE) {
                // SingleBeta
                j = i / helper.size_single_beta;
                k = i % helper.size_single_beta;
                ib = helper.SinglesFromBetaBraIndex[k];
                jb = helper.SinglesFromBetaKetIndex[k];
            } else {
                // DoubleBeta
                j = i / helper.size_double_beta;
                k = i % helper.size_double_beta;
                ib = helper.DoublesFromBetaBraIndex[k];
                jb = helper.DoublesFromBetaKetIndex[k];
            }
            ia = j + helper.braAlphaStart;
            ja = ia;
            if (j >= braAlphaSize) return;
        }

        braIdx = (ia - helper.braAlphaStart) * (helper.braBetaEnd - helper.braBetaStart)
                + ib - helper.braBetaStart;
#ifndef SBD_USE_RANK_DISTRIBUTION
        if( (braIdx % this->mpi_size_h) != this->mpi_rank_h ) return;
#endif
        size_t* DetI = this->det_I + ((ia - helper.braAlphaStart) * this->bdets_size + ib - helper.braBetaStart) * this->D_size;
        if (AlphaOrBeta == SB_MULT_ALPHA) {
            if (SingleOrDouble == SB_MULT_SINGLE) {
                // SingleAlpha
                eij = this->OneExcite(
                    DetI,
                    helper.SinglesAlphaCrAnSM[j],
                    helper.SinglesAlphaCrAnSM[j + helper.size_single_alpha]);
            } else {
                // DoubleAlpha
                eij = this->TwoExcite(
                    DetI,
                    helper.DoublesAlphaCrAnSM[j],
                    helper.DoublesAlphaCrAnSM[j + helper.size_double_alpha],
                    helper.DoublesAlphaCrAnSM[j + 2 * helper.size_double_alpha],
                    helper.DoublesAlphaCrAnSM[j + 3 * helper.size_double_alpha]);
            }
        } else {
            if (SingleOrDouble == SB_MULT_SINGLE) {
                // SingleBeta
                eij = this->OneExcite(
                    DetI,
                    helper.SinglesBetaCrAnSM[k],
                    helper.SinglesBetaCrAnSM[k + helper.size_single_beta]);
            } else {
                // DoubleBeta
                eij = this->TwoExcite(
                    DetI,
                    helper.DoublesBetaCrAnSM[k],
                    helper.DoublesBetaCrAnSM[k + helper.size_double_beta],
                    helper.DoublesBetaCrAnSM[k + 2 * helper.size_double_beta],
                    helper.DoublesBetaCrAnSM[k + 3 * helper.size_double_beta]);
            }
        }
        if (eij != 0) {
            size_t ketIdx = (ja - helper.ketAlphaStart) * (helper.ketBetaEnd - helper.ketBetaStart)
                           + jb - helper.ketBetaStart;
            eij *= this->T[ketIdx];
        }
    }

    // kernel entry point
    __device__ void operator()(size_t i)
    {
        int64_t braIdx;
        ElemT eij;
        loop_body(i, braIdx, eij);
        if ((braIdx < 0) || (eij == 0)) return;
        atomicAdd(this->Wb + braIdx, eij);
    }
};

// MultUnified_Vec extends MultUnified by applying thread coarsening (multiple
// elements per thread). This is not SIMD vectorization; memory accesses are not
// contiguous. The goal is to reduce global atomic operations by accumulating
// contributions within a thread before issuing atomic updates.
template <typename ElemT, int AlphaOrBeta, int SingleOrDouble, int VecLen = 2>
class MultUnified_Vec : public MultKernelBase<ElemT>
{
protected:
    TaskHelpersThrust<ElemT> helper;
public:
    MultUnified_Vec(const TaskHelpersThrust<ElemT>& h,
                    const thrust::device_vector<ElemT>& v_wb,
                    const thrust::device_vector<ElemT>& v_t,
                    const MultTPBThrust<ElemT>& data
        ) : MultKernelBase<ElemT>(v_wb, v_t, data)
    {
        helper = h;
    }

    // NOTE: loop_body is intentionally duplicated in both MultUnified and
    // MultUnified_Vec. While it would be cleaner to share the implementation
    // via inheritance, doing so resulted in noticeable performance degradation,
    // so the duplication is kept to preserve performance.
    __device__ inline void loop_body(size_t i, int64_t& braIdx, ElemT& eij) {
        braIdx = -1;
        eij = 0;
        size_t k;
        size_t j;
        size_t ia;
        size_t ja;
        size_t ib;
        size_t jb;
        if (AlphaOrBeta == SB_MULT_ALPHA) {
            size_t braBetaSize = helper.braBetaEnd - helper.braBetaStart;
            if (SingleOrDouble == SB_MULT_SINGLE) {
                // SingleAlpha
                k = i / helper.size_single_alpha;
                j = i % helper.size_single_alpha;
                ia = helper.SinglesFromAlphaBraIndex[j];
                ja = helper.SinglesFromAlphaKetIndex[j];
            } else {
                // DoubleAlpha
                k = i / helper.size_double_alpha;
                j = i % helper.size_double_alpha;
                ia = helper.DoublesFromAlphaBraIndex[j];
                ja = helper.DoublesFromAlphaKetIndex[j];
            }
            ib = k + helper.braBetaStart;
            jb = ib;
            if (k >= braBetaSize) return;
        } else {
            size_t braAlphaSize = helper.braAlphaEnd - helper.braAlphaStart;
            if (SingleOrDouble == SB_MULT_SINGLE) {
                // SingleBeta
                j = i / helper.size_single_beta;
                k = i % helper.size_single_beta;
                ib = helper.SinglesFromBetaBraIndex[k];
                jb = helper.SinglesFromBetaKetIndex[k];
            } else {
                // DoubleBeta
                j = i / helper.size_double_beta;
                k = i % helper.size_double_beta;
                ib = helper.DoublesFromBetaBraIndex[k];
                jb = helper.DoublesFromBetaKetIndex[k];
            }
            ia = j + helper.braAlphaStart;
            ja = ia;
            if (j >= braAlphaSize) return;
        }

        braIdx = (ia - helper.braAlphaStart) * (helper.braBetaEnd - helper.braBetaStart)
                + ib - helper.braBetaStart;
#ifndef SBD_USE_RANK_DISTRIBUTION
        if( (braIdx % this->mpi_size_h) != this->mpi_rank_h ) return;
#endif
        size_t* DetI = this->det_I + ((ia - helper.braAlphaStart) * this->bdets_size + ib - helper.braBetaStart) * this->D_size;
        if (AlphaOrBeta == SB_MULT_ALPHA) {
            if (SingleOrDouble == SB_MULT_SINGLE) {
                // SingleAlpha
                eij = this->OneExcite(
                    DetI,
                    helper.SinglesAlphaCrAnSM[j],
                    helper.SinglesAlphaCrAnSM[j + helper.size_single_alpha]);
            } else {
                // DoubleAlpha
                eij = this->TwoExcite(
                    DetI,
                    helper.DoublesAlphaCrAnSM[j],
                    helper.DoublesAlphaCrAnSM[j + helper.size_double_alpha],
                    helper.DoublesAlphaCrAnSM[j + 2 * helper.size_double_alpha],
                    helper.DoublesAlphaCrAnSM[j + 3 * helper.size_double_alpha]);
            }
        } else {
            if (SingleOrDouble == SB_MULT_SINGLE) {
                // SingleBeta
                eij = this->OneExcite(
                    DetI,
                    helper.SinglesBetaCrAnSM[k],
                    helper.SinglesBetaCrAnSM[k + helper.size_single_beta]);
            } else {
                // DoubleBeta
                eij = this->TwoExcite(
                    DetI,
                    helper.DoublesBetaCrAnSM[k],
                    helper.DoublesBetaCrAnSM[k + helper.size_double_beta],
                    helper.DoublesBetaCrAnSM[k + 2 * helper.size_double_beta],
                    helper.DoublesBetaCrAnSM[k + 3 * helper.size_double_beta]);
            }
        }
        if (eij != 0) {
            size_t ketIdx = (ja - helper.ketAlphaStart) * (helper.ketBetaEnd - helper.ketBetaStart)
                           + jb - helper.ketBetaStart;
            eij *= this->T[ketIdx];
        }
    }

    // kernel entry point
    __device__ void operator()(size_t i0)
    {
        size_t i = (VecLen * i0);
        int64_t braIdx;
        ElemT eij;
        loop_body(i, braIdx, eij);
        for (size_t i1 = 1; i1 < VecLen; i1++) {
            i = (VecLen * i0) + i1;
            int64_t braIdx_new;
            ElemT eij_new;
            loop_body(i, braIdx_new, eij_new);
            if (braIdx == braIdx_new) {
                if (braIdx >= 0) {
                    eij += eij_new;
                }
                continue;
            }
            if ((braIdx >= 0) && (eij != 0)) {
                atomicAdd(this->Wb + braIdx, eij);
            }
            braIdx = braIdx_new;
            eij = eij_new;
        }
        if ((braIdx >= 0) && (eij != 0)) {
            atomicAdd(this->Wb + braIdx, eij);
        }
    }
};


template <typename ElemT>
class MultTask0 : public MultKernelBase<ElemT>
{
protected:
    TaskHelpersThrust<ElemT> helper;
    size_t offset;
    bool use_pre_dets;
public:
    MultTask0(const TaskHelpersThrust<ElemT>& h,
                const thrust::device_vector<ElemT>& v_wb,
                const thrust::device_vector<ElemT>& v_t,
                const MultTPBThrust<ElemT>& data, size_t o,
                bool pre) : MultKernelBase<ElemT>(v_wb, v_t, data)
    {
        helper = h;
        offset = o;
        use_pre_dets = pre;
    }

    // kernel entry point
    __device__ __host__ void operator()(size_t i)
    {
        size_t braIdx = i + offset;
        size_t braBetaSize = helper.braBetaEnd - helper.braBetaStart;
        size_t a = braIdx / braBetaSize;
        size_t b = braIdx - a * braBetaSize;
        size_t* DetI;
        size_t ia = a + helper.braAlphaStart;
        size_t ib = b + helper.braBetaStart;
        ElemT e = 0.0;

        if ((braIdx % this->mpi_size_h) == this->mpi_rank_h ) {
            if (use_pre_dets)
                DetI = this->det_I + braIdx * this->D_size;
            else {
                DetI = this->det_I + i * this->D_size;
                this->DetFromAlphaBeta(DetI, this->adets + ia * this->D_half_size, this->bdets + ib * this->D_half_size);
            }
            for (size_t j = helper.SinglesFromAlphaOffset[a]; j < helper.SinglesFromAlphaOffset[a + 1]; j++) {
                size_t ja = helper.SinglesFromAlphaKetIndex[j];
                for (size_t k = helper.SinglesFromBetaOffset[b]; k < helper.SinglesFromBetaOffset[b + 1]; k++) {
                    size_t jb = helper.SinglesFromBetaKetIndex[k];
                    size_t ketIdx = (ja - helper.ketAlphaStart) * (helper.ketBetaEnd - helper.ketBetaStart)
                                    + jb - helper.ketBetaStart;
                    ElemT eij = this->TwoExcite(DetI,
                                        helper.SinglesAlphaCrAnSM[j], helper.SinglesBetaCrAnSM[k],
                                        helper.SinglesAlphaCrAnSM[j + helper.size_single_alpha], helper.SinglesBetaCrAnSM[k + helper.size_single_beta]);
                    e += eij * this->T[ketIdx];
                }
            }
            this->Wb[braIdx] += e;
        }
    }
};

template <typename ElemT>
class MultTask1 : public MultKernelBase<ElemT>
{
protected:
    TaskHelpersThrust<ElemT> helper;
    size_t offset;
    bool use_pre_dets;
public:
    MultTask1(const TaskHelpersThrust<ElemT>& h,
                const thrust::device_vector<ElemT>& v_wb,
                const thrust::device_vector<ElemT>& v_t,
                const MultTPBThrust<ElemT>& data, size_t o,
                bool pre) : MultKernelBase<ElemT>(v_wb, v_t, data)
    {
        helper = h;
        offset = o;
        use_pre_dets = pre;
    }

    // kernel entry point
    __device__ __host__ void operator()(size_t i)
    {
        size_t braIdx = i + offset;
        size_t braBetaSize = helper.braBetaEnd - helper.braBetaStart;
        size_t a = braIdx / braBetaSize;
        size_t b = braIdx - a * braBetaSize;
        size_t* DetI;
        size_t ia = a + helper.braAlphaStart;
        size_t ib = b + helper.braBetaStart;
        ElemT e = 0.0;

        if ((braIdx % this->mpi_size_h) == this->mpi_rank_h ) {
            if (use_pre_dets)
                DetI = this->det_I + braIdx * this->D_size;
            else {
                DetI = this->det_I + i * this->D_size;
                this->DetFromAlphaBeta(DetI, this->adets + ia * this->D_half_size, this->bdets + ib * this->D_half_size);
            }

            for (size_t k = helper.SinglesFromBetaOffset[b]; k < helper.SinglesFromBetaOffset[b + 1]; k++) {
                size_t ja = ia;
                size_t jb = helper.SinglesFromBetaKetIndex[k];
                size_t ketIdx = (ja - helper.ketAlphaStart) * (helper.ketBetaEnd - helper.ketBetaStart)
                                + jb - helper.ketBetaStart;
                ElemT eij = this->OneExcite(DetI, helper.SinglesBetaCrAnSM[k], helper.SinglesBetaCrAnSM[k + helper.size_single_beta]);
                e += eij * this->T[ketIdx];
            }
            for (size_t k = helper.DoublesFromBetaOffset[b]; k < helper.DoublesFromBetaOffset[b + 1]; k++) {
                size_t ja = ia;
                size_t jb = helper.DoublesFromBetaKetIndex[k];
                size_t ketIdx = (ja - helper.ketAlphaStart) * (helper.ketBetaEnd - helper.ketBetaStart)
                                + jb - helper.ketBetaStart;
                ElemT eij = this->TwoExcite(DetI,
                                    helper.DoublesBetaCrAnSM[k], helper.DoublesBetaCrAnSM[k + helper.size_double_beta],
                                    helper.DoublesBetaCrAnSM[k + 2 * helper.size_double_beta], helper.DoublesBetaCrAnSM[k + 3 * helper.size_double_beta]);
                e += eij * this->T[ketIdx];
            }
            this->Wb[braIdx] += e;
        }
    }
};

template <typename ElemT>
class MultTask2 : public MultKernelBase<ElemT>
{
protected:
    TaskHelpersThrust<ElemT> helper;
    size_t offset;
    bool use_pre_dets;
public:
    MultTask2(const TaskHelpersThrust<ElemT>& h,
                const thrust::device_vector<ElemT>& v_wb,
                const thrust::device_vector<ElemT>& v_t,
                const MultTPBThrust<ElemT>& data, size_t o,
                bool pre) : MultKernelBase<ElemT>(v_wb, v_t, data)
    {
        helper = h;
        offset = o;
        use_pre_dets = pre;
    }

    // kernel entry point
    __device__ __host__ void operator()(size_t i)
    {
        size_t braIdx = i + offset;
        size_t braBetaSize = helper.braBetaEnd - helper.braBetaStart;
        size_t a = braIdx / braBetaSize;
        size_t b = braIdx - a * braBetaSize;
        size_t* DetI;
        size_t ia = a + helper.braAlphaStart;
        size_t ib = b + helper.braBetaStart;
        ElemT e = 0.0;

        if ((braIdx % this->mpi_size_h) == this->mpi_rank_h ) {
            if (use_pre_dets)
                DetI = this->det_I + braIdx * this->D_size;
            else {
                DetI = this->det_I + i * this->D_size;
                this->DetFromAlphaBeta(DetI, this->adets + ia * this->D_half_size, this->bdets + ib * this->D_half_size);
            }
            for (size_t j = helper.SinglesFromAlphaOffset[a]; j < helper.SinglesFromAlphaOffset[a + 1]; j++) {
                size_t ja = helper.SinglesFromAlphaKetIndex[j];
                size_t jb = ib;
                size_t ketIdx = (ja - helper.ketAlphaStart) * (helper.ketBetaEnd - helper.ketBetaStart)
                                + jb - helper.ketBetaStart;
                ElemT eij = this->OneExcite(DetI, helper.SinglesAlphaCrAnSM[j], helper.SinglesAlphaCrAnSM[j + helper.size_single_alpha]);
                e += eij * this->T[ketIdx];
            }
            for (size_t j = helper.DoublesFromAlphaOffset[a]; j < helper.DoublesFromAlphaOffset[a + 1]; j++) {
                size_t ja = helper.DoublesFromAlphaKetIndex[j];
                size_t jb = ib;
                size_t ketIdx = (ja - helper.ketAlphaStart) * (helper.ketBetaEnd - helper.ketBetaStart)
                                + jb - helper.ketBetaStart;
                ElemT eij = this->TwoExcite(DetI,
                                    helper.DoublesAlphaCrAnSM[j], helper.DoublesAlphaCrAnSM[j + helper.size_double_alpha],
                                    helper.DoublesAlphaCrAnSM[j + 2 * helper.size_double_alpha], helper.DoublesAlphaCrAnSM[j + 3 * helper.size_double_alpha]);
                e += eij * this->T[ketIdx];
            }
            this->Wb[braIdx] += e;
        }
    }
};


// kernel for Wb initialization
template <typename ElemT>
class Wb_init_kernel {
protected:
    ElemT* Wb;
    ElemT* hii;
    ElemT* T;
public:
    Wb_init_kernel(thrust::device_vector<ElemT>& Wb_in, const thrust::device_vector<ElemT>& hii_in, const thrust::device_vector<ElemT>& T_in)
    {
        Wb = (ElemT*)thrust::raw_pointer_cast(Wb_in.data());
        hii = (ElemT*)thrust::raw_pointer_cast(hii_in.data());
        T = (ElemT*)thrust::raw_pointer_cast(T_in.data());
    }
    __host__ __device__ void operator()(size_t i)
    {
        Wb[i] += hii[i] * T[i];
    }
};


template <typename ElemT>
void MultTPBThrust<ElemT>::run(
            const thrust::device_vector<ElemT> &hii,
            const thrust::device_vector<ElemT> &Wk,
            thrust::device_vector<ElemT> &Wb)
{

#ifdef SBD_DEBUG_TUNING
    std::cout << " multiplication by Robert is called " << std::endl;
#endif

    int mpi_rank_h = 0;
    int mpi_size_h = 1;
    MPI_Comm_rank(this->h_comm_, &mpi_rank_h);
    MPI_Comm_size(this->h_comm_, &mpi_size_h);

    int mpi_size_b;
    MPI_Comm_size(this->b_comm_, &mpi_size_b);
    int mpi_rank_b;
    MPI_Comm_rank(this->b_comm_, &mpi_rank_b);
    int mpi_size_t;
    MPI_Comm_size(this->t_comm_, &mpi_size_t);
    int mpi_rank_t;
    MPI_Comm_rank(this->t_comm_, &mpi_rank_t);
    int mpi_size_a;
    MPI_Comm_size(this->a_comm_, &mpi_size_a);
    int mpi_rank_a;
    MPI_Comm_rank(this->a_comm_, &mpi_rank_a);

    size_t braAlphaSize = 0;
    size_t braBetaSize = 0;

    size_t adet_min = 0;
    size_t adet_max = adets.size();
    size_t bdet_min = 0;
    size_t bdet_max = bdets.size();
    get_mpi_range(adet_comm_size,0,adet_min,adet_max);
    get_mpi_range(bdet_comm_size,0,bdet_min,bdet_max);

    auto& T = slide_buf;
    int active_T = 0;
    int recv_T = 1;
    size_t task_sent = 0;
    // Pre-allocate both slide buffers to global max on first use so every subsequent
    // B.resize(recv_size) inside ExchangeAsync is a cudaMalloc no-op (capacity already
    // >= recv_size).  recv_size == Wk.size() for the uniform dense W case, but
    // MPI_Allreduce guards against any asymmetry.
    if (mpi_size_b > 1 && helper.size() != 0 && !slide_buf_ready) {
        size_t local_T_size = Wk.size();
        size_t global_max_T_size;
        MPI_Allreduce(&local_T_size, &global_max_T_size, 1, SBD_MPI_SIZE_T, MPI_MAX, this->b_comm_);
        T[0].resize(global_max_T_size);
        T[1].resize(global_max_T_size);
        slide_buf_ready = true;
    }

    auto time_copy_start = std::chrono::high_resolution_clock::now();
    if (helper.size() != 0) {
        if (mpi_size_b > 1) {
            Mpi2dSlide(Wk, T[active_T], adet_comm_size, bdet_comm_size,
                        -helper[0].adetShift, -helper[0].bdetShift, this->b_comm_);
        } else {
            T[active_T] = Wk;
        }
    }
    auto time_copy_end = std::chrono::high_resolution_clock::now();

    auto time_mult_start = std::chrono::high_resolution_clock::now();

    if (mpi_rank_t == 0) {
        auto ci = thrust::counting_iterator<size_t>(0);
        {
            SBD_NVTX_RANGE_COLOR("thrust::for_each_n", __LINE__);
            thrust::for_each_n(thrust::device, ci, T[active_T].size(), Wb_init_kernel(Wb, hii, T[active_T]));
        }
    }

    double time_slid = 0.0;
    for (size_t task = 0; task < helper.size(); task++) {
        SBD_NVTX_RANGE_COLOR("for (size_t task ...", __LINE__ + task);
#ifdef SBD_DEBUG_MULT
        auto time_task_start = std::chrono::high_resolution_clock::now();
        std::cout << " Start multiplication for task " << task << " at (h,b,t) = ("
                    << mpi_rank_h << "," << mpi_rank_b << "," << mpi_rank_t << "): task type = "
                    << helper[task].taskType << ", bra-adet range = ["
                    << helper[task].braAlphaStart << "," << helper[task].braAlphaEnd << "), bra-bdet range = ["
                    << helper[task].braBetaStart << "," << helper[task].braBetaEnd << "), ket-adet range = ["
                    << helper[task].ketAlphaStart << "," << helper[task].ketAlphaEnd << "), ket-bdet range = ["
                    << helper[task].ketBetaStart << "," << helper[task].ketBetaEnd << "), ket wf =";
        for (size_t i = 0; i < std::min(static_cast<size_t>(4), T[active_T].size()); i++) {
            std::cout << " " << T[active_T][i];
        }
        std::cout << std::endl;
#endif

        // synchronize 2d slide
        if (task_sent == task) {
            if (task_sent != 0) {
                auto time_slid_start = std::chrono::high_resolution_clock::now();
                if (slide_mpi2d.Sync(this->b_comm_)) {
                    int t = active_T;
                    active_T = recv_T;
                    recv_T = t;
                }
                auto time_slid_end = std::chrono::high_resolution_clock::now();
                auto time_slid_count = std::chrono::duration_cast<std::chrono::microseconds>(time_slid_end - time_slid_start).count();
                time_slid += 1.0e-6 * time_slid_count;
            }

            // exchange T asynchronously for later tasks
            for (size_t extask = task_sent; extask < helper.size() - 1; extask++) {
                if (helper[extask].taskType == 0) {
#ifdef SBD_DEBUG_MULT
                    size_t adet_rank = mpi_rank_b / bdet_comm_size;
                    size_t bdet_rank = mpi_rank_b % bdet_comm_size;
                    size_t adet_rank_task = (adet_rank + helper[extask].adetShift) % adet_comm_size;
                    size_t bdet_rank_task = (bdet_rank + helper[extask].bdetShift) % bdet_comm_size;
                    size_t adet_rank_next = (adet_rank + helper[extask + 1].adetShift) % adet_comm_size;
                    size_t bdet_rank_next = (bdet_rank + helper[extask + 1].bdetShift) % bdet_comm_size;
                    std::cout << " mult: task " << task << " at mpi process (h,b,t) = ("
                                << mpi_rank_h << "," << mpi_rank_b << "," << mpi_rank_t
                                << "): two-dimensional slide communication from ("
                                << adet_rank_task << "," << bdet_rank_task << ") to ("
                                << adet_rank_next << "," << bdet_rank_next << ")"
                                << std::endl;
#endif
                    int adetslide = helper[extask].adetShift - helper[extask + 1].adetShift;
                    int bdetslide = helper[extask].bdetShift - helper[extask + 1].bdetShift;
                    slide_mpi2d.ExchangeAsync(T[active_T], T[recv_T], adet_comm_size, bdet_comm_size, adetslide, bdetslide, this->b_comm_, extask);
                    task_sent = extask + 1;
                    break;
                }
            }
        }

        braAlphaSize = helper[task].braAlphaEnd - helper[task].braAlphaStart;
        braBetaSize = helper[task].braBetaEnd - helper[task].braBetaStart;

        size_t offset;
        size_t size;
        if (use_precalculated_dets && collapse_loop) {
            // precalculate DetI (if update needed)
            UpdateDet(task);

            if (helper[task].taskType == 2) {
                // SingleAlpha
                size = helper[task].size_single_alpha * braBetaSize;
#ifndef SBD_USE_RANK_DISTRIBUTION
                MultSingleAlpha single_kernel(helper[task], Wb, T[active_T], *this);
                single_kernel.set_mpi_size(mpi_rank_h, mpi_size_h);
#else // #ifndef SBD_USE_RANK_DISTRIBUTION
                size = (size + mpi_size_h - 1) / mpi_size_h;
#ifndef SBD_USE_VECTORIZATION
                MultUnified<ElemT, SB_MULT_ALPHA, SB_MULT_SINGLE>
                    single_kernel(helper[task], Wb, T[active_T], *this);
#else
                constexpr int VecLenS = 2;
                size = (size + VecLenS - 1) / VecLenS;
                MultUnified_Vec<ElemT, SB_MULT_ALPHA, SB_MULT_SINGLE, VecLenS>
                    single_kernel(helper[task], Wb, T[active_T], *this);
#endif
                single_kernel.set_mpi_size(mpi_rank_h, mpi_size_h);
#endif // #ifndef SBD_USE_RANK_DISTRIBUTION
                {
                    SBD_NVTX_RANGE_COLOR("mult_kernel", __LINE__);
                    launch_tpb_for_each_n(size, single_kernel,
                        (size_t)mpi_rank_h, (size_t)mpi_size_h, size);
                }

                // DoubleAlpha
                size = helper[task].size_double_alpha * braBetaSize;
#ifndef SBD_USE_RANK_DISTRIBUTION
                MultDoubleAlpha double_kernel(helper[task], Wb, T[active_T], *this);
                double_kernel.set_mpi_size(mpi_rank_h, mpi_size_h);
#else // #ifndef SBD_USE_RANK_DISTRIBUTION
                size = (size + mpi_size_h - 1) / mpi_size_h;
#ifndef SBD_USE_VECTORIZATION
                MultUnified<ElemT, SB_MULT_ALPHA, SB_MULT_DOUBLE>
                    double_kernel(helper[task], Wb, T[active_T], *this);
#else
                constexpr int VecLenD = 2;
                size = (size + VecLenD - 1) / VecLenD;
                MultUnified_Vec<ElemT, SB_MULT_ALPHA, SB_MULT_DOUBLE, VecLenD>
                    double_kernel(helper[task], Wb, T[active_T], *this);
#endif
                double_kernel.set_mpi_size(mpi_rank_h, mpi_size_h);
#endif // #ifndef SBD_USE_RANK_DISTRIBUTION
                {
                    SBD_NVTX_RANGE_COLOR("mult_kernel", __LINE__);
                    launch_tpb_for_each_n(size, double_kernel,
                        (size_t)mpi_rank_h, (size_t)mpi_size_h, size);
                }
            } else if(helper[task].taskType == 1) {
                // SingleBeta
                size = helper[task].size_single_beta * braAlphaSize;
#ifndef SBD_USE_RANK_DISTRIBUTION
                MultSingleBeta single_kernel(helper[task], Wb, T[active_T], *this);
                single_kernel.set_mpi_size(mpi_rank_h, mpi_size_h);
#else // #ifndef SBD_USE_RANK_DISTRIBUTION
                size = (size + mpi_size_h - 1) / mpi_size_h;
#ifndef SBD_USE_VECTORIZATION
                MultUnified<ElemT, SB_MULT_BETA, SB_MULT_SINGLE>
                    single_kernel(helper[task], Wb, T[active_T], *this);
#else
                constexpr int VecLenS = 2;
                size = (size + VecLenS - 1) / VecLenS;
                MultUnified_Vec<ElemT, SB_MULT_BETA, SB_MULT_SINGLE, VecLenS>
                    single_kernel(helper[task], Wb, T[active_T], *this);
#endif
                single_kernel.set_mpi_size(mpi_rank_h, mpi_size_h);
#endif // #ifndef SBD_USE_RANK_DISTRIBUTION
                {
                    SBD_NVTX_RANGE_COLOR("mult_kernel", __LINE__);
                    launch_tpb_for_each_n(size, single_kernel,
                        (size_t)mpi_rank_h, (size_t)mpi_size_h, size);
                }

                // DoubleBeta
                size = helper[task].size_double_beta * braAlphaSize;
#ifndef SBD_USE_RANK_DISTRIBUTION
                MultDoubleBeta double_kernel(helper[task], Wb, T[active_T], *this);
                double_kernel.set_mpi_size(mpi_rank_h, mpi_size_h);
#else // #ifndef SBD_USE_RANK_DISTRIBUTION
                size = (size + mpi_size_h - 1) / mpi_size_h;
#ifndef SBD_USE_VECTORIZATION
                MultUnified<ElemT, SB_MULT_BETA, SB_MULT_DOUBLE>
                    double_kernel(helper[task], Wb, T[active_T], *this);
#else
                constexpr int VecLenD = 2;
                size = (size + VecLenD - 1) / VecLenD;
                MultUnified_Vec<ElemT, SB_MULT_BETA, SB_MULT_DOUBLE, VecLenD>
                    double_kernel(helper[task], Wb, T[active_T], *this);
#endif
                double_kernel.set_mpi_size(mpi_rank_h, mpi_size_h);
#endif // #ifndef SBD_USE_RANK_DISTRIBUTION
                {
                    SBD_NVTX_RANGE_COLOR("mult_kernel", __LINE__);
                    launch_tpb_for_each_n(size, double_kernel,
                        (size_t)mpi_rank_h, (size_t)mpi_size_h, size);
                }
            } else {
                //
                size = helper[task].size_single_alpha * helper[task].size_single_beta;
#ifndef SBD_USE_RANK_DISTRIBUTION
                MultAlphaBeta kernel(helper[task], Wb, T[active_T], *this);
                kernel.set_mpi_size(mpi_rank_h, mpi_size_h);
#else // #ifndef SBD_USE_RANK_DISTRIBUTION
                size = (size + mpi_size_h - 1) / mpi_size_h;
#ifndef SBD_USE_VECTORIZATION
                MultAlphaBeta kernel(helper[task], Wb, T[active_T], *this);
#else
                constexpr int VecLen = 2;
                size = (size + VecLen - 1) / VecLen;
                MultAlphaBeta_Vec<ElemT, VecLen> kernel(helper[task], Wb, T[active_T], *this);
#endif
                kernel.set_mpi_size(mpi_rank_h, mpi_size_h);
#endif // #ifndef SBD_USE_RANK_DISTRIBUTION
                {
                    SBD_NVTX_RANGE_COLOR("mult_kernel", __LINE__);
                    launch_tpb_for_each_n(size, kernel,
                        (size_t)mpi_rank_h, (size_t)mpi_size_h, size);
                }
            }
        } else {
            size = braAlphaSize * braBetaSize;
            if (use_precalculated_dets) {
                num_max_threads = size;
                // precalculate DetI (if update needed)
                UpdateDet(task);
            }

            if (helper[task].taskType == 2) {
                offset = 0;
                while (offset < size) {
                    size_t num_threads = num_max_threads;
                    if (offset + num_threads > size) {
                        num_threads = size - offset;
                    }
                    MultTask2 kernel(helper[task], Wb, T[active_T], *this, offset, use_precalculated_dets);
                    kernel.set_mpi_size(mpi_rank_h, mpi_size_h);

                    auto ci = thrust::counting_iterator<size_t>(0);
                    {
                        SBD_NVTX_RANGE_COLOR("thrust::for_each_n", __LINE__);
                        thrust::for_each_n(thrust::device, ci, num_threads, kernel);
                    }
                    offset += num_threads;
                }
            } else if(helper[task].taskType == 1) {
                offset = 0;
                while (offset < size) {
                    size_t num_threads = num_max_threads;
                    if (offset + num_threads > size) {
                        num_threads = size - offset;
                    }

                    MultTask1 kernel(helper[task], Wb, T[active_T], *this, offset, use_precalculated_dets);
                    kernel.set_mpi_size(mpi_rank_h, mpi_size_h);

                    auto ci = thrust::counting_iterator<size_t>(0);
                    {
                        SBD_NVTX_RANGE_COLOR("thrust::for_each_n", __LINE__);
                        thrust::for_each_n(thrust::device, ci, num_threads, kernel);
                    }
                    offset += num_threads;
                }
            } else {
                offset = 0;
                while (offset < size) {
                    size_t num_threads = num_max_threads;
                    if (offset + num_threads > size) {
                        num_threads = size - offset;
                    }

                    MultTask0 kernel(helper[task], Wb, T[active_T], *this, offset, use_precalculated_dets);
                    kernel.set_mpi_size(mpi_rank_h, mpi_size_h);

                    auto ci = thrust::counting_iterator<size_t>(0);
                    {
                        SBD_NVTX_RANGE_COLOR("thrust::for_each_n", __LINE__);
                        thrust::for_each_n(thrust::device, ci, num_threads, kernel);
                    }
                    offset += num_threads;
                }
            }
        }

#ifdef SBD_DEBUG_MULT
        auto time_task_end = std::chrono::high_resolution_clock::now();
        auto time_task_count = std::chrono::duration_cast<std::chrono::microseconds>(time_task_end - time_task_start).count();
        std::cout << "     time for task " << task << " [" << helper[task].taskType << "] : " << 1.0e-6 * time_task_count << std::endl;
#endif
    } // end for(size_t task=0; task < helper.size(); task++)

    auto time_mult_end = std::chrono::high_resolution_clock::now();

    auto time_comm_start = std::chrono::high_resolution_clock::now();
#ifdef SBD_USE_NCCL
    if (mpi_size_a > 1) {
        nccl_allreduce(Wb, ncclSum, this->a_nccl_comm_);
    }
#else
    if (mpi_size_t > 1) {
        MpiAllreduce(Wb, MPI_SUM, this->t_comm_);
    }
    if (mpi_size_h > 1) {
        MpiAllreduce(Wb, MPI_SUM, this->h_comm_);
    }
#endif
    auto time_comm_end = std::chrono::high_resolution_clock::now();

#ifdef SBD_DEBUG_MULT
    auto time_copy_count = std::chrono::duration_cast<std::chrono::microseconds>(time_copy_end - time_copy_start).count();
    auto time_mult_count = std::chrono::duration_cast<std::chrono::microseconds>(time_mult_end - time_mult_start).count();
    auto time_comm_count = std::chrono::duration_cast<std::chrono::microseconds>(time_comm_end - time_comm_start).count();

    double time_copy = 1.0e-6 * time_copy_count;
    double time_mult = 1.0e-6 * time_mult_count;
    double time_comm = 1.0e-6 * time_comm_count;
    std::cout << " mult: time for first copy     = " << time_copy << std::endl;
    std::cout << " mult: time for multiplication = " << time_mult << std::endl;
    std::cout << " mult: time for 2d slide comm  = " << time_slid << std::endl;
    std::cout << " mult: time for allreduce comm = " << time_comm << std::endl;
#endif

} // end function



template <typename ElemT>
class MakeQChamDiagTermKernel : public MultKernelBase<ElemT>
{
protected:
    TaskHelpersThrust<ElemT> helper;
    ElemT* hii;
    size_t offset;
    bool use_pre_dets;
public:
    MakeQChamDiagTermKernel(thrust::device_vector<ElemT>& hii_in, const TaskHelpersThrust<ElemT>& h, const MultTPBThrust<ElemT>& data, size_t o, bool pre)
                        : MultKernelBase<ElemT>(data)
    {
        helper = h;
        hii = (ElemT*)thrust::raw_pointer_cast(hii_in.data());
        offset = o;
        use_pre_dets = pre;
    }

    // kernel entry point
    __device__ __host__ void operator()(size_t i)
    {
        size_t braIdx = i + offset;
        if (braIdx % this->mpi_size_h == this->mpi_rank_h) {
            size_t* Det = this->det_I + i * this->D_size;
            if (!use_pre_dets) {
                size_t braBetaSize = helper.braBetaEnd - helper.braBetaStart;
                size_t a = braIdx / braBetaSize;
                size_t b = braIdx - a * braBetaSize;
                size_t ia = a + helper.braAlphaStart;
                size_t ib = b + helper.braBetaStart;
                this->DetFromAlphaBeta(Det, this->adets + ia * this->D_half_size, this->bdets + ib * this->D_half_size);
            }
            hii[braIdx] = this->ZeroExcite(Det);
        }
    }
};


template <typename ElemT>
void MultTPBThrust<ElemT>::makeQChamDiagTerms(thrust::device_vector<ElemT> &hii)
{
    int mpi_rank_h = 0;
    int mpi_size_h = 1;
    MPI_Comm_rank(this->h_comm_, &mpi_rank_h);
    MPI_Comm_size(this->h_comm_, &mpi_size_h);

    size_t braAlphaSize = 0;
    size_t braBetaSize = 0;
    if( helper.size() != 0 ) {
        braAlphaSize = helper[0].braAlphaEnd - helper[0].braAlphaStart;
        braBetaSize = helper[0].braBetaEnd - helper[0].braBetaStart;
    }
    size_t braSize = braAlphaSize * braBetaSize;

    if (use_precalculated_dets)
        UpdateDet(0);

    hii.resize(braSize, ElemT(0.0));

    if (use_precalculated_dets) {
        MakeQChamDiagTermKernel kernel(hii, helper[0], *this, 0, true);
        kernel.set_mpi_size(mpi_rank_h, mpi_size_h);
        auto ci = thrust::counting_iterator<size_t>(0);
        thrust::for_each_n(thrust::device, ci, braSize, kernel);
    } else {
        size_t offset = 0;
        while (offset < braSize) {
            size_t num_threads = num_max_threads;
            if (offset + num_threads > braSize) {
                num_threads = braSize - offset;
            }

            MakeQChamDiagTermKernel kernel(hii, helper[0], *this, offset, use_precalculated_dets);
            kernel.set_mpi_size(mpi_rank_h, mpi_size_h);
            auto ci = thrust::counting_iterator<size_t>(0);
            thrust::for_each_n(thrust::device, ci, num_threads, kernel);
            offset += num_threads;
        }
    }
}

// =======================================================
// classes for pre-calculated Hamiltonian
// =======================================================
template <typename ElemT>
class MultTPBThrustPreHamiltonian : public MultTPBThrust<ElemT> {
protected:
    std::vector<thrust::device_vector<ElemT>> hij_storage;
    std::vector<thrust::device_vector<size_t>> hij_offset;
    size_t num_gpu_threads;
    size_t num_gpu_blocks;
    std::vector<size_t> num_mult_threads;
public:
    MultTPBThrustPreHamiltonian() {}

    virtual void Init(
        const det_vector<size_t, det_kind::half> &adets_in,
        const det_vector<size_t, det_kind::half> &bdets_in,
        const uint32_t bit_length_in,
        const size_t norbs_in,
        const size_t adet_comm_size_in,
        const size_t bdet_comm_size_in,
        const std::vector<TaskHelpers> &helper_in,
        const ElemT &I0_in,
        const oneInt<ElemT> &I1_in,
        const twoInt<ElemT> &I2_in,
        MPI_Comm h_comm_in,
        MPI_Comm b_comm_in,
        MPI_Comm t_comm_in,
#ifdef SBD_USE_NCCL
        MPI_Comm a_comm_in,
        ncclComm_t h_nccl_comm,
        ncclComm_t b_nccl_comm,
        ncclComm_t t_nccl_comm,
        ncclComm_t a_nccl_comm
#else
        MPI_Comm a_comm_in
#endif
    );
    // Release the data that is only needed while the Hamiltonian is being
    // pre-calculated. Only valid once Init() and makeQChamDiagTerms() are done,
    // and it makes the inherited correlation() unusable (it re-derives the
    // determinants from adets/bdets and needs the integral tables).
    void free_unused_storage(void)
    {
        this->adets.clear();
        this->adets.shrink_to_fit();
        this->bdets.clear();
        this->bdets.shrink_to_fit();
        this->dets.clear();
        this->dets.shrink_to_fit();
    }

    void precalculateHamiltonian(size_t task);

    void run(const thrust::device_vector<ElemT> &hii,
                    const thrust::device_vector<ElemT> &Wk,
                    thrust::device_vector<ElemT> &Wb) override;

    void makeQChamDiagTerms(thrust::device_vector<ElemT> &hii);
};

// contructor for Mult data for pre-calculated Hamiltonian (method = 0, 2)
template <typename ElemT>
void MultTPBThrustPreHamiltonian<ElemT>::Init(
    const det_vector<size_t, det_kind::half> &adets_in,
    const det_vector<size_t, det_kind::half> &bdets_in,
    const uint32_t bit_length_in,
    const size_t norbs_in,
    const size_t adet_comm_size_in,
    const size_t bdet_comm_size_in,
    const std::vector<TaskHelpers> &helper_in,
    const ElemT &I0_in,
    const oneInt<ElemT> &I1_in,
    const twoInt<ElemT> &I2_in,
    MPI_Comm h_comm_in,
    MPI_Comm b_comm_in,
    MPI_Comm t_comm_in,
#ifdef SBD_USE_NCCL
    MPI_Comm a_comm_in,
    ncclComm_t h_nccl_comm,
    ncclComm_t b_nccl_comm,
    ncclComm_t t_nccl_comm,
    ncclComm_t a_nccl_comm
#else
    MPI_Comm a_comm_in
#endif
    )
{
    SBD_NVTX_RANGE_COLOR("Init", __LINE__);

#ifdef SBD_USE_RANK_DISTRIBUTION
#ifdef SBD_USE_BLOCK_RANK_DISTRIBUTION
    printf("[%s,%d] Block rank distribution enabled\n", __FILE__, __LINE__);
#else
    printf("[%s,%d] Cyclic (strided) rank distribution enabled\n", __FILE__, __LINE__);
#endif
#ifdef SBD_USE_VECTORIZATION
    printf("[%s,%d] Vectorization enabled\n", __FILE__, __LINE__);
#endif
#endif

#ifdef SBD_USE_32BIT_PARITY
    printf("[%s,%d] 32-bit version of parity used (bit_length = %u)\n",
           __FILE__, __LINE__, bit_length_in);
    if (bit_length_in > 32) {
        fprintf(stderr, "[ERROR] bit_length is too large for 32-bit version\n");
        exit(-1);
    }
#endif

    this->bit_length_ = bit_length_in;
    this->norbs_ = norbs_in;
    this->D_size_ = (2 * norbs_in + bit_length_in - 1) / bit_length_in;
    this->D_half_size_ = (norbs_in + bit_length_in - 1) / bit_length_in;

    this->h_comm_ = h_comm_in;
    this->b_comm_ = b_comm_in;
    this->t_comm_ = t_comm_in;
    this->a_comm_ = a_comm_in;
#ifdef SBD_USE_NCCL
    this->h_nccl_comm_ = h_nccl_comm;
    this->b_nccl_comm_ = b_nccl_comm;
    this->t_nccl_comm_ = t_nccl_comm;
    this->a_nccl_comm_ = a_nccl_comm;
#endif

    this->adet_comm_size = adet_comm_size_in;
    this->bdet_comm_size = bdet_comm_size_in;

    this->I0 = I0_in;
    // copyin I1
    this->I1_store.resize(I1_in.store.size());
    thrust::copy_n(I1_in.store.begin(), I1_in.store.size(), this->I1_store.begin());
    this->I1 = oneInt_Thrust<ElemT>(this->I1_store, I1_in.norbs);

    // copyin I2
    this->I2_store.resize(I2_in.store.size());
    thrust::copy_n(I2_in.store.begin(), I2_in.store.size(), this->I2_store.begin());
    this->I2_dm.resize(I2_in.DirectMat.size());
    thrust::copy_n(I2_in.DirectMat.begin(), I2_in.DirectMat.size(), this->I2_dm.begin());
    this->I2_em.resize(I2_in.ExchangeMat.size());
    thrust::copy_n(I2_in.ExchangeMat.begin(), I2_in.ExchangeMat.size(), this->I2_em.begin());
    this->I2 = twoInt_Thrust<ElemT>(this->I2_store, I2_in.norbs, this->I2_dm, this->I2_em, I2_in.zero, I2_in.maxEntry);

    this->adets_size = 0;
    this->bdets_size = 0;
    this->bra_adets_begin = 0;
    this->bra_adets_end = 0;
    this->bra_bdets_begin = 0;
    this->bra_bdets_end = 0;
    this->ket_adets_begin = 0;
    this->ket_adets_end = 0;
    this->ket_bdets_begin = 0;
    this->ket_bdets_end = 0;

    // copyin adets, bdets: det_vector is flat-packed, one H2D per array.
    this->adets.resize(this->D_half_size_ * adets_in.size());
    thrust::copy_n(adets_in.cflat().data(), this->adets.size(), this->adets.begin());
    this->bdets.resize(this->D_half_size_ * bdets_in.size());
    thrust::copy_n(bdets_in.cflat().data(), this->bdets.size(), this->bdets.begin());

    this->helper.clear();
    this->helper_storage.resize(helper_in.size());

    // we do not use CrAn after pre-calculation
    //this->CrAn_storage.resize(helper_in.size());

    // initialize hij storage
    hij_storage.resize(helper_in.size());
    hij_offset.resize(helper_in.size());

    num_mult_threads.resize(helper_in.size());

    // allocate determinants buffer
    size_t size = 0;
    for (size_t task = 0; task < helper_in.size(); task++) {
        size_t braAlphaSize = helper_in[task].braAlphaEnd - helper_in[task].braAlphaStart;
        size_t braBetaSize = helper_in[task].braBetaEnd - helper_in[task].braBetaStart;
        this->adets_size = std::max(this->adets_size, braAlphaSize);
        this->bdets_size = std::max(this->bdets_size, braBetaSize);
        size = std::max(size, braAlphaSize * braBetaSize);
    }

    size_t free_mem, total_mem;
    cudaMemGetInfo(&free_mem, &total_mem);

    num_gpu_blocks = std::max((size + 3) / 4, (size_t)1);

    this->dets_size = 0;
    this->num_max_threads = 0;

    this->use_precalculated_dets = false;
    this->collapse_loop = false;
    this->max_memory_gb_for_determinants = 0;

    for (size_t task = 0; task < helper_in.size(); task++) {
        thrust::device_vector<int> cran_tmp;
        this->helper.push_back(TaskHelpersThrust<ElemT>(this->helper_storage[task], cran_tmp, helper_in[task], true));

        precalculateHamiltonian(task);
    }
}

template <typename ElemT>
class CountHamiltonianKernel : public MultKernelBase<ElemT>
{
protected:
    TaskHelpersThrust<ElemT> helper;
public:
    CountHamiltonianKernel(const TaskHelpersThrust<ElemT>& h,
                const MultTPBThrustPreHamiltonian<ElemT>& data) : MultKernelBase<ElemT>(data)
    {
        helper = h;
    }

    __device__ __host__ void count_hamiltonian(size_t i)
    {
        size_t braIdx = i;
        size_t braBetaSize = helper.braBetaEnd - helper.braBetaStart;
        size_t a = braIdx / braBetaSize;
        size_t b = braIdx - a * braBetaSize;

        size_t count = 0;

        if ((braIdx % this->mpi_size_h) == this->mpi_rank_h) {
            if (helper.taskType == 2) {
                count += helper.SinglesFromAlphaOffset[a + 1] - helper.SinglesFromAlphaOffset[a];
                count += helper.DoublesFromAlphaOffset[a + 1] - helper.DoublesFromAlphaOffset[a];
            } else if (helper.taskType == 1) {
                count += helper.SinglesFromBetaOffset[b + 1] - helper.SinglesFromBetaOffset[b];
                count += helper.DoublesFromBetaOffset[b + 1] - helper.DoublesFromBetaOffset[b];
            } else {
                count += (helper.SinglesFromAlphaOffset[a + 1] - helper.SinglesFromAlphaOffset[a]) *
                         (helper.SinglesFromBetaOffset[b + 1] - helper.SinglesFromBetaOffset[b]);
            }
        }
        helper.Hij_offset[i + 1] = count;
        if (i == 0)
            helper.Hij_offset[0] = 0;
    }

    // kernel entry point
    __device__ __host__ void operator()(size_t i)
    {
        count_hamiltonian(i);
    }
};

template <typename ElemT>
class MakeHamiltonianKernel : public MultKernelBase<ElemT>
{
protected:
    TaskHelpersThrust<ElemT> helper;
public:
    MakeHamiltonianKernel(const TaskHelpersThrust<ElemT>& h,
                const MultTPBThrustPreHamiltonian<ElemT>& data) : MultKernelBase<ElemT>(data)
    {
        helper = h;
    }

    __device__ __host__ size_t size(void)
    {
        size_t braAlphaSize = helper.braAlphaEnd - helper.braAlphaStart;
        size_t braBetaSize = helper.braBetaEnd - helper.braBetaStart;
        size_t size = braAlphaSize * braBetaSize;
        return size;
    }

    __device__ void make_hamiltonian(size_t* DetI, size_t i)
    {
        size_t braIdx = i;
        size_t braBetaSize = helper.braBetaEnd - helper.braBetaStart;
        size_t a = braIdx / braBetaSize;
        size_t b = braIdx - a * braBetaSize;
        size_t ia = a + helper.braAlphaStart;
        size_t ib = b + helper.braBetaStart;
        int tid = threadIdx.x;
        int nid = blockDim.x;

        if ((braIdx % this->mpi_size_h) != this->mpi_rank_h) return;

        __syncthreads();
        if (tid == 0)
            this->DetFromAlphaBeta(DetI, this->adets + ia * this->D_half_size, this->bdets + ib * this->D_half_size);
        __syncthreads();

        size_t pos = helper.Hij_offset[i];

        if (helper.taskType == 2) {
            size_t idx_offset = tid;
            size_t j;
            pos -= helper.SinglesFromAlphaOffset[a];
            for (j = helper.SinglesFromAlphaOffset[a] + idx_offset; j < helper.SinglesFromAlphaOffset[a + 1]; j += nid) {
                helper.Hij[pos + j] = this->OneExcite(DetI, helper.SinglesAlphaCrAnSM[j], helper.SinglesAlphaCrAnSM[j + helper.size_single_alpha]);
            }
            idx_offset = j - helper.SinglesFromAlphaOffset[a + 1];
            pos += helper.SinglesFromAlphaOffset[a + 1] - helper.DoublesFromAlphaOffset[a];
            for (j = helper.DoublesFromAlphaOffset[a] + idx_offset; j < helper.DoublesFromAlphaOffset[a + 1]; j += nid) {
                helper.Hij[pos + j] = this->TwoExcite(DetI,
                                    helper.DoublesAlphaCrAnSM[j], helper.DoublesAlphaCrAnSM[j + helper.size_double_alpha],
                                    helper.DoublesAlphaCrAnSM[j + 2 * helper.size_double_alpha], helper.DoublesAlphaCrAnSM[j + 3 * helper.size_double_alpha]);
            }
        } else if (helper.taskType == 1) {
            size_t idx_offset = tid;
            size_t k;
            pos -= helper.SinglesFromBetaOffset[b];
            for (k = helper.SinglesFromBetaOffset[b] + idx_offset; k < helper.SinglesFromBetaOffset[b + 1]; k += nid) {
                helper.Hij[pos + k] = this->OneExcite(DetI, helper.SinglesBetaCrAnSM[k], helper.SinglesBetaCrAnSM[k + helper.size_single_beta]);
            }
            idx_offset = k - helper.SinglesFromBetaOffset[b + 1];
            pos += helper.SinglesFromBetaOffset[b + 1] - helper.DoublesFromBetaOffset[b];
            for (k = helper.DoublesFromBetaOffset[b] + idx_offset; k < helper.DoublesFromBetaOffset[b + 1]; k += nid) {
                helper.Hij[pos + k] = this->TwoExcite(DetI,
                                    helper.DoublesBetaCrAnSM[k], helper.DoublesBetaCrAnSM[k + helper.size_double_beta],
                                    helper.DoublesBetaCrAnSM[k + 2 * helper.size_double_beta], helper.DoublesBetaCrAnSM[k + 3 * helper.size_double_beta]);
            }
        } else {
            size_t idx_offset = tid;
            for (size_t j = helper.SinglesFromAlphaOffset[a]; j < helper.SinglesFromAlphaOffset[a + 1]; j++) {
                size_t k;
                pos -= helper.SinglesFromBetaOffset[b];
                for (k = helper.SinglesFromBetaOffset[b] + idx_offset; k < helper.SinglesFromBetaOffset[b + 1]; k += nid) {
                    helper.Hij[pos + k] = this->TwoExcite(DetI,
                                        helper.SinglesAlphaCrAnSM[j], helper.SinglesBetaCrAnSM[k],
                                        helper.SinglesAlphaCrAnSM[j + helper.size_single_alpha], helper.SinglesBetaCrAnSM[k + helper.size_single_beta]);
                }
                idx_offset = k - helper.SinglesFromBetaOffset[b + 1];
                pos += helper.SinglesFromBetaOffset[b + 1];
            }
        }
    }
};


template <typename ElemT>
__global__ void make_hamiltonian_kernel(MakeHamiltonianKernel<ElemT> mk)
{
    extern __shared__ size_t det[];

    size_t tid = blockIdx.x;
    size_t nid = gridDim.x;
    size_t size = mk.size();

    for (size_t i = tid; i < size; i += nid) {
        mk.make_hamiltonian(det, i);
    }
}


template <typename ElemT>
void MultTPBThrustPreHamiltonian<ElemT>::precalculateHamiltonian(size_t task)
{
    int mpi_rank_h = 0;
    int mpi_size_h = 1;
    MPI_Comm_rank(this->h_comm_, &mpi_rank_h);
    MPI_Comm_size(this->h_comm_, &mpi_size_h);

    size_t braAlphaSize = 0;
    size_t braBetaSize = 0;

    braAlphaSize = this->helper[task].braAlphaEnd - this->helper[task].braAlphaStart;
    braBetaSize = this->helper[task].braBetaEnd - this->helper[task].braBetaStart;
    size_t size = braAlphaSize * braBetaSize;

    num_mult_threads[task] = 32;
    if (size == 0) {
        return;
    }

    hij_offset[task].resize(size + 1);
    this->helper[task].Hij_offset = (size_t*)thrust::raw_pointer_cast(hij_offset[task].data());

    CountHamiltonianKernel count_kernel(this->helper[task], *this);
    count_kernel.set_mpi_size(mpi_rank_h, mpi_size_h);
    {
        auto ci = thrust::counting_iterator<size_t>(0);
        SBD_NVTX_RANGE_COLOR("thrust::for_each_n", __LINE__);
        thrust::for_each_n(thrust::device, ci, size, count_kernel);
    }
    // convert count to offset
    thrust::inclusive_scan(thrust::device, hij_offset[task].begin(), hij_offset[task].end(), hij_offset[task].begin());
    std::vector<size_t> offset(1);
    thrust::copy_n(hij_offset[task].end() - 1, 1, offset.begin());

    size_t max_threads = offset[0] / size;
    if (max_threads > 1024)
        max_threads = 1024;
    while(num_mult_threads[task] * 2 <= max_threads) {
        num_mult_threads[task] *= 2;
    }

    hij_storage[task].resize(offset[0]);
    this->helper[task].Hij = (ElemT*)thrust::raw_pointer_cast(hij_storage[task].data());

    MakeHamiltonianKernel make_kernel(this->helper[task], *this);
    make_kernel.set_mpi_size(mpi_rank_h, mpi_size_h);
    make_hamiltonian_kernel<<<num_gpu_blocks, num_mult_threads[task], this->D_size_ * sizeof(size_t)>>>(make_kernel);
    SBD_CHECK_CUDA(cudaDeviceSynchronize());
} // end function


template <typename ElemT>
class MultPreCalculatedHamiltonianKernel : public MultKernelBase<ElemT>
{
protected:
    TaskHelpersThrust<ElemT> helper;
public:
    MultPreCalculatedHamiltonianKernel(const TaskHelpersThrust<ElemT>& h,
                const thrust::device_vector<ElemT>& v_wb,
                const thrust::device_vector<ElemT>& v_t,
                const MultTPBThrustPreHamiltonian<ElemT>& data) : MultKernelBase<ElemT>(v_wb, v_t, data)
    {
        helper = h;
    }

    __device__ __host__ size_t size(void)
    {
        size_t braAlphaSize = helper.braAlphaEnd - helper.braAlphaStart;
        size_t braBetaSize = helper.braBetaEnd - helper.braBetaStart;
        size_t size = braAlphaSize * braBetaSize;
        return size;
    }

    __device__ void mult(size_t i)
    {
        size_t braIdx = i;
        size_t braBetaSize = helper.braBetaEnd - helper.braBetaStart;
        size_t a = braIdx / braBetaSize;
        size_t b = braIdx - a * braBetaSize;
        size_t ia = a + helper.braAlphaStart;
        size_t ib = b + helper.braBetaStart;
        int tid = threadIdx.x;
        int nid = blockDim.x;

        if ((braIdx % this->mpi_size_h) != this->mpi_rank_h) return;

        size_t pos = helper.Hij_offset[i];
        ElemT e = 0.0;

        if (helper.taskType == 2) {
            size_t idx_offset = tid;
            size_t j;
            pos -= helper.SinglesFromAlphaOffset[a];
            for (j = helper.SinglesFromAlphaOffset[a] + idx_offset; j < helper.SinglesFromAlphaOffset[a + 1]; j += nid) {
                size_t ja = helper.SinglesFromAlphaKetIndex[j];
                size_t jb = ib;
                size_t ketIdx = (ja - helper.ketAlphaStart) * (helper.ketBetaEnd - helper.ketBetaStart)
                                + jb - helper.ketBetaStart;
                e += helper.Hij[pos + j] * this->T[ketIdx];
            }
            idx_offset = j - helper.SinglesFromAlphaOffset[a + 1];
            pos += helper.SinglesFromAlphaOffset[a + 1] - helper.DoublesFromAlphaOffset[a];
            for (j = helper.DoublesFromAlphaOffset[a] + idx_offset; j < helper.DoublesFromAlphaOffset[a + 1]; j += nid) {
                size_t ja = helper.DoublesFromAlphaKetIndex[j];
                size_t jb = ib;
                size_t ketIdx = (ja - helper.ketAlphaStart) * (helper.ketBetaEnd - helper.ketBetaStart)
                                + jb - helper.ketBetaStart;
                e += helper.Hij[pos + j] * this->T[ketIdx];
            }
        } else if (helper.taskType == 1) {
            size_t idx_offset = tid;
            size_t k;
            pos -= helper.SinglesFromBetaOffset[b];
            for (k = helper.SinglesFromBetaOffset[b] + idx_offset; k < helper.SinglesFromBetaOffset[b + 1]; k += nid) {
                size_t ja = ia;
                size_t jb = helper.SinglesFromBetaKetIndex[k];
                size_t ketIdx = (ja - helper.ketAlphaStart) * (helper.ketBetaEnd - helper.ketBetaStart)
                                + jb - helper.ketBetaStart;
                e += helper.Hij[pos + k] * this->T[ketIdx];
            }
            idx_offset = k - helper.SinglesFromBetaOffset[b + 1];
            pos += helper.SinglesFromBetaOffset[b + 1] - helper.DoublesFromBetaOffset[b];
            for (k = helper.DoublesFromBetaOffset[b] + idx_offset; k < helper.DoublesFromBetaOffset[b + 1]; k += nid) {
                size_t ja = ia;
                size_t jb = helper.DoublesFromBetaKetIndex[k];
                size_t ketIdx = (ja - helper.ketAlphaStart) * (helper.ketBetaEnd - helper.ketBetaStart)
                                + jb - helper.ketBetaStart;
                e += helper.Hij[pos + k] * this->T[ketIdx];
            }
        } else {
            size_t idx_offset = tid;
            for (size_t j = helper.SinglesFromAlphaOffset[a]; j < helper.SinglesFromAlphaOffset[a + 1]; j++) {
                size_t ja = helper.SinglesFromAlphaKetIndex[j];
                size_t k;
                pos -= helper.SinglesFromBetaOffset[b];
                for (k = helper.SinglesFromBetaOffset[b] + idx_offset; k < helper.SinglesFromBetaOffset[b + 1]; k += nid) {
                    size_t jb = helper.SinglesFromBetaKetIndex[k];
                    size_t ketIdx = (ja - helper.ketAlphaStart) * (helper.ketBetaEnd - helper.ketBetaStart)
                                    + jb - helper.ketBetaStart;
                    e += helper.Hij[pos + k] * this->T[ketIdx];
                }
                idx_offset = k - helper.SinglesFromBetaOffset[b + 1];
                pos += helper.SinglesFromBetaOffset[b + 1];
            }
        }
        e = reduce_sum_threads_in_block(e);
        if (tid == 0)
            this->Wb[braIdx] += e;
    }
};


template <typename ElemT>
__global__ void mult_precalculated_hamiltonian_kernel(MultPreCalculatedHamiltonianKernel<ElemT> mk)
{
    size_t tid = blockIdx.x;
    size_t nid = gridDim.x;
    size_t size = mk.size();

    for (size_t i = tid; i < size; i += nid) {
        mk.mult(i);
        __syncthreads();
    }
}

template <typename ElemT>
void MultTPBThrustPreHamiltonian<ElemT>::run(
            const thrust::device_vector<ElemT> &hii,
            const thrust::device_vector<ElemT> &Wk,
            thrust::device_vector<ElemT> &Wb)
{

#ifdef SBD_DEBUG_TUNING
    std::cout << " multiplication by Robert is called " << std::endl;
#endif

    int mpi_rank_h = 0;
    int mpi_size_h = 1;
    MPI_Comm_rank(this->h_comm_, &mpi_rank_h);
    MPI_Comm_size(this->h_comm_, &mpi_size_h);

    int mpi_size_b;
    MPI_Comm_size(this->b_comm_, &mpi_size_b);
    int mpi_rank_b;
    MPI_Comm_rank(this->b_comm_, &mpi_rank_b);
    int mpi_size_t;
    MPI_Comm_size(this->t_comm_, &mpi_size_t);
    int mpi_rank_t;
    MPI_Comm_rank(this->t_comm_, &mpi_rank_t);
    int mpi_size_a;
    MPI_Comm_size(this->a_comm_, &mpi_size_a);
    int mpi_rank_a;
    MPI_Comm_rank(this->a_comm_, &mpi_rank_a);

    size_t adet_min = 0;
    size_t adet_max = this->adets.size();
    size_t bdet_min = 0;
    size_t bdet_max = this->bdets.size();
    get_mpi_range(this->adet_comm_size,0,adet_min,adet_max);
    get_mpi_range(this->bdet_comm_size,0,bdet_min,bdet_max);

    thrust::device_vector<ElemT> T[2];
    int active_T = 0;
    int recv_T = 1;
    size_t task_sent = 0;
    Mpi2dSlider<ElemT> mpi2dslider;

    auto time_copy_start = std::chrono::high_resolution_clock::now();
    if (this->helper.size() != 0) {
        if (mpi_size_b > 1) {
            Mpi2dSlide(Wk, T[active_T], this->adet_comm_size, this->bdet_comm_size,
                        -this->helper[0].adetShift, -this->helper[0].bdetShift, this->b_comm_);
        } else {
            T[active_T] = Wk;
        }
    }
    auto time_copy_end = std::chrono::high_resolution_clock::now();

    auto time_mult_start = std::chrono::high_resolution_clock::now();

    if (mpi_rank_t == 0) {
        auto ci = thrust::counting_iterator<size_t>(0);
        {
            SBD_NVTX_RANGE_COLOR("thrust::for_each_n", __LINE__);
            thrust::for_each_n(thrust::device, ci, T[active_T].size(), Wb_init_kernel(Wb, hii, T[active_T]));
        }
    }

    double time_slid = 0.0;
    for (size_t task = 0; task < this->helper.size(); task++) {
        SBD_NVTX_RANGE_COLOR("for (size_t task ...", __LINE__ + task);
#ifdef SBD_DEBUG_MULT
        auto time_task_start = std::chrono::high_resolution_clock::now();
        std::cout << " Start multiplication for task " << task << " at (h,b,t) = ("
                    << mpi_rank_h << "," << mpi_rank_b << "," << mpi_rank_t << "): task type = "
                    << this->helper[task].taskType << ", bra-adet range = ["
                    << this->helper[task].braAlphaStart << "," << this->helper[task].braAlphaEnd << "), bra-bdet range = ["
                    << this->helper[task].braBetaStart << "," << this->helper[task].braBetaEnd << "), ket-adet range = ["
                    << this->helper[task].ketAlphaStart << "," << this->helper[task].ketAlphaEnd << "), ket-bdet range = ["
                    << this->helper[task].ketBetaStart << "," << this->helper[task].ketBetaEnd << "), ket wf =";
        for (size_t i = 0; i < std::min(static_cast<size_t>(4), T[active_T].size()); i++) {
            std::cout << " " << T[active_T][i];
        }
        std::cout << std::endl;
#endif

        // synchronize 2d slide
        if (task_sent == task) {
            if (task_sent != 0) {
                auto time_slid_start = std::chrono::high_resolution_clock::now();
                if (mpi2dslider.Sync(this->b_comm_)) {
                    int t = active_T;
                    active_T = recv_T;
                    recv_T = t;
                }
                auto time_slid_end = std::chrono::high_resolution_clock::now();
                auto time_slid_count = std::chrono::duration_cast<std::chrono::microseconds>(time_slid_end - time_slid_start).count();
                time_slid += 1.0e-6 * time_slid_count;
            }

            // exchange T asynchronously for later tasks
            for (size_t extask = task_sent; extask < this->helper.size() - 1; extask++) {
                if (this->helper[extask].taskType == 0) {
#ifdef SBD_DEBUG_MULT
                    size_t adet_rank = mpi_rank_b / this->bdet_comm_size;
                    size_t bdet_rank = mpi_rank_b % this->bdet_comm_size;
                    size_t adet_rank_task = (adet_rank + this->helper[extask].adetShift) % this->adet_comm_size;
                    size_t bdet_rank_task = (bdet_rank + this->helper[extask].bdetShift) % this->bdet_comm_size;
                    size_t adet_rank_next = (adet_rank + this->helper[extask + 1].adetShift) % this->adet_comm_size;
                    size_t bdet_rank_next = (bdet_rank + this->helper[extask + 1].bdetShift) % this->bdet_comm_size;
                    std::cout << " mult: task " << task << " at mpi process (h,b,t) = ("
                                << mpi_rank_h << "," << mpi_rank_b << "," << mpi_rank_t
                                << "): two-dimensional slide communication from ("
                                << adet_rank_task << "," << bdet_rank_task << ") to ("
                                << adet_rank_next << "," << bdet_rank_next << ")"
                                << std::endl;
#endif
                    int adetslide = this->helper[extask].adetShift - this->helper[extask + 1].adetShift;
                    int bdetslide = this->helper[extask].bdetShift - this->helper[extask + 1].bdetShift;
                    mpi2dslider.ExchangeAsync(T[active_T], T[recv_T], this->adet_comm_size, this->bdet_comm_size, adetslide, bdetslide, this->b_comm_, extask);
                    task_sent = extask + 1;
                    break;
                }
            }
        }


        MultPreCalculatedHamiltonianKernel kernel(this->helper[task], Wb, T[active_T], *this);
        kernel.set_mpi_size(mpi_rank_h, mpi_size_h);
        mult_precalculated_hamiltonian_kernel<<<num_gpu_blocks, num_mult_threads[task]>>>(kernel);
        SBD_CHECK_CUDA(cudaDeviceSynchronize());

#ifdef SBD_DEBUG_MULT
        auto time_task_end = std::chrono::high_resolution_clock::now();
        auto time_task_count = std::chrono::duration_cast<std::chrono::microseconds>(time_task_end - time_task_start).count();
        std::cout << "     time for task " << task << " [" << this->helper[task].taskType << "] : " << 1.0e-6 * time_task_count << std::endl;
#endif
    } // end for(size_t task=0; task < helper.size(); task++)

    auto time_mult_end = std::chrono::high_resolution_clock::now();

    auto time_comm_start = std::chrono::high_resolution_clock::now();
#ifdef SBD_USE_NCCL
    if (mpi_size_a > 1) {
        nccl_allreduce(Wb, ncclSum, this->a_nccl_comm_);
    }
#else
    if (mpi_size_t > 1) {
        MpiAllreduce(Wb, MPI_SUM, this->t_comm_);
    }
    if (mpi_size_h > 1) {
        MpiAllreduce(Wb, MPI_SUM, this->h_comm_);
    }
#endif
    auto time_comm_end = std::chrono::high_resolution_clock::now();

#ifdef SBD_DEBUG_MULT
    auto time_copy_count = std::chrono::duration_cast<std::chrono::microseconds>(time_copy_end - time_copy_start).count();
    auto time_mult_count = std::chrono::duration_cast<std::chrono::microseconds>(time_mult_end - time_mult_start).count();
    auto time_comm_count = std::chrono::duration_cast<std::chrono::microseconds>(time_comm_end - time_comm_start).count();

    double time_copy = 1.0e-6 * time_copy_count;
    double time_mult = 1.0e-6 * time_mult_count;
    double time_comm = 1.0e-6 * time_comm_count;
    std::cout << " mult: time for first copy     = " << time_copy << std::endl;
    std::cout << " mult: time for multiplication = " << time_mult << std::endl;
    std::cout << " mult: time for 2d slide comm  = " << time_slid << std::endl;
    std::cout << " mult: time for allreduce comm = " << time_comm << std::endl;
#endif
} // end function


template <typename ElemT>
class MakeQChamDiagTermPreHamiltonianKernel : public MultKernelBase<ElemT>
{
protected:
    TaskHelpersThrust<ElemT> helper;
    ElemT* hii;
public:
    MakeQChamDiagTermPreHamiltonianKernel(thrust::device_vector<ElemT>& hii_in, const TaskHelpersThrust<ElemT>& h, const MultTPBThrustPreHamiltonian<ElemT>& data)
                        : MultKernelBase<ElemT>(data)
    {
        helper = h;
        hii = (ElemT*)thrust::raw_pointer_cast(hii_in.data());
    }

    __device__ __host__ size_t size(void)
    {
        size_t braAlphaSize = helper.braAlphaEnd - helper.braAlphaStart;
        size_t braBetaSize = helper.braBetaEnd - helper.braBetaStart;
        size_t size = braAlphaSize * braBetaSize;
        return size;
    }

    __device__ void run(size_t* Det, size_t i)
    {
        size_t braIdx = i;
        if ((braIdx % this->mpi_size_h) != this->mpi_rank_h) return;
        size_t braBetaSize = helper.braBetaEnd - helper.braBetaStart;
        size_t a = braIdx / braBetaSize;
        size_t b = braIdx - a * braBetaSize;
        size_t ia = a + helper.braAlphaStart;
        size_t ib = b + helper.braBetaStart;
        size_t* DetI = Det + threadIdx.x * this->D_size;
        this->DetFromAlphaBeta(DetI, this->adets + ia * this->D_half_size, this->bdets + ib * this->D_half_size);
        hii[braIdx] = this->ZeroExcite(DetI);
    }
};

template <typename ElemT>
__global__ void make_qchem_kernel(MakeQChamDiagTermPreHamiltonianKernel<ElemT> mk)
{
    extern __shared__ size_t det[];

    size_t tid = threadIdx.x + blockIdx.x * blockDim.x;
    size_t nid = blockDim.x * gridDim.x;
    size_t size = mk.size();

    for (size_t i = tid; i < size; i += nid) {
        mk.run(det, i);
    }
}

template <typename ElemT>
void MultTPBThrustPreHamiltonian<ElemT>::makeQChamDiagTerms(thrust::device_vector<ElemT> &hii)
{
    int mpi_rank_h = 0;
    int mpi_size_h = 1;
    MPI_Comm_rank(this->h_comm_, &mpi_rank_h);
    MPI_Comm_size(this->h_comm_, &mpi_size_h);

    size_t braAlphaSize = 0;
    size_t braBetaSize = 0;
    if( this->helper.size() != 0 ) {
        braAlphaSize = this->helper[0].braAlphaEnd - this->helper[0].braAlphaStart;
        braBetaSize = this->helper[0].braBetaEnd - this->helper[0].braBetaStart;
    }
    size_t braSize = braAlphaSize * braBetaSize;
    hii.resize(braSize, ElemT(0.0));
    if (braSize == 0) return;

    size_t max_threads = SBD_MAX_DYNAMIC_SHARED_BYTES / (this->D_size_ * sizeof(size_t));
    if (max_threads > 1024)
        max_threads = 1024;
    size_t nthreads = 1;
    while(nthreads * 2 <= max_threads) {
        nthreads *= 2;
    }
    size_t nblocks = std::max(((braSize + nthreads - 1) / nthreads + 3) / 4, (size_t)1);

    MakeQChamDiagTermPreHamiltonianKernel kernel(hii, this->helper[0], *this);
    kernel.set_mpi_size(mpi_rank_h, mpi_size_h);
    make_qchem_kernel<<<nblocks, nthreads, nthreads * this->D_size_ * sizeof(size_t)>>>(kernel);
    SBD_CHECK_CUDA(cudaDeviceSynchronize());
}


}

#endif
