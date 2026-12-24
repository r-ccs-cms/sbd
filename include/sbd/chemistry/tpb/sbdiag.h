/**
@file sbd/chemistry/tpb/sbdiag.h
@brief Function used for sample-based diagonalization
*/
#ifndef SBD_CHEMISTRY_TPB_SBDIAG_H
#define SBD_CHEMISTRY_TPB_SBDIAG_H

#include "sbd/framework/determinant_initialization.h"

#ifdef SBD_USE_NCCL
#include <nccl.h>
#endif

#include "sbd/framework/nvtx.h"
#include <omp.h>

#ifdef USE_OMP_OFFLOAD
#include "../basic/omp_offload.h"
#endif

namespace sbd {

  namespace tpb {

    struct SBD {
      int task_comm_size = 1;
      int adet_comm_size = 1;
      int bdet_comm_size = 1;
      int h_comm_size = 1;

      int method = 0;
      int max_it = 1;
      int max_nb = 10;
      double eps = 1.0e-4;
      double max_time = 86400.0;
      int init = 0;
      std::string initial_adeterminant_bitstring;
      std::string initial_bdeterminant_bitstring;
      size_t seed = 1729;
      int do_shuffle = 0;
      int do_rdm = 0;
      int carryover_type = 0;
      double ratio = 0.0;
      double threshold = 0.01;

      /// S^2 level-shift penalty: H + spin_penalty*(S^2 - spin_sq). 0 = off.
      double spin_penalty = 0.0;
      double spin_sq = 0.0;

      size_t bit_length = 20;

      std::string dump_matrix_form_wf;

#ifdef SBD_THRUST
	  bool use_precalculated_dets = true;
	  int max_memory_gb_for_determinants = -1;
	  bool thrust_collapse_loops = true;
	  bool cpu_subspace = false;
#endif
	  // --factored_mult 1: H·C from string factors (mult_factored_thrust.h; Thrust builds only);
	  // --factored_mult_check 1 compares it with the method 0 multiplication first;
	  // --factored_passes Q brings in 1/Q of the input vector at a time (memory per GPU ~2N/Q);
	  // 0 (the default) takes the smallest Q from 2 that fits in GPU memory
	  int factored_mult = 0;
	  int factored_mult_check = 0;
	  int factored_passes = 0;
	};

    SBD generate_sbd_data(int argc, char *argv[]) {
      SBD sbd_data;
      for(int i=0; i < argc; i++) {
	if( std::string(argv[i]) == "--adet_comm_size" ) {
	  sbd_data.adet_comm_size = std::atoi(argv[++i]);
	}
	if( std::string(argv[i]) == "--bdet_comm_size" ) {
	  sbd_data.bdet_comm_size = std::atoi(argv[++i]);
	}
	if( std::string(argv[i]) == "--task_comm_size" ) {
	  sbd_data.task_comm_size = std::atoi(argv[++i]);
	}
	if( std::string(argv[i]) == "--method" ) {
	  sbd_data.method = std::atoi(argv[++i]);
	}
	if( std::string(argv[i]) == "--init" ) {
	  sbd_data.init = std::atoi(argv[++i]);
	}
	if( std::string(argv[i]) == "--initial_adeterminant_bitstring" ||
	    std::string(argv[i]) == "--initial-adeterminant-bitstring" ) {
	  sbd_data.initial_adeterminant_bitstring = std::string(argv[++i]);
	}
	if( std::string(argv[i]) == "--initial_bdeterminant_bitstring" ||
	    std::string(argv[i]) == "--initial-bdeterminant-bitstring" ) {
	  sbd_data.initial_bdeterminant_bitstring = std::string(argv[++i]);
	}
	if( std::string(argv[i]) == "--seed" ) {
	  sbd_data.seed = std::atoi(argv[++i]);
	}
	if( std::string(argv[i]) == "--iteration" ) {
	  sbd_data.max_it = std::atoi(argv[++i]);
	}
	if( std::string(argv[i]) == "--block" ) {
	  sbd_data.max_nb = std::atoi(argv[++i]);
	}
	if( std::string(argv[i]) == "--tolerance" ) {
	  sbd_data.eps = std::atof(argv[++i]);
	}
	if( std::string(argv[i]) == "--carryover_type" ) {
	  sbd_data.carryover_type = std::atoi(argv[++i]);
	}
	if( std::string(argv[i]) == "--carryover_ratio" ) {
	  sbd_data.ratio = std::atof(argv[++i]);
	}
	if( std::string(argv[i]) == "--spin_penalty" ) {
	  sbd_data.spin_penalty = std::atof(argv[++i]);
	}
	if( std::string(argv[i]) == "--spin_sq" ) {
	  sbd_data.spin_sq = std::atof(argv[++i]);
	}
	if( std::string(argv[i]) == "--carryover_threshold" ) {
	  sbd_data.threshold = std::atof(argv[++i]);
	}
	if( std::string(argv[i]) == "--max_time" ) {
		sbd_data.max_time = std::atof(argv[++i]);
	}
	if( std::string(argv[i]) == "--shuffle" ) {
	  sbd_data.do_shuffle = std::atoi(argv[++i]);
	}
	if( std::string(argv[i]) == "--rdm" ) {
	  sbd_data.do_rdm = std::atoi(argv[++i]);
	}
	if( std::string(argv[i]) == "--bit_length" ) {
	  sbd_data.bit_length = std::atoi(argv[++i]);
	}
	if( std::string(argv[i]) == "--dump_matrix_form_wf" ) {
	  sbd_data.dump_matrix_form_wf = std::string(argv[++i]);
	}
#ifdef SBD_THRUST
	if( std::string(argv[i]) == "--use_precalculated_dets" ) {
	  sbd_data.use_precalculated_dets = std::atoi(argv[i+1]) == 1;
	  i++;
	}
	if( std::string(argv[i]) == "--max_memory_gb_for_determinants" ) {
	  sbd_data.max_memory_gb_for_determinants = std::atoi(argv[i+1]);
	  i++;
	}
	if( std::string(argv[i]) == "--thrust_collapse_loops" ) {
	  sbd_data.thrust_collapse_loops = std::atoi(argv[i+1]) == 1;
	  i++;
	}
	if( std::string(argv[i]) == "--cpu_subspace" ) {
	  sbd_data.cpu_subspace = std::atoi(argv[i+1]) == 1;
	  i++;
	}
#endif
	if( std::string(argv[i]) == "--factored_mult" ) {
	  sbd_data.factored_mult = std::atoi(argv[++i]);
	}
	if( std::string(argv[i]) == "--factored_mult_check" ) {
	  sbd_data.factored_mult_check = std::atoi(argv[++i]);
	}
	if( std::string(argv[i]) == "--factored_passes" ) {
	  sbd_data.factored_passes = std::atoi(argv[++i]);
	}
      }
#ifndef SBD_THRUST
      // parsed in every build so that it is refused here rather than silently ignored
      if( sbd_data.factored_mult != 0 ) {
	throw std::invalid_argument("--factored_mult 1 needs a Thrust (CUDA) build of sbd");
      }
#endif
      return sbd_data;
    }

    /**
       Main function to perform the diagonalization for selected basis
       @param[in] comm: communicator
       @param[in] sbd_data: parameters for setup
       @param[in] fcidump: sbd::FCIDump data
       @param[in] adet: bitstrings for alpha-spin orbitals
       @param[in] bdet: bitstrings for beta-spin orbitals
       @param[in] loadname: load filename for wavefunction data. if string is empty, use HF det as a initial state.
       @param[in] savename: save filename for wavefunction data. if string is empty, do not save.
       @param[out] energy: obtained energy after davidson method
       @param[out] density: diagonal part of 1pRDM for configuration recovery
       @param[out] carryover_bitstrings: dominant bitstrings for alpha-spin orbitals
       @param[out] one_p_rdm: one-particle reduced density matrix if sbd_data.do_rdm != 0
       @param[out] two_p_rdm: two-particle reduced density matrix if sbd_data.do_rdm != 0
     */
    void diag(const MPI_Comm & comm,
	      const SBD & sbd_data,
	      const sbd::FCIDump & fcidump,
	      const det_vector<size_t, det_kind::half> & adet,
	      const det_vector<size_t, det_kind::half> & bdet,
	      const std::string & loadname,
	      const std::string & savename,
	      double & energy,
	      std::vector<double> & density,
	      det_vector<size_t, det_kind::half> & co_adet,
	      det_vector<size_t, det_kind::half> & co_bdet,
	      std::vector<std::vector<double>> & one_p_rdm,
	      std::vector<std::vector<double>> & two_p_rdm) {

      int mpi_master = 0;
      int mpi_rank; MPI_Comm_rank(comm,&mpi_rank);
      int mpi_size; MPI_Comm_size(comm,&mpi_size);

#ifdef SBD_THRUST
      if (omp_get_max_threads() == 1) {
          if (mpi_rank == mpi_master)
              std::cerr << "Error: omp_get_max_threads() == 1; host-side work needs "
                           "OpenMP threads > 1. Set OMP_NUM_THREADS (and srun --cpus-per-task).\n";
          MPI_Abort(comm, 1);
      }
#endif

      int task_comm_size = sbd_data.task_comm_size;
      int adet_comm_size = sbd_data.adet_comm_size;
      int bdet_comm_size = sbd_data.bdet_comm_size;
      int base_comm_size = adet_comm_size*bdet_comm_size;
      int h_comm_size = mpi_size / (task_comm_size * base_comm_size);

      int L;
      int N;

      int method = sbd_data.method;
      // --factored_mult replaces both multiplications, so --method only selects Davidson or Lanczos
      if( sbd_data.factored_mult != 0 ) method = sbd_data.method & 2;
	  int max_it = sbd_data.max_it;
      int max_nb = sbd_data.max_nb;
      double eps = sbd_data.eps;
      double max_time = sbd_data.max_time;
      int init = sbd_data.init;
      size_t seed = sbd_data.seed;
      int do_shuffle = sbd_data.do_shuffle;
      int do_rdm = sbd_data.do_rdm;
      double ratio = sbd_data.ratio;
      double threshold = sbd_data.threshold;

      size_t bit_length = sbd_data.bit_length;

      /**
	 Setup system parameters from fcidump
       */
      double I0;
      sbd::oneInt<double> I1;
      sbd::twoInt<double> I2;
      sbd::SetupIntegrals(fcidump,L,N,I0,I1,I2);

      int norbs = L;
      sbd::det_vector<size_t>::init_elem_size((2*norbs + bit_length - 1) / bit_length);
      sbd::det_vector<size_t, sbd::det_kind::half>::init_elem_size((norbs + bit_length - 1) / bit_length);

#ifdef USE_OMP_OFFLOAD
      // check orbital count and determinant size : there are limits in omp_offload.h
      size_t detSize = (2*norbs + bit_length - 1) / bit_length;
      if ( detSize > SBD_MAX_DETSIZE ) {
        if (mpi_rank == mpi_master) {
          std::cerr << "Error: determinant size " << detSize << " exceeds the current limit " << SBD_MAX_DETSIZE << std::endl;
          std::cerr << "increase bit_length or increase SBD_MAX_DETSIZE in omp_offload.h ... exiting" << std::endl;
        }
        MPI_Abort(comm, 1);
      }
      if ( 2*norbs > SBD_MAX_SPINORBITALS ) {
        if (mpi_rank == mpi_master) {
          std::cerr << "Error: the number of spin-orbitals " << 2*norbs << " exceeds the current limit " << SBD_MAX_SPINORBITALS << std::endl;
          std::cerr << "increase SBD_MAX_SPINORBITALS in omp_offload.h ... exiting" << std::endl;
        }
        MPI_Abort(comm, 1);
      }

      // Flatten I1/I2 integrals once and keep on GPU for all tasks
      I1_size = (2 * norbs) * (2 * norbs);
      I2_size = (norbs * (norbs + 1) / 2) * ((norbs * (norbs + 1) / 2) + 1) / 2;
      I2_Direct_size = norbs * norbs;
      I2_Exchange_size = norbs * norbs;
      std::vector<double> I1_flat(I1_size);
      std::vector<double> I2_flat(I2_size);
      std::vector<double> I2_Direct_flat(I2_Direct_size);
      std::vector<double> I2_Exchange_flat(I2_Exchange_size);

      for (size_t i = 0; i < 2 * norbs; i++) {
        for (size_t j = 0; j < 2 * norbs; j++) {
          I1_flat[i * (2 * norbs) + j] = I1.Value(i, j);
        }
      }
      for (size_t ij = 0; ij < I2_size; ij++) {
        I2_flat[ij] = I2.store[ij];
      }
      for (size_t i = 0; i < norbs; i++) {
        for (size_t j = 0; j < norbs; j++) {
          I2_Direct_flat[i + norbs * j] = I2.DirectValue(i, j);
          I2_Exchange_flat[i + norbs * j] = I2.ExchangeValue(i, j);
        }
      }

      I1_ptr = I1_flat.data();
      I2_ptr = I2_flat.data();
      I2_Direct_ptr = I2_Direct_flat.data();
      I2_Exchange_ptr = I2_Exchange_flat.data();
#pragma omp target enter data map(to : I1_ptr[0 : I1_size],                    \
                                       I2_ptr[0 : I2_size],                     \
                                       I2_Direct_ptr[0 : I2_Direct_size],       \
                                       I2_Exchange_ptr[0 : I2_Exchange_size])
#endif

      /**
	 Setup helpers
       */
      std::vector<sbd::TaskHelpers> helper;
      MPI_Comm h_comm;
      MPI_Comm b_comm;
      MPI_Comm t_comm;
      // a_comm is introduced as a combined communicator of t_comm and h_comm.
      // This enables replacing consecutive AllReduce operations over t_comm
      // and h_comm with a single collective call, reducing communication
      // overhead and latency.
      MPI_Comm a_comm;
      sbd::TaskCommunicator(comm,
			    h_comm_size,adet_comm_size,bdet_comm_size,task_comm_size,
			    h_comm,b_comm,t_comm,a_comm);

      // The factored multiplication reads only the rank's ranges; the excitation lists are for
      // the method 0 multiplication, which --factored_mult_check and --rdm 1 still use.
      const bool helper_ranges_only = sbd_data.factored_mult != 0 && sbd_data.factored_mult_check == 0
	&& do_rdm == 0;
      auto time_start_help = std::chrono::high_resolution_clock::now();
      if( helper_ranges_only ) {
	sbd::MakeHelperRanges(adet,bdet,helper,b_comm,adet_comm_size,bdet_comm_size);
      } else {
	sbd::MakeHelpers(adet,bdet,bit_length,L,helper,
			 h_comm,b_comm,t_comm,
			 adet_comm_size,bdet_comm_size);
	sbd::RemakeHelpers(adet,bdet,bit_length,L,helper,
			   h_comm,b_comm,t_comm,
			   adet_comm_size,bdet_comm_size);
      }
      auto time_end_help = std::chrono::high_resolution_clock::now();
      auto elapsed_help_count = std::chrono::duration_cast<std::chrono::microseconds>(time_end_help-time_start_help).count();
      double elapsed_help = 0.000001 * elapsed_help_count;
      if( mpi_rank == 0 ) {
	std::cout << " Elapsed time for helper construction " << elapsed_help << " (sec) " << std::endl;
      }

      int mpi_rank_h; MPI_Comm_rank(h_comm,&mpi_rank_h);
      int mpi_size_h; MPI_Comm_size(h_comm,&mpi_size_h);
      int mpi_rank_b; MPI_Comm_rank(b_comm,&mpi_rank_b);
      int mpi_size_b; MPI_Comm_size(b_comm,&mpi_size_b);
      int mpi_rank_t; MPI_Comm_rank(t_comm,&mpi_rank_t);
      int mpi_size_t; MPI_Comm_size(t_comm,&mpi_size_t);
      int mpi_rank_a; MPI_Comm_rank(a_comm,&mpi_rank_a);
      int mpi_size_a; MPI_Comm_size(a_comm,&mpi_size_a);

      /**
	 Initialize/Load wave function
      */
      auto time_start_init = std::chrono::high_resolution_clock::now();
      std::vector<double> W;
      if( loadname == std::string("") ) {
	const bool has_initial_adet =
	    !sbd_data.initial_adeterminant_bitstring.empty();
	const bool has_initial_bdet =
	    !sbd_data.initial_bdeterminant_bitstring.empty();
	if( !has_initial_adet && has_initial_bdet ) {
	  throw std::invalid_argument(
	      "an initial beta determinant requires an initial alpha determinant");
	}
	if( !has_initial_adet ) {
	  if( mpi_rank == 0 ) {
	    std::cout << "# initial vector source: default" << std::endl;
	  }
	  sbd::BasisInitVector(W,adet,bdet,adet_comm_size,bdet_comm_size,
	                       h_comm,b_comm,t_comm,init,seed);
	} else {
	  if( mpi_rank == 0 ) {
	    std::cout << "# initial vector source: explicit determinants" << std::endl;
	    std::cout << "# initial alpha determinant bitstring: "
	              << sbd_data.initial_adeterminant_bitstring << std::endl;
	    if( has_initial_bdet ) {
	      std::cout << "# initial beta determinant bitstring: "
	                << sbd_data.initial_bdeterminant_bitstring << std::endl;
	    } else {
	      std::cout << "# initial beta determinant bitstring: same as alpha"
	                << std::endl;
	    }
	  }
	  const auto initial_adet = from_string_checked(
	      sbd_data.initial_adeterminant_bitstring, bit_length,
	      static_cast<size_t>(L));
	  const auto initial_bdet = from_string_checked(
	      has_initial_bdet ? sbd_data.initial_bdeterminant_bitstring
	                       : sbd_data.initial_adeterminant_bitstring,
	      bit_length,
	      static_cast<size_t>(L));
	  sbd::BasisInitVectorFromDeterminants(
	      W,adet,bdet,adet_comm_size,bdet_comm_size,
	      initial_adet,initial_bdet,b_comm);
	}
      } else {
	if( mpi_rank == 0 ) {
	  std::cout << "# initial vector source: load" << std::endl;
	  std::cout << "# load name: " << loadname << std::endl;
	}
	sbd::LoadWavefunction(loadname,adet,bdet,
			      adet_comm_size,bdet_comm_size,
			      h_comm,b_comm,t_comm,W);
      }
      auto time_end_init = std::chrono::high_resolution_clock::now();
      auto elapsed_init_count = std::chrono::duration_cast<std::chrono::microseconds>(time_end_init-time_start_init).count();
      double elapsed_init = 1.0e-6 * elapsed_init_count;
      if( mpi_rank == 0 ) {
	std::cout << " Elapsed time for init " << elapsed_init << " (sec) " << std::endl;
      }

#ifdef SBD_USE_NCCL
      // Initialize NCCL communicators.
      // Only b_nccl_comm and a_nccl_comm are initialized, as all collective
      // operations are performed on a_comm. Other NCCL communicators are
      // omitted to reduce initialization overhead and resource usage.
      ncclComm_t h_nccl_comm;
      ncclComm_t b_nccl_comm;
      ncclComm_t t_nccl_comm;
      ncclComm_t a_nccl_comm;
      if (false && mpi_size_h > 1) {
          init_nccl_comm(&h_nccl_comm, h_comm);
          thrust::device_vector<double> A(W.size(), 0.0);
          nccl_allreduce(A, ncclSum, h_nccl_comm);
      }
      if (mpi_size_b > 1) {
          init_nccl_comm(&b_nccl_comm, b_comm);
          thrust::device_vector<double> A(1, 0.0);
          nccl_allreduce(A, ncclSum, b_nccl_comm);
      }
      if (false && mpi_size_t > 1) {
          init_nccl_comm(&t_nccl_comm, t_comm);
          thrust::device_vector<double> A(1, 0.0);
          nccl_allreduce(A, ncclSum, t_nccl_comm);
      }
      if (mpi_size_a > 1) {
          init_nccl_comm(&a_nccl_comm, a_comm);
          thrust::device_vector<double> A(1, 0.0);
          nccl_allreduce(A, ncclSum, a_nccl_comm);
      }
      printf("[%s,%d] NCCL communicators have been created.\n",
             __FILE__, __LINE__);
#endif

      // Optional S^2 level-shift penalty; inactive unless --spin_penalty is set.
      SpinPenalty spin_penalty_data;
      spin_penalty_data.lam = sbd_data.spin_penalty;
      spin_penalty_data.ss  = sbd_data.spin_sq;
      if( spin_penalty_data.active() ) {
	if( adet.size() == 0 || bdet.size() == 0 ) {
	  throw std::runtime_error("--spin_penalty needs a nonempty basis");
	}
	auto det0 = DetFromAlphaBeta(adet[0],bdet[0],bit_length,static_cast<size_t>(L));
	DetElectrons(det0,bit_length,static_cast<size_t>(L),
		     spin_penalty_data.na,spin_penalty_data.nb);
	if( !spin_penalty_data.linear_form_is_valid() ) {
	  throw std::runtime_error(
	    "--spin_sq is above the lowest spin of this electron sector, which the"
	    " linear penalty cannot reach; the quadratic form needed there is"
	    " four-body and is not implemented.");
	}
#ifdef SBD_THRUST
	throw std::runtime_error("--spin_penalty is not implemented on the Thrust"
				 " backend; build without SBD_THRUST.");
#endif
	if( mpi_rank == 0 ) {
	  std::cout << "# spin penalty: lambda " << spin_penalty_data.lam
		    << ", target S^2 " << spin_penalty_data.ss
		    << ", sector (" << spin_penalty_data.na << ","
		    << spin_penalty_data.nb << ")" << std::endl;
	}
      }

#ifdef SBD_THRUST
	// multiplyer class for TPB on Thrust
	MultTPBThrust<double> device_mult;
	bool device_mult_ready = false;  // the factored path initializes it only when it is needed
	auto init_device_mult = [&]() {
	    if( device_mult_ready ) return;
	    SBD_NVTX_RANGE_COLOR("device_mult.Init", __LINE__);
	    device_mult.Init(adet, bdet, bit_length, static_cast<size_t>(L),
	                     adet_comm_size,bdet_comm_size, helper, I0, I1, I2,
	                     h_comm,b_comm,t_comm,a_comm,
#ifdef SBD_USE_NCCL
	                     h_nccl_comm, b_nccl_comm, t_nccl_comm, a_nccl_comm,
#endif
	                     sbd_data.use_precalculated_dets, sbd_data.max_memory_gb_for_determinants, sbd_data.thrust_collapse_loops);
	    device_mult_ready = true;
	};
	MultTPBFactored<double> factored_mult;
	const bool use_factored = sbd_data.factored_mult != 0;
#endif

      /**
	 Diagonalization
      */
      if( method == 0 || method == 2 ) {

	/**
	   Default method 0: Calculation without storing hamiltonian elements
	*/

	auto time_start_diag = std::chrono::high_resolution_clock::now();
#ifdef SBD_THRUST
	auto time_start_mult_init = std::chrono::high_resolution_clock::now();
	if( use_factored ) {
	    SBD_NVTX_RANGE_COLOR("factored_mult.Init", __LINE__);
	    factored_mult.Init(adet, bdet, bit_length, static_cast<size_t>(L), helper, I0, I1, I2,
	                       h_comm, b_comm, t_comm, a_comm, sbd_data.factored_passes,
	                       // allocated later: the eigensolver's vectors on the GPU and the diagonal
	                       sizeof(double) * (helper[0].braAlphaEnd - helper[0].braAlphaStart) * bdet.size()
	                       * static_cast<size_t>(sbd_data.cpu_subspace ? 5 : 2 * max_nb + 5));
	}
	if( !use_factored || sbd_data.factored_mult_check ) {
	    init_device_mult();
	}
	auto time_end_mult_init = std::chrono::high_resolution_clock::now();
	auto elapsed_mult_init_count = std::chrono::duration_cast<std::chrono::microseconds>(time_end_mult_init-time_start_mult_init).count();
	double elapsed_mult_init = 1.0e-6 * elapsed_mult_init_count;
	if( mpi_rank == 0 ) {
		std::cout << " Elapsed time for mult.Init() " << elapsed_mult_init << " (sec) " << std::endl;
	}

	auto time_start_qcham = std::chrono::high_resolution_clock::now();
	thrust::device_vector<double> hii;
        {
            SBD_NVTX_RANGE_COLOR("device_mult.makeQChamDiagTerms", __LINE__);
            if( use_factored ) factored_mult.makeQChamDiagTerms(hii);
            else device_mult.makeQChamDiagTerms(hii);
        }
	MultBase<double>& thrust_mult = use_factored ? static_cast<MultBase<double>&>(factored_mult)
	                                             : static_cast<MultBase<double>&>(device_mult);
	if( use_factored && sbd_data.factored_mult_check ) {
	    thrust::device_vector<double> hii_ref;
	    device_mult.makeQChamDiagTerms(hii_ref);
	    double diag_diff = 0.0, mult_diff = 0.0;
	    factored_mult.CompareWithReference(device_mult, hii, hii_ref, diag_diff, mult_diff);
	    if( mpi_rank == 0 ) {
	      const std::streamsize prec = std::cout.precision(3);
	      std::cout << " factored_mult check against method 0: diagonal rel diff " << diag_diff
	                << ", H*x rel diff " << mult_diff << std::endl;
	      std::cout.precision(prec);  // the Davidson lines that follow print at full precision
	    }
	}
#else
	auto time_start_qcham = std::chrono::high_resolution_clock::now();
	std::vector<double> hii;
	sbd::makeQChamDiagTerms(adet,bdet,bit_length,L,
				helper,I0,I1,I2,spin_penalty_data,hii,
				h_comm,b_comm,t_comm);
#endif
	auto time_end_qcham = std::chrono::high_resolution_clock::now();
	auto elapsed_qcham_count = std::chrono::duration_cast<std::chrono::microseconds>(time_end_qcham-time_start_qcham).count();
	double elapsed_qcham = 1.0e-6 * elapsed_qcham_count;
	if( mpi_rank == 0 ) {
		std::cout << " Elapsed time for makeQChamDiagTerms " << elapsed_qcham << " (sec) " << std::endl;
	}

	auto time_start_davidson = std::chrono::high_resolution_clock::now();
#ifdef SBD_THRUST
	if( method == 0 ) {
            SBD_NVTX_RANGE_COLOR("Davidson", __LINE__);
            sbd::Davidson(hii, W, thrust_mult,
                          max_it,max_nb,eps,max_time,sbd_data.cpu_subspace);
	} else {
            SBD_NVTX_RANGE_COLOR("Lanczos", __LINE__);
            sbd::Lanczos(hii, W, thrust_mult,
                         max_it,max_nb,eps,sbd_data.cpu_subspace);
	}
#else
	if( method == 0 ) {
	  sbd::Davidson(hii,W,
			adet,bdet,bit_length,static_cast<size_t>(L),
			adet_comm_size,bdet_comm_size,helper,
			I0,I1,I2,spin_penalty_data,
			h_comm,b_comm,t_comm,
			max_it,max_nb,eps,max_time);
	} else if ( method == 2 ) {
	  sbd::Lanczos(hii,W,
		       adet,bdet,bit_length,static_cast<size_t>(L),
		       adet_comm_size,bdet_comm_size,helper,
		       I0,I1,I2,spin_penalty_data,
		       h_comm,b_comm,t_comm,
		       max_it,max_nb,eps);
	}
#endif
	auto time_end_davidson = std::chrono::high_resolution_clock::now();
	auto elapsed_davidson_count = std::chrono::duration_cast<std::chrono::microseconds>(time_end_davidson-time_start_davidson).count();
	double elapsed_davidson = 0.000001 * elapsed_davidson_count;
	if( mpi_rank == 0 ) {
	  std::cout << " Elapsed time for davidson " << elapsed_davidson << " (sec) " << std::endl;
	}

	auto time_end_diag = std::chrono::high_resolution_clock::now();
	auto elapsed_diag_count = std::chrono::duration_cast<std::chrono::microseconds>(time_end_diag-time_start_diag).count();
	double elapsed_diag = 0.000001 * elapsed_diag_count;
	if( mpi_rank == 0 ) {
	  std::cout << " Elapsed time for diagonalization " << elapsed_diag << " (sec) " << std::endl;
	}

	/**
	   Evaluation of Hamiltonian expectation value
	*/

	std::vector<double> C(W.size(),0.0);

	auto time_start_mult = std::chrono::high_resolution_clock::now();
#ifdef SBD_THRUST
        // copyin W
        thrust::device_vector<double> W_dev(W.size());
        thrust::copy_n(W.begin(), W.size(), W_dev.begin());

        thrust::device_vector<double> C_dev(C.size(), 0.0);

        {
            SBD_NVTX_RANGE_COLOR("device_mult.run", __LINE__);
            thrust_mult.run(hii, W_dev, C_dev);
        }

	thrust::copy_n(C_dev.begin(), C_dev.size(), C.begin());
#else
	sbd::mult(hii,W,C,adet,bdet,bit_length,static_cast<size_t>(L),
		  adet_comm_size,bdet_comm_size,helper,
		  I0,I1,I2,spin_penalty_data,h_comm,b_comm,t_comm);
#endif

	auto time_end_mult = std::chrono::high_resolution_clock::now();
	auto elapsed_mult_count = std::chrono::duration_cast<std::chrono::microseconds>(time_end_mult-time_start_mult).count();
	double elapsed_mult = 0.000001 * elapsed_mult_count;
	if ( mpi_rank == 0 ) {
	  std::cout << " Elapsed time for mult " << elapsed_mult << " (sec) " << std::endl;
	}

	double E = 0.0;
	sbd::InnerProduct(W,C,E,b_comm);
	double EE = 0.0;
	std::vector<double> Cd(C);
	sbd::InnerProduct(Cd,C,EE,b_comm);
	std::cout.precision(16);
	if( mpi_rank == 0 ) {
	  std::cout << " Energy = " << E << std::endl;
	}
	energy = E;
      } else if ( method == 1 || method == 3 ) {

	/**
	   Method 1: Calculation with storing hamiltonian elements
	*/
	auto time_start_diag = std::chrono::high_resolution_clock::now();
	auto time_start_mkham = std::chrono::high_resolution_clock::now();

#ifdef SBD_THRUST
	MultTPBThrustPreHamiltonian<double> device_mult_pre;
	auto time_start_mult_init = std::chrono::high_resolution_clock::now();
	device_mult_pre.Init(adet, bdet, bit_length, static_cast<size_t>(L),
                         adet_comm_size,bdet_comm_size, helper, I0, I1, I2,
#ifdef SBD_USE_NCCL
                         h_comm, b_comm, t_comm, a_comm,
                         h_nccl_comm, b_nccl_comm, t_nccl_comm, a_nccl_comm);
#else
                         h_comm, b_comm, t_comm, a_comm);
#endif
	auto time_end_mult_init = std::chrono::high_resolution_clock::now();
	auto elapsed_mult_init_count = std::chrono::duration_cast<std::chrono::microseconds>(time_end_mult_init-time_start_mult_init).count();
	double elapsed_mult_init = 1.0e-6 * elapsed_mult_init_count;
	if( mpi_rank == 0 ) {
		std::cout << " Elapsed time for mult.Init() " << elapsed_mult_init << " (sec) " << std::endl;
	}

	thrust::device_vector<double> hii;
	device_mult_pre.makeQChamDiagTerms(hii);
#else
	std::vector<double> hii;
	std::vector<std::vector<size_t*>> ih;
	std::vector<std::vector<size_t*>> jh;
	std::vector<std::vector<double*>> hij;
	std::vector<std::vector<size_t>> len;
	std::vector<size_t> tasktype;
	std::vector<size_t> adetshift;
	std::vector<size_t> bdetshift;
	std::vector<size_t> sharedSizeT;
	std::vector<double> sharedElemT;

	sbd::makeQCham(adet,bdet,bit_length,L,helper,I0,I1,I2,spin_penalty_data,
		       hii,ih,jh,hij,len,tasktype,adetshift,bdetshift,
		       sharedSizeT,sharedElemT,
		       h_comm,b_comm,t_comm);
#endif
    auto time_end_mkham = std::chrono::high_resolution_clock::now();
	auto elapsed_mkham_count = std::chrono::duration_cast<std::chrono::microseconds>(time_end_mkham-time_start_mkham).count();
	double elapsed_mkham = 0.000001 * elapsed_mkham_count;
	if( mpi_rank == 0 ) {
	  std::cout << " Elapsed time for make Hamiltonian " << elapsed_mkham << " (sec) " << std::endl;
	}

	auto time_start_davidson = std::chrono::high_resolution_clock::now();
	// W was initialized or loaded before Hamiltonian construction.
#ifdef SBD_THRUST
	if( method == 1 ) {
		sbd::Davidson(hii, W, device_mult_pre,
				max_it,max_nb,eps,max_time,sbd_data.cpu_subspace);
	} else {
		sbd::Lanczos(hii, W, device_mult_pre,
				max_it,max_nb,eps,sbd_data.cpu_subspace);
	}
#else
	if( method == 1 ) {
	  sbd::Davidson(hii,ih,jh,hij,len,tasktype,
			adetshift,bdetshift,adet_comm_size,bdet_comm_size,
			W,
			h_comm,b_comm,t_comm,
			max_it,max_nb,bit_length,eps);
	} else if ( method == 3 ) {
	  sbd::Lanczos(hii,ih,jh,hij,len,tasktype,
		       adetshift,bdetshift,adet_comm_size,bdet_comm_size,
		       W,
		       h_comm,b_comm,t_comm,
		       max_it,max_nb,bit_length,eps);
	}
#endif
	auto time_end_davidson = std::chrono::high_resolution_clock::now();
	auto elapsed_davidson_count = std::chrono::duration_cast<std::chrono::microseconds>(time_end_davidson-time_start_davidson).count();
	double elapsed_davidson = 0.000001 * elapsed_davidson_count;
	if( mpi_rank == 0 ) {
	  std::cout << " Elapsed time for davidson " << elapsed_davidson << " (sec) " << std::endl;
	}

	auto time_end_diag = std::chrono::high_resolution_clock::now();
	auto elapsed_diag_count = std::chrono::duration_cast<std::chrono::microseconds>(time_end_diag-time_start_diag).count();
	double elapsed_diag = 0.000001 * elapsed_diag_count;
	if( mpi_rank == 0 ) {
	  std::cout << " Elapsed time for diagonalization " << elapsed_diag << " (sec) " << std::endl;
	}

	/**
	   Evaluation of Hamiltonian expectation value
	*/

	std::vector<double> C(W.size(),0.0);

	auto time_start_mult = std::chrono::high_resolution_clock::now();
#ifdef SBD_THRUST
	thrust::device_vector<double> W_dev(W.size());
	thrust::copy_n(W.begin(), W.size(), W_dev.begin());

	thrust::device_vector<double> C_dev(C.size(), 0.0);

	device_mult_pre.run(hii, W_dev, C_dev);

	thrust::copy_n(C_dev.begin(), C_dev.size(), C.begin());
#else
	sbd::mult(hii,ih,jh,hij,len,
		  tasktype,adetshift,bdetshift,
		  adet_comm_size,bdet_comm_size,
		  W,C,bit_length,h_comm,b_comm,t_comm);
#endif
	auto time_end_mult = std::chrono::high_resolution_clock::now();
	auto elapsed_mult_count = std::chrono::duration_cast<std::chrono::microseconds>(time_end_mult-time_start_mult).count();
	double elapsed_mult = 0.000001 * elapsed_mult_count;
	if( mpi_rank == 0 ) {
	  std::cout << " Elapsed time for mult " << elapsed_mult << " (sec) " << std::endl;
	}

	double E = 0.0;
	sbd::InnerProduct(W,C,E,b_comm);
	std::cout.precision(16);
	if( mpi_rank == 0 ) {
	  std::cout << " Energy = " << E << std::endl;
	}
	energy = E;

      }
#ifdef USE_OMP_OFFLOAD
      // Clean up GPU memory for integrals
#pragma omp target exit data map(delete : I1_ptr[0 : I1_size],                    \
                                          I2_ptr[0 : I2_size],                     \
                                          I2_Direct_ptr[0 : I2_Direct_size],      \
                                          I2_Exchange_ptr[0 : I2_Exchange_size])
#endif

      /**
	 Evaluation of expectation values
      */
      if( do_rdm == 0 ) {

	/**
	   do_rdm == 0: calculation only the diagonal part of 1p-RDM
	 */
	auto time_start_meas = std::chrono::high_resolution_clock::now();

	int p_size = mpi_size_t * mpi_size_h;
	int p_rank = mpi_rank_h * mpi_size_t + mpi_rank_t;
	size_t o_start = 0;
	size_t o_end   = L;
	sbd::get_mpi_range(p_size,p_rank,o_start,o_end);
	size_t o_size = o_end - o_start;
	std::vector<int> oIdx(o_size);
	std::iota(oIdx.begin(),oIdx.end(),o_start);
	std::vector<double> res_density;
	sbd::OccupationDensity(oIdx,W,adet,bdet,bit_length,
			       adet_comm_size,bdet_comm_size,
			       b_comm,res_density);
	std::vector<double> density_rank(2*L,0.0);
	std::vector<double> density_group(2*L,0.0);
	density.resize(2*L,0.0);
	for(size_t io=o_start; io < o_end; io++) {
	  density_rank[2*io]   = res_density[2*(io-o_start)];
	  density_rank[2*io+1] = res_density[2*(io-o_start)+1];
	}
	MPI_Allreduce(density_rank.data(),density_group.data(),2*L,MPI_DOUBLE,MPI_SUM,t_comm);
	MPI_Allreduce(density_group.data(),density.data(),2*L,MPI_DOUBLE,MPI_SUM,h_comm);
	auto time_end_meas = std::chrono::high_resolution_clock::now();
	auto elapsed_meas_count = std::chrono::duration_cast<std::chrono::microseconds>(time_end_meas-time_start_meas).count();
	double elapsed_meas = 0.000001 * elapsed_meas_count;
	if( mpi_rank == 0 ) {
	  std::cout << " Elapsed time for measurement " << elapsed_meas << " (sec) " << std::endl;
	}

      } else {

	/**
	   do_rdm != 0: calculation all one- and two-particle RDM
	 */

	auto time_start_meas = std::chrono::high_resolution_clock::now();
#ifdef SBD_THRUST
	if ( method == 1 || method == 3 ) {
		// for device 1 and 3, does not have CrAn storage
		// so init them here for correlation
		// this is temporary implementaiton
		device_mult.Init(adet, bdet, bit_length, static_cast<size_t>(L),
							adet_comm_size,bdet_comm_size, helper, I0, I1, I2,
							h_comm,b_comm,t_comm,a_comm,
#ifdef SBD_USE_NCCL
							h_nccl_comm, b_nccl_comm, t_nccl_comm, a_nccl_comm,
#endif
							false, sbd_data.max_memory_gb_for_determinants, false);
		device_mult_ready = true;
	}
	{
		SBD_NVTX_RANGE_COLOR("device_mult.correlation", __LINE__);
		init_device_mult();  // not yet initialized on the factored path
		device_mult.correlation(W,
								one_p_rdm,
								two_p_rdm);
	}
#else
	Correlation(W,adet,bdet,bit_length,L,
		    adet_comm_size,bdet_comm_size,
		    helper,
		    h_comm,b_comm,t_comm,
		    one_p_rdm,
		    two_p_rdm);
#endif
	auto time_end_meas = std::chrono::high_resolution_clock::now();
	auto elapsed_meas_count = std::chrono::duration_cast<std::chrono::microseconds>(time_end_meas-time_start_meas).count();
	double elapsed_meas = 0.000001 * elapsed_meas_count;
	density.resize(2*L);
	for(size_t io=0; io < L; io++) {
	  density[2*io+0] = one_p_rdm[0][io+L*io];
	  density[2*io+1] = one_p_rdm[1][io+L*io];
	}

	if( mpi_rank == 0 ) {
	  std::cout << " Elapsed time for measurement " << elapsed_meas << " (sec) " << std::endl;
	  /*
	  for(size_t io=0; io < L; io++) {
	    std::cout << " Occupation density for orbital " << io
		      << ": " << density[2*io]+density[2*io+1]
		      << ", " << density[2*io]
		      << " for alpha, " << density[2*io+1]
		      << " for beta " << std::endl;
	  }
	  */
	}

      }

      /**
	 Evaluation of carry-over bit-strings
       */
      if ( sbd_data.carryover_type == 1 || sbd_data.carryover_type == 2 ) {
	if ( ratio == 0.0 ) {
	  sbd::CarryOverAdet(W,adet,bdet,
			     adet_comm_size,bdet_comm_size,
			     b_comm,co_adet,threshold);
	  sbd::CarryOverBdet(W,adet,bdet,
			     adet_comm_size,bdet_comm_size,
			     b_comm,co_bdet,threshold);
	} else {
	  size_t n_kept_a = static_cast<size_t>(ratio * adet.size());
	  double truncated_weight = 0.0;
	  sbd::CarryOverAdet(W,adet,bdet,
			     adet_comm_size,bdet_comm_size,
			     b_comm,n_kept_a,co_adet,truncated_weight);
	  if( mpi_rank == 0 ) {
	    std::cout << " truncated weight in carry-over for alpha-det = " << truncated_weight << std::endl;
	  }
	  size_t n_kept_b = static_cast<size_t>(ratio * bdet.size());
	  sbd::CarryOverBdet(W,adet,bdet,
			     adet_comm_size,bdet_comm_size,
			     b_comm,n_kept_b,co_bdet,truncated_weight);
	  if( mpi_rank == 0 ) {
	    std::cout << " truncated weight in carry-over for beta-det = " << truncated_weight << std::endl;
	  }
	}
	if( sbd_data.carryover_type == 2 ) {
	  det_vector<size_t, det_kind::half> res_adet;
	  det_vector<size_t, det_kind::half> res_bdet;
	  sbd::SinglesExtendHalfdets(co_adet,co_bdet,bit_length,L,
				     adet_comm_size,bdet_comm_size,b_comm,
				     res_adet,res_bdet);
	  co_adet = res_adet;
	  co_bdet = res_bdet;
	}
      } else if ( sbd_data.carryover_type == 3 ) {
	double total_weight = 0.0;
	sbd::SinglesExtendHalfdets(W,adet,bdet,bit_length,L,
				   adet_comm_size,bdet_comm_size,b_comm,
				   threshold,co_adet,co_bdet,total_weight);
	if( mpi_rank == 0 ) {
	  std::cout << " percentage of wf used in augmentation: "
		    << total_weight*100.0 << std::endl;
	}
      }

      /**
	 Save wavefunctions
       */

      if( savename != std::string("") ) {
	SaveWavefunction(savename,adet,bdet,
			 adet_comm_size,bdet_comm_size,
			 h_comm,b_comm,t_comm,W);
      }

      /**
	 Save wavefunction in matrix form
       */
      if( sbd_data.dump_matrix_form_wf != std::string("") ) {
	SaveMatrixFormWF(sbd_data.dump_matrix_form_wf,
			 bit_length,L,adet,bdet,
			 adet_comm_size,bdet_comm_size,
			 h_comm,b_comm,t_comm,W);
      }

      FreeHelpers(helper);

#ifdef SBD_USE_NCCL
      if (mpi_size_b > 1) {
          ncclCommDestroy(b_nccl_comm);
      }
      if (mpi_size_a > 1) {
          ncclCommDestroy(a_nccl_comm);
      }
#endif

      MPI_Comm_free(&h_comm);
      MPI_Comm_free(&b_comm);
      MPI_Comm_free(&t_comm);
      MPI_Comm_free(&a_comm);
    } // end void diag function

    /**
       Main function to perform the diagonalization for selected basis
       @param[in] comm: communicator
       @param[in] sbd_data: parameters for setup
       @param[in] fcidumpfile: filename for fcidump data
       @param[in] adetfile: bitstrings for alpha-spin orbitals
       @param[in] loadname: load filename for wavefunction data. if string is empty, use HF det as a initial state.
       @param[in] savename: save filename for wavefunction data. if string is empty, do not save.
       @param[out] energy: obtained energy after davidson method
       @param[out] density: diagonal part of 1pRDM for configuration recovery
       @param[out] carryover_bitstrings: dominant bitstrings for alpha-spin orbitals
       @param[out] one_p_rdm: one-particle reduced density matrix if sbd_data.do_rdm != 0
       @param[out] two_p_rdm: two-particle reduced density matrix if sbd_data.do_rdm != 0
     */
    void diag(const MPI_Comm & comm,
	      const SBD & sbd_data,
	      const std::string & fcidumpfile,
	      const std::string & adetfile,
	      const std::string & loadname,
	      const std::string & savename,
	      double & energy,
	      std::vector<double> & density,
	      det_vector<size_t, det_kind::half> & co_adet,
	      det_vector<size_t, det_kind::half> & co_bdet,
	      std::vector<std::vector<double>> & one_p_rdm,
	      std::vector<std::vector<double>> & two_p_rdm) {

      int mpi_master = 0;
      int mpi_rank; MPI_Comm_rank(comm,&mpi_rank);
      int mpi_size; MPI_Comm_size(comm,&mpi_size);


      size_t L;
      size_t N;

      /**
	 Load fcidump data
       */
      sbd::FCIDump fcidump;
      if( mpi_rank == 0 ) {
	fcidump = sbd::LoadFCIDump(fcidumpfile);
      }
      sbd::MpiBcast(fcidump,0,comm);

      for(const auto & [key,value] : fcidump.header) {
	if( key == std::string("NORB") ) {
	  L = std::atoi(value.c_str());
	}
	if( key == std::string("NELEC") ) {
	  N = std::atoi(value.c_str());
	}
      }
      /**
	 Load dets file
       */

      int do_shuffle = sbd_data.do_shuffle;
      det_vector<size_t, det_kind::half> adet;
      det_vector<size_t, det_kind::half> bdet;

      if( mpi_rank == 0 ) {
	sbd::LoadAlphaDets(adetfile,adet,sbd_data.bit_length,L);
	sbd::sort_bitarray(adet);
      }

      if( do_shuffle == 0 ) {
	sbd::MpiBcast(adet,0,comm);
	bdet = adet;
      } else if ( do_shuffle == 1 ) {
	if( mpi_rank == 0 ) {
	  unsigned int seeda = static_cast<unsigned int>(std::chrono::high_resolution_clock::now().time_since_epoch().count());
	  sbd::ShuffleDet(adet,seeda);
	}
	sbd::MpiBcast(adet,0,comm);
	bdet = adet;
      } else if ( do_shuffle == 2 ) {
	if( mpi_rank == 0 ) {
	  unsigned int seeda = static_cast<unsigned int>(std::chrono::high_resolution_clock::now().time_since_epoch().count());
	  bdet = adet;
	  sbd::ShuffleDet(adet,seeda);
	  unsigned int seedb = static_cast<unsigned int>(std::chrono::high_resolution_clock::now().time_since_epoch().count());
	  sbd::ShuffleDet(bdet,seedb);
	}
	sbd::MpiBcast(adet,0,comm);
	sbd::MpiBcast(bdet,0,comm);
      } else if ( do_shuffle == 3 ) {
	if( mpi_rank == 0 ) {
	  unsigned int HitchhikerGuide = 42;
	  sbd::ShuffleDet(adet,HitchhikerGuide);
	}
	sbd::MpiBcast(adet,0,comm);
	bdet = adet;
      } else if ( do_shuffle == 4 ) {
	if( mpi_rank == 0 ) {
	  bdet = adet;
	  unsigned int Taxi = 1729;
	  sbd::ShuffleDet(adet,Taxi);
	  unsigned int Magic = 137;
	  sbd::ShuffleDet(bdet,Magic);
	}
	sbd::MpiBcast(adet,0,comm);
	sbd::MpiBcast(bdet,0,comm);
      }

      diag(comm,sbd_data,fcidump,adet,bdet,
	   loadname,savename,
	   energy,density,co_adet,co_bdet,
	   one_p_rdm,two_p_rdm);

    } // end diag for file-name version


  } // end namespace for tpb (tensor-product basis)

} // end namespace for sbd

#endif
