/**
@file sbd/chemistry/tpb/davidson.h
@brief davidson for parallel task management for distributed basis
Modified by MIQuLab (2026): added the multi-root block Davidson path.
Changes are listed in NOTICE.  Upstream: https://github.com/r-ccs-cms/sbd
*/
#ifndef SBD_CHEMISTRY_TPB_DAVIDSON_H
#define SBD_CHEMISTRY_TPB_DAVIDSON_H

#include "sbd/framework/jacobi.h"
#include "sbd/framework/hp_numeric.h"
#include "sbd/framework/dm_vector.h"

namespace sbd {

/**

   --- b_comm --- color rule: y = const

    o -- o -- o -- o

    o -- o -- o -- o

    o -- o -- o -- o

x = 0    1    2    3

   --- t_comm --- color rule: x = const
                      y
    o    o    o    o  2
    |    |    |    |
    o    o    o    o  1
    |    |    |    |
    o    o    o    o  0
x = 0    1    2    3

   -----------------------

   - h_comm is the communicator in direction
     perpendicular to b_comm times k_comm plane.

 */

/**
   Initializer for the wave function
   @tparam ElemT: Type of elements for the Hamiltonian and the wave functions
   @param[out] W: The wave vector to be initialized.
   @param[in] helper: helper array to construct the Hamiltonian
   @param[in] h_comm: Communicator to split the row-index when performing the Hamiltonian operations
   @param[in] b_comm: Communicator to split the wave function data
   @param[in] t_comm: Communicator to split the operation in column basis when performing the Hamiltonian operations
   @param[in] init: Select type of initial state. init==0 corresponds to the HF solution. init==1 is the random state.
 */


  template <typename ElemT>
  void BasisInitVector(std::vector<ElemT> & W,
		       const std::vector<TaskHelpers> helper,
		       MPI_Comm h_comm,
		       MPI_Comm b_comm,
		       MPI_Comm t_comm,
		       int init,
		       size_t seed) {
    int mpi_rank_h; MPI_Comm_rank(h_comm,&mpi_rank_h);
    int mpi_size_h; MPI_Comm_size(h_comm,&mpi_size_h);
    int mpi_rank_b; MPI_Comm_rank(b_comm,&mpi_rank_b);
    int mpi_size_b; MPI_Comm_size(b_comm,&mpi_size_b);
    int mpi_rank_t; MPI_Comm_rank(t_comm,&mpi_rank_t);
    int mpi_size_t; MPI_Comm_size(t_comm,&mpi_size_t);

    size_t AlphaSize = 0;
    size_t BetaSize  = 0;
    if( helper.size() != 0 ) {
      AlphaSize = helper[0].braAlphaEnd - helper[0].braAlphaStart;
      BetaSize  = helper[0].braBetaEnd  - helper[0].braBetaStart;
    }
    W.resize(AlphaSize*BetaSize,ElemT(0.0));
    if( init == 0 ) { // default = start from fermi sea
      if( mpi_rank_b == 0 ) {
	W[0] = ElemT(1.0);
      }
      MpiBcast(W,0,t_comm);
    } else if ( init == 1 ) {
      if( mpi_rank_t == 0 ) {
	Randomize(seed,W,b_comm,h_comm);
      }
      MpiBcast(W,0,t_comm);
    }
  }

  template <typename ElemT>
  void BasisInitVectorFromDeterminants(
      std::vector<ElemT> & W,
      const det_vector<size_t, det_kind::half> & adet,
      const det_vector<size_t, det_kind::half> & bdet,
      const size_t adet_comm_size, const size_t bdet_comm_size,
      const std::vector<size_t> & requested_adet,
      const std::vector<size_t> & requested_bdet, MPI_Comm b_comm) {
    auto unique_index = [](const auto & basis, const auto & requested,
                           const char * name) {
      const auto match = std::find(basis.begin(), basis.end(), requested);
      if(match == basis.end()) {
        throw std::invalid_argument(
            std::string("initial ") + name + " is not present in the basis");
      }
      if(std::find(std::next(match), basis.end(), requested) != basis.end()) {
        throw std::invalid_argument(
            std::string("initial ") + name +
            " occurs more than once in the basis");
      }
      return static_cast<size_t>(std::distance(basis.begin(), match));
    };

    const size_t ia = unique_index(adet, requested_adet, "alpha determinant");
    const size_t ib = unique_index(bdet, requested_bdet, "beta determinant");
    int mpi_rank_b = 0;
    MPI_Comm_rank(b_comm, &mpi_rank_b);
    const int adet_rank = mpi_rank_b / static_cast<int>(bdet_comm_size);
    const int bdet_rank = mpi_rank_b % static_cast<int>(bdet_comm_size);
    size_t adet_start = 0, adet_end = adet.size();
    size_t bdet_start = 0, bdet_end = bdet.size();
    get_mpi_range(adet_comm_size, adet_rank, adet_start, adet_end);
    get_mpi_range(bdet_comm_size, bdet_rank, bdet_start, bdet_end);
    W.assign((adet_end-adet_start)*(bdet_end-bdet_start), ElemT(0));
    if(adet_start <= ia && ia < adet_end &&
       bdet_start <= ib && ib < bdet_end) {
      W[(ia-adet_start)*(bdet_end-bdet_start) + (ib-bdet_start)] = ElemT(1);
    }
  }

/**
   Initializer for the wave function
   @tparam ElemT: Type of elements for the Hamiltonian and the wave functions
   @param[out] W: The wave vector to be initialized.
   @param[in] adet: Array of bit string for alpha det
   @param[in] bdet: Array of bit string for beta det
   @param[in] adet_comm_size: Number of communicators used to split the adet
   @param[in] bdet_comm_size: Number of communicators used to split the bdet
   @param[in] h_comm: Communicator to split the row-index when performing the Hamiltonian operations
   @param[in] b_comm: Communicator to split the wave function data
   @param[in] t_comm: Communicator to split the operation in column basis when performing the Hamiltonian operations
   @param[in] init: Select type of initial state. init==0 corresponds to the HF solution. init==1 is the random state.
 */


  template <typename ElemT>
  void BasisInitVector(std::vector<ElemT> & W,
		       const det_vector<size_t, det_kind::half> & adet,
		       const det_vector<size_t, det_kind::half> & bdet,
		       const size_t adet_comm_size,
		       const size_t bdet_comm_size,
		       MPI_Comm h_comm,
		       MPI_Comm b_comm,
		       MPI_Comm t_comm,
		       int init,
		       size_t seed) {

    int mpi_rank_h; MPI_Comm_rank(h_comm,&mpi_rank_h);
    int mpi_size_h; MPI_Comm_size(h_comm,&mpi_size_h);
    int mpi_rank_b; MPI_Comm_rank(b_comm,&mpi_rank_b);
    int mpi_size_b; MPI_Comm_size(b_comm,&mpi_size_b);
    int mpi_rank_t; MPI_Comm_rank(t_comm,&mpi_rank_t);
    int mpi_size_t; MPI_Comm_size(t_comm,&mpi_size_t);

    int adet_rank = mpi_rank_b / bdet_comm_size;
    int bdet_rank = mpi_rank_b % bdet_comm_size;
    size_t adet_start = 0;
    size_t adet_end   = adet.size();
    size_t bdet_start = 0;
    size_t bdet_end   = bdet.size();
    get_mpi_range(adet_comm_size,adet_rank,adet_start,adet_end);
    get_mpi_range(bdet_comm_size,bdet_rank,bdet_start,bdet_end);
    size_t adet_size = adet_end-adet_start;
    size_t bdet_size = bdet_end-bdet_start;
    W.resize(adet_size*bdet_size,ElemT(0.0));
    if( init == 0 ) { // default = start from fermi sea
      if( mpi_rank_b == 0 ) {
	W[0] = ElemT(1.0);
      }
    } else if ( init == 1 ) {
      if( mpi_rank_t == 0 ) {
	Randomize(seed,W,b_comm,h_comm);
      }
      MpiBcast(W,0,t_comm);
    }
  }

  /**
     Davidson method for the stored Hamiltonian constructed by the TaskHelpers
     @tparam ElemT: Type of the elements of the Hamiltonian and the wave functions
     @param[in] hii: Diagonal elements for the Hamiltonian matrix
     @param[in] ih: row-index of the off-diagonal term
     @param[in] jh: column-index of the off-diagonal term
     @param[in] hij: Value of elements of off-diagonal term
     @param[in] len: Length of the each (ih[x],jh[x],hij[x])
     @param[in] tasktype: Type of task
     @param[in] adetshift: Shift of ket-side block of alpha-string index
     @param[in] bdetshift: Shift of ket-side block of beta-string index
     @param[in] adet_comm_size: Number of division in alpha-string array
     @param[in] bdet_comm_size: Number of division in beta-string array
     @param[in/out] W: Initial vector in input, ground state wave function in output.
     @param[in] h_comm: Communicator used to cyclicly split the row-index when performing the multiplication of Hamiltonian
     @param[in] b_comm: Communicator to split the wave vector
     @param[in] t_comm: Communicator to split the tasks in column-index when performing the multiplication
     @param[in] max_iteration: Number of maximum interation of the Davidson iteration
     @param[in] num_block: Maximum size of Litz vector space
     @param[in] eps: error torelance (norm of the residual vector)
   */

  template <typename ElemT, typename RealT>
  void Davidson(const std::vector<ElemT> & hii,
		const std::vector<std::vector<size_t*>> & ih,
		const std::vector<std::vector<size_t*>> & jh,
		const std::vector<std::vector<ElemT*>> & hij,
		const std::vector<std::vector<size_t>> & len,
		const std::vector<size_t> & tasktype,
		const std::vector<size_t> & adetshift,
		const std::vector<size_t> & bdetshift,
		const size_t adet_comm_size,
		const size_t bdet_comm_size,
		std::vector<ElemT> & W,
		MPI_Comm h_comm,
		MPI_Comm b_comm,
		MPI_Comm t_comm,
		int max_iteration,
		int num_block,
		size_t bit_length,
		RealT eps) {

    RealT eps_reg = 1.0e-12;

    std::vector<std::vector<ElemT>> C(num_block,W);
    std::vector<std::vector<ElemT>> HC(num_block,W);
    std::vector<ElemT> R(W);
    std::vector<ElemT> dii(hii);
    int mpi_rank_h; MPI_Comm_rank(h_comm,&mpi_rank_h);
    int mpi_size_h; MPI_Comm_size(h_comm,&mpi_size_h);
    int mpi_rank_b; MPI_Comm_rank(b_comm,&mpi_rank_b);
    int mpi_size_b; MPI_Comm_size(b_comm,&mpi_size_b);
    int mpi_rank_t; MPI_Comm_rank(t_comm,&mpi_rank_t);
    int mpi_size_t; MPI_Comm_size(t_comm,&mpi_size_t);

    ElemT * H = (ElemT *) calloc(num_block*num_block,sizeof(ElemT));
    ElemT * U = (ElemT *) calloc(num_block*num_block,sizeof(ElemT));
    RealT * E = (RealT *) malloc(num_block*sizeof(RealT));
    char jobz = 'V';
    char uplo = 'U';
    int nb = num_block;
    MPI_Datatype DataE = GetMpiType<RealT>::MpiT;
    MPI_Datatype DataH = GetMpiType<ElemT>::MpiT;

    GetTotalD(hii,dii,h_comm);

#ifdef SBD_DEBUG_DAVIDSON
    std::cout << " diagonal term at mpi process (h,b,t) = ("
	      << mpi_rank_h << "," << mpi_rank_b << ","
	      << mpi_rank_t << "): ";
    for(size_t id=0; id < std::min(W.size(),static_cast<size_t>(6)); id++) {
      std::cout << " " << dii[id];
    }
    std::cout << std::endl;
#endif

    bool do_continue = true;

    for(int it=0; it < max_iteration; it++) {
#pragma omp parallel for
      for(size_t is=0; is < W.size(); is++) {
	C[0][is] = W[is];
      }

      for(int ib=0; ib < nb; ib++) {

	Zero(HC[ib]);
	mult(hii,ih,jh,hij,len,
	     tasktype,adetshift,bdetshift,adet_comm_size,bdet_comm_size,
	     C[ib],HC[ib],bit_length,h_comm,b_comm,t_comm);

#ifdef SBD_DEBUG_DAVIDSON
	std::cout << " (h,b,t) = ("
		  << mpi_rank_h << "," << mpi_rank_b << ","
		  << mpi_rank_t << "): Hv(" << ib << ") =";
	for(size_t n=0; n < std::min(static_cast<size_t>(6),W.size()); n++) {
	  std::cout << " " << HC[ib][n];
	}
	std::cout << " ... " << HC[ib][W.size()-1] << std::endl;
	std::cout << " (h,b,t) = ("
		  << mpi_rank_h << "," << mpi_rank_b << ","
		  << mpi_rank_t << "):  v(" << ib << ") =";
	for(size_t n=0; n < std::min(static_cast<size_t>(6),W.size()); n++) {
	  std::cout << " " << C[ib][n];
	}
	std::cout << " ... " << C[ib][W.size()-1] << std::endl;
#endif

	for(int jb=0; jb <= ib; jb++) {
	  InnerProduct(C[jb],HC[ib],H[jb+nb*ib],b_comm);
	  H[ib+nb*jb] = Conjugate(H[jb+nb*ib]);
	}
	for(int jb=0; jb <= ib; jb++) {
	  for(int kb=0; kb <= ib; kb++) {
	    U[jb+nb*kb] = H[jb+nb*kb];
	  }
	}

	hp_numeric::MatHeev(jobz,uplo,ib+1,U,nb,E);

	ElemT x = U[0];
#pragma omp parallel for
	for(size_t is=0; is < W.size(); is++) {
	  W[is] = C[0][is] * x;
	}
	x = ElemT(-1.0) * U[0];
#pragma omp parallel for
	for(size_t is=0; is < W.size(); is++) {
	  R[is] = HC[0][is] * x;
	}
	for(int kb=1; kb <= ib; kb++) {
	  x = U[kb];
#pragma omp parallel for
	  for(size_t is=0; is < W.size(); is++) {
	    W[is] += C[kb][is] * x;
	  }
	  x = ElemT(-1.0) * U[kb];
#pragma omp parallel for
	  for(size_t is=0; is < W.size(); is++) {
	    R[is] += HC[kb][is] * x;
	  }
	}
#pragma omp parallel for
	for(size_t is=0; is < W.size(); is++) {
	  R[is] += E[0]*W[is];
	}

	// #ifdef SBD_FUAGKUPATCH
	if (mpi_size_t > 1) MpiAllreduce(W,MPI_SUM,t_comm);
	if (mpi_size_h > 1) MpiAllreduce(W,MPI_SUM,h_comm);
	if (mpi_size_t > 1) MpiAllreduce(R,MPI_SUM,t_comm);
	if (mpi_size_h > 1) MpiAllreduce(R,MPI_SUM,h_comm);
        ElemT volp(1.0/(mpi_size_h*mpi_size_t));
#pragma	omp parallel for
        for(size_t is=0; is < W.size(); is++) {
          W[is] *= volp;
	}
#pragma omp parallel for
	for(size_t is=0; is < R.size(); is++) {
          R[is] *= volp;
	}
	// #endif

	RealT norm_W;
	Normalize(W,norm_W,b_comm);

	RealT norm_R;
	Normalize(R,norm_R,b_comm);

#ifdef SBD_DEBUG_DAVIDSON
	std::cout << " Davidson iteration " << it << "." << ib
		  << " at mpi (h,b,t) = ("
		  << mpi_rank_h << "," << mpi_rank_b << ","
		  << mpi_rank_t << "): (tol=" << norm_R << "):";
	for(int p=0; p < std::min(ib+1,4); p++) {
	  std::cout << " " << E[p];
	}
	std::cout << std::endl;
#else
	if( mpi_rank_h == 0 ) {
	  if( mpi_rank_t == 0 ) {
	    if( mpi_rank_b == 0 ) {
	      std::cout << " Davidson iteration " << it << "." << ib
			<< " (tol=" << norm_R << "):";
	      for(int p=0; p < std::min(ib+1,4); p++) {
		std::cout << " " << E[p];
	      }
	      std::cout << std::endl;
	    }
	  }
	}
#endif

	if( norm_R < eps ) {
	  do_continue = false;
	  break;
	}

	if( ib < nb-1 ) {
	// Determine
#pragma omp parallel for
	  for(size_t is=0; is < W.size(); is++) {
	    if( std::abs(E[0]-dii[is]) > eps_reg ) {
	      C[ib+1][is] = R[is]/(E[0] - dii[is]);
	    } else {
	      C[ib+1][is] = R[is]/(E[0] - dii[is] - eps_reg);
	    }
	  }

	  // Gram-Schmidt orthogonalization
	  for(int kb=0; kb < ib+1; kb++) {
	    ElemT olap;
	    InnerProduct(C[kb],C[ib+1],olap,b_comm);
	    olap *= ElemT(-1.0);
#pragma omp parallel for
	    for(size_t is=0; is < W.size(); is++) {
	      C[ib+1][is] += C[kb][is]*olap;
	    }
	  }

	  RealT norm_C;
	  Normalize(C[ib+1],norm_C,b_comm);

	}
      } // end for(int ib=0; ib < nb; ib++)

      if( !do_continue ) {
	break;
      }

      // Restart with C[0] = W;
#pragma omp parallel for
      for(size_t is=0; is < W.size(); is++) {
	C[0][is] = W[is];
      }

    } // end for(int it=0; it < max_iteration; it++)

    free(H);
    free(U);
    free(E);

  }

  /**
     Davidson method for the direct multiplication using TaskHelpers
     @tparam ElemT: Type of the Hamiltonian and wave functions
     @tparam RealT: Real type of ElemT
     @param[in] hii: Diagonal elements for the Hamiltonian matrix
     @param[in/out] W: Initialized wave function in input. Obtained ground state at output.
     @param[in] adets: bit strings to span the Hilbert space for alpha spins
     @param[in] bdets: bit strings to span the Hilbert space for beta spins
     @param[in] bit_length: Bit length managed by each size_t in adets and bdets
     @param[in] norbs: Overall bit length of alpha-det and beta-det, corresponding to the number of orbitals
     @param[in] adet_comm_size: number of nodes used to split the alpha-dets
     @param[in] bdet_comm_size: number of nodes used to split the beta-dets
     @param[in] helper: TaskHelpers to perform the Hamiltonian operatorations
     @param[in] I0: Constant shift of energy
     @param[in] I1: One-body integrals
     @param[in] I2: Two-body integrals
     @param[in] h_comm: Communicator used to cyclicly split the row-index when performing the multiplication of Hamiltonian
     @param[in] b_comm: Communicator to split the wave vector
     @param[in] t_comm: Communicator to split the tasks in column-index when performing the multiplication
     @param[in] max_iteration: Number of maximum interation of the Davidson iteration
     @param[in] num_block: Maximum size of Litz vector space
     @param[in] eps: error torelance (norm of the residual vector)
  */

  template <typename ElemT, typename RealT>
  void Davidson(const std::vector<ElemT> & hii,
		std::vector<ElemT> & W,
		const det_vector<size_t, det_kind::half> & adets,
		const det_vector<size_t, det_kind::half> & bdets,
		const size_t bit_length,
		const size_t norbs,
		const size_t adet_comm_size,
		const size_t bdet_comm_size,
		const std::vector<TaskHelpers> & helper,
		const ElemT & I0,
		const oneInt<ElemT> & I1,
		const twoInt<ElemT> & I2,
		MPI_Comm h_comm,
		MPI_Comm b_comm,
		MPI_Comm t_comm,
		int max_iteration,
		int num_block,
		RealT eps) {

    RealT eps_reg = 1.0e-12;

    std::vector<std::vector<ElemT>> C(num_block,W);
    std::vector<std::vector<ElemT>> HC(num_block,W);
    std::vector<ElemT> R(W);
    std::vector<ElemT> dii(hii);
    int mpi_rank_h; MPI_Comm_rank(h_comm,&mpi_rank_h);
    int mpi_size_h; MPI_Comm_size(h_comm,&mpi_size_h);
    int mpi_rank_b; MPI_Comm_rank(b_comm,&mpi_rank_b);
    int mpi_size_b; MPI_Comm_size(b_comm,&mpi_size_b);
    int mpi_rank_t; MPI_Comm_rank(t_comm,&mpi_rank_t);
    int mpi_size_t; MPI_Comm_size(t_comm,&mpi_size_t);

    ElemT * H = (ElemT *) calloc(num_block*num_block,sizeof(ElemT));
    ElemT * U = (ElemT *) calloc(num_block*num_block,sizeof(ElemT));
    RealT * E = (RealT *) malloc(num_block*sizeof(RealT));
    char jobz = 'V';
    char uplo = 'U';
    int nb = num_block;
    MPI_Datatype DataE = GetMpiType<RealT>::MpiT;
    MPI_Datatype DataH = GetMpiType<ElemT>::MpiT;

    GetTotalD(hii,dii,h_comm);

#ifdef SBD_DEBUG_DAVIDSON
    std::cout << " diagonal term at mpi process (h,b,t) = ("
	      << mpi_rank_h << "," << mpi_rank_b << ","
	      << mpi_rank_t << "): ";
    for(size_t id=0; id < std::min(W.size(),static_cast<size_t>(6)); id++) {
      std::cout << " " << dii[id];
    }
    std::cout << std::endl;
#endif

    bool do_continue = true;

    for(int it=0; it < max_iteration; it++) {

#pragma omp parallel for
      for(size_t is=0; is < W.size(); is++) {
	C[0][is] = W[is];
      }

      for(int ib=0; ib < nb; ib++) {

	Zero(HC[ib]);
	mult(hii,C[ib],HC[ib],
	     adets,bdets,bit_length,norbs,
	     adet_comm_size,bdet_comm_size,
	     helper,I0,I1,I2,
	     h_comm,b_comm,t_comm);
    ElemT t;
    InnerProduct(HC[ib], HC[ib], t, b_comm);
    std::cout << "  dot(HC) = " << t << std::endl;

#ifdef SBD_DEBUG_DAVIDSON
	std::cout << " (h,b,t) = ("
		  << mpi_rank_h << "," << mpi_rank_b << ","
		  << mpi_rank_t << "): Hv(" << ib << ") =";
	for(size_t n=0; n < std::min(static_cast<size_t>(6),W.size()); n++) {
	  std::cout << " " << HC[ib][n];
	}
	std::cout << " ... " << HC[ib][W.size()-1] << std::endl;
	std::cout << " (h,b,t) = ("
		  << mpi_rank_h << "," << mpi_rank_b << ","
		  << mpi_rank_t << "):  v(" << ib << ") =";
	for(size_t n=0; n < std::min(static_cast<size_t>(6),W.size()); n++) {
	  std::cout << " " << C[ib][n];
	}
	std::cout << " ... " << C[ib][W.size()-1] << std::endl;
#endif

	for(int jb=0; jb <= ib; jb++) {
	  InnerProduct(C[jb],HC[ib],H[jb+nb*ib],b_comm);
	  H[ib+nb*jb] = Conjugate(H[jb+nb*ib]);
	}
	for(int jb=0; jb <= ib; jb++) {
	  for(int kb=0; kb <= ib; kb++) {
	    U[jb+nb*kb] = H[jb+nb*kb];
	  }
	}

	hp_numeric::MatHeev(jobz,uplo,ib+1,U,nb,E);

	ElemT x = U[0];
#pragma omp parallel for
	for(size_t is=0; is < W.size(); is++) {
	  W[is] = C[0][is] * x;
	}
	x = ElemT(-1.0) * U[0];
#pragma omp parallel for
	for(size_t is=0; is < W.size(); is++) {
	  R[is] = HC[0][is] * x;
	}
	for(int kb=1; kb <= ib; kb++) {
	  x = U[kb];
#pragma omp parallel for
	  for(size_t is=0; is < W.size(); is++) {
	    W[is] += C[kb][is] * x;
	  }
	  x = ElemT(-1.0) * U[kb];
#pragma omp parallel for
	  for(size_t is=0; is < W.size(); is++) {
	    R[is] += HC[kb][is] * x;
	  }
	}
#pragma omp parallel for
	for(size_t is=0; is < W.size(); is++) {
	  R[is] += E[0]*W[is];
	}

	// #ifdef SBD_FUAGKUPATCH
	if (mpi_size_t > 1) MpiAllreduce(W,MPI_SUM,t_comm);
	if (mpi_size_h > 1) MpiAllreduce(W,MPI_SUM,h_comm);
	if (mpi_size_t > 1) MpiAllreduce(R,MPI_SUM,t_comm);
	if (mpi_size_h > 1) MpiAllreduce(R,MPI_SUM,h_comm);
        ElemT volp(1.0/(mpi_size_h*mpi_size_t));
#pragma	omp parallel for
        for(size_t is=0; is < W.size(); is++) {
          W[is] *= volp;
	}
#pragma omp parallel for
	for(size_t is=0; is < R.size(); is++) {
          R[is] *= volp;
	}
	// #endif
	RealT norm_W;
	Normalize(W,norm_W,b_comm);

	RealT norm_R;
	Normalize(R,norm_R,b_comm);

#ifdef SBD_DEBUG_DAVIDSON
	std::cout << " Davidson iteration " << it << "." << ib
		  << " at mpi (h,b,t) = ("
		  << mpi_rank_h << "," << mpi_rank_b << ","
		  << mpi_rank_t << "): (tol=" << norm_R << "):";
	for(int p=0; p < std::min(ib+1,4); p++) {
	  std::cout << " " << E[p];
	}
	std::cout << std::endl;
#else
	if( mpi_rank_h == 0 ) {
	  if( mpi_rank_t == 0 ) {
	    if( mpi_rank_b == 0  ) {
	      std::cout << " Davidson iteration " << it << "." << ib
			<< " (tol=" << norm_R << "):";
	      for(int p=0; p < std::min(ib+1,4); p++) {
		std::cout << " " << E[p];
	      }
	      std::cout << std::endl;
	    }
	  }
	}
#endif

	if( norm_R < eps ) {
	  do_continue = false;
	  break;
	}

	if( ib < nb-1 ) {
	// Determine
#pragma omp parallel for
	  for(size_t is=0; is < W.size(); is++) {
	    if( std::abs(E[0]-dii[is]) > eps_reg ) {
	      C[ib+1][is] = R[is]/(E[0] - dii[is]);
	    } else {
	      C[ib+1][is] = R[is]/(E[0] - dii[is] - eps_reg);
	    }
	  }

	  // Gram-Schmidt orthogonalization
	  for(int kb=0; kb < ib+1; kb++) {
	    ElemT olap;
	    InnerProduct(C[kb],C[ib+1],olap,b_comm);
	    olap *= ElemT(-1.0);
#pragma omp parallel for
	    for(size_t is=0; is < W.size(); is++) {
	      C[ib+1][is] += C[kb][is]*olap;
	    }
	  }

	  RealT norm_C;
	  Normalize(C[ib+1],norm_C,b_comm);

	}
      } // end for(int ib=0; ib < nb; ib++)

      if( !do_continue ) {
	break;
      }

      // Restart with C[0] = W;
#pragma omp parallel for
      for(size_t is=0; is < W.size(); is++) {
	C[0][is] = W[is];
      }

    } // end for(int it=0; it < max_iteration; it++)

    free(H);
    free(U);
    free(E);

  }

#ifndef SBD_THRUST
  /**
     Davidson method for the direct multiplication using TaskHelpers, specialized for the SQD loop calculation.
     @tparam ElemT: Type of the Hamiltonian and wave functions
     @tparam RealT: Real type of ElemT
     @param[in] hii: Diagonal elements for the Hamiltonian matrix
     @param[in/out] W: Initialized wave function in input. Obtained ground state at output.
     @param[in] adets: bit strings to span the Hilbert space for alpha spins
     @param[in] bdets: bit strings to span the Hilbert space for beta spins
     @param[in] bit_length: Bit length managed by each size_t in adets and bdets
     @param[in] norbs: Overall bit length of alpha-det and beta-det, corresponding to the number of orbitals
     @param[in] adet_comm_size: number of nodes used to split the alpha-dets
     @param[in] bdet_comm_size: number of nodes used to split the beta-dets
     @param[in] helper: TaskHelpers to perform the Hamiltonian operatorations
     @param[in] I0: Constant shift of energy
     @param[in] I1: One-body integrals
     @param[in] I2: Two-body integrals
     @param[in] h_comm: Communicator used to cyclicly split the row-index when performing the multiplication of Hamiltonian
     @param[in] b_comm: Communicator to split the wave vector
     @param[in] t_comm: Communicator to split the tasks in column-index when performing the multiplication
     @param[in] max_iteration: Number of maximum interation of the Davidson iteration
     @param[in] num_block: Maximum size of Litz vector space
     @param[in] eps: error torelance (norm of the residual vector)
     @param[in] max_time: Maximum time allowed to perform the calculation
   */

  template <typename ElemT, typename RealT>
  void Davidson(const std::vector<ElemT> & hii,
		std::vector<ElemT> & W,
		const det_vector<size_t, det_kind::half> & adets,
		const det_vector<size_t, det_kind::half> & bdets,
		const size_t bit_length,
		const size_t norbs,
		const size_t adet_comm_size,
		const size_t bdet_comm_size,
		const std::vector<TaskHelpers> & helper,
		const ElemT & I0,
		const oneInt<ElemT> & I1,
		const twoInt<ElemT> & I2,
		MPI_Comm h_comm,
		MPI_Comm b_comm,
		MPI_Comm t_comm,
		int max_iteration,
		int num_block,
		RealT eps,
		RealT max_time) {

    RealT eps_reg = 1.0e-12;

    std::vector<std::vector<ElemT>> C(num_block,W);
    std::vector<std::vector<ElemT>> HC(num_block,W);
    std::vector<ElemT> R(W);
    std::vector<ElemT> dii(hii);
    int mpi_rank_h; MPI_Comm_rank(h_comm,&mpi_rank_h);
    int mpi_size_h; MPI_Comm_size(h_comm,&mpi_size_h);
    int mpi_rank_b; MPI_Comm_rank(b_comm,&mpi_rank_b);
    int mpi_size_b; MPI_Comm_size(b_comm,&mpi_size_b);
    int mpi_rank_t; MPI_Comm_rank(t_comm,&mpi_rank_t);
    int mpi_size_t; MPI_Comm_size(t_comm,&mpi_size_t);

    ElemT * H = (ElemT *) calloc(num_block*num_block,sizeof(ElemT));
    ElemT * U = (ElemT *) calloc(num_block*num_block,sizeof(ElemT));
    RealT * E = (RealT *) malloc(num_block*sizeof(RealT));
    char jobz = 'V';
    char uplo = 'U';
    int nb = num_block;
    MPI_Datatype DataE = GetMpiType<RealT>::MpiT;
    MPI_Datatype DataH = GetMpiType<ElemT>::MpiT;

    GetTotalD(hii,dii,h_comm);

#ifdef SBD_DEBUG_DAVIDSON
    std::cout << " diagonal term at mpi process (h,b,t) = ("
	      << mpi_rank_h << "," << mpi_rank_b << ","
	      << mpi_rank_t << "): ";
    for(size_t id=0; id < std::min(W.size(),static_cast<size_t>(6)); id++) {
      std::cout << " " << dii[id];
    }
    std::cout << std::endl;
#endif

    bool do_continue = true;

    std::vector<double> onestep_times(num_block*max_iteration,0.0);
    auto start_time = std::chrono::high_resolution_clock::now();

    for(int it=0; it < max_iteration; it++) {

#pragma omp parallel for
      for(size_t is=0; is < W.size(); is++) {
	C[0][is] = W[is];
      }

      for(int ib=0; ib < nb; ib++) {

	auto step_start = std::chrono::high_resolution_clock::now();

	Zero(HC[ib]);
	mult(hii,C[ib],HC[ib],
	     adets,bdets,bit_length,norbs,
	     adet_comm_size,bdet_comm_size,
	     helper,I0,I1,I2,
	     h_comm,b_comm,t_comm);

#ifdef SBD_DEBUG_DAVIDSON
	std::cout << " (h,b,t) = ("
		  << mpi_rank_h << "," << mpi_rank_b << ","
		  << mpi_rank_t << "): Hv(" << ib << ") =";
	for(size_t n=0; n < std::min(static_cast<size_t>(6),W.size()); n++) {
	  std::cout << " " << HC[ib][n];
	}
	std::cout << " ... " << HC[ib][W.size()-1] << std::endl;
	std::cout << " (h,b,t) = ("
		  << mpi_rank_h << "," << mpi_rank_b << ","
		  << mpi_rank_t << "):  v(" << ib << ") =";
	for(size_t n=0; n < std::min(static_cast<size_t>(6),W.size()); n++) {
	  std::cout << " " << C[ib][n];
	}
	std::cout << " ... " << C[ib][W.size()-1] << std::endl;
#endif

	for(int jb=0; jb <= ib; jb++) {
	  InnerProduct(C[jb],HC[ib],H[jb+nb*ib],b_comm);
	  H[ib+nb*jb] = Conjugate(H[jb+nb*ib]);
	}
	for(int jb=0; jb <= ib; jb++) {
	  for(int kb=0; kb <= ib; kb++) {
	    U[jb+nb*kb] = H[jb+nb*kb];
	  }
	}

#ifdef SBD_NO_LAPACK
	hp_numeric::JacobiHeev(ib+1,U,nb,E);
#else
	hp_numeric::MatHeev(jobz,uplo,ib+1,U,nb,E);
#endif

	ElemT x = U[0];
#pragma omp parallel for
	for(size_t is=0; is < W.size(); is++) {
	  W[is] = C[0][is] * x;
	}
	x = ElemT(-1.0) * U[0];
#pragma omp parallel for
	for(size_t is=0; is < W.size(); is++) {
	  R[is] = HC[0][is] * x;
	}
	for(int kb=1; kb <= ib; kb++) {
	  x = U[kb];
#pragma omp parallel for
	  for(size_t is=0; is < W.size(); is++) {
	    W[is] += C[kb][is] * x;
	  }
	  x = ElemT(-1.0) * U[kb];
#pragma omp parallel for
	  for(size_t is=0; is < W.size(); is++) {
	    R[is] += HC[kb][is] * x;
	  }
	}
#pragma omp parallel for
	for(size_t is=0; is < W.size(); is++) {
	  R[is] += E[0]*W[is];
	}

	/**
	   Patch for stability on Fugaku
	 */
	// #ifdef SBD_FUAGKUPATCH
	if (mpi_size_t > 1) MpiAllreduce(W,MPI_SUM,t_comm);
	if (mpi_size_h > 1) MpiAllreduce(W,MPI_SUM,h_comm);
	if (mpi_size_t > 1) MpiAllreduce(R,MPI_SUM,t_comm);
	if (mpi_size_h > 1) MpiAllreduce(R,MPI_SUM,h_comm);
        ElemT volp(1.0/(mpi_size_h*mpi_size_t));
#pragma	omp parallel for
        for(size_t is=0; is < W.size(); is++) {
          W[is] *= volp;
	}
#pragma omp parallel for
	for(size_t is=0; is < R.size(); is++) {
          R[is] *= volp;
	}
	// #endif

	RealT norm_W;
	Normalize(W,norm_W,b_comm);

	RealT norm_R;
	Normalize(R,norm_R,b_comm);

#ifdef SBD_DEBUG_DAVIDSON
	std::cout << " Davidson iteration " << it << "." << ib
		  << " at mpi (h,b,t) = ("
		  << mpi_rank_h << "," << mpi_rank_b << ","
		  << mpi_rank_t << "): (tol=" << norm_R << "):";
	for(int p=0; p < std::min(ib+1,4); p++) {
	  std::cout << " " << E[p];
	}
	std::cout << std::endl;
#else
	if( mpi_rank_h == 0 ) {
	  if( mpi_rank_t == 0 ) {
	    if( mpi_rank_b == 0 ) {
	      std::cout << " Davidson iteration " << it << "." << ib
			<< " (tol=" << norm_R << "):";
	      for(int p=0; p < std::min(ib+1,4); p++) {
		std::cout << " " << E[p];
	      }
	      std::cout << std::endl;
	    }
	  }
	}
#endif

	if( norm_R < eps ) {
	  do_continue = false;
	  break;
	}

	if( ib < nb-1 ) {
	// Determine
#pragma omp parallel for
	  for(size_t is=0; is < W.size(); is++) {
	    if( std::abs(E[0]-dii[is]) > eps_reg ) {
	      C[ib+1][is] = R[is]/(E[0] - dii[is]);
	    } else {
	      C[ib+1][is] = R[is]/(E[0] - dii[is] - eps_reg);
	    }
	  }

	  // Gram-Schmidt orthogonalization
	  for(int kb=0; kb < ib+1; kb++) {
	    ElemT olap;
	    InnerProduct(C[kb],C[ib+1],olap,b_comm);
	    olap *= ElemT(-1.0);
#pragma omp parallel for
	    for(size_t is=0; is < W.size(); is++) {
	      C[ib+1][is] += C[kb][is]*olap;
	    }
	  }

	  RealT norm_C;
	  Normalize(C[ib+1],norm_C,b_comm);

	}

	auto step_end = std::chrono::high_resolution_clock::now();
	onestep_times[it*nb+ib] = std::chrono::duration<double>(step_end-step_start).count();
	double ave_time_per_step = 0.0;
	for(int ks=0; ks <= it*nb+ib; ks++) {
	  ave_time_per_step += onestep_times[ks];
	}
	ave_time_per_step /= (it*nb+ib+1);

	auto current_time = std::chrono::high_resolution_clock::now();
	double total_elapsed = std::chrono::duration<double>(current_time - start_time).count();
	double predicted_next_end = total_elapsed + ave_time_per_step;
	if( mpi_rank_h == 0 ) {
	  if( mpi_rank_t == 0 ) {
	    MPI_Bcast(&predicted_next_end,1,MPI_DOUBLE,0,b_comm);
	  }
	  MPI_Bcast(&predicted_next_end,1,MPI_DOUBLE,0,t_comm);
	}
	MPI_Bcast(&predicted_next_end,1,MPI_DOUBLE,0,h_comm);

	if( predicted_next_end > max_time ) {
	  do_continue = false;
          if (mpi_rank_h + mpi_rank_t + mpi_rank_b == 0) std::cerr << "halting iterations due to max_time limit" << std::endl;
	  break;
	}


      } // end for(int ib=0; ib < nb; ib++)

      if( !do_continue ) {
	break;
      }

      // Restart with C[0] = W;
#pragma omp parallel for
      for(size_t is=0; is < W.size(); is++) {
	C[0][is] = W[is];
      }

    } // end for(int it=0; it < max_iteration; it++)

    free(H);
    free(U);
    free(E);

  }

  /**
     Block Davidson method for the direct multiplication using TaskHelpers,
     specialized for the SQD loop calculation.  Converges the lowest `nroots`
     eigenpairs SIMULTANEOUSLY.

     The single-root Davidson above is left untouched.  With nroots == 1 this
     routine performs the same algebra, so it can be cross-checked against it.

     Four differences from the single-root routine matter numerically:

       - `nroots` correction vectors are added per subspace step, each
         preconditioned with ITS OWN Ritz value E[r].  Preconditioning every
         correction with E[0] converges only the ground state.

       - Gram-Schmidt runs TWICE against the whole subspace.  One pass is not
         enough once several roots are converging together: their corrections
         become nearly parallel and the subspace matrix goes singular.  The
         target application here is a conical intersection, where the two
         lowest roots can be ~1e-4 Ha apart, so this is the expected case
         rather than an edge case.

       - A correction whose norm collapses under orthogonalisation is DROPPED
         rather than normalised, which would amplify round-off into the
         subspace.  The block therefore shrinks adaptively, so the subspace
         size `m` is tracked explicitly instead of being (ib+1)*nroots.

       - Convergence is on the LARGEST residual over the roots, not on root 0.

     @tparam ElemT: Type of the Hamiltonian and wave functions
     @tparam RealT: Real type of ElemT
     @param[in] hii: Diagonal elements for the Hamiltonian matrix
     @param[in/out] W: `nroots` initialized wave functions in, converged
                       eigenvectors out (resized if shorter than nroots)
     @param[out] evals: the `nroots` lowest eigenvalues, ascending
     @param[in] nroots: number of eigenpairs to converge
     @param[in] adets: bit strings to span the Hilbert space for alpha spins
     @param[in] bdets: bit strings to span the Hilbert space for beta spins
     @param[in] bit_length: Bit length managed by each size_t in adets and bdets
     @param[in] norbs: Overall bit length of alpha-det and beta-det
     @param[in] adet_comm_size: number of nodes used to split the alpha-dets
     @param[in] bdet_comm_size: number of nodes used to split the beta-dets
     @param[in] helper: TaskHelpers to perform the Hamiltonian operatorations
     @param[in] I0: Constant shift of energy
     @param[in] I1: One-body integrals
     @param[in] I2: Two-body integrals
     @param[in] h_comm: Communicator for the cyclic row-index split in mult
     @param[in] b_comm: Communicator to split the wave vector
     @param[in] t_comm: Communicator to split the tasks in column-index
     @param[in] max_iteration: Number of maximum restarts
     @param[in] num_block: Subspace depth in BLOCKS; the subspace holds up to
                           num_block*nroots vectors
     @param[in] eps: error torelance (norm of the largest residual vector)
     @param[in] max_time: Maximum time allowed to perform the calculation
   */

  template <typename ElemT, typename RealT>
  void BlockDavidson(const std::vector<ElemT> & hii,
		     std::vector<std::vector<ElemT> > & W,
		     std::vector<RealT> & evals,
		     const int nroots,
		     const det_vector<size_t, det_kind::half> & adets,
		     const det_vector<size_t, det_kind::half> & bdets,
		     const size_t bit_length,
		     const size_t norbs,
		     const size_t adet_comm_size,
		     const size_t bdet_comm_size,
		     const std::vector<TaskHelpers> & helper,
		     const ElemT & I0,
		     const oneInt<ElemT> & I1,
		     const twoInt<ElemT> & I2,
		     MPI_Comm h_comm,
		     MPI_Comm b_comm,
		     MPI_Comm t_comm,
		     int max_iteration,
		     int num_block,
		     RealT eps,
		     RealT max_time) {

    RealT eps_reg = 1.0e-12;
    // Relative threshold below which an orthogonalised correction counts as
    // linearly dependent on the existing subspace and is discarded.
    RealT drop_tol = 1.0e-8;

    if( W.empty() ) {
      throw std::runtime_error("BlockDavidson: W must contain at least one "
			       "initialised vector to size the subspace.");
    }
    const int nr = std::max(1,nroots);
    const int nvec_max = std::max(num_block,2) * nr;
    /**
       A caller that supplies MORE than one starting vector is warm-starting
       (sbdiag.h loads them from <loadname>_root<r>).  Loaded vectors can be
       blind to a state the previous space described poorly -- measured: three
       vectors saved in the ethylene 3e-3 space and loaded into the 1e-3 space
       converged root 2 onto the triplet at -77.69771 and MISSED the singlet at
       -77.69984 that a cold start finds, while roots 0 and 1 were exact.  It is
       the same trap as PySCF's last root, and it passes every residual test,
       because the wrong state is a genuine eigenpair.  A cold start is immune
       because its random vectors overlap every state.  So a warm start gets
       n_guard random vectors in its FIRST subspace: it keeps the head start of
       the loaded vectors and restores the overlap a cold start has, for one
       extra H*v each.  Later restarts reseed from Ritz vectors only.
     */
    const bool warm_start = W.size() > 1;
    const int n_guard = warm_start ? 1 : 0;
    if( static_cast<int>(W.size()) < nr ) W.resize(nr,W[0]);
    evals.assign(nr,RealT(0));

    std::vector<std::vector<ElemT> > C(nvec_max,W[0]);
    std::vector<std::vector<ElemT> > HC(nvec_max,W[0]);
    std::vector<std::vector<ElemT> > R(nr,W[0]);
    std::vector<ElemT> dii(hii);

    int mpi_rank_h; MPI_Comm_rank(h_comm,&mpi_rank_h);
    int mpi_size_h; MPI_Comm_size(h_comm,&mpi_size_h);
    int mpi_rank_b; MPI_Comm_rank(b_comm,&mpi_rank_b);
    int mpi_size_b; MPI_Comm_size(b_comm,&mpi_size_b);
    int mpi_rank_t; MPI_Comm_rank(t_comm,&mpi_rank_t);
    int mpi_size_t; MPI_Comm_size(t_comm,&mpi_size_t);

    ElemT * H = (ElemT *) calloc(nvec_max*nvec_max,sizeof(ElemT));
    ElemT * U = (ElemT *) calloc(nvec_max*nvec_max,sizeof(ElemT));
    RealT * E = (RealT *) malloc(nvec_max*sizeof(RealT));
    char jobz = 'V';
    char uplo = 'U';
    const int ld = nvec_max;

    GetTotalD(hii,dii,h_comm);

    // Orthonormalise C[k] against C[0..k-1] with a second pass, and return the
    // norm it had after orthogonalisation.  The norm is computed explicitly
    // rather than via Normalize() so that a collapsed vector can be rejected
    // BEFORE dividing by it.
    auto orthonormalize = [&](int k) -> RealT {
      for(int pass=0; pass < 2; pass++) {
	for(int j=0; j < k; j++) {
	  ElemT olap;
	  InnerProduct(C[j],C[k],olap,b_comm);
	  olap *= ElemT(-1.0);
#pragma omp parallel for
	  for(size_t is=0; is < C[k].size(); is++) {
	    C[k][is] += C[j][is]*olap;
	  }
	}
      }
      ElemT self;
      InnerProduct(C[k],C[k],self,b_comm);
      RealT nrm = std::sqrt(std::abs(self));
      if( nrm < drop_tol ) return nrm;
      ElemT inv = ElemT(1.0/nrm);
#pragma omp parallel for
      for(size_t is=0; is < C[k].size(); is++) {
	C[k][is] *= inv;
      }
      return nrm;
    };

    // W and R are replicated over h_comm and t_comm, so any vector built
    // independently per rank must be made consistent across those replicas
    // before it is used.  Same sum-and-average as the iteration body.
    auto replicate = [&](std::vector<ElemT> & v) {
      if (mpi_size_t > 1) MpiAllreduce(v,MPI_SUM,t_comm);
      if (mpi_size_h > 1) MpiAllreduce(v,MPI_SUM,h_comm);
      ElemT volp(1.0/(mpi_size_h*mpi_size_t));
#pragma omp parallel for
      for(size_t is=0; is < v.size(); is++) {
	v[is] *= volp;
      }
    };

    // Fill C[k] with a deterministic pseudo-random vector.  A caller with only
    // one converged guess (the usual case: the app has a single W) cannot supply
    // `nroots` independent starts, and seeding the block with copies of one
    // vector would leave every root but the first to be dropped as linearly
    // dependent.  A plain LCG is used so no <random> dependency is introduced
    // and the sequence is reproducible run to run.
    auto random_fill = [&](int k, uint64_t tag) {
      uint64_t x = 88172645463325252ULL ^ tag;
      for(size_t is=0; is < C[k].size(); is++) {
	x ^= x << 13; x ^= x >> 7; x ^= x << 17;
	double u = static_cast<double>(x >> 11) / 9007199254740992.0;
	C[k][is] = ElemT(2.0*u - 1.0);
      }
      replicate(C[k]);
    };

    bool converged = false;
    auto start_time = std::chrono::high_resolution_clock::now();

    for(int it=0; it < max_iteration && !converged; it++) {

      // Restart: seed the subspace with the current Ritz vectors.
      int m = 0;
      for(int r=0; r < nr; r++) {
#pragma omp parallel for
	for(size_t is=0; is < W[r].size(); is++) {
	  C[m][is] = W[r][is];
	}
	if( orthonormalize(m) >= drop_tol ) m++;
      }
      // Top the block up if the caller supplied fewer independent vectors than
      // roots -- and, on a warm start's first pass, add the guard vectors (see
      // n_guard above).  Later restarts reseed from converged Ritz vectors, which
      // are orthonormal by construction.
      const int m_target = nr + ((it == 0) ? n_guard : 0);
      for(int attempt=0; m < m_target && attempt < 4*m_target; attempt++) {
	random_fill(m,static_cast<uint64_t>(1+attempt+7*m));
	if( orthonormalize(m) >= drop_tol ) m++;
      }
      if( m == 0 ) break;

      int m_done = 0;

      while( m > m_done ) {

	auto step_start = std::chrono::high_resolution_clock::now();

	// H*C for the newly added vectors only
	for(int k=m_done; k < m; k++) {
	  Zero(HC[k]);
	  mult(hii,C[k],HC[k],
	       adets,bdets,bit_length,norbs,
	       adet_comm_size,bdet_comm_size,
	       helper,I0,I1,I2,
	       h_comm,b_comm,t_comm);
	}

	// subspace matrix: new columns only
	for(int k=m_done; k < m; k++) {
	  for(int j=0; j <= k; j++) {
	    InnerProduct(C[j],HC[k],H[j+ld*k],b_comm);
	    H[k+ld*j] = Conjugate(H[j+ld*k]);
	  }
	}
	m_done = m;

	for(int j=0; j < m; j++) {
	  for(int k=0; k < m; k++) {
	    U[j+ld*k] = H[j+ld*k];
	  }
	}

#ifdef SBD_NO_LAPACK
	hp_numeric::JacobiHeev(m,U,ld,E);
#else
	hp_numeric::MatHeev(jobz,uplo,m,U,ld,E);
#endif

	// A drop can leave the subspace smaller than nroots; only the roots the
	// subspace can actually support are formed this step.
	const int nrr = std::min(nr,m);
	RealT max_res = RealT(0);
	std::vector<RealT> res_norm(nrr,RealT(0));

	for(int r=0; r < nrr; r++) {
	  ElemT x = U[0+ld*r];
#pragma omp parallel for
	  for(size_t is=0; is < W[r].size(); is++) {
	    W[r][is] = C[0][is] * x;
	  }
	  x = ElemT(-1.0) * U[0+ld*r];
#pragma omp parallel for
	  for(size_t is=0; is < R[r].size(); is++) {
	    R[r][is] = HC[0][is] * x;
	  }
	  for(int k=1; k < m; k++) {
	    x = U[k+ld*r];
#pragma omp parallel for
	    for(size_t is=0; is < W[r].size(); is++) {
	      W[r][is] += C[k][is] * x;
	    }
	    x = ElemT(-1.0) * U[k+ld*r];
#pragma omp parallel for
	    for(size_t is=0; is < R[r].size(); is++) {
	      R[r][is] += HC[k][is] * x;
	    }
	  }
#pragma omp parallel for
	  for(size_t is=0; is < R[r].size(); is++) {
	    R[r][is] += E[r]*W[r][is];
	  }

	  /**
	     Same replication patch as the single-root routine: W and R are
	     replicated over h_comm and t_comm, so they are summed and averaged.
	   */
	  if (mpi_size_t > 1) MpiAllreduce(W[r],MPI_SUM,t_comm);
	  if (mpi_size_h > 1) MpiAllreduce(W[r],MPI_SUM,h_comm);
	  if (mpi_size_t > 1) MpiAllreduce(R[r],MPI_SUM,t_comm);
	  if (mpi_size_h > 1) MpiAllreduce(R[r],MPI_SUM,h_comm);
	  ElemT volp(1.0/(mpi_size_h*mpi_size_t));
#pragma omp parallel for
	  for(size_t is=0; is < W[r].size(); is++) {
	    W[r][is] *= volp;
	  }
#pragma omp parallel for
	  for(size_t is=0; is < R[r].size(); is++) {
	    R[r][is] *= volp;
	  }

	  RealT norm_W;
	  Normalize(W[r],norm_W,b_comm);
	  RealT norm_R;
	  Normalize(R[r],norm_R,b_comm);

	  evals[r] = E[r];
	  res_norm[r] = norm_R;
	  if( norm_R > max_res ) max_res = norm_R;
	}

	if( mpi_rank_h == 0 && mpi_rank_t == 0 && mpi_rank_b == 0 ) {
	  std::cout << " BlockDavidson iteration " << it << "." << m
		    << " (nroots=" << nrr << ", max_res=" << max_res << "):";
	  for(int r=0; r < nrr; r++) {
	    std::cout << " " << E[r];
	  }
	  std::cout << std::endl;
	}

	if( max_res < eps ) {
	  converged = true;
	  break;
	}

	if( m >= nvec_max ) break;	// subspace full: restart

	// Expand: one preconditioned correction per root, each with its OWN
	// Ritz value.
	int added = 0;
	for(int r=0; r < nrr && m < nvec_max; r++) {
	  /**
	     Root locking.  A converged root's residual is at round-off, so its
	     preconditioned correction is noise; normalising it would inject that
	     noise into the subspace and push the OTHER roots' residuals back up.
	     Observed directly before this was added: with nroots=2 on N2, root 0
	     converged to 1e-13 and root 1's residual then drifted from 1.1e-6 up
	     to 4.5e-6 as the sweep continued.  Skip converged roots.
	   */
	  if( res_norm[r] < eps ) continue;
#pragma omp parallel for
	  for(size_t is=0; is < C[m].size(); is++) {
	    if( std::abs(E[r]-dii[is]) > eps_reg ) {
	      C[m][is] = R[r][is]/(E[r] - dii[is]);
	    } else {
	      C[m][is] = R[r][is]/(E[r] - dii[is] - eps_reg);
	    }
	  }
	  if( orthonormalize(m) >= drop_tol ) {
	    m++;
	    added++;
	  }
	}
	if( added == 0 ) break;		// cannot expand: restart

	auto step_end = std::chrono::high_resolution_clock::now();
	double step_time = std::chrono::duration<double>(step_end-step_start).count();
	double total_elapsed =
	  std::chrono::duration<double>(step_end-start_time).count();
	double predicted_next_end = total_elapsed + step_time;
	MPI_Bcast(&predicted_next_end,1,MPI_DOUBLE,0,b_comm);
	MPI_Bcast(&predicted_next_end,1,MPI_DOUBLE,0,t_comm);
	MPI_Bcast(&predicted_next_end,1,MPI_DOUBLE,0,h_comm);
	if( predicted_next_end > max_time ) {
	  if( mpi_rank_h == 0 && mpi_rank_t == 0 && mpi_rank_b == 0 ) {
	    std::cout << " BlockDavidson stopped on the time budget after "
		      << total_elapsed << " sec." << std::endl;
	  }
	  converged = true;
	  break;
	}

      } // end while( m > m_done )

    } // end for(int it=0; it < max_iteration; it++)

    free(H);
    free(U);
    free(E);

  }
#endif	// SBD_THRUST


}

#endif
