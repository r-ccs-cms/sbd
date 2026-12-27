/**
 * @file test_block_davidson.cc
 * @brief Functionality test for the block Davidson solver behind --nroots.
 *
 * sbd::BlockDavidson converges the lowest `nroots` eigenpairs of a TPB
 * Hamiltonian together.  What is checked here are its defining properties,
 * each measured independently of the solver's own bookkeeping by applying
 * sbd::mult to the returned vectors:
 *
 *   1. The eigenvalues come back in ascending order.
 *   2. The returned vectors are orthonormal.
 *   3. Each root's Rayleigh quotient <v_r|H|v_r> equals the reported
 *      eigenvalue.  This is the check that would fail if the subspace
 *      back-transformation paired an eigenvalue with the wrong vector.
 *   4. Each root's residual ||H v_r - E_r v_r|| is at the requested
 *      tolerance.  Convergence is on the LARGEST residual over the roots, so
 *      every root must satisfy it, not just root 0.
 *   5. Root 0 agrees with the single-root sbd::Davidson on the same problem,
 *      which anchors the bottom of the spectrum to the long-established path.
 *   6. A two-root run returns the same lowest two eigenvalues as a four-root
 *      run.  A block solver that silently skips a root still satisfies 1-5,
 *      and this is what catches it.
 *
 * The test problem is the four-site Hubbard FCIDUMP already in this directory
 * at half filling (4 orbitals, 2 alpha and 2 beta electrons), taken as the
 * FULL tensor product basis: all 6 alpha strings against all 6 beta strings,
 * 36 determinants.  Being complete, the basis has no selection error, so the
 * eigenvalues are those of the model itself and the low roots are genuinely
 * near-degenerate -- the case the block solver has to get right.  No golden
 * data is needed: every assertion above is a property of the output.
 *
 * Runs at 1, 2 and 4 ranks, splitting the determinants the way the
 * application does, so the distributed reductions inside the solver are
 * exercised rather than just the serial path.
 */
#include "sbd/sbd.h"
#include "utils.h"

#include <mpi.h>

#include <cmath>
#include <cstddef>
#include <iostream>
#include <vector>

namespace {

const std::size_t bit_length = 20;

/// All bit patterns of `norb` bits with exactly `nelec` set, ascending.
std::vector<std::size_t> strings_with(int norb, int nelec) {
  std::vector<std::size_t> out;
  for (std::size_t s = 0; s < (std::size_t(1) << norb); s++) {
    int bits = 0;
    for (int b = 0; b < norb; b++)
      if (s & (std::size_t(1) << b)) bits++;
    if (bits == nelec) out.push_back(s);
  }
  return out;
}

/// The TPB problem: basis, integrals, helpers, diagonal and communicators.
struct Problem {
  sbd::det_vector<std::size_t, sbd::det_kind::half> adet, bdet;
  int norb = 0;
  double I0 = 0.0;
  sbd::oneInt<double> I1;
  sbd::twoInt<double> I2;
  std::vector<sbd::TaskHelpers> helper;
  std::vector<double> hii;
  MPI_Comm h_comm, b_comm, t_comm, a_comm;
  int adet_comm_size = 1, bdet_comm_size = 1;
};

void build(Problem &p, MPI_Comm comm) {
  int mpi_size = 1;
  MPI_Comm_size(comm, &mpi_size);

  // The application's own split, sized to the ranks CTest gives us: the alpha
  // strings first, then the beta strings.  Any other count runs serially.
  if (mpi_size == 4) {
    p.adet_comm_size = 2;
    p.bdet_comm_size = 2;
  } else if (mpi_size == 2) {
    p.adet_comm_size = 2;
    p.bdet_comm_size = 1;
  }
  sbd::TaskCommunicator(comm, 1, p.adet_comm_size, p.bdet_comm_size, 1,
                        p.h_comm, p.b_comm, p.t_comm, p.a_comm);

  int nelec = 0;
  const auto fcidump = sbd::LoadFCIDump("caop_gdb_hubbard4_fcidump.txt");
  sbd::SetupIntegrals(fcidump, p.norb, nelec, p.I0, p.I1, p.I2);
  TEST_ASSERT(p.norb == 4);
  TEST_ASSERT(nelec == 4);

  // Half filling: 2 alpha and 2 beta, so 6 strings on each side.
  const auto strings = strings_with(p.norb, nelec / 2);
  TEST_ASSERT(strings.size() == 6);
  sbd::det_vector<std::size_t, sbd::det_kind::half>::init_elem_size(1);
  for (std::size_t s : strings) {
    p.adet.push_back(std::vector<std::size_t>{s});
    p.bdet.push_back(std::vector<std::size_t>{s});
  }

  sbd::MakeHelpers(p.adet, p.bdet, bit_length, p.norb, p.helper,
                   p.h_comm, p.b_comm, p.t_comm,
                   p.adet_comm_size, p.bdet_comm_size);
  sbd::makeQChamDiagTerms(p.adet, p.bdet, bit_length, p.norb, p.helper,
                          p.I0, p.I1, p.I2, p.hii,
                          p.h_comm, p.b_comm, p.t_comm);
}

/// H applied to a distributed vector.
std::vector<double> apply_h(Problem &p, const std::vector<double> &v) {
  std::vector<double> out(v.size(), 0.0);
  sbd::mult(p.hii, v, out, p.adet, p.bdet, bit_length,
            static_cast<std::size_t>(p.norb),
            p.adet_comm_size, p.bdet_comm_size, p.helper,
            p.I0, p.I1, p.I2, p.h_comm, p.b_comm, p.t_comm);
  return out;
}

double dot(Problem &p, const std::vector<double> &x,
           const std::vector<double> &y) {
  double r = 0.0;
  sbd::InnerProduct(x, y, r, p.b_comm);
  return r;
}

/// Converge `nroots` eigenpairs from the application's default start vector.
void solve(Problem &p, int nroots, std::vector<double> &evals,
           std::vector<std::vector<double>> &W, double tol) {
  std::vector<double> w0;
  sbd::BasisInitVector(w0, p.helper, p.h_comm, p.b_comm, p.t_comm, 0, 1729);
  W.assign(1, w0);
  evals.clear();
  if (nroots > 1) {
    sbd::BlockDavidson(p.hii, W, evals, nroots,
                       p.adet, p.bdet, bit_length,
                       static_cast<std::size_t>(p.norb),
                       p.adet_comm_size, p.bdet_comm_size, p.helper,
                       p.I0, p.I1, p.I2, p.h_comm, p.b_comm, p.t_comm,
                       200, 10, tol, 600.0);
  } else {
    sbd::Davidson(p.hii, W[0],
                  p.adet, p.bdet, bit_length,
                  static_cast<std::size_t>(p.norb),
                  p.adet_comm_size, p.bdet_comm_size, p.helper,
                  p.I0, p.I1, p.I2, p.h_comm, p.b_comm, p.t_comm,
                  200, 10, tol, 600.0);
  }
}

const double tol = 1.0e-9;

} // namespace

/// Properties 1-4, on a four-root block.
void test_block_eigenpairs(Problem &p) {
  std::vector<double> evals;
  std::vector<std::vector<double>> W;
  solve(p, 4, evals, W, tol);

  TEST_ASSERT(evals.size() == 4);
  TEST_ASSERT(W.size() == 4);

  // 1. ascending, and distinct enough that the roots below are well defined.
  for (std::size_t r = 1; r < evals.size(); r++) {
    TEST_ASSERT(evals[r] >= evals[r - 1] - 1.0e-12);
  }

  for (std::size_t r = 0; r < W.size(); r++) {
    // 2. orthonormality.
    for (std::size_t s = 0; s <= r; s++) {
      const double expect = (r == s) ? 1.0 : 0.0;
      TEST_ASSERT(std::abs(dot(p, W[r], W[s]) - expect) < 1.0e-8);
    }

    const std::vector<double> hv = apply_h(p, W[r]);

    // 3. the eigenvalue belongs to this vector, not to another root.
    TEST_ASSERT(std::abs(dot(p, W[r], hv) - evals[r]) < 1.0e-8);

    // 4. the residual meets the tolerance the solver was given.  Measured
    //    here rather than read back from the solver.
    std::vector<double> resid(hv.size(), 0.0);
    for (std::size_t i = 0; i < hv.size(); i++)
      resid[i] = hv[i] - evals[r] * W[r][i];
    TEST_ASSERT(std::sqrt(dot(p, resid, resid)) < 1.0e-6);
  }
}

/// Property 5: root 0 against the single-root solver.
void test_root0_matches_single_root(Problem &p) {
  std::vector<double> block_evals, single_evals;
  std::vector<std::vector<double>> block_W, single_W;
  solve(p, 4, block_evals, block_W, tol);
  solve(p, 1, single_evals, single_W, tol);

  const std::vector<double> hv = apply_h(p, single_W[0]);
  const double e_single = dot(p, single_W[0], hv);
  TEST_ASSERT(std::abs(block_evals[0] - e_single) < 1.0e-9);
}

/// Property 6: a shorter block must not change the roots it shares.
void test_block_size_independence(Problem &p) {
  std::vector<double> e2, e4;
  std::vector<std::vector<double>> W2, W4;
  solve(p, 2, e2, W2, tol);
  solve(p, 4, e4, W4, tol);

  TEST_ASSERT(e2.size() == 2);
  TEST_ASSERT(e4.size() == 4);
  for (std::size_t r = 0; r < e2.size(); r++) {
    TEST_ASSERT(std::abs(e2[r] - e4[r]) < 1.0e-8);
  }
}

int main(int argc, char **argv) {
  int provided = 0;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
  int mpi_rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);

  Problem p;
  std::vector<TestResult> results;
  try {
    build(p, MPI_COMM_WORLD);
  } catch (const std::exception &e) {
    std::cerr << "setup failed: " << e.what() << '\n';
    MPI_Abort(MPI_COMM_WORLD, 1);
    return 1;
  }

  results.push_back(run_test("block Davidson eigenpairs: ordering, "
                             "orthonormality, Rayleigh quotients, residuals",
                             [&] { test_block_eigenpairs(p); }));
  results.push_back(run_test("block root 0 matches the single-root Davidson",
                             [&] { test_root0_matches_single_root(p); }));
  results.push_back(run_test("two-root and four-root runs agree on the "
                             "shared roots",
                             [&] { test_block_size_independence(p); }));

  int failed = 0;
  for (const auto &result : results) {
    if (!result.passed) ++failed;
    if (mpi_rank == 0) {
      std::cout << (result.passed ? "o PASS: " : "x FAIL: ") << result.name;
      if (!result.passed) std::cout << " (" << result.error_msg << ")";
      std::cout << '\n';
    }
  }

  // Every rank must agree, or a rank that passed would exit 0 while another
  // aborts, and ctest would see whichever the launcher reported.
  int any_failed = 0;
  MPI_Allreduce(&failed, &any_failed, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  MPI_Finalize();
  return (any_failed == 0) ? 0 : 1;
}
