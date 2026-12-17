/**
 * @file test_spin_penalty.cc
 * @brief Unit tests for the optional S^2 level-shift penalty.
 *
 * Expected values in spin_penalty_golden.h are elements of lam*(S^2 - ss),
 * generated from an S^2 term list that reproduces pyscf.fci.spin_op.contract_ss
 * to 0.0 across nine (norb, nelec) sectors, so the penalty is checked against
 * the physics rather than against a second copy of the same formula.
 *
 * Needs no MPI and no integrals.
 */

#include "sbd/chemistry/basic/spin_penalty.h"
#include "spin_penalty_golden.h"
#include "utils.h"

#include <vector>

using namespace sbd;

namespace {

/// Pack a bit mask into SBD's word layout for a given bit_length.
std::vector<size_t> det_from_mask(unsigned long long mask, size_t bit_length,
                                  size_t num_spin_orbitals) {
  std::vector<size_t> det((num_spin_orbitals + bit_length - 1) / bit_length, 0);
  for (size_t bit = 0; bit < num_spin_orbitals; bit++) {
    if ((mask >> bit) & 1ULL) {
      det[bit / bit_length] |= (size_t(1) << (bit % bit_length));
    }
  }
  return det;
}

SpinPenalty penalty(int na, int nb, double ss, double lam) {
  SpinPenalty sp;
  sp.lam = lam;
  sp.ss = ss;
  sp.na = na;
  sp.nb = nb;
  return sp;
}

void test_against_reference() {
  int nonzero = 0;
  for (const auto &c : kDiagCases) {
    const auto sp = penalty(c.na, c.nb, c.ss, kSpinPenaltyLam);
    const auto det = det_from_mask(c.mask, 64, 2 * size_t(c.L));
    TEST_ASSERT(approx_equal(SpinPenaltyDiag(det, 64, size_t(c.L), sp),
                             c.expected, 1e-12));
  }
  for (const auto &c : kAlphaBetaCases) {
    const auto sp = penalty(c.na, c.nb, c.ss, kSpinPenaltyLam);
    const auto det = det_from_mask(c.bra, 64, 2 * size_t(c.L));
    TEST_ASSERT(approx_equal(
        SpinPenaltyAlphaBeta(det, 64, c.crA, c.crB, c.anA, c.anB, sp),
        c.expected, 1e-12));
    if (c.expected > 1e-14 || c.expected < -1e-14) {
      nonzero++;
    }
  }
  // Guards the data: a table of zeros would pass everything above.
  TEST_ASSERT(nonzero > 5);
}

/// The same determinant must give the same answer however it is packed.
void test_bit_length_invariant() {
  for (const auto &c : kAlphaBetaCases) {
    const auto sp = penalty(c.na, c.nb, c.ss, kSpinPenaltyLam);
    for (size_t bl : {size_t(8), size_t(16), size_t(20), size_t(32)}) {
      const auto det = det_from_mask(c.bra, bl, 2 * size_t(c.L));
      TEST_ASSERT(approx_equal(
          SpinPenaltyAlphaBeta(det, bl, c.crA, c.crB, c.anA, c.anB, sp),
          c.expected, 1e-12));
    }
  }
  for (const auto &c : kDiagCases) {
    const auto sp = penalty(c.na, c.nb, c.ss, kSpinPenaltyLam);
    for (size_t bl : {size_t(8), size_t(16), size_t(20), size_t(32)}) {
      const auto det = det_from_mask(c.mask, bl, 2 * size_t(c.L));
      TEST_ASSERT(approx_equal(SpinPenaltyDiag(det, bl, size_t(c.L), sp),
                               c.expected, 1e-12));
    }
  }
}

/// lam == 0 must return exact zero, so an unpenalized run is bit-identical.
void test_inactive_is_exactly_zero() {
  const auto off = penalty(2, 2, 0.0, 0.0);
  TEST_ASSERT(!off.active());
  for (const auto &c : kDiagCases) {
    const auto det = det_from_mask(c.mask, 64, 2 * size_t(c.L));
    TEST_ASSERT(SpinPenaltyDiag(det, 64, size_t(c.L), off) == 0.0);
  }
  for (const auto &c : kAlphaBetaCases) {
    const auto det = det_from_mask(c.bra, 64, 2 * size_t(c.L));
    TEST_ASSERT(
        SpinPenaltyAlphaBeta(det, 64, c.crA, c.crB, c.anA, c.anB, off) == 0.0);
  }
}

/// S^2 connects only hops that exchange one pair of spatial orbitals.
void test_zero_off_the_pattern() {
  const auto sp = penalty(2, 2, 0.0, kSpinPenaltyLam);
  const auto det = det_from_mask(0b00001111ULL, 64, 8);
  // alpha 0->2 with beta 0->2: both hops move the same way, not an exchange.
  TEST_ASSERT(SpinPenaltyAlphaBeta(det, 64, 4, 5, 0, 1, sp) == 0.0);
  // alpha 0->2 with beta 1->3: unrelated spatial orbitals.
  TEST_ASSERT(SpinPenaltyAlphaBeta(det, 64, 4, 7, 0, 3, sp) == 0.0);
}

/// The linear form is only valid up to PySCF's own threshold.
void test_linear_form_threshold() {
  TEST_ASSERT(penalty(2, 2, 0.0, 1.0).linear_form_is_valid());
  TEST_ASSERT(!penalty(2, 2, 2.0, 1.0).linear_form_is_valid());
  TEST_ASSERT(penalty(3, 1, 2.0, 1.0).linear_form_is_valid());
  TEST_ASSERT(!penalty(3, 1, 6.0, 1.0).linear_form_is_valid());
  TEST_ASSERT(penalty(1, 3, 2.0, 1.0).linear_form_is_valid());
  TEST_ASSERT(penalty(3, 2, 0.75, 1.0).linear_form_is_valid());
  TEST_ASSERT(!penalty(3, 2, 3.75, 1.0).linear_form_is_valid());
}

} // namespace

int main() {
  std::vector<TestResult> results;
  results.push_back(run_test("against lam*(S^2-ss)", test_against_reference));
  results.push_back(run_test("bit_length invariant", test_bit_length_invariant));
  results.push_back(run_test("lam = 0 is exactly zero",
                             test_inactive_is_exactly_zero));
  results.push_back(run_test("zero off the pattern", test_zero_off_the_pattern));
  results.push_back(run_test("linear form threshold",
                             test_linear_form_threshold));

  int failed = 0;
  for (const auto &result : results) {
    if (!result.passed) {
      failed++;
      std::cout << "x FAIL: " << result.name << " (" << result.error_msg
                << ")\n";
    } else {
      std::cout << "+ PASS: " << result.name << "\n";
    }
  }
  std::cout << results.size() - failed << "/" << results.size()
            << " test groups passed\n";
  return (failed == 0) ? 0 : 1;
}
