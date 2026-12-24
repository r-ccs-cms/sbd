/**
@file sbd/chemistry/basic/spin_penalty.h
@brief Optional S^2 level-shift penalty, H + lam*(S^2 - ss)

In a fixed (N_alpha, N_beta) sector S^2 is a constant plus one two-body term:

  S^2 = [n_b + Sz(Sz+1)]*I - sum_pq a+(p,beta) a+(q,alpha) a(p,alpha) a(q,beta)

At p == q that is diagonal (SpinPenaltyDiag). At p != q it is one alpha hop
p->q with one beta hop q->p, which is the alpha-beta excitation class the
solvers already enumerate (SpinPenaltyAlphaBeta), so the penalty needs no new
enumeration and no two-electron integrals of its own. lam == 0 returns exact
zero from both, so an unpenalized run is bit-identical.

Spin orbitals are interleaved as elsewhere in SBD: 2p alpha, 2p+1 beta.
*/
#ifndef SBD_CHEMISTRY_BASIC_SPIN_PENALTY_H
#define SBD_CHEMISTRY_BASIC_SPIN_PENALTY_H

#include <cmath>
#include <cstddef>
#include "sbd/chemistry/basic/determinants.h"

namespace sbd {

/// Linear S^2 penalty, valid only for the electron sector it was built for.
struct SpinPenalty {
  double lam = 0.0; ///< Weight. 0 disables the penalty.
  double ss = 0.0;  ///< Target S^2 = s(s+1). 0 is a singlet, 2 a triplet.
  int na = 0;       ///< Alpha electrons of the sector.
  int nb = 0;       ///< Beta electrons of the sector.

  bool active() const { return lam != 0.0; }

  /// Whether the linear form can reach ss. Above the lowest spin of the sector
  /// it lowers the contaminants instead of raising them, so the solve converges
  /// to the wrong spin for any lam; PySCF switches to (S^2-ss)^2 at the same
  /// threshold, and that form is four-body. |Sz| here, unlike constant().
  bool linear_form_is_valid() const {
    const double z = std::abs(0.5 * (na - nb));
    return ss < z * (z + 1.0) + 0.1;
  }
};

/// Diagonal part of lam*(S^2 - ss), to add to the ZeroExcite element.
template <typename DetT>
inline double SpinPenaltyDiag(const DetT &det, const size_t bit_length,
                              const size_t L, const SpinPenalty &sp) {
  if (!sp.active()) {
    return 0.0;
  }
  int ndouble = 0;
  for (size_t p = 0; p < L; p++) {
    if (getocc(det, bit_length, int(2 * p)) &&
        getocc(det, bit_length, int(2 * p + 1))) {
      ndouble++;
    }
  }
  // The scalar part of lam*(S^2 - ss); Sz is signed here, unlike in
  // linear_form_is_valid().
  const double z = 0.5 * (sp.na - sp.nb);
  return sp.lam * (sp.nb + z * (z + 1.0) - sp.ss) - sp.lam * ndouble;
}

/// Off-diagonal part, for one alpha single (anA->crA) with one beta single
/// (anB->crB), to add to the TwoExcite element of that class. Nonzero only when
/// the two hops exchange one pair of spatial orbitals. Takes the same indices in
/// the same order as TwoExcite and reuses its parity, so the two cannot drift.
template <typename DetT>
inline double SpinPenaltyAlphaBeta(const DetT &det, const size_t bit_length,
                                   const int crA, const int crB, const int anA,
                                   const int anB, const SpinPenalty &sp) {
  if (!sp.active()) {
    return 0.0;
  }
  if (crA / 2 != anB / 2 || anA / 2 != crB / 2) {
    return 0.0;
  }
  const int I = std::min(crA, crB), J = std::max(crA, crB);
  const int A = std::min(anA, anB), B = std::max(anA, anB);
  double sgn = 1.0;
  parity(det, bit_length, std::min(I, A), std::max(I, A), sgn);
  parity(det, bit_length, std::min(J, B), std::max(J, B), sgn);
  if (A > J || B < I) {
    sgn = -sgn;
  }
  // TwoExcite forms Value(A,I,B,J) - Value(A,J,B,I). One index of each pair is
  // alpha and the other beta, so exactly one ordering pairs equal spins, and
  // which one it is sets the sign.
  return sgn * (A % 2 == I % 2 ? -sp.lam : sp.lam);
}

/// Alpha and beta electron counts of a determinant. Every determinant of a
/// sector has the same counts, so any one of them gives the sector's.
template <typename DetT>
inline void DetElectrons(const DetT &det, const size_t bit_length,
                         const size_t L, int &na, int &nb) {
  na = 0;
  nb = 0;
  for (size_t p = 0; p < L; p++) {
    if (getocc(det, bit_length, int(2 * p))) {
      na++;
    }
    if (getocc(det, bit_length, int(2 * p + 1))) {
      nb++;
    }
  }
}

} // end namespace sbd

#endif // SBD_CHEMISTRY_BASIC_SPIN_PENALTY_H
