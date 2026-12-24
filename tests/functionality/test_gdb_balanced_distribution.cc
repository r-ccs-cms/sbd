#include "sbd/sbd.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

// redistribution_balanced_bra_a on a basis whose determinants are concentrated
// on one alpha string. Runs on any number of ranks (the Makefile uses 4).
// Argument: number of orbitals, 8 (one word per determinant, default) or 70
// (three words); the row width of det_vector is fixed per process.
int main(int argc, char ** argv) {
  MPI_Init(&argc, &argv);
  int rank = 0, size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  bool ok = true;

  constexpr size_t ALPHA_MASK = 0x5555555555555555ULL;
  constexpr size_t bit_length = 64;

  try {
    // Exercise the exact int boundary without allocating metadata buffers.
    const size_t limit = static_cast<size_t>(std::numeric_limits<int>::max());
    std::vector<int> counts, displs;
    ok = ok && sbd::detail::checked_bra_metadata_layout({0, limit, 0}, counts, displs) == limit;
    ok = ok && counts == std::vector<int>({0, static_cast<int>(limit), 0});
    ok = ok && displs == std::vector<int>({0, 0, static_cast<int>(limit)});
    ok = ok && sbd::detail::checked_bra_metadata_layout({}, counts, displs) == 0;
    for (const auto& sizes : std::vector<std::vector<size_t>>{
             {limit + 1}, {limit, 1}, {limit / 2 + 1, limit / 2 + 1},
             {std::numeric_limits<size_t>::max()}}) {
      bool rejected = false;
      try { sbd::detail::checked_bra_metadata_layout(sizes, counts, displs); }
      catch (const std::overflow_error&) { rejected = true; }
      ok = ok && rejected;
    }
    // Only rank zero has an oversized count: all ranks see it and reject.
    const size_t mine = rank == 0 ? limit + 1 : 0;
    std::vector<size_t> sizes(size);
    MPI_Allgather(&mine, 1, SBD_MPI_SIZE_T, sizes.data(), 1, SBD_MPI_SIZE_T, MPI_COMM_WORLD);
    bool rejected = false;
    try { sbd::detail::checked_bra_metadata_layout(sizes, counts, displs); }
    catch (const std::overflow_error&) { rejected = true; }
    ok = ok && rejected;

    const size_t norb = (argc > 1) ? std::strtoul(argv[1], nullptr, 10) : 8;
    struct Case {
      size_t norb;
      std::vector<size_t> alpha_orbitals;   // one alpha electron
      std::vector<size_t> beta_orbitals;    // two beta electrons from these
    };
    const std::vector<Case> cases{
        {8, {0, 1, 2, 3, 4, 5, 6, 7}, {0, 1, 2, 3, 4, 5, 6, 7}},
        {70, {0, 5, 10, 33, 34, 64, 65, 69}, {0, 1, 2, 3, 64, 65, 66, 69}},
    };

    bool found = false;
    for(const auto & c : cases) {
      if(c.norb != norb) continue;
      found = true;
      const size_t total_bit_length = 2 * c.norb;
      const size_t clen = (total_bit_length + bit_length - 1) / bit_length;
      sbd::det_vector<size_t>::init_elem_size(clen);

      auto make_determinant = [&](size_t a, size_t b1, size_t b2) {
        std::vector<size_t> d(clen, 0);
        for(size_t p : {2 * a, 2 * b1 + 1, 2 * b2 + 1})
          d[p / bit_length] |= size_t(1) << (p % bit_length);
        return d;
      };
      // the first alpha string has every beta pair, the others three each
      std::vector<std::vector<size_t>> pairs;
      for(size_t i = 0; i < c.beta_orbitals.size(); ++i)
        for(size_t j = i + 1; j < c.beta_orbitals.size(); ++j)
          pairs.push_back({c.beta_orbitals[i], c.beta_orbitals[j]});
      std::vector<std::vector<size_t>> expected;
      std::vector<size_t> per_alpha;
      for(size_t ai = 0; ai < c.alpha_orbitals.size(); ++ai) {
        const size_t n_pairs = (ai == 0) ? pairs.size() : 3;
        for(size_t pi = 0; pi < n_pairs; ++pi)
          expected.push_back(make_determinant(c.alpha_orbitals[ai], pairs[pi][0], pairs[pi][1]));
        per_alpha.push_back(n_pairs);
      }
      const size_t total = expected.size();
      const size_t max_per_alpha = *std::max_element(per_alpha.begin(), per_alpha.end());

      auto alpha_key = [&](const std::vector<size_t> & d) {
        std::vector<size_t> k(clen);
        for(size_t w = 0; w < clen; ++w) k[w] = d[w] & ALPHA_MASK;
        return k;
      };
      auto key_less = [&](const std::vector<size_t> & x, const std::vector<size_t> & y) {
        for(size_t w = clen; w-- > 0;) {
          if(x[w] != y[w]) return x[w] < y[w];
        }
        return false;
      };

      auto local_input = [&](bool distributed) {
        sbd::det_vector<size_t> basis;
        for(size_t i = 0; i < expected.size(); ++i) {
          const int owner = distributed ? static_cast<int>((7 * i) % size) : 0;
          if(rank == owner) basis.emplace_back(expected[i]);
        }
        return basis;
      };

      std::vector<size_t> first_counts;
      for(const bool distributed : {false, true}) {
        sbd::det_vector<size_t> basis = local_input(distributed);
        sbd::redistribution_balanced_bra_a(basis, bit_length, total_bit_length, MPI_COMM_WORLD);

        // sorted for the kernels
        for(size_t i = 1; i < basis.size(); ++i)
          ok = ok && sbd::less_from_back(basis[i-1], basis[i]);

        // every determinant exactly once over all ranks
        std::vector<int> seen(total, 0);
        for(size_t i = 0; i < basis.size(); ++i) {
          std::vector<size_t> d(basis[i].begin(), basis[i].end());
          const auto it = std::find(expected.begin(), expected.end(), d);
          ok = ok && it != expected.end();
          if(it != expected.end()) seen[it - expected.begin()] += 1;
        }
        std::vector<int> global_seen(total, 0);
        MPI_Allreduce(seen.data(), global_seen.data(), static_cast<int>(total), MPI_INT, MPI_SUM,
                      MPI_COMM_WORLD);
        for(int s : global_seen) ok = ok && s == 1;

        // contiguous, disjoint alpha ranges in ascending rank order:
        // [min alpha key, max alpha key] of every rank, gathered on all ranks
        std::vector<size_t> lo(clen, ~size_t(0)), hi(clen, 0);
        bool has = !basis.empty();
        for(size_t i = 0; i < basis.size(); ++i) {
          std::vector<size_t> d(basis[i].begin(), basis[i].end());
          const auto k = alpha_key(d);
          if(i == 0 || key_less(k, lo)) lo = k;
          if(i == 0 || key_less(hi, k)) hi = k;
        }
        std::vector<size_t> mine(2 * clen + 1);
        std::copy(lo.begin(), lo.end(), mine.begin());
        std::copy(hi.begin(), hi.end(), mine.begin() + clen);
        mine[2 * clen] = has ? 1 : 0;
        std::vector<size_t> all(mine.size() * size);
        MPI_Allgather(mine.data(), static_cast<int>(mine.size()), SBD_MPI_SIZE_T, all.data(),
                      static_cast<int>(mine.size()), SBD_MPI_SIZE_T, MPI_COMM_WORLD);
        std::vector<size_t> prev_hi;
        for(int r = 0; r < size; ++r) {
          const size_t * e = &all[r * mine.size()];
          if(!e[2 * clen]) continue;
          std::vector<size_t> r_lo(e, e + clen), r_hi(e + clen, e + 2 * clen);
          if(!prev_hi.empty()) ok = ok && key_less(prev_hi, r_lo);
          prev_hi = r_hi;
        }

        // balanced by determinant count; no empty rank when there are enough alpha strings
        const size_t n_local = basis.size();
        std::vector<size_t> counts(size);
        MPI_Allgather(&n_local, 1, SBD_MPI_SIZE_T, counts.data(), 1, SBD_MPI_SIZE_T,
                      MPI_COMM_WORLD);
        const double mean = static_cast<double>(total) / size;
        for(size_t n : counts) {
          ok = ok && std::abs(static_cast<double>(n) - mean) < static_cast<double>(max_per_alpha);
          if(c.alpha_orbitals.size() >= static_cast<size_t>(size)) ok = ok && n > 0;
        }
        // the layout does not depend on where the determinants started
        if(first_counts.empty()) first_counts = counts;
        else ok = ok && first_counts == counts;

        // never worse than equal-bra-a
        sbd::det_vector<size_t> eq = local_input(distributed);
        sbd::redistribution_equal_bra_a(eq, bit_length, total_bit_length, MPI_COMM_WORLD);
        size_t n_eq = eq.size(), max_eq = 0, max_bal = 0;
        MPI_Allreduce(&n_eq, &max_eq, 1, SBD_MPI_SIZE_T, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&n_local, &max_bal, 1, SBD_MPI_SIZE_T, MPI_MAX, MPI_COMM_WORLD);
        ok = ok && max_bal <= max_eq;
        if(rank == 0) {
          std::cout << "  norb " << c.norb << (distributed ? " (distributed input)" : "")
                    << ": determinants per rank";
          for(size_t n : counts) std::cout << " " << n;
          std::cout << " (max " << max_bal << ", equal-bra-a max " << max_eq << ")" << std::endl;
        }
      }
    }
    if(!found) throw std::invalid_argument("norb must be 8 or 70, got " + std::to_string(norb));
  } catch(const std::exception & error) {
    std::cerr << "rank " << rank << ": " << error.what() << std::endl;
    ok = false;
  }

  int local_ok = ok ? 1 : 0;
  int global_ok = 0;
  MPI_Allreduce(&local_ok, &global_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if(rank == 0) {
    std::cout << "GDB balanced-bra-a redistribution: "
              << (global_ok ? "PASS" : "FAIL") << std::endl;
  }
  MPI_Finalize();
  return global_ok ? 0 : 1;
}
