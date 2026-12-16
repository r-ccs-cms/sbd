#include "sbd/sbd.h"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

// MpiSlide with more than INT_MAX elements. Opt-in (SBD_LARGE_TESTS=1): each
// rank holds two vectors of 2^31 + 3 uint32 values, about 17 GB per rank.
// Run on two or more ranks; without SBD_LARGE_TESTS=1 the test reports SKIP.
int main(int argc, char ** argv) {
  MPI_Init(&argc, &argv);
  int rank = 0, size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);

  const char * opt = std::getenv("SBD_LARGE_TESTS");
  if(opt == nullptr || std::string(opt) != "1" || size < 2) {
    if(rank == 0) {
      std::cout << "MpiSlide above INT_MAX elements: SKIP (needs SBD_LARGE_TESTS=1 and "
                << "at least two ranks)" << std::endl;
    }
    MPI_Finalize();
    return 0;
  }

  bool ok = true;
  try {
    const size_t n = static_cast<size_t>(std::numeric_limits<int>::max()) + 4;
    auto value = [](size_t i, int r) {
      return static_cast<uint32_t>(i * 2654435761u + static_cast<size_t>(r) * 40503u);
    };
    std::vector<uint32_t> a(n), b;
#pragma omp parallel for
    for(size_t i = 0; i < n; ++i) a[i] = value(i, rank);

    sbd::MpiSlide(a, b, 1, MPI_COMM_WORLD);

    const int source = (size + rank - 1) % size;
    size_t bad = (b.size() == n) ? 0 : 1;
    if(bad == 0) {
#pragma omp parallel for reduction(+:bad)
      for(size_t i = 0; i < n; ++i) bad += (b[i] != value(i, source));
    }
    ok = (bad == 0);
    if(!ok) {
      std::cerr << "rank " << rank << ": received " << b.size() << " of " << n
                << " elements, " << bad << " wrong" << std::endl;
    }
  } catch(const std::exception & error) {
    std::cerr << "rank " << rank << ": " << error.what() << std::endl;
    ok = false;
  }

  int local_ok = ok ? 1 : 0;
  int global_ok = 0;
  MPI_Allreduce(&local_ok, &global_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if(rank == 0) {
    std::cout << "MpiSlide above INT_MAX elements: " << (global_ok ? "PASS" : "FAIL")
              << std::endl;
  }
  MPI_Finalize();
  return global_ok ? 0 : 1;
}
