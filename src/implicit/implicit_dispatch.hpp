#pragma once

// C/C++
#include <cstdint>

// torch
#include <ATen/TensorIterator.h>
#include <ATen/native/DispatchStub.h>

//! the VIC device helpers called from a kernel: always inlined under nvcc.
//! The cell kernels run under torch's launch_legacy_kernel bounds (128
//! threads, 4 blocks per SM: at most 128 registers), and a helper emitted as
//! a separate device function must fit the caller's cap; inlined, ptxas
//! spills instead. Host builds: a plain inline (no change to the arithmetic)
#ifdef __CUDACC__
#define VIC_FORCEINLINE __forceinline__
#else
#define VIC_FORCEINLINE inline
#endif

namespace snap {

//! the three stages of the VIC column solve
enum class VicStage : int { assemble, solve, redistribute };
//! Bits of each column's status (I.rst section 7; skeleton
//! vertical_implicit.hpp), written by the column's own thread, no atomics
enum VicStatusBit : int32_t {
  kVicInputNonfinite = 1,   //!< a column's du, w or gamma is not finite
  kVicSingular = 2,         //!< the forward sweep rejected the column
  kVicResultNonfinite = 4,  //!< a nonfinite solution or redistribution
  kVicFp64Retried = 8,      //!< the column predicate ran the FP64 stage (I-6)
  kVicFp64Failed = 16,      //!< the FP64 retry failed too (I-6)
  //! internal (I-6): a column the predicated FP64 stage does not solve; it
  //! returns at once and never carries another bit
  kVicSkipColumn = 1 << 20
};

//! the bits of a failed solve
constexpr int32_t kVicFailBits =
    kVicInputNonfinite | kVicSingular | kVicResultNonfinite;

//! what one vic_stage call does: the stage, the block size n (3: partial,
//! 5: full), the Woodbury solve (operands z0, z1), and the kernel scalars.
//! dir carries the gravity-work flags below for the assembly.
struct VicParams {
  VicStage stage = VicStage::assemble;
  int n = 3;
  bool woodbury = false;
  double dt = 0., grav = 0.;
  //! V3 C4: a captured stage's device dt (a 0-dim FP64 tensor's data on the
  //! iterator's device), which the kernels read in place of dt, so one graph
  //! serves every dt; null: the host dt above
  double const* dt_device = nullptr;
  int dir = 0;
  //! a periodic line held in one block (x2 / x3, task c2): the assembly
  //! couples the two ends (no wall merge) and the solve is the cyclic block
  //! Thomas plus block Woodbury (vic_cyclic_impl.h); false everywhere else
  bool periodic = false;
};

}  // namespace snap

namespace at::native {

using vic_stage_fn = void (*)(at::TensorIterator& iter,
                              snap::VicParams const& prm);
using donor_cap_fn = void (*)(at::Tensor& P, at::Tensor const& held, int is,
                              int ie);

//! the VIC column solve, one stage per call (vic_kernels.h)
DECLARE_DISPATCH(vic_stage_fn, vic_stage);
DECLARE_DISPATCH(donor_cap_fn, donor_cap);

}  // namespace at::native
