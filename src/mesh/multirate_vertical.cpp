// torch
#include <ATen/Parallel.h>
#include <torch/torch.h>

#include "multirate_vertical.hpp"
#include "multirate_vertical_impl.h"

namespace snap {

void fast_vertical_cpu(c10::Device, FastVerticalArgs const& args) {
  int64_t ncol = (int64_t)args.nc3 * args.nc2;
  at::parallel_for(0, ncol, 0, [&](int64_t begin, int64_t end) {
    for (int64_t col = begin; col < end; ++col)
      fast_vertical_column(args, static_cast<int>(col));
  });
}

}  // namespace snap

namespace at::native {

DEFINE_DISPATCH(call_fast_vertical);
REGISTER_ALL_CPU_DISPATCH(call_fast_vertical, &snap::fast_vertical_cpu);

}  // namespace at::native
