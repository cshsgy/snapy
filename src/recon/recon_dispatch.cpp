#include <algorithm>

// torch
#include <ATen/Dispatch.h>
#include <ATen/Parallel.h>

// snap
#include <snap/snap.h>

#include <snap/utils/on_host.hpp>

#include "recon_dispatch.hpp"
#include "recon_faces.hpp"

namespace snap {

void recon_faces_cpu(const at::Tensor& w, at::Tensor& faces, int dim,
                     int scheme, bool scale, const at::Tensor& cm,
                     const at::Tensor& cp, bool per_face, bool compact,
                     bool nonnegative) {
  auto loop = [&](auto cell) {
    if constexpr (decltype(cell)::wenoz) {
      cell.standard_z = !cell.row_stride;
      for (int j = 0; cell.standard_z && j < kWeno5NuCoeff; ++j)
        cell.standard_z = cell.standard_coefficient(j, kUniformWeno5);
    }
    at::parallel_for(0, w.numel(), at::internal::GRAIN_SIZE,
                     [&](int64_t begin, int64_t end) {
                       while (begin < end) {
                         int center = (begin / cell.stride) % cell.length;
                         int span = cell.stride == 1
                                        ? cell.length - center
                                        : cell.stride - begin % cell.stride;
                         int count = std::min<int64_t>(end - begin, span);
                         if (cell.stride == 1) {
                           for (int j = 0; j < count; ++j)
                             cell(begin + j, center + j);
                         } else {
                           for (int j = 0; j < count; ++j)
                             cell(begin + j, center);
                         }
                         begin += count;
                       }
                     });
  };
  launch_recon_faces(w, faces, dim, scheme, scale, cm, cp, per_face, compact,
                     nonnegative, loop);
}

// Iterate consecutive faces for one variable at a time so the comparisons
// and density/pressure clamps can vectorize along each chunk.
void face_floors_cpu(at::Tensor& faces, at::Tensor& masks, bool floor_thermo,
                     double density, double pressure) {
  if (faces.numel() == 0) return;
  const int nvar = faces.size(1), spatial = faces.stride(1),
            nface = 2 * spatial;
  auto* flags = masks.data_ptr<bool>();
  AT_DISPATCH_FLOATING_TYPES(faces.scalar_type(), "face_floors_cpu", [&] {
    auto* values = faces.data_ptr<scalar_t>();
    at::parallel_for(
        0, nface, at::internal::GRAIN_SIZE, [&](int64_t begin, int64_t end) {
          while (begin < end) {
            const int side = begin / spatial;
            const int count =
                std::min<int64_t>(end, (side + 1) * spatial) - begin;
            auto* v = values + side * faces.stride(0) + begin % spatial;
            auto* mask = flags + begin;
            auto clamp = [&](int var, scalar_t limit) {
              auto* row = v + var * spatial;
              for (int i = 0; i < count; ++i) {
                mask[i] = below_face_floor(row[i], limit);
                row[i] = std::max(row[i], limit);
              }
            };
            if (floor_thermo) {
              clamp(IDN, density);
              if (nvar > IPR) {
                mask = flags + nface + begin;
                clamp(IPR, pressure);
              }
            }
            if (nvar > ICY) {
              mask = flags + int(floor_thermo) * 2 * nface + begin;
              for (int i = 0; i < count; ++i)
                mask[i] = v[ICY * spatial + i] < 0;
              for (int n = ICY + 1; n < nvar; ++n)
                for (int i = 0; i < count; ++i)
                  mask[i] |= v[n * spatial + i] < 0;
            }
            begin += count;
          }
        });
  });
  // Preserve ATen's CPU signed-zero convention for the species floor.
  if (nvar > ICY) faces.narrow(1, ICY, nvar - ICY).clamp_min_(0.);
}

}  // namespace snap

namespace at::native {

DEFINE_DISPATCH(call_face_floors);
REGISTER_ALL_CPU_DISPATCH(call_face_floors, &snap::face_floors_cpu);
DEFINE_DISPATCH(call_restore_split_face);
REGISTER_NO_CPU_DISPATCH(call_restore_split_face);
DEFINE_DISPATCH(call_recon_faces);
REGISTER_ALL_CPU_DISPATCH(call_recon_faces, &snap::recon_faces_cpu);
REGISTER_MPS_DISPATCH(call_recon_faces,
                      &snap::OnHost<&snap::recon_faces_cpu>::run);

}  // namespace at::native
