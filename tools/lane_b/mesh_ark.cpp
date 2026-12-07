#include "mesh_ark.hpp"

#include <snap/coord/coord_utils.hpp>
#include <snap/coord/cubed_sphere_utils.hpp>
#include <snap/eos/ideal_moist.hpp>
#include <snap/hydro/hydro.hpp>
#include <snap/implicit/implicit_hydro.hpp>
#include <snap/layout/process_group.hpp>

#include <algorithm>
#include <limits>

namespace snap::lane_b {
namespace {
using Tensor = torch::Tensor;
using Tensors = std::vector<Tensor>;
constexpr std::array<double, 4> kWeights{
    .18764102434672383, -.595297473576955, .9717899277217721, ark_diagonal};

Tensor interior(Tensor t, const CoordinateImpl& c) {
  return t.slice(-3, c.kl(), c.ku() + 1).slice(-2, c.jl(), c.ju() + 1)
          .slice(-1, c.il(), c.iu() + 1);
}

int panel_number(MeshBlock const& b) {
  auto lay = b->get_layout();
  return std::get<2>(lay->loc_of(lay->options->rank()));
}

Tensor unpack_block(const Tensor& x, size_t b, const Tensor& representative,
                    const CoordinateImpl& c, bool keep_ghosts) {
  auto out = keep_ghosts ? representative.clone() : torch::zeros_like(representative);
  auto cells = interior(out, c);
  cells.copy_(x.narrow(0, b * cells.numel(), cells.numel()).view(cells.sizes()));
  return out;
}

Tensor pack(const Tensors& blocks) {
  Tensors rows;
  for (const auto& block : blocks) rows.push_back(block.flatten());
  return torch::cat(rows);
}

void sync_conserved(Mesh mesh, MeshVariables& vars) {
  mesh->run_block_jobs([&](size_t b) {
    mesh->blocks[b]->apply_boundaries(vars[b], vars[b].at("hydro_u"));
    mesh->blocks[b]->exchange_ghost_zones(vars[b]);
  });
}

// Tangent of the IdealMoist U->W map, evaluated once about the accepted state.
struct Projection {
  Tensor rho, velocity, gamma, sound, gammaspecies, offset, thermal, cosine;

  Projection(const Tensor& w, MeshBlock const& block) {
    auto& eos = dynamic_cast<IdealMoistImpl&>(*block->phydro->peos);
    rho = w[IDN];
    velocity = w.narrow(0, IVX, 3);
    auto y = w.narrow(0, ICY, w.size(0) - ICY);
    auto [energy, g, s] = eos.energy_gamma_sound_speed(w);
    gamma = g - 1.;
    sound = s;
    thermal = w[IPR] / gamma;
    auto mu = -torch::ones_like(eos.inv_mu_ratio_m1);
    auto vapor = thermo_vapor_rows(eos.pthermo->options);
    mu.narrow(0, 0, vapor).copy_(eos.inv_mu_ratio_m1.narrow(0, 0, vapor));
    gammaspecies = gamma * (mu.view({-1, 1, 1, 1}) / eos.f_eps(y) -
        eos.cv_ratio_m1.view({-1, 1, 1, 1}) / eos.f_sig(y));
    offset = eos.u0.view({-1, 1, 1, 1});
    cosine = block->pcoord->cosine_cell_kj;
  }

  Tensor apply(const Tensor& x, const Tensor& w) const {
    auto species = x.narrow(0, ICY, x.size(0) - ICY);
    auto drho = x[IDN] + species.sum(0);
    auto dm = x.narrow(0, IVX, 3);
    auto covariant = velocity.clone();
    coord_vec_lower_(covariant, cosine);
    auto kinetic = (velocity * dm).sum(0) -
                   .5 * (velocity * covariant).sum(0) * drho;
    auto doffset = offset[0] * x[IDN] + (offset.slice(0, 1) * species).sum(0);
    auto dy = (species - w.narrow(0, ICY, species.size(0)) * drho) / rho;
    auto primitive = torch::zeros_like(x);
    auto dv = dm / rho;
    coord_vec_raise_(dv, cosine);
    primitive.narrow(0, IVX, 3).copy_(dv - velocity * (drho / rho));
    primitive[IPR].copy_(gamma * (x[IPR] - kinetic - doffset)
                        + thermal * (gammaspecies * dy).sum(0));
    return primitive;
  }
};

struct Compact {
  std::array<LineFactors, 2> line;
  std::array<Tensor, 2> sin_angle;
  Tensor gamma, sound;

  Compact(Projection const& pr, MeshBlock const& b, double alpha) {
    auto& c = *b->pcoord;
    gamma = interior(pr.gamma, c);
    sound = interior(pr.sound, c);
    for (int j = 0; j < 2; ++j) {
      auto width = interior((j == 0 ? c.center_width2() : c.center_width3()).expand_as(pr.sound), c);
      auto rate = sound / width;
      line[j] = factor_upwind_lines(rate.transpose(-1, -2 - j), alpha);
      sin_angle[j] = interior(c.sine_cell_kj.expand_as(pr.sound), c);
    }
  }

  Tensor apply(Tensor x) const {
    // Characteristic block-local line solves with homogeneous incoming
    // perturbation. Only the pressure/normal-momentum pair is modified.
    for (int j = 0; j < 2; ++j) {
      auto dp = x[IPR] * gamma;
      auto impedance_m = sound * sin_angle[j];
      auto cm = impedance_m * x[IVY + j];
      auto a = (dp + cm).transpose(-1, -2 - j);
      auto b = (dp - cm).transpose(-1, -2 - j);
      auto solved = sweep_upwind_lines({a, b}, line[j]);
      auto plus = solved[0].transpose(-1, -2 - j);
      auto minus = solved[1].transpose(-1, -2 - j);
      x[IPR].copy_((plus + minus) / (2. * gamma));
      x[IVY + j].copy_((plus - minus) / (2. * impedance_m));
    }
    return x;
  }
};

}  // namespace

MeshArk::MeshArk(Mesh mesh)
    : mesh_(std::move(mesh)), face_spacing_(mesh_->blocks.size()),
      face_normal_(mesh_->blocks.size()) {
  MeshVariables geometry(mesh_->blocks.size());
  for (size_t b = 0; b < geometry.size(); ++b) {
    auto block = mesh_->blocks[b];
    auto c = block->pcoord;
    auto chart = torch::meshgrid({c->x3v, c->x2v, c->x1v}, "ij");
    auto xyz = torch::zeros({3, c->x3v.numel(), c->x2v.numel(), c->x1v.numel()},
                            c->x1v.options());
    xyz[0].copy_(chart[2]);
    cs_contra_to_cart_(xyz, chart[1], chart[0], panel_number(block));
    geometry[b]["cart"] = xyz;  // Cartesian rows travel without rotation
  }
  mesh_->exchange(geometry, SyncOptions().type(kScalar).cross_panel_only(true)
                                            .interpolate(false).phyid(25));
  for (size_t b = 0; b < geometry.size(); ++b) {
    auto block = mesh_->blocks[b];
    auto c = block->pcoord;
    auto xyz = geometry[b].at("cart");
    for (int j = 0; j < 2; ++j) {
      int axis = -2 - j;
      int start = j == 0 ? c->jl() : c->kl();
      int end = (j == 0 ? c->ju() : c->ku()) + 1;
      auto trim_other = [&](Tensor t) {
        int off = j == 0 ? c->kl() : c->jl();
        int stop = (j == 0 ? c->ku() : c->ju()) + 1;
        return t.slice(j == 0 ? -3 : -2, off, stop).slice(-1, c->il(), c->iu() + 1);
      };
      auto span = trim_other(xyz);
      auto delta = span.slice(axis, start, end + 1) - span.slice(axis, start - 1, end);
      auto alpha = j == 0 ? c->x2f.slice(0, start, end + 1) : c->x2v.slice(0, c->jl(), c->ju()+1);
      auto beta = j == 0 ? c->x3v.slice(0, c->kl(), c->ku()+1) : c->x3f.slice(0, start, end + 1);
      auto r = c->x1v.slice(0, c->il(), c->iu() + 1);
      auto chart = torch::meshgrid({beta, alpha, r}, "ij");
      auto normal = torch::zeros_like(delta);
      normal[j+1].fill_(1.);
      auto cosine = j == 0 ? c->cosine_face2_kj : c->cosine_face3_kj;
      // The face cosine has a singleton radial axis.
      const int other_start = j == 0 ? c->kl() : c->jl();
      const int other_end = (j == 0 ? c->ku() : c->ju()) + 1;
      auto face_cos = cosine.slice(j, other_start, other_end)
                            .slice(1-j, start, end + 1);
      coord_vec_raise_(normal, face_cos);
      cs_contra_to_cart_(normal, chart[1], chart[0], panel_number(block));
      normal /= normal.square().sum(0).sqrt();
      face_spacing_[b][j] = (delta * normal).sum(0).abs();
      TORCH_CHECK(face_spacing_[b][j].min().item<double>() > 0., "zero face normal spacing");
      face_normal_[b][j] = std::move(normal);
    }
  }
}

torch::Tensor MeshArk::global(torch::Tensor value, bool maximum) const {
  auto l = mesh_->blocks.front()->get_layout();
  if (l->has_process_group()) {
    // Match the native reductions: transport one contiguous host tensor.
    auto device = value.device();
    std::vector<Tensor> t{value.cpu().contiguous()};
    l->comm->allreduce(t, maximum ? c10d::ReduceOp::MAX : c10d::ReduceOp::SUM);
    return t.front().to(device);
  }
  return value;
}

MeshArk::Rates MeshArk::rates(MeshVariables const& vars, bool include_wind) {
  MeshVariables state(vars.size());
  for (size_t b = 0; b < vars.size(); ++b) {
    auto block = mesh_->blocks[b];
    auto w = vars[b].at("hydro_w");
    auto sound = block->phydro->peos->sound_speed(w).unsqueeze(0);
    if (include_wind) {
      auto c = block->pcoord;
      auto wind = w.narrow(0, IVX, 3).clone();
      cs_contra_to_cart_(wind, c->x2v.view({1, -1, 1}), c->x3v.view({-1, 1, 1}),
                         panel_number(block));
      sound = torch::cat({sound, wind});
    }
    state[b]["wave_speed"] = std::move(sound);
  }
  mesh_->exchange(state, SyncOptions().type(kScalar).cross_panel_only(true)
                                         .interpolate(false).phyid(26));
  Rates rates;
  for (size_t b = 0; b < state.size(); ++b) {
    auto c = mesh_->blocks[b]->pcoord;
    auto all = state[b].at("wave_speed");
    for (int j = 0; j < 2; ++j) {
      int axis = -2-j;
      auto slice = j == 0 ? all.slice(1, c->kl(), c->ku()+1)
                          : all.slice(2, c->jl(), c->ju()+1);
      slice = slice.slice(-1, c->il(), c->iu()+1);
      int start = j == 0 ? c->jl() : c->kl();
      int end = (j == 0 ? c->ju() : c->ku()) + 1;
      auto left = slice.slice(axis, start-1, end), right = slice.slice(axis, start, end+1);
      auto acoustic = torch::maximum(left[0], right[0]) / face_spacing_[b][j];
      rates.sound = std::max(rates.sound, acoustic.max().item<double>());
      if (include_wind) {
        auto normal_speed = [&](Tensor x) {
          return (x.narrow(0, 1, 3) * face_normal_[b][j]).sum(0).abs();
        };
        auto wind = torch::maximum(normal_speed(left), normal_speed(right)) / face_spacing_[b][j];
        rates.wind = std::max(rates.wind, wind.max().item<double>());
      }
    }
  }
  auto reduced = global(torch::tensor({rates.sound, rates.wind}, torch::kFloat64), true);
  return {reduced[0].item<double>(), reduced[1].item<double>()};
}

bool MeshArk::admissible(MeshVariables const& vars) const {
  bool bad = false;
  for (size_t b = 0; b < vars.size(); ++b) {
    auto block = mesh_->blocks[b];
    auto ph = block->phydro;
    auto total = ph->total_u(vars[b].at("hydro_u"));
    auto u = interior(total, *block->pcoord);
    auto kinetic = ph->peos->compute("U->K", {total});
    auto thermal = u[IPR] - interior(kinetic + ph->peos->internal_energy_offset(total), *block->pcoord);
    bad |= !(u.isfinite().all() & u[IDN].gt(0.).all() &
             u.slice(0, ICY).ge(0.).all() & thermal.gt(0.).all()).item<bool>();
  }
  return global(torch::tensor(int(bad)), true).item<int>() == 0;
}

MeshArk::FloorReport MeshArk::floor_state(MeshVariables& vars, double hard_clip_relative) const {
  FloorReport report;
  for (size_t b = 0; b < vars.size(); ++b) {
    auto block = mesh_->blocks[b];
    auto& u = vars[b].at("hydro_u");
    auto before = interior(u, *block->pcoord).clone();
    // the same call as the native stage (MeshBlockImpl::advance_local); the
    // limiter marks are left armed so the attempt's marks reach floor_stage
    block->phydro->peos->apply_conserved_limiter_(u, /*whole_column=*/true);
    auto change = (interior(u, *block->pcoord) - before).abs().flatten(1);
    auto changed = change.ne(0.);
    auto scale = before.abs().flatten(1).amax(1).clamp_min(1e-300).unsqueeze(1);
    auto relative = change / scale;
    auto rows = changed.sum(1).cpu();
    auto max_rows = relative.amax(1).cpu();
    if (report.cells_rows.empty()) {
      report.cells_rows.assign(rows.numel(), 0);
      report.max_relative_rows.assign(rows.numel(), 0.);
    }
    for (int64_t r = 0; r < rows.numel(); ++r) {
      report.cells_rows[r] += rows[r].item<int64_t>();
      report.max_relative_rows[r] = std::max(report.max_relative_rows[r], max_rows[r].item<double>());
    }
    report.cells += changed.any(0).sum().item<int64_t>();
    report.hard_cells += relative.gt(hard_clip_relative).any(0).sum().item<int64_t>();
    report.max_relative = std::max(report.max_relative, relative.max().item<double>());
  }
  return report;
}

ArkStep MeshArk::attempt(MeshVariables& vars, double t, double dt,
                         Timing& timing, const ArkOptions& options) {
  const size_t n = vars.size();
  Tensors u, w, packed, scales;
  const auto device = vars.front().at("hydro_u").device();
  for (size_t b = 0; b < n; ++b) {
    auto block = mesh_->blocks[b];
    auto ph = block->phydro;
    TORCH_CHECK(ph->sources.splits().empty(), "lane B expects unsplit deck sources");
    u.push_back(vars[b].at("hydro_u"));
    w.push_back(vars[b].at("hydro_w").clone());
    auto base = interior(u.back(), *block->pcoord);
    auto peak = base.abs().flatten(1).amax(1);
    scales.push_back(peak);
    packed.push_back(base);
    auto& reg = ph->flux_register();
    reg.begin_step();
    ph->peos->reset_limiter_marks(u.back());
    if (ph->picorr) {
      ph->picorr->reset_status();
      ph->picorr->reset_dry_clamp_step();
    }
  }
  auto scale = global(torch::stack(scales).amax(0), true).clamp_min(1e-9)
                   .view({-1, 1, 1, 1});
  for (auto& cell : packed) cell = cell / scale;
  auto base = pack(packed);
  timing.basis_capacity_bytes = base.nbytes() * (options.restart + 1);

  std::vector<Projection> projection;
  std::vector<Compact> preconditioners;
  std::unique_ptr<FrozenSphere> action;
  timing.measure("setup", device, [&] {
    action = std::make_unique<FrozenSphere>(mesh_, w);
    action->timing = &timing;
    for (size_t b = 0; b < n; ++b) {
      projection.emplace_back(w[b], mesh_->blocks[b]);
      preconditioners.emplace_back(projection.back(), mesh_->blocks[b], dt * ark_diagonal);
    }
  });
  timing.coefficient_bytes = std::max(timing.coefficient_bytes, action->coefficient_bytes());
  timing.setup_peak_allocated_bytes = device_memory(device).peak_allocated;
  auto decode = [&](const Tensor& y, bool full_state) {
    MeshVariables out(n);
    for (size_t b = 0; b < n; ++b) {
      auto& c = *mesh_->blocks[b]->pcoord;
      auto x = unpack_block(y, b, u[b], c, full_state);
      interior(x, c).mul_(scale);
      out[b]["hydro_u"] = x;
      if (full_state) {
        out[b]["hydro_w"] = torch::empty_like(w[b]);
        if (vars[b].count("boundary_reference_w"))
          out[b]["boundary_reference_w"] = vars[b].at("boundary_reference_w");
      }
    }
    return out;
  };
  auto frozen = [&](const Tensor& q) {
    return timing.measure("action", device, [&] {
      auto directions = decode(q, false);
      Tensors primitive(n);
      for (size_t b = 0; b < n; ++b)
        primitive[b] = projection[b].apply(directions[b].at("hydro_u"), w[b]);
      auto result = action->apply(primitive);
      for (size_t b = 0; b < n; ++b)
        result[b] = interior(result[b], *mesh_->blocks[b]->pcoord) / scale;
      return pack(result);
    });
  };
  Action compact = [&](const Tensor& q) {
    auto directions = decode(q, false);
    Tensors result(n);
    for (size_t b = 0; b < n; ++b) {
      auto cell = interior(directions[b].at("hydro_u"), *mesh_->blocks[b]->pcoord);
      result[b] = preconditioners[b].apply(cell) / scale;
    }
    return pack(result);
  };
  auto sum = [&](Tensor x) { return global(std::move(x)); };
  // Each stage state and the output pass through the native floor before the
  // admissibility test (fix (a), 2026-12-07): a GMRES stage at rtol 1e-8
  // leaves species negative at round-off where the base is exactly zero, and
  // the exact >= 0 test rejected every attempt. The floored interior is
  // written back into y so the stage RHS and the output use it.
  ArkStep floors;  // accumulates the floor reports of this attempt
  Admissible positive = [&](Tensor& y, bool floor) {
    auto state = decode(y, true);
    if (floor) {
      auto report = floor_state(state, options.hard_clip_relative);
      if (floors.floor_clipped_cells_rows.empty()) {
        floors.floor_clipped_cells_rows.assign(report.cells_rows.size(), 0);
        floors.floor_max_relative_rows.assign(report.cells_rows.size(), 0.);
      }
      for (size_t r = 0; r < report.cells_rows.size(); ++r) {
        floors.floor_clipped_cells_rows[r] += report.cells_rows[r];
        floors.floor_max_relative_rows[r] =
            std::max(floors.floor_max_relative_rows[r], report.max_relative_rows[r]);
      }
      floors.floor_clipped_cells += report.cells;
      floors.floor_hard_cells += report.hard_cells;
      floors.floor_max_relative = std::max(floors.floor_max_relative, report.max_relative);
      if (report.cells > 0) {
        ++floors.floored_states;
        Tensors cells(n);
        for (size_t b = 0; b < n; ++b)
          cells[b] = interior(state[b].at("hydro_u"), *mesh_->blocks[b]->pcoord) / scale;
        y.copy_(pack(cells));
      }
    }
    return admissible(state);
  };
  FullRhs rhs = [&](const Tensor& y, double /* stage time, deck sources autonomous */, int s) {
    return timing.measure("rhs", device, [&] {
      auto stage = decode(y, true);
      sync_conserved(mesh_, stage);
      Tensors increments(n);
      mesh_->run_block_jobs([&](size_t b) {
        auto block = mesh_->blocks[b];
        auto hydro = block->phydro;
        auto& reg = hydro->flux_register();
        reg.begin_stage(s, harp::IntegratorWeight().wght1(s > 0).wght2(kWeights[s]));
        // For the prototype L_dt, evaluate the native x1 correction at a
        // common gamma*dt. L_dt is fixed as a stage RHS rule within the step.
        // The unmodified rk3s4 control keeps its native VIC stage fractions.
        auto prior = block->pintg->stages[0].wght2();
        block->pintg->stages[0].wght2(ark_diagonal);
        hydro->rk_stage = 0;
        try {
          increments[b] = hydro->forward(StepDt(dt), stage[b].at("hydro_u"), stage[b]);
        } catch (...) {
          block->pintg->stages[0].wght2(prior);
          throw;
        }
        block->pintg->stages[0].wght2(prior);
        reg.end_stage(StepDt(dt));
        increments[b] = interior(increments[b], *block->pcoord) / (dt * scale);
      });
      return pack(increments);
    });
  };

  // Probe the actual row-scaled, frozen action. Its Rayleigh norm is an
  // estimate of the induced norm and gives a stricter tolerance if low.
  auto probe = (torch::arange(base.numel(), base.options()) * .7301).sin();
  auto image = frozen(probe);
  double rate = std::sqrt((sum(image.dot(image)) / sum(probe.dot(probe))).item<double>());
  auto result = ark3_step(base, t, dt, rhs, frozen, compact, sum, positive, rate, options);
  result.floor_clipped_cells_rows = floors.floor_clipped_cells_rows;
  result.floor_max_relative_rows = floors.floor_max_relative_rows;
  result.floor_clipped_cells = floors.floor_clipped_cells;
  result.floor_hard_cells = floors.floor_hard_cells;
  result.floor_max_relative = floors.floor_max_relative;
  result.floored_states = floors.floored_states;
  if (result.retry_cause) return result;
  auto candidate = decode(result.state, true);
  sync_conserved(mesh_, candidate);
  mesh_->run_block_jobs([&](size_t b) {
    auto block = mesh_->blocks[b];
    block->stage_saturation(candidate[b], StepDt(dt), 3);
    block->stage_chemistry(candidate[b], StepDt(dt), 3);
  });
  if (!admissible(candidate)) {
    result.retry_cause = "source_positivity";
    return result;
  }
  sync_conserved(mesh_, candidate);
  for (size_t b = 0; b < n; ++b) {
    vars[b].at("hydro_u").copy_(candidate[b].at("hydro_u"));
    auto copy = vars[b].at("hydro_u").clone();
    mesh_->blocks[b]->phydro->peos->forward(copy, vars[b].at("hydro_w"));
  }
  return result;
}

}  // namespace snap::lane_b
