// MeshBlock, part BlockRedo (owner X; flags from EF, K, R): retry flags, the
// decision, restore. (V3 X5: src/mesh/meshblock.cpp in six parts)

// C/C++
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>

// snap
#include <snap/coord/coord_utils.hpp>
#include <snap/coord/gnomonic_equiangle.hpp>
#include <snap/diagnostics/limiter_ledger.hpp>
#include <snap/eos/ideal_moist.hpp>
#include <snap/hydro/flux_positivity.hpp>
#include <snap/hydro/gravity_work_radial.hpp>
#include <snap/implicit/implicit_dispatch.hpp>
#include <snap/mesh/signal_handler.hpp>
#include <snap/output/restart.hpp>
#include <snap/output/restart_metadata.hpp>
#include <snap/output/writer_core.hpp>
#include <snap/utils/log.hpp>

#include "meshblock.hpp"
#include "meshblock_internal.hpp"
#include "stage_executor.hpp"

namespace snap {

//! the tracer check of check_redo (#489): a step whose passive tracer ends
//! below the tracer's smallest ratio at the step's start (if negative) minus
//! this fraction of its largest ratio, both over the whole domain, is redone
//! at a smaller dt (cause bit 6). The domain-wide values keep a nearly empty
//! column from triggering it, and the decision does not depend on the rank
//! layout. Smaller negatives, which the column transfer's donor cap cannot
//! always repay, stay accepted; so does a tracer whose largest starting
//! ratio is not above zero, and a negative a tracer already carries at the
//! step's start (a signed tracer, a restart), which a smaller step could
//! not remove.
static constexpr double kTracerNegativeFraction = 1.e-2;

static void refresh_accepted_primitives(HydroImpl &hydro, Variables const &vars,
                                        EBGeometry const *eb,
                                        torch::Tensor const &neutral_u) {
  // The EOS may limit its input in place. The accepted conserved state is
  // also the RK input for the next step. Covered cells see the neutral state.
  DeferVaporCheck defer(hydro.peos.get());
  auto const &hydro_u = vars.at("hydro_u");
  auto checked = eb ? torch::where(eb->flags.eq(2),
                                   neutral_u.to(hydro_u.options()), hydro_u)
                    : hydro_u.clone();
  hydro.peos->forward(checked, vars.at("hydro_w"));
}

int MeshBlockImpl::apply_redo(Variables &vars, int causes) {
  // V3 I-5: the VIC's failed columns (cause bit 5), logged on a redo only
  if ((causes & 32) && phydro->picorr)
    phydro->picorr->report_failure(std::cerr);
  if (causes) {
    SINFO(MeshBlock)
        << "Density/pressure at or within 0.1% of the floor, the VIC dry-gas "
           "clamp emptied a cell, the limiter patched one or found a NaN, or "
           "the saturation adjustment left a cell unadjusted, or the VIC "
           "solve rejected a singular/near-singular or nonfinite column, or "
           "a passive tracer ended clearly negative (#489). "
           "Redoing the step with smaller dt (causes:"
        << (causes & 1 ? " floor" : "") << (causes & 2 ? " clamp" : "")
        << (causes & 4 ? " limiter" : "") << (causes & 8 ? " nan" : "")
        << (causes & 16 ? " saturation" : "")
        << (causes & 32 ? " vic-solve" : "") << (causes & 64 ? " tracer" : "")
        << ")." << std::endl;
    pintg->current_redo += 1;
    if (pintg->current_redo > pintg->options->max_redo() && !(causes & 32)) {
      SINFO(MeshBlock)
          << "Maximum number of redo attempts exceeded. Terminating."
          << std::endl;
      return -1;  // terminate
    }

    // reset variables
    phydro->flux_register().rollback();  // the census keeps accepted steps
    if (limiter_ledger) limiter_ledger->rollback();
    for (int s = EfStatus::kPosHits; s < EfStatus::kNumSlots; ++s)
      if (_meters0[s].defined() && pefs->slot(EfStatus::Slot(s)).defined())
        pefs->slot(EfStatus::Slot(s)).copy_(_meters0[s]);  // and its meters
    _state.adopt(vars);
    _state.restore();
    for (auto &s : phydro->sources.splits()) s->restore_split(vars["hydro_u"]);
    // K4 (K.rst 3.4): the retry starts from the attempt's initial active set
    if (auto pthermo = thermo())
      if (_active_set0.second.defined())
        pthermo->restore_active_set(_active_set0);
    // this U->W limits the state the next attempt starts from
    if (limiter_ledger) limiter_ledger->restore_before(vars["hydro_u"]);
    phydro->peos->forward(vars["hydro_u"], vars["hydro_w"]);
    if (limiter_ledger) limiter_ledger->restore_after(vars["hydro_u"]);
    if (vars.count("scalar_s")) {
      set_scalar_primitive(vars, vars["scalar_s"], vars["hydro_u"], *phydro);
    }

    // The caller advances the cycle only after an accepted step.
    // decided: floor_hit's and the restore's cons2prim must not mark the redo
    phydro->peos->reset_limiter_marks(vars["hydro_u"]);
    if (pintg->current_redo > pintg->options->max_redo()) {
      SINFO(MeshBlock)
          << "Maximum number of redo attempts exceeded. Terminating after "
             "restoring the rejected VIC step input."
          << std::endl;
      return -1;
    }
    return 1;  // redo
  }

  // good to go
  pintg->current_redo = 0;
  if (limiter_ledger) accept_limiter_ledger();
  // O's consumers read the accepted step (O.rst 3.2)
  for (auto &output_type : output_types)
    output_type->observe(this, vars, step_dt);
  return 0;
}

void MeshBlockImpl::accept_limiter_ledger() {
  limiter_ledger->accept(pcoord->cell_volume(),
                         part({0, 0, 0}, PartOptions().exterior(false)));
  auto const &rows = limiter_ledger->amount();
  auto amount = torch::zeros({phydro->peos->nvar()}, rows.options());
  amount[IDN].copy_(rows[0]);
  if (amount.size(0) > ICY) amount.slice(0, ICY).copy_(rows.slice(0, 1));
  phydro->flux_register().accepted_amount("eos.limiter", amount,
                                          AmountKind::floor);
}

torch::Tensor MeshBlockImpl::local_redo_flag_tensor(Variables const &vars) {
  // floor_hit's test, kept on the device
  auto hydro_u = vars.at("hydro_u");
  auto interior = part({0, 0, 0}, PartOptions().exterior(false));
  TORCH_CHECK(vars.count("hydro_w"),
              "MeshBlock::check_redo needs hydro_w to restore the primitives");
  // Retain the checked primitives for output and the next timestep.
  // A rejected step restores both fields in apply_redo.
  auto const &hydro_w = vars.at("hydro_w");
  refresh_accepted_primitives(*phydro, vars, _eb.get(), _eb_neutral_u);
  auto w = hydro_w.index(interior);
  auto const &eos = phydro->peos->options;
  // negated so a NaN, which fails every comparison, counts as a hit
  auto fluid = _eb ? _eb->flags.ne(2).index(
                         part({0, 0, 0}, PartOptions().exterior(false).ndim(3)))
                   : torch::Tensor();
  auto floor_hit = [&](int row, double threshold) {
    if (!_eb) return (w[row].min() > threshold).logical_not();
    return ((w[row] > threshold).logical_not() & fluid).any();
  };
  auto floor = floor_hit(IDN, 1.001 * eos->density_floor());
  if (w.size(0) > IPR) {  // shallow water carries no pressure row
    floor = floor.logical_or(floor_hit(IPR, 1.001 * eos->pressure_floor()));
  }
  if (_eb) {
    auto const &mon = phydro->flux_register().monitor();
    floor =
        floor.logical_or(mon.retry_flags[mon.retry_index("eb.inadmissible")]);
  }
  auto opts = hydro_u.options();
  auto zero = torch::zeros({}, opts);

  auto clamp = phydro->picorr
                   ? (phydro->picorr->dry_clamp_step()[0] > 0.).to(opts)
                   : zero;

  // floor's cons2prim may mark a limiter repair: stacked after it, in order
  auto const &m = phydro->peos->limiter_marks();
  auto marks = m.defined() ? m.to(opts) : torch::zeros({2}, opts);

  // K2 (K.rst 3.2): retry cause 4 is row 0 of the device counter, consumed
  // in place (rows 1-2 stay for the step-end post); no host read here
  auto sat = zero;
  if (auto pthermo = thermo()) {
    auto flag = torch::zeros({1}, opts);
    pthermo->consume_failures(flag);
    sat = flag.reshape({});
  }

  // the VIC failure latch, read in the one copy below
  auto solve =
      phydro->picorr ? phydro->picorr->solve_failed_tensor(opts) : zero;
  // 7th: the step's deferred vapor-repair failures, a limiter cause
  auto const &nfv = phydro->peos->vapor_failures();
  auto vapor = nfv.defined() ? (nfv > 0).to(opts) : zero;
  auto moist = dynamic_cast<IdealMoistImpl *>(phydro->peos.get());
  auto heat = moist && moist->heat_capacity_failure().defined()
                  ? moist->heat_capacity_failure().to(opts)
                  : zero;
  auto out = torch::stack(
      {floor.to(opts), clamp, marks[0], marks[1], sat, solve, vapor, heat});
  if (nfv.defined()) nfv.zero_();  // read once: after the stack, in order
  // the tracer check (#489), beside the eight flags: per tracer its largest
  // ratio at the step's start, minus its smallest ratio now, and minus its
  // smallest ratio at the start (covered cells count as 0), in the tracers'
  // own dtype (no cast); all reduce with MAX, decide_retry compares them
  if (_tracer_r_max0.defined() && vars.count("scalar_r")) {
    auto r = vars.at("scalar_r").index(interior);
    if (_eb)
      r = torch::where(fluid.unsqueeze(0), r, torch::zeros({}, r.options()));
    auto rmin = r.amin({1, 2, 3});
    // a NaN fails every comparison below, so it gets its own entry per
    // tracer (1 where any interior cell is NaN), tested here, before the
    // reduction and before the skip for a maximum at or below zero
    auto nan = torch::isnan(r).flatten(1).any(1).to(r.scalar_type());
    _tracer_stats = torch::cat({_tracer_r_max0, -rmin, -_tracer_r_min0, nan});
  } else {
    _tracer_stats = torch::Tensor();
  }
  return out;
}

std::array<bool, 6> MeshBlockImpl::read_redo_flags(torch::Tensor const &flags) {
  auto c = flags.cpu();  // the one device-to-host read, in its own dtype
  std::array<double, 8> a{};
  AT_DISPATCH_FLOATING_TYPES(c.scalar_type(), "read_redo_flags", [&] {
    auto acc = c.accessor<scalar_t, 1>();
    for (int64_t i = 0; i < c.size(0) && i < 8; ++i) a[i] = acc[i];
  });
  std::array<bool, 6> out{};
  for (size_t i = 0; i < 6; ++i) out[i] = a[i] > 0.;
  // a vapor column the limiter could not repair: redo at a smaller dt (#317)
  if (c.size(0) > 6 && a[6] > 0.) {
    std::cerr << "[MeshBlock] rank=" << get_rank()
              << " vapor repair failed; check_redo will redo the step."
              << std::endl;
    out[2] = true;
  }
  if (c.size(0) > 7 && a[7] > 0.) out[2] = true;
  return out;
}

std::array<bool, 6> MeshBlockImpl::local_redo_flags(Variables const &vars) {
  return read_redo_flags(local_redo_flag_tensor(vars));
}

int MeshBlockImpl::decide_retry(std::vector<MeshBlockImpl *> const &blocks,
                                std::vector<Variables const *> const &vars) {
  // A hit in any local block rolls back every block on every process: one
  // device-to-host read for all local blocks on a common device
  std::vector<torch::Tensor> local;
  for (size_t i = 0; i < blocks.size(); ++i)
    local.push_back(blocks[i]->local_redo_flag_tensor(*vars[i]));
  bool same_device = true;
  for (auto const &t : local)
    same_device = same_device && t.device() == local.front().device();
  std::array<bool, 6> flags{};
  if (same_device) {
    flags = read_redo_flags(torch::stack(local).amax(0));
  } else {
    for (auto const &t : local) {
      auto f = read_redo_flags(t);
      for (size_t j = 0; j < flags.size(); ++j) flags[j] = flags[j] || f[j];
    }
  }
  // the tracer entries (#489): max over the local blocks' _tracer_stats, read
  // on the host through an accessor in their own dtype (no cross-dtype op)
  std::vector<double> stats;
  auto take_stats = [&](torch::Tensor const &dev) {
    auto host = dev.cpu();
    std::vector<double> v(host.size(0));
    AT_DISPATCH_FLOATING_TYPES(host.scalar_type(), "tracer_stats", [&] {
      auto acc = host.accessor<scalar_t, 1>();
      for (int64_t i = 0; i < host.size(0); ++i) v[i] = acc[i];
    });
    if (stats.empty())
      stats = v;
    else
      for (size_t i = 0; i < stats.size() && i < v.size(); ++i)
        stats[i] = std::max(stats[i], v[i]);
  };
  std::vector<torch::Tensor> tstats;
  for (auto const *b : blocks)
    if (b->_tracer_stats.defined()) tstats.push_back(b->_tracer_stats);
  if (!tstats.empty()) {
    bool one_device = true;
    for (auto const &t : tstats)
      one_device = one_device && t.device() == tstats.front().device();
    if (one_device)
      take_stats(torch::stack(tstats).amax(0));
    else
      for (auto const &t : tstats) take_stats(t);
  }
  int64_t nstat = static_cast<int64_t>(stats.size());
  auto flag = torch::zeros({static_cast<int64_t>(flags.size()) + nstat},
                           torch::dtype(torch::kFloat64));
  auto f = flag.accessor<double, 1>();
  for (size_t i = 0; i < flags.size(); ++i) f[i] = flags[i] ? 1. : 0.;
  for (int64_t i = 0; i < nstat; ++i) f[flags.size() + i] = stats[i];
  std::vector<at::Tensor> reduced = {flag};
  auto layout = blocks.front()->get_layout();
  if (layout->has_process_group())
    layout->comm->allreduce(reduced, c10d::ReduceOp::MAX);
  auto global = reduced[0].accessor<double, 1>();
  int causes = 0;
  for (size_t i = 0; i < flags.size(); ++i) causes |= (global[i] > 0.) << i;
  // the tracer check (#489): minus the domain-wide smallest ratio at the
  // step's end against the fraction of the domain-wide largest ratio at its
  // start plus the negative the tracer already carried at the start; a
  // tracer whose largest starting ratio is not above zero is not checked (a
  // round-off negative of an empty tracer, or a negative field, would
  // otherwise reject every step)
  int64_t ntracer = nstat / 4, base = static_cast<int64_t>(flags.size());
  for (int64_t t = 0; t < ntracer; ++t) {
    double rmax0 = global[base + t], neg_end = global[base + ntracer + t],
           neg0 = std::max(global[base + 2 * ntracer + t], 0.),
           nan = global[base + 3 * ntracer + t];
    if (nan > 0.) causes |= 64;  // a NaN tracer: rejected, skip or not
    if (rmax0 > 0. && neg_end > kTracerNegativeFraction * rmax0 + neg0)
      causes |= 64;
  }
  return causes;
}

int MeshBlockImpl::check_redo(Variables &vars) {
  return check_redo(vars, true);
}

int MeshBlockImpl::accept_unchecked(Variables &vars, bool refresh_primitives) {
  if (refresh_primitives || !output_types.empty())
    refresh_accepted_primitives(*phydro, vars, _eb.get(), _eb_neutral_u);
  return apply_redo(vars, 0);
}

int MeshBlockImpl::check_redo(Variables &vars, bool refresh_primitives) {
  // a bare block (no Mesh) reads the stop signal here; the step just
  // computed is still accepted or retried as usual (#510)
  if (SignalHandler::GetInstance()->CheckSignalFlags(this))
    stop_requested_ = true;
  if (!options->redo()) return accept_unchecked(vars, refresh_primitives);
  return apply_redo(vars, decide_retry({this}, {&vars}));
}

bool MeshBlockImpl::stop(int cycle, double time) {
  return stop_requested_ || pintg->stop(cycle, time);
}

}  // namespace snap
