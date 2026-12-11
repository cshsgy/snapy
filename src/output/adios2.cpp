// ADIOS2 sink (lane 5 of the output-formats campaign, sketch): one BP5 (or
// SST) stream per output, one step per write, every block Put at its global
// offset, no combine. Serial ADIOS2 build: each rank writes its own stream,
// with the block's global Shape/Start/Count recorded in the variable, so a
// reader assembles the ranks without a combine pass.
//
// Deck: `type: adios2`, `engine: BP5|SST` (default BP5); float32 unless
// `double_precision: true`. Refused at setup when the build has ADIOS2=OFF
// (meshblock.cpp names the type), and here when `include_ghost_zones` is on
// (the ghost rows of neighbouring blocks would overlap in the global array).

// C/C++
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <vector>

// snap
#include <configure.h>

#include <snap/mesh/meshblock.hpp>

#include "output_type.hpp"
#include "writer_core.hpp"

#ifdef ADIOS2OUTPUT
#include <adios2.h>
#ifdef ADIOS2_HAVE_GPU_SUPPORT
#include <torch/cuda.h>
#endif
#endif

namespace snap {

#ifdef ADIOS2OUTPUT
namespace {

class Adios2Sink : public Sink {
 public:
  explicit Adios2Sink(OutputOptionsImpl const& op) {
    if (op.include_ghost_zones())
      throw std::runtime_error(
          "Output type 'adios2' does not accept include_ghost_zones: the "
          "ghost rows of neighbouring blocks overlap in the global array");
    device_direct_ = op.device_direct();
    engine_name_ = op.engine().empty() ? "BP5" : op.engine();
    if (engine_name_ != "BP5" && engine_name_ != "SST")
      throw std::runtime_error("Output type 'adios2': engine must be BP5 or "
                               "SST, got '" + engine_name_ + "'");
  }

  ~Adios2Sink() override {
    if (engine_) engine_.Close();
  }

  bool device_direct() const override { return device_direct_; }
  void write(MeshBlockImpl* pmb, Frame const& fr, OutputOptionsImpl const& op,
             int file_number, double time) override;

 private:
  //! open at the first write; `time` is that write's time, which on a
  //! restart selects the stored steps to keep (see AppendAfterSteps)
  void open(MeshBlockImpl* pmb, OutputOptionsImpl const& op, double time);
  //! Put t (host, or device memory when ADIOS2 has GPU support) deferred
  template <typename T>
  void put(adios2::Variable<T> var, torch::Tensor const& t);

  bool device_direct_ = false;
  std::string engine_name_;
  std::unique_ptr<adios2::ADIOS> adios_;
  adios2::IO io_;
  adios2::Engine engine_;
  bool double_ = false;
  bool coords_written_ = false;
};

template <typename T>
void Adios2Sink::put(adios2::Variable<T> var, torch::Tensor const& t) {
#ifdef ADIOS2_HAVE_GPU_SUPPORT
  if (t.is_cuda()) {
    // the kernels that produced t run on torch's current stream; ADIOS2
    // copies on the default stream, so finish them first
    torch::cuda::synchronize(t.device().index());
    // ADIOS2 (2.10) takes a GPU buffer for column-major and reverses the
    // dims of a variable whose layout is still Auto; a contiguous torch
    // tensor is row-major, so pin the layout before the memory space
    var.SetArrayLayout(adios2::ArrayOrdering::RowMajor);
    var.SetMemorySpace(adios2::MemorySpace::GPU);
    engine_.Put(var, t.data_ptr<T>());
    return;
  }
#else
  if (t.is_cuda())
    throw std::runtime_error(
        "Output type 'adios2': device_direct needs ADIOS2 built with CUDA");
#endif
  var.SetMemorySpace(adios2::MemorySpace::Host);
  engine_.Put(var, t.data_ptr<T>());
}

void Adios2Sink::open(MeshBlockImpl* pmb, OutputOptionsImpl const& op,
                      double time) {
  int rank = pmb->options->layout()->rank();
  int nproc = pmb->options->layout()->process_world_size();
  make_output_dir(pmb);
  // <basename>.<fileid>[.r<rank>].bp ; one stream per output and rank
  std::string fname = pmb->options->output_dir() + "/" +
                      pmb->options->basename() + "." + op.file_id() +
                      (nproc > 1 ? ".r" + std::to_string(rank) : "") + ".bp";
  adios_ = std::make_unique<adios2::ADIOS>();
  io_ = adios_->DeclareIO("snapy." + op.file_id());
  io_.SetEngine(engine_name_);
  if (engine_name_ == "SST") {
    // no reader: neither wait nor fail; a slow reader cannot stall the model
    io_.SetParameters({{"RendezvousReaderCount", "0"},
                       {"QueueLimit", "3"},
                       {"QueueFullPolicy", "Discard"},
                       {"ReserveQueueLimit", "1"},
                       {"MarshalMethod", "BP5"}});
  }
  double_ = op.double_precision();
  // BP5 appends on a restart; SST is a live stream and always starts fresh.
  // A resumed run repeats the output times beyond the restart point (the
  // writer schedule restores next_time), so the stored steps from that point
  // on are overwritten rather than kept: AppendAfterSteps keeps only the
  // steps whose time precedes this (first) write and the engine appends
  // after them. Readers then see one record per time and need no
  // de-duplication, as with the netcdf file-number overwrite.
  auto mode = adios2::Mode::Write;
  if (engine_name_ == "BP5") {
    std::ifstream probe(fname + "/md.idx");
    if (probe.good()) {
      size_t keep = 0;
      {
        adios2::ADIOS reader;
        auto rio = reader.DeclareIO("snapy.probe." + op.file_id());
        rio.SetEngine("BP5");
        auto reng = rio.Open(fname, adios2::Mode::ReadRandomAccess);
        auto tv = rio.InquireVariable<double>("time");
        if (tv) {
          size_t nsteps = tv.Steps();
          tv.SetStepSelection({0, nsteps});
          std::vector<double> stored(nsteps);
          reng.Get(tv, stored, adios2::Mode::Sync);
          double eps = 1e-9 * std::max(1.0, std::abs(time));
          for (double s : stored)
            if (s < time - eps) ++keep;
        }
        reng.Close();
      }
      io_.SetParameter("AppendAfterSteps", std::to_string(keep));
      mode = adios2::Mode::Append;
    }
  }
  engine_ = io_.Open(fname, mode);
}

void Adios2Sink::write(MeshBlockImpl* pmb, Frame const& fr,
                       OutputOptionsImpl const& op, int file_number,
                       double time) {
  if (!engine_) open(pmb, op, time);
  int rank = pmb->options->layout()->rank();
  auto layout = pmb->get_layout();
  auto [level, lx1, lx2, lx3, nb1, nb2, nb3, face, pcol, prow] =
      output_block_location(layout, rank);
  bool sl[3] = {!op.x1_slice().empty(), !op.x2_slice().empty(),
                !op.x3_slice().empty()};
  int nc[3] = {fr.ie - fr.is + 1, fr.je - fr.js + 1, fr.ke - fr.ks + 1};
  int loc[3] = {lx1, lx2, lx3}, nb[3] = {nb1, nb2, nb3};
  for (int d = 0; d < 3; ++d)
    if (sl[d]) loc[d] = 0, nb[d] = 1;
  bool cs = layout->options->is_cubed_sphere();
  // the panels are laid out 3 x 2 along (x2, x3), as the netcdf combine does
  if (cs) {
    nb[1] *= 3, nb[2] *= 2;
    loc[1] += pcol * nb1 * 0 + pcol * (nb[1] / 3);
    loc[2] += prow * (nb[2] / 2);
  }

  engine_.BeginStep();
  if (!io_.InquireVariable<double>("time"))
    io_.DefineVariable<double>("time");
  engine_.Put(io_.InquireVariable<double>("time"), time);
  if (!io_.InquireVariable<int>("file_number"))
    io_.DefineVariable<int>("file_number");
  engine_.Put(io_.InquireVariable<int>("file_number"), file_number);

  // coordinates once per stream: the block's cell centres along each axis,
  // at their global offsets (faces follow in the full implementation); their
  // type follows the stream precision, as the netcdf coordinates do
  std::vector<torch::Tensor> keep;  // deferred Put: alive until EndStep
  if (!coords_written_) {
    auto pc = pmb->pcoord;
    torch::Tensor cv[3] = {pc->x1v, pc->x2v, pc->x3v};
    int lo[3] = {fr.is, fr.js, fr.ks};
    double shift[3] = {0., pcol * M_PI / 2., prow * M_PI / 2.};
    for (int d = 0; d < 3; ++d) {
      std::string name = "x" + std::to_string(d + 1);
      auto x = cv[d].to(torch::kCPU, torch::kFloat64).contiguous();
      std::vector<double> v;
      auto const* xp = x.data_ptr<double>();
      for (int i = lo[d]; i < lo[d] + nc[d]; ++i)
        v.push_back(xp[sl[d] ? fr.slice[d][i] : i] + (cs ? shift[d] : 0.));
      adios2::Dims cshape{size_t(nc[d] * nb[d])}, cstart{size_t(nc[d] * loc[d])},
          ccount{size_t(nc[d])};
      if (double_) {
        auto var = io_.InquireVariable<double>(name);
        if (!var) var = io_.DefineVariable<double>(name, cshape, cstart, ccount);
        keep.push_back(torch::tensor(v, torch::kFloat64));
        engine_.Put(var, keep.back().data_ptr<double>());
      } else {
        auto var = io_.InquireVariable<float>(name);
        if (!var) var = io_.DefineVariable<float>(name, cshape, cstart, ccount);
        keep.push_back(torch::tensor(v, torch::kFloat64).to(torch::kFloat32));
        engine_.Put(var, keep.back().data_ptr<float>());
      }
    }
    coords_written_ = true;
  }

  // fields: cells ('c') as one global array [x1, x3, x2]; every other kind
  // (face grids, columns, planes, scalars) as a block-local array for now
  for (auto const& f : fr.fields) {
    char k = fr.kind(f);
    std::array<size_t, 3> count;
    if (k == 'p')
      count = {1, size_t(nc[2]), size_t(nc[1])};
    else
      count = {size_t(k == '1' || k == 'f' ? nc[0] + 1 : nc[0]),
               size_t(k == '3' ? nc[2] + 1 : nc[2]),
               size_t(k == '2' ? nc[1] + 1 : nc[1])};
    adios2::Dims shape, start, cnt(count.begin(), count.end());
    // cells and (off the sphere) face grids are one global array: a face
    // axis holds nc*nb + 1 points, each block writes its nc + 1 faces from
    // nc*loc, so neighbours overlap on the one shared face and write the
    // same value twice, as the netcdf combine does; columns, planes and
    // scalars stay block-local for now, and so do face grids on the cubed
    // sphere: there the face axis would span the whole 3 x 2 mosaic with
    // one shared point at each panel boundary (nc*nb_mosaic + 1, as the
    // netcdf combine lays it out), and the two panels meeting at that
    // index hold different values, so exactly one of them may write it;
    // that single-writer rule is left to the follow-up
    bool global = k == 'c' || (!cs && (k == '1' || k == '2' || k == '3'));
    if (global) {
      shape = {size_t(nc[0] * nb[0] + (k == '1')),
               size_t(nc[2] * nb[2] + (k == '3')),
               size_t(nc[1] * nb[1] + (k == '2'))};
      start = {size_t(nc[0] * loc[0]), size_t(nc[2] * loc[2]),
               size_t(nc[1] * loc[1])};
    }
    int n = 0;
    for (auto const& raw_name : f.names()) {
      std::string name = sanitize_netcdf_name(raw_name);
      auto t = fr.pack(f, n++);
      if (double_) {
        auto var = io_.InquireVariable<double>(name);
        if (!var) var = io_.DefineVariable<double>(name, shape, start, cnt);
        else if (global) var.SetSelection({start, cnt});
        keep.push_back(t.to(torch::kFloat64).contiguous());
        put(var, keep.back());
      } else {
        auto var = io_.InquireVariable<float>(name);
        if (!var) var = io_.DefineVariable<float>(name, shape, start, cnt);
        else if (global) var.SetSelection({start, cnt});
        keep.push_back(t.to(torch::kFloat32).contiguous());
        put(var, keep.back());
      }
    }
  }
  engine_.EndStep();  // the step becomes visible to a reader here
}

}  // namespace

std::shared_ptr<Sink> make_adios2_sink(OutputOptionsImpl const& op) {
  return std::make_shared<Adios2Sink>(op);
}
#else
std::shared_ptr<Sink> make_adios2_sink(OutputOptionsImpl const&) {
  throw std::runtime_error("Output type 'adios2' requires ADIOS2=ON.");
}
#endif

}  // namespace snap
