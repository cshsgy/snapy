// ADIOS2 sink (lane 5 of the output-formats campaign): one BP5 (or SST)
// stream per output and rank, one ADIOS2 step per write (the step is the
// time axis), every block Put at its global offset, no combine. Serial ADIOS2
// build: each rank writes its own stream with the block's global
// Shape/Start/Count recorded in the variable, so a reader assembles the ranks
// without a combine pass. Cells are [x1, x3, x2]; on the cubed sphere every
// global array carries a face axis, [x1, face, x3, x2], with lon and lat as
// [face, x3, x2] arrays (CANOE-108); the 3 x 2 panel mosaic stays in the
// netcdf and pnetcdf files only.
//
// Beside every stream a `<stream>.index.json` (written atomically after the
// first step) records the block rank, its process and local index, its face,
// the layout and, per variable, the global shape, start and count; the same
// values sit on the stream as attributes (`<name>/global_shape`, `<name>/start`,
// `<name>/count`; `layout`, `time_axis`, `precision`, `block_rank`, `face`).
// Before lane 1's per-process stream lands, every block writes its own stream
// and index file; a reader lists the index files to assemble the run.
//
// Deck: `type: adios2`, `engine: BP5|SST` (default BP5); float32 unless
// `double_precision: true`. Refused at setup when the build has ADIOS2=OFF
// (meshblock.cpp names the type), and here when `include_ghost_zones` is on
// (the ghost rows of neighbouring blocks would overlap in the global array).

// C/C++
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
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
  //! open at the first write; on a restart `file_number` (the restored
  //! counter) selects the stored steps to keep (see AppendAfterSteps) and
  //! `time` is that write's time, checked against the last kept step
  void open(MeshBlockImpl* pmb, OutputOptionsImpl const& op, int file_number,
            double time);
  //! Put t (host, or device memory when ADIOS2 has GPU support) deferred
  template <typename T>
  void put(adios2::Variable<T> var, torch::Tensor const& t);
  //! the stream-level and per-variable attributes, once, before the first
  //! EndStep (so a reader of step 0 sees them)
  void define_attributes(int rank, int face, bool cs);
  //! `<stream>.index.json` beside the stream, written to a temporary name and
  //! renamed, once the first step is committed
  void write_index_file(MeshBlockImpl const* pmb, int rank, int face, bool cs);

  //! a variable as this block writes it: global shape (empty when the
  //! variable is block-local), start and count
  struct VarMeta {
    adios2::Dims shape, start, count;
  };

  bool device_direct_ = false;
  std::string engine_name_;
  std::string fname_;
  std::unique_ptr<adios2::ADIOS> adios_;
  adios2::IO io_;
  adios2::Engine engine_;
  bool double_ = false;
  bool coords_written_ = false;
  bool index_written_ = false;
  std::map<std::string, VarMeta> meta_;
};

namespace {
std::string json_escape(std::string const& s) {
  std::string out;
  for (char c : s) {
    if (c == '\\' || c == '"') out += '\\';
    out += c;
  }
  return out;
}
std::string json_dims(adios2::Dims const& d) {
  std::string s = "[";
  for (size_t i = 0; i < d.size(); ++i)
    s += (i ? ", " : "") + std::to_string(d[i]);
  return s + "]";
}
}  // namespace

void Adios2Sink::define_attributes(int rank, int face, bool cs) {
  io_.DefineAttribute<std::string>("layout",
                                   std::string(cs ? "cubed-sphere" : "cartesian"));
  io_.DefineAttribute<std::string>("time_axis", std::string("adios2 step"));
  io_.DefineAttribute<std::string>(
      "precision", std::string(double_ ? "float64" : "float32"));
  io_.DefineAttribute<int64_t>("block_rank", int64_t(rank));
  io_.DefineAttribute<int64_t>("face", cs ? int64_t(face) : int64_t(-1));
  for (auto const& [name, m] : meta_) {
    std::vector<int64_t> gs(m.shape.begin(), m.shape.end()),
        st(m.start.begin(), m.start.end()), ct(m.count.begin(), m.count.end());
    if (!gs.empty()) {
      io_.DefineAttribute<int64_t>("global_shape", gs.data(), gs.size(), name);
      io_.DefineAttribute<int64_t>("start", st.data(), st.size(), name);
    }
    io_.DefineAttribute<int64_t>("count", ct.data(), ct.size(), name);
  }
}

void Adios2Sink::write_index_file(MeshBlockImpl const* pmb, int rank, int face,
                                  bool cs) {
  auto lo = pmb->options->layout();
  std::string path = fname_.substr(0, fname_.size() - 3) + ".index.json";
  std::ostringstream o;
  o << "{\n  \"stream\": \"" << json_escape(fname_) << "\",\n"
    << "  \"engine\": \"" << engine_name_ << "\",\n"
    << "  \"rank\": " << rank << ",\n"
    << "  \"process\": " << lo->owner_process_rank(rank) << ",\n"
    << "  \"local_block\": " << lo->local_block_index(rank) << ",\n"
    << "  \"face\": " << (cs ? std::to_string(face) : std::string("null"))
    << ",\n"
    << "  \"layout\": \"" << (cs ? "cubed-sphere" : "cartesian") << "\",\n"
    << "  \"time\": \"adios2 step\",\n"
    << "  \"precision\": \"" << (double_ ? "float64" : "float32") << "\",\n"
    << "  \"variables\": {\n";
  bool first = true;
  for (auto const& [name, m] : meta_) {
    o << (first ? "" : ",\n") << "    \"" << json_escape(name)
      << "\": {\"global_shape\": " << json_dims(m.shape)
      << ", \"start\": " << json_dims(m.start) << ", \"count\": "
      << json_dims(m.count) << "}";
    first = false;
  }
  o << "\n  }\n}\n";
  std::string tmp = path + ".tmp";
  {
    std::ofstream f(tmp);
    if (!f) throw std::runtime_error("Output type 'adios2': cannot write " + tmp);
    f << o.str();
  }
  if (std::rename(tmp.c_str(), path.c_str()) != 0)
    throw std::runtime_error("Output type 'adios2': cannot rename " + tmp +
                             " to " + path);
}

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
                      int file_number, double time) {
  int rank = pmb->options->layout()->rank();
  // every block of the run (the cubed-sphere panels are not in the px*py*pz count)
  int nblocks = pmb->options->layout()->process_world_size() *
                pmb->options->layout()->blocks_per_process();
  make_output_dir(pmb);
  // <basename>.<fileid>[.r<rank>].bp ; one stream per output and block rank
  // (one block per process: the block rank is the process rank; several
  // blocks on a process each keep their own stream until lane 1's shared
  // per-process stream lands)
  std::string fname = pmb->options->output_dir() + "/" +
                      pmb->options->basename() + "." + op.file_id() +
                      (nblocks > 1 ? ".r" + std::to_string(rank) : "") + ".bp";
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
  // The writer numbers every record it emits (file_number), and the restart
  // file restores that counter, so the store keeps exactly the first
  // file_number records (AppendAfterSteps) and the engine appends after
  // them: records beyond the counter were written by the run that died and
  // are overwritten by the replay, as the netcdf file-number overwrite does.
  // Step i of the store therefore always carries file_number i; if the
  // schedule fires again at the resume point the duplicate time appears in
  // BP5 exactly as it appears in the netcdf numbering.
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
        auto fv = rio.InquireVariable<int>("file_number");
        size_t nsteps = tv ? tv.Steps() : 0;
        if (file_number < 0 || size_t(file_number) > nsteps) {
          reng.Close();
          throw std::runtime_error(
              "Output type 'adios2': the restart counter is " +
              std::to_string(file_number) + " but " + fname + " holds " +
              std::to_string(nsteps) + " steps; the store is short of the "
              "restart file");
        }
        keep = size_t(file_number);
        if (keep > 0) {
          // consistency: the last kept record precedes or coincides with
          // this (first resumed) write and carries counter keep - 1
          double tlast = 0.0;
          int flast = -1;
          tv.SetStepSelection({keep - 1, 1});
          reng.Get(tv, &tlast, adios2::Mode::Sync);
          if (fv) {
            fv.SetStepSelection({keep - 1, 1});
            reng.Get(fv, &flast, adios2::Mode::Sync);
          }
          double eps = 1e-9 * std::max(1.0, std::abs(time));
          if (tlast > time + eps || (fv && flast != file_number - 1)) {
            reng.Close();
            throw std::runtime_error(
                "Output type 'adios2': restart keeps " + std::to_string(keep) +
                " stored steps of " + fname + " but the last kept step has "
                "time " + std::to_string(tlast) + " (this write: " +
                std::to_string(time) + ") and file_number " +
                std::to_string(flast) + " (expected " +
                std::to_string(file_number - 1) + ")");
          }
        }
        reng.Close();
      }
      io_.SetParameter("AppendAfterSteps", std::to_string(keep));
      mode = adios2::Mode::Append;
    }
  }
  fname_ = fname;
  engine_ = io_.Open(fname, mode);
}

void Adios2Sink::write(MeshBlockImpl* pmb, Frame const& fr,
                       OutputOptionsImpl const& op, int file_number,
                       double time) {
  if (!engine_) open(pmb, op, file_number, time);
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
  // CANOE-108 (Q2): on the cubed sphere every global array carries a face
  // axis, [x1, face, x3, x2], and a block's x2/x3 indices are panel-local;
  // output_block_location folds the panels 3 x 2 for netcdf, undone here
  if (cs) {
    if (!sl[1]) nb[1] /= 3, loc[1] -= pcol * nb[1];
    if (!sl[2]) nb[2] /= 2, loc[2] -= prow * nb[2];
  }

  engine_.BeginStep();
  if (!io_.InquireVariable<double>("time"))
    io_.DefineVariable<double>("time");
  engine_.Put(io_.InquireVariable<double>("time"), time);
  if (!io_.InquireVariable<int>("file_number"))
    io_.DefineVariable<int>("file_number");
  engine_.Put(io_.InquireVariable<int>("file_number"), file_number);

  // coordinates once per stream: the block's cell centres along each axis at
  // their global offsets; their type follows the stream precision, as the
  // netcdf coordinates do. On the sphere x2 and x3 are the panel-local angles
  // (the same on every face) and lon/lat follow as [face, x3, x2] arrays.
  std::vector<torch::Tensor> keep;  // deferred Put: alive until EndStep
  if (!coords_written_) {
    auto pc = pmb->pcoord;
    torch::Tensor cv[3] = {pc->x1v, pc->x2v, pc->x3v};
    int lo[3] = {fr.is, fr.js, fr.ks};
    for (int d = 0; d < 3; ++d) {
      std::string name = "x" + std::to_string(d + 1);
      auto x = cv[d].to(torch::kCPU, torch::kFloat64).contiguous();
      std::vector<double> v;
      auto const* xp = x.data_ptr<double>();
      for (int i = lo[d]; i < lo[d] + nc[d]; ++i)
        v.push_back(xp[sl[d] ? fr.slice[d][i] : i]);
      adios2::Dims cshape{size_t(nc[d] * nb[d])}, cstart{size_t(nc[d] * loc[d])},
          ccount{size_t(nc[d])};
      meta_[name] = VarMeta{cshape, cstart, ccount};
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
    if (cs) {
      // CANOE-108: lon and lat of the cell centres as [face, x3, x2] global
      // arrays in the stream's precision, from the panel's longitude/latitude
      // the coordinate registers at reset (this block's interior)
      auto bufs = std::dynamic_pointer_cast<torch::nn::Module>(pmb->pcoord)
                      ->named_buffers();
      std::vector<long> jdx, kdx;
      for (int j = fr.js; j < fr.js + nc[1]; ++j)
        jdx.push_back(sl[1] ? fr.slice[1][j] : j);
      for (int k = fr.ks; k < fr.ks + nc[2]; ++k)
        kdx.push_back(sl[2] ? fr.slice[2][k] : k);
      auto ji = torch::tensor(jdx, torch::kLong);
      auto ki = torch::tensor(kdx, torch::kLong);
      adios2::Dims lshape{6, size_t(nc[2] * nb[2]), size_t(nc[1] * nb[1])},
          lstart{size_t(face), size_t(nc[2] * loc[2]), size_t(nc[1] * loc[1])},
          lcount{1, size_t(nc[2]), size_t(nc[1])};
      std::pair<std::string, std::string> const ll[2] = {
          {"lon", "longitude"}, {"lat", "latitude"}};
      for (auto const& [name, key] : ll) {
        meta_[name] = VarMeta{lshape, lstart, lcount};
        auto t = bufs[key]
                     .squeeze(-1)
                     .to(torch::kCPU, torch::kFloat64)
                     .index_select(0, ki)
                     .index_select(1, ji)
                     .contiguous();
        if (double_) {
          auto var = io_.InquireVariable<double>(name);
          if (!var)
            var = io_.DefineVariable<double>(name, lshape, lstart, lcount);
          keep.push_back(t);
          engine_.Put(var, keep.back().data_ptr<double>());
        } else {
          auto var = io_.InquireVariable<float>(name);
          if (!var)
            var = io_.DefineVariable<float>(name, lshape, lstart, lcount);
          keep.push_back(t.to(torch::kFloat32).contiguous());
          engine_.Put(var, keep.back().data_ptr<float>());
        }
      }
    }
    coords_written_ = true;
  }

  // fields: cells ('c') as one global array [x1, x3, x2], or [x1, face, x3,
  // x2] on the cubed sphere; every other kind (face grids, columns, planes,
  // scalars) as a block-local array for now
  for (auto const& f : fr.fields) {
    char k = fr.kind(f);
    // on the sphere the frame also carries the panel's lon/lat as planes
    // (load_hydro_output_data); the stream has them once as [face, x3, x2]
    // from the coordinate, so the planes are not written a second time
    if (cs && k == 'p' && f.names().size() == 1 &&
        (f.names().front() == "lon" || f.names().front() == "lat"))
      continue;
    // horizontal face grids on the cubed sphere are refused by name until a
    // per-panel face axis is designed (CANOE-114 ruling; no registered field
    // uses them today: *_flux grids are CCF, kind '1')
    if (cs && (k == '2' || k == '3'))
      throw std::runtime_error(
          "Output type 'adios2': field '" + f.names().front() +
          "' lives on an x" + std::string(1, k) +
          " face grid, which is not written on the cubed sphere: the "
          "per-panel face axis for x2/x3 face grids is not designed");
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
    // scalars stay block-local for now; on the cubed sphere the global
    // arrays carry the face axis, [x1, face, x3, x2], the x1 face grid
    // included, and the x2/x3 face grids are refused above
    bool global = k == 'c' || k == '1' || (!cs && (k == '2' || k == '3'));
    if (global && cs) {
      shape = {size_t(nc[0] * nb[0] + (k == '1')), 6, size_t(nc[2] * nb[2]),
               size_t(nc[1] * nb[1])};
      start = {size_t(nc[0] * loc[0]), size_t(face), size_t(nc[2] * loc[2]),
               size_t(nc[1] * loc[1])};
      cnt = {count[0], 1, count[1], count[2]};
    } else if (global) {
      shape = {size_t(nc[0] * nb[0] + (k == '1')),
               size_t(nc[2] * nb[2] + (k == '3')),
               size_t(nc[1] * nb[1] + (k == '2'))};
      start = {size_t(nc[0] * loc[0]), size_t(nc[2] * loc[2]),
               size_t(nc[1] * loc[1])};
    }
    int n = 0;
    for (auto const& raw_name : f.names()) {
      std::string name = sanitize_netcdf_name(raw_name);
      meta_[name] = VarMeta{shape, start, cnt};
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
  if (!index_written_) define_attributes(rank, face, cs);
  engine_.EndStep();  // the step becomes visible to a reader here
  if (!index_written_) {
    write_index_file(pmb, rank, face, cs);
    index_written_ = true;
  }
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
