"""Build the two Lane B launch layouts and normalize each rank's environment."""
import argparse
import json
import os
from pathlib import Path
import socket
import sys


RANKS = 6


def result_role(gpu_model):
    return "screen-only" if "L40S" in gpu_model.upper() else "gate-candidate"


def add_layout_arguments(parser):
    parser.add_argument("--layout", choices=("single-node", "six-node"), default="single-node")
    parser.add_argument("--hostfile", type=Path, help="Open MPI hostfile for six-node layout")
    parser.add_argument("--master-addr", help="reachable first host for native CUDA UCX rendezvous")
    parser.add_argument("--port", type=int, default=29517, help="native rendezvous port")


def layout_identity(args):
    if args.layout == "single-node":
        if args.hostfile or args.master_addr:
            raise ValueError("single-node does not take a hostfile or master address")
        return {"layout": args.layout, "nodes": 1, "ranks_per_node": RANKS,
                "master_addr": "127.0.0.1", "port": args.port}
    if not args.hostfile or not args.master_addr:
        raise ValueError("six-node requires a hostfile and a reachable first host")
    hosts = [line.strip() for line in args.hostfile.read_text().splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
    if (len(hosts) != RANKS or len(set(hosts)) != RANKS or
            any(len(host.split()) != 1 or host.startswith("-") for host in hosts)):
        raise ValueError("use six distinct hostnames, one per hostfile line, without slot options")
    if args.master_addr != hosts[0] or args.master_addr in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("use the first hostfile hostname as the reachable master address")
    return {"layout": args.layout, "nodes": RANKS, "ranks_per_node": 1,
            "master_addr": args.master_addr, "port": args.port, "hosts": hosts}


def native_command(args, native_args, *, inventory=None, receipt=None, profile=None):
    layout = layout_identity(args)
    if args.layout == "single-node":
        # Keep torchrun's own rendezvous on a different port from the native TCPStore.
        command = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                   f"--nproc-per-node={RANKS}", "--no-python"]
    else:
        command = ["mpirun", "--hostfile", str(args.hostfile.resolve()), "-np", str(RANKS),
                   "--map-by", "ppr:1:node", "--rank-by", "slot", "--bind-to", "none"]
    wrapper = [sys.executable, str(Path(__file__).resolve()), "--layout", args.layout,
               "--master-addr", layout["master_addr"], "--port", str(layout["port"])]
    if inventory is not None:
        wrapper += ["--inventory", str(inventory.resolve())]
    if receipt is not None:
        wrapper += ["--receipt", str(receipt.resolve())]
    if profile is not None:
        wrapper += ["--profile", str(profile.resolve())]
    return command + wrapper + ["--", str(args.driver.resolve()), *native_args]


def rank_environment(layout, source):
    if layout == "single-node":
        rank, size, local_rank, local_size = (
            int(source[key]) for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE")
        )
        expected_size = RANKS
        expected_rank = rank
    else:
        rank, size, local_rank, local_size = (
            int(source["OMPI_COMM_WORLD_" + key])
            for key in ("RANK", "SIZE", "LOCAL_RANK", "LOCAL_SIZE")
        )
        expected_size = 1
        expected_rank = 0
    if size != RANKS or not 0 <= rank < RANKS or local_size != expected_size or local_rank != expected_rank:
        raise ValueError("launcher did not place ranks according to the selected layout")
    return rank, local_rank


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", choices=("single-node", "six-node"), required=True)
    parser.add_argument("--master-addr", required=True)
    parser.add_argument("--port", required=True)
    parser.add_argument("--inventory", type=Path)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("supply the native command after --")
    rank, local_rank = rank_environment(args.layout, os.environ)
    placement = {"rank": rank, "local_rank": local_rank, "host": socket.gethostname(),
                 "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                 "cuda_device_order": os.environ.get("CUDA_DEVICE_ORDER")}
    gpu_info = None
    if args.inventory:
        import torch

        count = torch.cuda.device_count()
        if ((args.layout == "single-node" and count < RANKS) or
                (args.layout == "six-node" and count != 1)):
            raise ValueError("expose at least six GPUs on one node or exactly one GPU per separate node")
        gpu = torch.cuda.get_device_properties(local_rank)
        gpu_info = {"name": gpu.name, "total_memory": gpu.total_memory,
                    "uuid": str(getattr(gpu, "uuid", ""))}
        (args.inventory / f"placement-{rank}.json").write_text(json.dumps({
            **placement, "gpu": gpu_info,
        }) + "\n")
    if args.receipt:
        expected = json.loads(args.receipt.read_text())["placements"][rank]
        if any(expected[key] != value for key, value in placement.items()):
            raise ValueError("rank placement differs from the step 0 receipt")
        gpu_info = expected["gpu"]
    if gpu_info is not None:
        command += ["--result-role", result_role(gpu_info["name"])]
    if args.profile:
        command = ["nsys", "profile", "--trace=cuda,nvtx,osrt", "--sample=none",
                   "--capture-range=cudaProfilerApi", "--capture-range-end=stop",
                   "-o", str(args.profile / f"rank-{rank}"), *command]
    os.environ.update(RANK=str(rank), PROCESS_RANK=str(rank), WORLD_SIZE=str(RANKS),
                      PROCESS_WORLD_SIZE=str(RANKS), LOCAL_RANK=str(local_rank),
                      MASTER_ADDR=args.master_addr, MASTER_PORT=args.port, BACKEND="ucx")
    os.execvp(command[0], command)


if __name__ == "__main__":
    main()
