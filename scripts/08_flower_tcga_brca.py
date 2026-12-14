#!/usr/bin/env python3
"""Same Fed-TCGA-BRCA FedAvg, but through Flower (ClientApp/ServerApp, simulation engine).

Purpose: prove the Flower environment works and that it reproduces the in-process engine
(scripts/00_smoke_flamby_tcga_brca.py, FedAvg row). Once this matches, moving the PSMA
U-Net to real separate machines is a transport change, not a maths change.

Needs: pip install "flwr[simulation]"   (tested with flwr 1.37)
"""
import argparse
import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fedpsma.flamby_tcga import cindex, cox_loss, load, tensors  # noqa: E402

from flwr.app import ArrayRecord, ConfigRecord, Context, Message, MetricRecord, RecordDict  # noqa: E402
from flwr.clientapp import ClientApp  # noqa: E402
from flwr.serverapp import Grid, ServerApp  # noqa: E402
from flwr.serverapp.strategy import FedAvg  # noqa: E402
from flwr.simulation import run_simulation  # noqa: E402

DATA_DIR = ROOT / "data" / "flamby_tcga_brca"
ARGS = {"rounds": 30, "seed": 0}
RESULT = {}

client_app = ClientApp()


@client_app.train()
def train(msg: Message, context: Context) -> Message:
    center = int(context.node_config["partition-id"])       # one supernode = one TCGA center
    df = load(DATA_DIR)
    local = df[(df.part == "train") & (df.center == center)]
    model = nn.Linear(39, 1)
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    seed = int(msg.content["config"]["seed"]) + center
    dl = DataLoader(TensorDataset(*tensors(local)), batch_size=8, shuffle=True,
                    generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.Adam(model.parameters(), lr=float(msg.content["config"]["lr"]))
    model.train()
    for x, y in dl:
        opt.zero_grad()
        cox_loss(model(x), y).backward()
        opt.step()
    reply = RecordDict({"arrays": ArrayRecord(model.state_dict()),
                        "metrics": MetricRecord({"num-examples": len(local)})})
    return Message(content=reply, reply_to=msg)


server_app = ServerApp()


@server_app.main()
def main_server(grid: Grid, context: Context) -> None:
    torch.manual_seed(ARGS["seed"])
    df = load(DATA_DIR)
    test = df[df.part == "test"]

    def evaluate_fn(server_round: int, arrays: ArrayRecord) -> MetricRecord:
        # simulation convenience: the server scores the pooled test set; clients' raw data never move
        m = nn.Linear(39, 1)
        m.load_state_dict(arrays.to_torch_state_dict())
        c = cindex(m, test)
        RESULT.setdefault("curve", []).append((server_round, c))
        return MetricRecord({"pooled_test_cindex": c})

    strategy = FedAvg(fraction_train=1.0, fraction_evaluate=0.0, min_train_nodes=6, min_available_nodes=6)
    result = strategy.start(grid=grid, initial_arrays=ArrayRecord(nn.Linear(39, 1).state_dict()),
                            num_rounds=ARGS["rounds"],
                            train_config=ConfigRecord({"lr": 0.1, "seed": ARGS["seed"]}),
                            evaluate_fn=evaluate_fn)
    final = nn.Linear(39, 1)
    final.load_state_dict(result.arrays.to_torch_state_dict())
    RESULT["final_cindex"] = cindex(final, test)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    ARGS.update(rounds=args.rounds, seed=args.seed)
    load(DATA_DIR)  # download once before workers start
    run_simulation(server_app=server_app, client_app=client_app, num_supernodes=6,
                   backend_config={"client_resources": {"num_cpus": 1, "num_gpus": 0.0}})
    out = ROOT / "results" / "smoke_flamby"
    out.mkdir(parents=True, exist_ok=True)
    line = f"Flower FedAvg (seed {args.seed}, {args.rounds} rounds): pooled test C-index = {RESULT.get('final_cindex', float('nan')):.3f}"
    (out / "FLOWER_SMOKE_TEST.md").write_text(f"# Flower smoke test\n\n{line}\n")
    print(line)


if __name__ == "__main__":
    main()
