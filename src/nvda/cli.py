"""Command line: `python -m nvda.cli train` (used by `make train`)."""
from __future__ import annotations

import argparse
import json
import logging
import sys

from .agent import Agent
from .config import load_settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="nvda")
    sub = ap.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train", help="train a candidate on the currently visible data and gate it")
    tr.add_argument("--trigger", default="manual_make_train")
    sub.add_parser("status", help="print serving model and registry history")
    args = ap.parse_args(argv)

    s = load_settings()
    agent = Agent(s, client=None) if not s.replay else Agent(s)
    if args.cmd == "train":
        # offline: development CSV; replay: currently visible merged history (state/history.csv)
        agent.history = agent.load_dev_history()
        cur = agent.registry.current()
        out = agent._train(trigger=args.trigger, as_of=None, label_cutoff=None)
        agent._record_train_outcome(None, out, trigger_evidence=None)
        man = out.details.get("manifest", {})
        print(json.dumps({"status": out.status, "candidate": out.candidate_version,
                          "serving": agent.serving_version(),
                          "previous_serving": cur["model_version"] if cur else None,
                          "holdout": man.get("holdout"), "gate": man.get("gate"),
                          "mlflow_run_id": man.get("mlflow_run_id")}, indent=2, default=str))
        return 0
    if args.cmd == "status":
        print(json.dumps({"current": agent.registry.current(),
                          "history": agent.registry.history()[-10:]}, indent=2, default=str))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
