import argparse
import json

from bc_subtype.data import prepare
from bc_subtype.download import download
from bc_subtype.evaluate import evaluate
from bc_subtype.interpretation import interpret
from bc_subtype.selection import rank_folds
from bc_subtype.stability import analyze


def main():
    parser = argparse.ArgumentParser(description="TCGA-BRCA data and baseline setup")
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("download", help="Fetch and verify pinned public source files")
    fetch.add_argument("--raw-dir", default="data/raw")
    prep = commands.add_parser("prepare", help="Match, log-transform and audit the cohort")
    prep.add_argument("--raw-dir", default="data/raw")
    prep.add_argument("--out-dir", default="data/processed")
    run = commands.add_parser("baseline", help="Run reference baseline validation")
    run.add_argument("--data-dir", default="data/processed")
    run.add_argument("--config", default="configs/baselines.json")
    run.add_argument("--output-dir", default="results/baselines")
    run.add_argument("--rankings", help="Also evaluate fold-wise ANOVA/L1 top-k gene panels")
    rank = commands.add_parser("rank", help="Rank genes (ANOVA, L1) on every training fold")
    rank.add_argument("--data-dir", default="data/processed")
    rank.add_argument("--config", default="configs/baselines.json")
    rank.add_argument("--output-dir", default="results/selection")
    rank.add_argument("--methods", nargs="+", default=["anova", "l1"])
    rank.add_argument("--n-rank", type=int, default=500)
    rank.add_argument("--jobs", type=int, default=4)
    stab = commands.add_parser("stability", help="Selection frequency, Jaccard and PAM50 overlap")
    stab.add_argument("--rankings", default="docs/validation/selection-rankings.tsv")
    stab.add_argument("--qc", default="docs/validation/qc.json")
    stab.add_argument("--output-dir", default="results/stability")
    interp = commands.add_parser(
        "interpret", help="Expression profiles of selected genes, ERBB2 checks and Figure 5"
    )
    interp.add_argument("--data-dir", default="data/processed")
    interp.add_argument("--validation-dir", default="docs/validation")
    interp.add_argument("--output-dir", default="results/interpretation")
    subm = commands.add_parser(
        "submission", help="Build the Canvas project/ folder, notebook and project.zip"
    )
    subm.add_argument("--data-dir", default="data/processed")
    subm.add_argument("--output-dir", default="results/submission")
    args = parser.parse_args()
    if args.command == "download":
        download(args.raw_dir)
    elif args.command == "prepare":
        print(json.dumps(prepare(args.raw_dir, args.out_dir), indent=2))
    elif args.command == "rank":
        rankings = rank_folds(
            args.data_dir, args.output_dir, args.config, args.methods, args.n_rank, args.jobs
        )
        print(f"Saved {len(rankings)} ranked genes to {args.output_dir}/rankings.tsv")
    elif args.command == "stability":
        print(analyze(args.rankings, args.output_dir, args.qc).to_string(index=False))
    elif args.command == "submission":
        from bc_subtype.submission import build  # needs the optional "submission" extra

        print(json.dumps(build(args.data_dir, args.output_dir), indent=2))
    elif args.command == "interpret":
        result = interpret(args.data_dir, args.validation_dir, args.output_dir)
        print(result["consistent"].to_string(index=False))
        print(f"Saved tables and Figure 5 to {args.output_dir}")
    else:
        summary = evaluate(args.data_dir, args.output_dir, args.config, args.rankings)
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
