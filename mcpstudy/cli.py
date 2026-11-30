"""Command line entry point: python -m mcpstudy.cli [demo|score|run]."""
from __future__ import annotations

import argparse

from .data import DETECTORS


def _names(raw: str) -> tuple[str, ...]:
    names = tuple(s.strip().lower() for s in raw.split(",") if s.strip())
    if not names or len(names) != len(set(names)) or set(names) - set(DETECTORS):
        raise argparse.ArgumentTypeError(f"Choose unique names from {', '.join(DETECTORS)}")
    return names


def main() -> None:
    parser = argparse.ArgumentParser(description="Fixed vs balanced MCP for AI text detection")
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="Generate synthetic scored CSV (pipeline check only)")
    demo.add_argument("--output", required=True)
    demo.add_argument("--n-human", type=int, default=8000)
    demo.add_argument("--n-ai", type=int, default=3000)
    demo.add_argument("--max-tokens", type=int, default=512)
    scorer = sub.add_parser("score", help="Use actual pretrained models to score input CSV")
    scorer.add_argument("--input", required=True)
    scorer.add_argument("--output", required=True)
    scorer.add_argument("--detectors", type=_names, default=DETECTORS)
    scorer.add_argument("--lm-model", default="gpt2-xl")
    scorer.add_argument("--binoculars-observer", default="tiiuae/falcon-7b")
    scorer.add_argument("--binoculars-performer", default="tiiuae/falcon-7b-instruct")
    scorer.add_argument("--max-tokens", type=int, default=512)
    scorer.add_argument("--device", default="cpu")
    scorer.add_argument("--bfloat16", action="store_true")
    runner = sub.add_parser("run", help="Calibrate and evaluate an existing scored CSV")
    runner.add_argument("--input", required=True)
    runner.add_argument("--output-dir", required=True)
    runner.add_argument("--detectors", type=_names, default=DETECTORS)
    runner.add_argument("--alphas", default="0.01,0.005")
    runner.add_argument("--seeds", default="42,43,44,45,46")
    runner.add_argument("--width", type=int, default=100)
    runner.add_argument("--max-tokens", type=int, default=512)
    runner.add_argument("--n-design", type=int, default=1000)
    runner.add_argument("--n-cal", type=int, default=4000)
    runner.add_argument("--n-test-human", type=int, default=2500)
    runner.add_argument("--n-test-ai", type=int, default=2500)
    runner.add_argument("--no-charts", action="store_true")
    args = parser.parse_args()
    if args.command == "demo":
        from .demo import generate
        generate(args.output, args.n_human, args.n_ai, args.max_tokens)
        print(f"Synthetic check data written to {args.output}")
    elif args.command == "score":
        from .scoring import score_csv
        score_csv(args.input, args.output, args.detectors, args.lm_model,
                  args.binoculars_observer, args.binoculars_performer,
                  args.max_tokens, args.device, args.bfloat16)
        print(f"Model scores written to {args.output}")
    else:
        from .pipeline import run
        try:
            alphas = tuple(float(x) for x in args.alphas.split(","))
            seeds = tuple(int(x) for x in args.seeds.split(","))
            if not alphas or not seeds: raise ValueError("Empty alphas or seeds")
        except ValueError as exc:
            parser.error(str(exc))
        result = run(args.input, args.output_dir, args.detectors, alphas, seeds,
                     args.width, args.max_tokens, args.n_design, args.n_cal,
                     args.n_test_human, args.n_test_ai, not args.no_charts)
        print(result.to_string(index=False))
        print(f"Tables and charts: {args.output_dir}")


if __name__ == "__main__":
    main()
