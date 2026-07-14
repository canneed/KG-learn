from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from kgie.engine import evaluate, load_config, predict, train
from kgie.prepare import convert_cluener, convert_duie


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description="KGIE Chinese information extraction toolkit")
    commands = root.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="convert a public dataset to unified JSONL")
    prepare.add_argument("--dataset", required=True, choices=["cluener", "duie"])
    prepare.add_argument("--input", required=True); prepare.add_argument("--output", required=True)
    for name in ("train", "evaluate", "predict"):
        sub = commands.add_parser(name)
        sub.add_argument("--config", required=True)
        if name != "train": sub.add_argument("--checkpoint", required=True)
        if name == "predict":
            # nargs/const keeps PowerShell's `--text ''` from failing before our
            # intentional empty-text handling can run.
            sub.add_argument("--text", nargs="?", const="", required=True)
    pipeline = commands.add_parser("pipeline", help="run NER followed by relation classification")
    pipeline.add_argument("--ner-config", required=True); pipeline.add_argument("--ner-checkpoint", required=True)
    pipeline.add_argument("--relation-config", required=True); pipeline.add_argument("--relation-checkpoint", required=True)
    pipeline.add_argument("--text", nargs="?", const="", required=True)
    prompt = commands.add_parser("llm-prompt", help="build a provider-independent structured extraction prompt")
    prompt.add_argument("--text", required=True); prompt.add_argument("--relations", nargs="+", required=True)
    validate = commands.add_parser("llm-validate", help="validate an LLM JSON response against its source text")
    validate.add_argument("--text", required=True)
    source = validate.add_mutually_exclusive_group(required=True)
    source.add_argument("--response")
    source.add_argument("--response-file")
    return root


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.command == "prepare":
        (convert_cluener if args.dataset == "cluener" else convert_duie)(args.input, args.output)
        return 0
    if args.command == "pipeline":
        from kgie.pipeline import predict_pipeline
        output = predict_pipeline(args.text, load_config(args.ner_config), args.ner_checkpoint,
                                  load_config(args.relation_config), args.relation_checkpoint)
        print(json.dumps(output, ensure_ascii=False, indent=2)); return 0
    if args.command == "llm-prompt":
        from kgie.llm import build_prompt
        print(build_prompt(args.text, args.relations)); return 0
    if args.command == "llm-validate":
        from kgie.llm import validate_llm_output
        raw = args.response if args.response is not None else Path(args.response_file).read_text(encoding="utf-8")
        print(json.dumps(validate_llm_output(args.text, raw).to_dict(), ensure_ascii=False, indent=2)); return 0
    config = load_config(args.config)
    if args.command == "train":
        print(train(config)); return 0
    if args.command == "evaluate":
        evaluate(config, args.checkpoint); return 0
    print(json.dumps(predict(config, args.checkpoint, args.text), ensure_ascii=False, indent=2)); return 0


if __name__ == "__main__":
    sys.exit(main())
