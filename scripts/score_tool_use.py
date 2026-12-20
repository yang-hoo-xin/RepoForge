"""Score a frozen JSONL corpus against recorded tool trajectories or compare paired menus."""

import argparse
import json
from pathlib import Path

from src.mod_agent.evaluation.tool_selection import compare, load_rows, score_suite


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--compare-on-demand", type=Path)
    args = parser.parse_args()
    cases, actual = load_rows(args.cases), load_rows(args.observations)
    result = (
        compare(cases, actual, load_rows(args.compare_on_demand))
        if args.compare_on_demand
        else score_suite(cases, actual)
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
