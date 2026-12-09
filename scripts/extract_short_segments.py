"""CLI to extract and verify CMNav short-trajectory-segment datasets.

Examples:
  # List built-in short-segment presets
  python scripts/extract_short_segments.py --list-presets

  # Extract a single preset from an existing CMNav delivery learning.json
  python scripts/extract_short_segments.py \
      --input data/research_deliveries/mp3d_oracle_dev_v1/learning.json \
      --output data/research_short_segments/mp3d_oracle_dev_v1_short16_motion \
      --preset short16_motion

  # Batch-extract multiple short standards at once from a session catalog
  python scripts/extract_short_segments.py \
      --input data/research_batches/20261023_scale_catalog_v1/index.json \
      --output data/research_short_segments/20261023_scale_suite \
      --presets short8_raw,short16_raw,short16_motion,short32_motion \
      --split-by trajectory --val-ratio 0.15 --test-ratio 0.15

  # Verify an extracted short-segment dataset
  python scripts/extract_short_segments.py --verify data/research_short_segments/mp3d_oracle_dev_v1_short16_motion
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys

_REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if _REPO_SRC.is_dir() and str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

try:
    from cmnav.research_data.short_segments import (
        PRESETS,
        extract_short_segments,
        verify_short_segments,
    )
except ModuleNotFoundError:
    _MOD_PATH = _REPO_SRC / "cmnav/research_data/short_segments.py"
    _SPEC = importlib.util.spec_from_file_location("cmnav_short_segments", _MOD_PATH)
    assert _SPEC is not None and _SPEC.loader is not None
    _MOD = importlib.util.module_from_spec(_SPEC)
    _SPEC.loader.exec_module(_MOD)
    PRESETS = _MOD.PRESETS
    extract_short_segments = _MOD.extract_short_segments
    verify_short_segments = _MOD.verify_short_segments


def _parse_remap(value: str | None) -> tuple[str, str] | None:
    if value is None:
        return None
    if "=" not in value:
        raise ValueError("--remap-prefix must have the form OLD_PREFIX=NEW_PREFIX")
    old, new = value.split("=", 1)
    if not old or not new:
        raise ValueError("--remap-prefix requires non-empty OLD_PREFIX and NEW_PREFIX")
    return (old, new)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list-presets", action="store_true", help="Print built-in short-segment standards and exit.")
    parser.add_argument("--verify", type=Path, help="Verify an existing short-segment dataset directory.")
    parser.add_argument("--verify-arrays", action="store_true", help="Also load start/end RGB-D arrays during verification.")

    parser.add_argument("--input", type=Path, help="Input learning.json, session catalog index.json, raw run dir, or trajectory dir.")
    parser.add_argument("--output", type=Path, help="Output directory (single dataset or parent dir when using --presets).")
    parser.add_argument("--version", type=str, default=None, help="Dataset version label (defaults to output directory name).")

    parser.add_argument("--preset", choices=sorted(PRESETS), default=None, help="Use one built-in short-segment standard.")
    parser.add_argument(
        "--presets",
        type=str,
        default=None,
        help="Comma-separated list of presets (or 'all') to build a multi-standard suite under --output.",
    )

    parser.add_argument("--length", type=int, default=16, help="Number of actions per short segment (T actions, T+1 frames).")
    parser.add_argument("--stride", type=int, default=None, help="Sliding window stride (defaults to --length for non-overlapping).")
    parser.add_argument("--min-forward-actions", type=int, default=0, help="Minimum MOVE_FORWARD actions required per segment.")
    parser.add_argument("--max-turn-ratio", type=float, default=1.0, help="Maximum allowed fraction of TURN_LEFT/TURN_RIGHT actions.")
    parser.add_argument("--exclude-stop", action="store_true", help="Reject windows containing a STOP action.")
    parser.add_argument("--include-short-tail", action="store_true", help="Also emit remaining tail segment if >= --min-tail-length.")
    parser.add_argument("--min-tail-length", type=int, default=4, help="Minimum tail length when --include-short-tail is enabled.")
    parser.add_argument("--max-segments-per-trajectory", type=int, default=None, help="Optional cap on accepted segments per source trajectory.")

    parser.add_argument("--split-by", choices=("none", "trajectory", "scene"), default="none", help="Group-level split assigned BEFORE slicing.")
    parser.add_argument("--val-ratio", type=float, default=0.0, help="Validation split fraction (when --split-by != none).")
    parser.add_argument("--test-ratio", type=float, default=0.0, help="Test split fraction (when --split-by != none).")
    parser.add_argument("--seed", type=int, default=20261206, help="Deterministic seed for group splitting.")
    parser.add_argument("--remap-prefix", type=str, default=None, help="Remap absolute paths inside manifests: OLD_PREFIX=NEW_PREFIX.")
    parser.add_argument("--purpose", type=str, default="development", help="Dataset purpose metadata field.")

    args = parser.parse_args(argv)

    if args.list_presets:
        print(json.dumps(PRESETS, ensure_ascii=False, indent=2))
        return 0

    if args.verify is not None:
        result = verify_short_segments(args.verify, verify_arrays=args.verify_arrays)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if args.input is None or args.output is None:
        parser.error("--input and --output are required unless --list-presets or --verify is specified.")

    remap = _parse_remap(args.remap_prefix)

    if args.presets is not None:
        if args.preset is not None:
            parser.error("Use either --preset or --presets, not both.")
        preset_names = sorted(PRESETS) if args.presets.strip().lower() == "all" else [
            name.strip() for name in args.presets.split(",") if name.strip()
        ]
        unknown = [name for name in preset_names if name not in PRESETS]
        if unknown:
            parser.error(f"Unknown preset(s): {', '.join(unknown)}")
        suite_root = args.output.resolve()
        suite_root.mkdir(parents=True, exist_ok=True)
        suite_results = []
        for name in preset_names:
            cfg = PRESETS[name]
            target_dir = suite_root / name
            version = f"{args.version or suite_root.name}_{name}"
            res = extract_short_segments(
                args.input,
                target_dir,
                dataset_version=version,
                length=cfg["length"],
                stride=cfg["stride"],
                min_forward_actions=cfg["min_forward_actions"],
                max_turn_ratio=cfg["max_turn_ratio"],
                exclude_stop=args.exclude_stop,
                include_short_tail=args.include_short_tail,
                min_tail_length=args.min_tail_length,
                max_segments_per_trajectory=args.max_segments_per_trajectory,
                split_by=args.split_by,
                val_ratio=args.val_ratio,
                test_ratio=args.test_ratio,
                seed=args.seed,
                remap=remap,
                purpose=args.purpose,
            )
            suite_results.append({"preset": name, **res})
        print(json.dumps({"status": "passed", "suite_root": str(suite_root), "datasets": suite_results}, ensure_ascii=False, indent=2))
        return 0

    if args.preset is not None:
        cfg = PRESETS[args.preset]
        length = cfg["length"]
        stride = cfg["stride"]
        min_forward_actions = cfg["min_forward_actions"]
        max_turn_ratio = cfg["max_turn_ratio"]
    else:
        length = args.length
        stride = args.stride
        min_forward_actions = args.min_forward_actions
        max_turn_ratio = args.max_turn_ratio

    dataset_version = args.version or args.output.resolve().name
    result = extract_short_segments(
        args.input,
        args.output,
        dataset_version=dataset_version,
        length=length,
        stride=stride,
        min_forward_actions=min_forward_actions,
        max_turn_ratio=max_turn_ratio,
        exclude_stop=args.exclude_stop,
        include_short_tail=args.include_short_tail,
        min_tail_length=args.min_tail_length,
        max_segments_per_trajectory=args.max_segments_per_trajectory,
        split_by=args.split_by,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        remap=remap,
        purpose=args.purpose,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
