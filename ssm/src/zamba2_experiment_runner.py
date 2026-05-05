import argparse
import json
import subprocess
from pathlib import Path


def run_cmd(cmd: list[str]) -> None:
    print("[RUN]", " ".join(cmd))
    subprocess.run(cmd, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="统一运行 Phase1/2/3")
    parser.add_argument("--python", type=str, default="python")
    parser.add_argument("--model-id", type=str, default="Zyphra/Zamba2-1.2B-instruct")
    parser.add_argument("--prefix-a", type=str, required=True)
    parser.add_argument("--prefix-b", type=str, required=True)
    parser.add_argument("--suffix", type=str, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--output-root", type=str, default="ssm/runs/zamba2_suffix_blend")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.output_root)
    p1 = root / "phase1"
    p2 = root / "phase2"
    p3 = root / "phase3"
    root.mkdir(parents=True, exist_ok=True)

    common = [
        "--model-id",
        args.model_id,
        "--max-new-tokens",
        str(args.max_new_tokens),
        "--device",
        args.device,
        "--dtype",
        args.dtype,
        "--seed",
        str(args.seed),
    ]
    if args.trust_remote_code:
        common.append("--trust-remote-code")

    run_cmd(
        [
            args.python,
            "ssm/src/zamba2_phase1_baseline.py",
            "--prefix-a",
            args.prefix_a,
            "--suffix",
            args.suffix,
            "--output-dir",
            str(p1),
            *common,
        ]
    )

    run_cmd(
        [
            args.python,
            "ssm/src/zamba2_phase2_naive_injection.py",
            "--prefix-a",
            args.prefix_a,
            "--prefix-b",
            args.prefix_b,
            "--suffix",
            args.suffix,
            "--phase1-cache",
            str(p1 / "phase1_cache_snapshot.pt"),
            "--phase1-metrics",
            str(p1 / "phase1_metrics.json"),
            "--output-dir",
            str(p2),
            *common,
        ]
    )

    run_cmd(
        [
            args.python,
            "ssm/src/zamba2_phase3_variants.py",
            "--prefix-a",
            args.prefix_a,
            "--prefix-b",
            args.prefix_b,
            "--suffix",
            args.suffix,
            "--phase1-cache",
            str(p1 / "phase1_cache_snapshot.pt"),
            "--warmup-ratio",
            str(args.warmup_ratio),
            "--output-dir",
            str(p3),
            *common,
        ]
    )

    with (root / "runner_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "phase1": str(p1 / "phase1_metrics.json"),
                "phase2": str(p2 / "phase2_metrics.json"),
                "phase3": str(p3 / "phase3_metrics.json"),
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(f"[Runner] done: {root / 'runner_manifest.json'}")


if __name__ == "__main__":
    main()
