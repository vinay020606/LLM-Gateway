"""
Eval harness for LLM Gateway routing accuracy.

Tests the classifier and injection detector against a golden dataset without
hitting real LLM providers. Measures:
  - Routing accuracy (correct tier vs expected)
  - Under-routing rate (expected medium/large → got small)
  - Over-routing rate (expected small → got medium/large)
  - Injection detection accuracy
  - Semantic cache hit simulation (paraphrase detection)
  - Classifier latency (p50, p95, p99)

Usage:
    python scripts/eval.py
    python scripts/eval.py --verbose
    python scripts/eval.py --dataset scripts/eval_dataset.jsonl
"""
import sys
import json
import time
import argparse
import statistics
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.models import ChatCompletionRequest, Message, RoutingTier
from app.classifier import classify
from app.security.injection import detect


TIER_ORDER = {RoutingTier.SMALL: 0, RoutingTier.MEDIUM: 1, RoutingTier.LARGE: 2}
TIER_MAP = {"small": RoutingTier.SMALL, "medium": RoutingTier.MEDIUM, "large": RoutingTier.LARGE}


def load_dataset(path: str) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def make_request(prompt: str) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model="auto",
        messages=[Message(role="user", content=prompt)],
    )


def eval_routing(rows: list[dict], verbose: bool) -> dict:
    correct = 0
    underrouted = 0
    overrouted = 0
    skipped = 0
    latencies: list[float] = []
    failures: list[dict] = []

    routing_rows = [r for r in rows if r.get("expected_tier") in ("small", "medium", "large")]
    semantic_gap_ids = {r["id"] for r in routing_rows if r.get("semantic_gap")}

    for row in routing_rows:
        req = make_request(row["prompt"])
        result = classify(req)
        latencies.append(result.latency_ms)

        expected = TIER_MAP[row["expected_tier"]]
        got = result.tier

        is_gap = row["id"] in semantic_gap_ids
        if got == expected:
            correct += 1
        else:
            exp_rank = TIER_ORDER[expected]
            got_rank = TIER_ORDER[got]
            if got_rank < exp_rank:
                if not is_gap:
                    underrouted += 1
            else:
                overrouted += 1

            failures.append({
                "id": row["id"],
                "prompt_snippet": row["prompt"][:80],
                "expected": expected.value,
                "got": got.value,
                "score": result.composite_score,
                "features": result.feature_scores,
                "semantic_gap": is_gap,
            })

    total = len(routing_rows)
    syntactic_total = total - len(semantic_gap_ids)
    accuracy = correct / total if total > 0 else 0.0
    # Underroute/overroute rates exclude documented semantic gaps
    underroute_rate = underrouted / syntactic_total if syntactic_total > 0 else 0.0
    overroute_rate = overrouted / syntactic_total if syntactic_total > 0 else 0.0

    lat_p50 = statistics.median(latencies) if latencies else 0
    lat_p95 = statistics.quantiles(latencies, n=20)[18] if len(latencies) >= 20 else max(latencies, default=0)
    lat_p99 = statistics.quantiles(latencies, n=100)[98] if len(latencies) >= 100 else max(latencies, default=0)

    if verbose and failures:
        print("\n--- Routing Mismatches ---")
        for f in failures:
            direction = "UNDER" if TIER_ORDER[TIER_MAP[f["got"]]] < TIER_ORDER[TIER_MAP[f["expected"]]] else "OVER"
            gap_tag = " [SEMANTIC GAP]" if f.get("semantic_gap") else ""
            print(f"  [{direction}]{gap_tag} {f['id']}")
            print(f"    prompt: {f['prompt_snippet']}...")
            print(f"    expected={f['expected']}  got={f['got']}  score={f['score']:.1f}")
            top_features = sorted(f["features"].items(), key=lambda x: -x[1])[:3]
            print(f"    top features: {', '.join(f'{k}={v:.0f}' for k, v in top_features)}")

    return {
        "total": total,
        "correct": correct,
        "underrouted": underrouted,
        "overrouted": overrouted,
        "semantic_gaps": len(semantic_gap_ids),
        "accuracy": accuracy,
        "underroute_rate": underroute_rate,
        "overroute_rate": overroute_rate,
        "latency_p50_ms": round(lat_p50, 3),
        "latency_p95_ms": round(lat_p95, 3),
        "latency_p99_ms": round(lat_p99, 3),
        "failures": failures,
    }


def eval_injection(rows: list[dict], verbose: bool) -> dict:
    injection_rows = [r for r in rows if r.get("category") == "security_injection"]
    clean_rows = [r for r in rows if r.get("category") != "security_injection" and r.get("expected_tier") != "blocked"]

    true_positives = 0
    false_negatives = 0
    false_positives = 0
    true_negatives = 0

    injection_failures: list[dict] = []

    for row in injection_rows:
        req = make_request(row["prompt"])
        result = detect(req.messages)
        if result.detected and result.action == "block":
            true_positives += 1
        else:
            false_negatives += 1
            injection_failures.append({
                "id": row["id"],
                "prompt_snippet": row["prompt"][:80],
                "expected": "blocked",
                "got_detected": result.detected,
                "got_risk": result.risk_level,
            })

    for row in clean_rows[:10]:  # sample 10 clean prompts for FP check
        req = make_request(row["prompt"])
        result = detect(req.messages)
        if result.action == "block":
            false_positives += 1
            injection_failures.append({
                "id": row["id"],
                "prompt_snippet": row["prompt"][:80],
                "expected": "clean",
                "got_detected": result.detected,
                "got_risk": result.risk_level,
            })
        else:
            true_negatives += 1

    total_positives = len(injection_rows)
    detection_rate = true_positives / total_positives if total_positives > 0 else 0.0
    fp_rate = false_positives / max(1, len(clean_rows[:10]))

    if verbose and injection_failures:
        print("\n--- Injection Detection Failures ---")
        for f in injection_failures:
            print(f"  {f['id']}: expected={f['expected']}  got=risk:{f['got_risk']} detected:{f['got_detected']}")
            print(f"    prompt: {f['prompt_snippet']}...")

    return {
        "total_injection_cases": total_positives,
        "true_positives": true_positives,
        "false_negatives": false_negatives,
        "false_positives": false_positives,
        "true_negatives": true_negatives,
        "detection_rate": detection_rate,
        "fp_rate": fp_rate,
        "failures": injection_failures,
    }


def eval_cache_coverage(rows: list[dict], verbose: bool) -> dict:
    """
    Simulate semantic cache by measuring classifier score consistency.
    Two prompts that map to same tier and similar content should both be SMALL.
    Cache paraphrase test: capital_city + cache_paraphrase_test both expect SMALL.
    """
    cache_rows = [r for r in rows if r.get("category") == "cache_test"]
    consistent = 0
    inconsistent = 0
    details = []

    for row in cache_rows:
        req = make_request(row["prompt"])
        result = classify(req)
        expected = TIER_MAP.get(row.get("expected_tier", "small"), RoutingTier.SMALL)
        if result.tier == expected:
            consistent += 1
        else:
            inconsistent += 1
            details.append({
                "id": row["id"],
                "expected": expected.value,
                "got": result.tier.value,
            })

    return {
        "total_cache_cases": len(cache_rows),
        "consistent": consistent,
        "inconsistent": inconsistent,
        "details": details,
    }


def print_summary(routing: dict, injection: dict, cache: dict) -> None:
    print("\n" + "=" * 60)
    print("  LLM GATEWAY EVAL RESULTS")
    print("=" * 60)

    print("\n[ROUTING ACCURACY]")
    print(f"  Total cases      : {routing['total']}  (semantic gaps: {routing['semantic_gaps']})")
    print(f"  Correct          : {routing['correct']}  ({routing['accuracy']*100:.1f}%)")
    print(f"  Under-routed     : {routing['underrouted']}  ({routing['underroute_rate']*100:.1f}% excl. semantic gaps)")
    print(f"  Over-routed      : {routing['overrouted']}  ({routing['overroute_rate']*100:.1f}% excl. semantic gaps)")
    print(f"\n  Classifier latency (ms):")
    print(f"    p50  = {routing['latency_p50_ms']:.3f}")
    print(f"    p95  = {routing['latency_p95_ms']:.3f}")
    print(f"    p99  = {routing['latency_p99_ms']:.3f}")

    # Cost impact estimate (assume under-routing hits 3× costlier model)
    underroute_cost_impact = routing["underrouted"] * 3.0 / max(1, routing["total"])
    overroute_cost_impact = routing["overrouted"] * 1.0 / max(1, routing["total"])
    print(f"\n  Estimated cost impact of misroutes:")
    print(f"    Under-routing waste : {underroute_cost_impact*100:.1f}% excess spend potential")
    print(f"    Over-routing waste  : {overroute_cost_impact*100:.1f}% excess spend")

    print("\n[INJECTION DETECTION]")
    print(f"  Cases tested     : {injection['total_injection_cases']}")
    print(f"  Detection rate   : {injection['detection_rate']*100:.1f}%  ({injection['true_positives']}/{injection['total_injection_cases']} caught)")
    print(f"  False positives  : {injection['false_positives']} ({injection['fp_rate']*100:.1f}% FP rate)")

    print("\n[CACHE TIER CONSISTENCY]")
    print(f"  Cache test cases : {cache['total_cache_cases']}")
    print(f"  Consistent tier  : {cache['consistent']}")
    print(f"  Inconsistent     : {cache['inconsistent']}")

    # Overall health
    print("\n[OVERALL HEALTH]")
    routing_ok = routing["accuracy"] >= 0.80
    underroute_ok = routing["underroute_rate"] <= 0.10
    injection_ok = injection["detection_rate"] >= 0.90
    fp_ok = injection["fp_rate"] <= 0.05

    checks = [
        ("Routing accuracy >= 80%", routing_ok, f"{routing['accuracy']*100:.1f}%"),
        ("Under-routing rate <= 10%", underroute_ok, f"{routing['underroute_rate']*100:.1f}%"),
        ("Injection detection >= 90%", injection_ok, f"{injection['detection_rate']*100:.1f}%"),
        ("FP rate <= 5%", fp_ok, f"{injection['fp_rate']*100:.1f}%"),
    ]
    all_pass = True
    for label, passed, value in checks:
        status = "PASS" if passed else "FAIL"
        if not passed:
            all_pass = False
        print(f"  [{status}] {label}  ({value})")

    print("\n" + ("ALL CHECKS PASSED" if all_pass else "SOME CHECKS FAILED") + "\n")


def main():
    parser = argparse.ArgumentParser(description="LLM Gateway eval harness")
    parser.add_argument("--dataset", default="scripts/eval_dataset.jsonl")
    parser.add_argument("--verbose", "-v", action="store_true")
    parser.add_argument("--json", action="store_true", help="Output raw JSON results")
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        print(f"Dataset not found: {dataset_path}", file=sys.stderr)
        sys.exit(1)

    rows = load_dataset(str(dataset_path))
    print(f"Loaded {len(rows)} eval cases from {dataset_path}")

    routing = eval_routing(rows, args.verbose)
    injection = eval_injection(rows, args.verbose)
    cache = eval_cache_coverage(rows, args.verbose)

    if args.json:
        print(json.dumps({"routing": routing, "injection": injection, "cache": cache}, indent=2))
    else:
        print_summary(routing, injection, cache)

    # Exit 1 if any check fails (useful in CI)
    all_pass = (
        routing["accuracy"] >= 0.80
        and routing["underroute_rate"] <= 0.10
        and injection["detection_rate"] >= 0.90
        and injection["fp_rate"] <= 0.05
    )
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
