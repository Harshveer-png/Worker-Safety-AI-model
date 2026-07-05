"""
compliance.py
-------------
Standalone compliance scoring utility.
Can be imported by the backend or used independently for testing.

Usage:
    from utils.compliance import compute_score, get_decision
"""

# ── PPE Weights ─────────────────────────────────────────────────────
PPE_WEIGHTS = {
    "helmet": 40,
    "vest":   35,
    "gloves": 25,
}

# ── Threshold ────────────────────────────────────────────────────────
SAFE_THRESHOLD = 75


def compute_score(ppe_status: dict) -> int:
    """
    Calculate compliance score (0–100) from PPE detection results.

    Parameters:
        ppe_status (dict): e.g. {"helmet": True, "vest": True, "gloves": False}

    Returns:
        int: Compliance score between 0 and 100.

    Example:
        >>> compute_score({"helmet": True, "vest": True, "gloves": False})
        75
    """
    score = 0
    for item, detected in ppe_status.items():
        if detected:
            score += PPE_WEIGHTS.get(item, 0)
    return min(score, 100)  # cap at 100 just in case


def get_decision(score: int) -> dict:
    """
    Determine SAFE / UNSAFE based on score.

    Parameters:
        score (int): Compliance score (0–100)

    Returns:
        dict: {
            "status":  "SAFE" | "UNSAFE",
            "access":  "GRANTED" | "DENIED",
            "color":   "green" | "red",
            "message": str,
        }
    """
    if score >= SAFE_THRESHOLD:
        return {
            "status":  "SAFE",
            "access":  "GRANTED",
            "color":   "green",
            "message": "All mandatory PPE detected. Worker may proceed.",
        }
    else:
        return {
            "status":  "UNSAFE",
            "access":  "DENIED",
            "color":   "red",
            "message": f"Compliance score {score}% is below required {SAFE_THRESHOLD}%. Access denied.",
        }


def get_missing_items(ppe_status: dict) -> list:
    """
    Return list of PPE items that are NOT detected.

    Parameters:
        ppe_status (dict): e.g. {"helmet": True, "vest": False, "gloves": False}

    Returns:
        list: e.g. ["vest", "gloves"]
    """
    return [item for item, detected in ppe_status.items() if not detected]


def generate_report(ppe_status: dict) -> str:
    """
    Generate a human-readable compliance report string.

    Useful for logging or displaying in the console.
    """
    score   = compute_score(ppe_status)
    decision = get_decision(score)
    missing  = get_missing_items(ppe_status)

    lines = [
        "=" * 45,
        "  PPE COMPLIANCE REPORT",
        "=" * 45,
    ]

    for item, detected in ppe_status.items():
        icon   = "✔" if detected else "✖"
        weight = PPE_WEIGHTS.get(item, 0)
        pts    = weight if detected else 0
        lines.append(f"  {icon} {item.upper():<12}  {pts:>2} / {weight} pts")

    lines += [
        "-" * 45,
        f"  SCORE   : {score} / 100",
        f"  STATUS  : {decision['status']}",
        f"  ACCESS  : {decision['access']}",
        f"  MISSING : {', '.join(missing) if missing else 'None'}",
        "=" * 45,
    ]

    return "\n".join(lines)


# ── Quick self-test ──────────────────────────────────────────────────
if __name__ == "__main__":
    test_cases = [
        {"helmet": True,  "vest": True,  "gloves": True},   # 100 — SAFE
        {"helmet": True,  "vest": True,  "gloves": False},  #  75 — SAFE (borderline)
        {"helmet": True,  "vest": False, "gloves": False},  #  40 — UNSAFE
        {"helmet": False, "vest": False, "gloves": False},  #   0 — UNSAFE
    ]

    for tc in test_cases:
        print(generate_report(tc))
        print()
