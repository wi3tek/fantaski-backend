import math
from typing import Any, List, Optional, Tuple

_UNCLASSIFIED_STATUSES = {"DNS", "DSQ", "NPS", "SCR", "DNF"}
_MIN_DISTANCE_M = 30.0
_MAX_DISTANCE_M = 260.0
_DROP_THRESHOLD = 0.20
_MISSING_FIS_THRESHOLD = 0.25
_MISSING_FIS_MIN_ATHLETES = 5

_DISTANCE_FIELDS = ("distance", "dist", "dist_1", "dist_2")
_POINTS_FIELDS = ("total_points", "points", "competition_points", "points_1", "points_2")
_SPEED_FIELDS = ("speed", "speed_1", "speed_2")


def _get_results_list(doc: Optional[dict]) -> list:
    if not isinstance(doc, dict):
        return []
    results_data = doc.get("results_data")
    if not isinstance(results_data, dict):
        return []
    res = results_data.get("results")
    return res if isinstance(res, list) else []


def _is_explicitly_cancelled(doc: Optional[dict]) -> bool:
    if not isinstance(doc, dict):
        return False
    results_data = doc.get("results_data")
    return bool(
        doc.get("is_cancelled") is True
        or (isinstance(results_data, dict) and results_data.get("is_cancelled") is True)
    )


def _count_classified(results: list) -> int:
    count = 0
    for row in results:
        if not isinstance(row, dict):
            continue
        status = str(row.get("status") or "").strip().upper()
        if status in _UNCLASSIFIED_STATUSES:
            continue
        count += 1
    return count


def _parse_finite_float(val: Any) -> Tuple[bool, Optional[float]]:
    """Zwraca (czy_poprawne, wartość_float_lub_None). Pomija None i pusty string."""
    if val is None or val == "":
        return True, None
    if isinstance(val, bool):
        return False, None
    try:
        parsed = float(val)
    except (TypeError, ValueError):
        return False, None
    if not math.isfinite(parsed):
        return False, None
    return True, parsed


def _check_numeric_fields(container: dict, flags_set: set) -> None:
    for field in _DISTANCE_FIELDS:
        if field in container:
            ok, dist = _parse_finite_float(container.get(field))
            if not ok or (dist is not None and not (_MIN_DISTANCE_M <= dist <= _MAX_DISTANCE_M)):
                flags_set.add("INVALID_DISTANCE")

    for field in _POINTS_FIELDS:
        if field in container:
            ok, _ = _parse_finite_float(container.get(field))
            if not ok:
                flags_set.add("INVALID_POINTS")

    for field in _SPEED_FIELDS:
        if field in container:
            ok, speed = _parse_finite_float(container.get(field))
            if not ok or (speed is not None and speed < 0.0):
                flags_set.add("INVALID_POINTS")


def validate_session_payload(
    new_doc: dict,
    existing_doc: dict | None = None,
) -> tuple[bool, list[str]]:
    """
    Waliduje merytoryczną poprawność payloadu sesji przed automatycznym zapisem do `sessions`.
    Zwraca (is_valid, anomaly_flags).
    """
    flags: List[str] = []
    new_results = _get_results_list(new_doc)
    existing_results = _get_results_list(existing_doc)
    new_cancelled = _is_explicitly_cancelled(new_doc)

    # 1. RESULTS_WIPED: existing_doc ma niepuste wyniki, a new_doc jest puste bez jawnego odwołania
    if existing_doc is not None and len(existing_results) > 0 and len(new_results) == 0 and not new_cancelled:
        flags.append("RESULTS_WIPED")

    # 2. ATHLETE_COUNT_DROP: liczba sklasyfikowanych zawodników spadła o > 20% względem existing_doc
    if existing_doc is not None and not new_cancelled:
        existing_classified = _count_classified(existing_results)
        new_classified = _count_classified(new_results)
        if existing_classified > 0 and new_classified > 0:
            drop_ratio = (existing_classified - new_classified) / existing_classified
            if drop_ratio > _DROP_THRESHOLD:
                flags.append("ATHLETE_COUNT_DROP")

    # 3. INVALID_DISTANCE / INVALID_POINTS: zakres odległości [30.0, 260.0], NaN/inf, ujemna prędkość
    numeric_flags: set = set()
    missing_fis_count = 0
    has_missing_name = False

    for row in new_results:
        if not isinstance(row, dict):
            has_missing_name = True
            missing_fis_count += 1
            continue

        if not str(row.get("name") or "").strip():
            has_missing_name = True

        if not str(row.get("fis_code") or "").strip():
            missing_fis_count += 1

        _check_numeric_fields(row, numeric_flags)

        for list_key in ("jumps", "rounds"):
            sub_items = row.get(list_key)
            if isinstance(sub_items, list):
                for item in sub_items:
                    if isinstance(item, dict):
                        _check_numeric_fields(item, numeric_flags)

    for nf in ("INVALID_DISTANCE", "INVALID_POINTS"):
        if nf in numeric_flags:
            flags.append(nf)

    # 4. MISSING_FIS_CODES: > 25% wyników (dla >= 5 zawodników) bez fis_code lub brak name
    if has_missing_name or (
        len(new_results) >= _MISSING_FIS_MIN_ATHLETES
        and (missing_fis_count / len(new_results)) > _MISSING_FIS_THRESHOLD
    ):
        flags.append("MISSING_FIS_CODES")

    # 5. MODIFIED_OFFICIAL: existing_doc jest OFFICIAL (lub brak results_status przy istniejących wynikach) i zmienił się checksum
    if existing_doc is not None:
        existing_status = existing_doc.get("results_status")
        is_existing_official = (
            existing_status == "OFFICIAL"
            or (not existing_status and len(existing_results) > 0)
        )
        if is_existing_official:
            from app.services.scrapers.results_job_manager import generate_full_checksum

            existing_hash = generate_full_checksum(existing_doc)
            new_hash = generate_full_checksum(new_doc)
            if existing_hash != new_hash:
                flags.append("MODIFIED_OFFICIAL")

    return (len(flags) == 0, flags)
