from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import Any

from sqlalchemy import text

from database import engine
from status_resolver import RESOLVED_STATUS_CTE, fetch_resolved_status_distribution

# Configurable threshold (%) for High Business-Screen Rejections
HIGH_BIZ_REJECT_THRESHOLD_PCT = 25.0

# Stage -> exact status names from `statuses` table (read-only; never modify `statuses`).
STAGE_STATUS_GROUPS: dict[str, list[str]] = {
    "final_offers": [
        "Final Select",
        "Yet To Join",
        "Joined",
    ],
    "l3_plus": [
        "L3 To Be Scheduled", "L3 Scheduled", "L3 Feedback Pending", "L3 Fb", "L3 Select", "L3 Hold",
        "L4 To Be Scheduled", "L4 Scheduled", "L4 Feedback Pending", "L4 Fb", "L4 Select", "L4 Hold",
        "L5 To Be Scheduled", "L5 Scheduled", "L5 Feedback Pending", "L5 Fb", "L5 Select", "L5 Hold",
    ],
    "l2": [
        "L2 To Be Scheduled", "L2 Scheduled", "L2 Feedback Pending", "L2 Select", "L2 Hold",
    ],
    "l1": [
        "L1 To Be Scheduled", "L1 Scheduled", "L1 Feedback Pending", "L1 Select", "L1 Hold",
    ],
    "screening": [
        "Awaiting Internal Screening Feedback",
        "HM Screening Pending",
        "Awaiting Screening Feedback",
        "Screening Scheduled",
        "Screen Fb",
        "Screen Feedback pending",
    ],
}

REJECTION_BRANCH_GROUPS: dict[str, list[str]] = {
    "final_reject": ["Final Reject", "Final Drop", "No Show", "Drop"],
    "l3_plus_reject": ["L3 Reject", "L3 Drop", "L4 Reject", "L4 Drop", "L5 Reject", "L5 Drop"],
    "l2_reject": ["L2 Reject", "L2 Drop"],
    "l1_reject": ["L1 Reject", "L1 Drop"],
    "screening_reject": ["Sourcing Reject", "Internal Reject", "Screen Reject", "Business Screen Reject"],
}

STAGE_LABELS: dict[str, str] = {
    "all_submissions": "All Candidates / Candidate Submissions",
    "screening": "Screening",
    "l1": "L1",
    "l2": "L2",
    "l3_plus": "L3 and Above",
    "final_offers": "Final Select / Offers",
    "screening_reject": "Screening Rejections",
    "l1_reject": "L1 Rejections & Drops",
    "l2_reject": "L2 Rejections & Drops",
    "l3_plus_reject": "L3 and Above Rejections & Drops",
    "final_reject": "Final / Offer Rejections & Drops",
    "other_unresolved": "Other / Unresolved",
}

INTERVIEW_COMPLETED_STATUSES = [
    "Completed",
    "L1 Select", "L2 Select", "L3 Select", "L4 Select", "L5 Select",
    "L1 Reject", "L2 Reject", "L3 Reject", "L4 Reject", "L5 Reject",
    "L1 Hold", "L2 Hold", "L3 Hold", "L4 Hold", "L5 Hold",
    "Final Select", "Final Reject",
]
INTERVIEW_SCHEDULED_STATUSES = [
    "Scheduled",
    "Screening Scheduled",
    "L1 Scheduled", "L2 Scheduled", "L3 Scheduled", "L4 Scheduled", "L5 Scheduled",
    "L1 Feedback Pending", "L2 Feedback Pending", "L3 Feedback Pending",
    "L4 Feedback Pending", "L5 Feedback Pending",
    "L1 Feedback pending", "L2 Feedback pending", "L3 Feedback pending",
    "L4 Feedback pending", "L5 Feedback pending",
]
INTERVIEW_NOSHOW_STATUSES = {"No Show", "No Show - Rescheduled", "No Show - Drop"}
WEEKDAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri"]

# Post-business-screen statuses (L1–L5 and Final/Offer/Joining/NoShow/Drop) from `statuses` table
POST_BUSINESS_SCREEN_STATUSES: tuple[str, ...] = (
    "L1 To Be Scheduled", "L1 Scheduled", "L1 Feedback Pending", "L1 Select", "L1 Reject", "L1 Hold", "L1 Drop",
    "L2 To Be Scheduled", "L2 Scheduled", "L2 Feedback Pending", "L2 Select", "L2 Reject", "L2 Hold", "L2 Drop",
    "L3 To Be Scheduled", "L3 Scheduled", "L3 Feedback Pending", "L3 Fb", "L3 Select", "L3 Reject", "L3 Hold", "L3 Drop",
    "L4 To Be Scheduled", "L4 Scheduled", "L4 Feedback Pending", "L4 Fb", "L4 Select", "L4 Reject", "L4 Hold", "L4 Drop",
    "L5 To Be Scheduled", "L5 Scheduled", "L5 Feedback Pending", "L5 Fb", "L5 Select", "L5 Reject", "L5 Hold", "L5 Drop",
    "Final Drop", "Final Reject", "Final Select", "Yet To Join", "Joined", "No Show", "Drop",
)


def _serialize(val: Any) -> Any:
    if isinstance(val, (date, datetime)):
        return val.isoformat()
    if isinstance(val, Decimal):
        return float(val)
    return val


def _current_week_bounds() -> tuple[date, date]:
    """Return (Monday, Sunday) of the current week."""
    today = date.today()
    week_start = today - timedelta(days=today.weekday())
    week_end = week_start + timedelta(days=6)
    return week_start, week_end


def _resolve_interview_range(
    range_preset: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> tuple[str, date, date]:
    """Resolve preset or custom date range for Interview Velocity & No-Show Radar."""
    today = date.today()
    preset = (range_preset or "this_week").strip().lower()

    if preset == "this_week":
        ws, we = _current_week_bounds()
        return "this_week", ws, we
    if preset == "last_week":
        ws, _ = _current_week_bounds()
        return "last_week", ws - timedelta(days=7), ws - timedelta(days=1)
    if preset == "last_10_days":
        return "last_10_days", today - timedelta(days=9), today
    if preset == "month":
        return "month", today.replace(day=1), today
    if preset == "custom":
        if not start_date or not end_date:
            raise ValueError("Custom date range requires both start_date and end_date (YYYY-MM-DD).")
        try:
            sd = date.fromisoformat(start_date.strip())
            ed = date.fromisoformat(end_date.strip())
        except ValueError as exc:
            raise ValueError("Invalid date format; expected YYYY-MM-DD.") from exc
        if sd > ed:
            raise ValueError("Start date cannot be after end date.")
        return "custom", sd, ed

    raise ValueError(f"Unsupported interview date range: {preset}")


SELECTED_INTERVIEWS_CTE = """
WITH ranked_interviews AS (
    SELECT
        i.id AS interview_id,
        i.requirement_candidate_id,
        i.round,
        i.interview_date,
        i.interview_time,
        i.mode,
        i.platform,
        i.status AS interview_status,
        rc.status AS rc_status,
        r.id AS requirement_id,
        r.req_id,
        r.role_title,
        c.name AS client_name,
        cand.full_name AS candidate_name,
        COALESCE(lv.name, 'Unspecified') AS round_label,
        EXTRACT(ISODOW FROM i.interview_date)::int AS isodow,
        ROW_NUMBER() OVER (
            PARTITION BY i.requirement_candidate_id, i.round
            ORDER BY i.interview_date DESC, i.id DESC
        ) AS rn_latest
    FROM public.interviews i
    JOIN public.requirement_candidates rc ON rc.id = i.requirement_candidate_id
    JOIN public.requirements r ON r.id = rc.requirement_id
    JOIN public.candidates cand ON cand.id = rc.candidate_id
    LEFT JOIN public.clients c ON c.id = r.client_id
    LEFT JOIN public.levels lv ON lv.id = i.round
    WHERE r.job_status = 'Open'
      AND rc.deleted_at IS NULL
      AND rc.is_archived = FALSE
      AND i.interview_date BETWEEN :range_start AND :range_end
),
selected_interviews AS (
    SELECT *
    FROM ranked_interviews
    WHERE NOT (interview_status = 'No Show - Rescheduled' AND rn_latest > 1)
)
"""


def _compute_interview_velocity(
    conn: Any,
    range_preset: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, Any]:
    """Compute Interview Velocity & No-Show Radar for the selected date range."""
    resolved_preset, range_start, range_end = _resolve_interview_range(
        range_preset, start_date, end_date
    )
    rows = conn.execute(
        text(
            f"""
            {SELECTED_INTERVIEWS_CTE}
            SELECT
                interview_id AS id,
                interview_date,
                interview_status,
                rc_status,
                isodow
            FROM selected_interviews
            """
        ),
        {"range_start": range_start, "range_end": range_end},
    ).mappings().all()

    completed_set = set(INTERVIEW_COMPLETED_STATUSES)
    scheduled_set = set(INTERVIEW_SCHEDULED_STATUSES)

    completed_count = 0
    scheduled_count = 0
    no_show_count = 0
    denominator_count = 0
    weekday_completed = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}

    for row in rows:
        ist = row["interview_status"]
        rst = row["rc_status"]
        is_no_show = (ist in INTERVIEW_NOSHOW_STATUSES) or (
            rst in INTERVIEW_NOSHOW_STATUSES and ist not in completed_set
        )
        is_completed = ist in completed_set and not is_no_show
        is_scheduled = ist in scheduled_set and not is_no_show

        if is_no_show:
            no_show_count += 1
            denominator_count += 1
        elif is_completed:
            completed_count += 1
            denominator_count += 1
            if row["isodow"] in weekday_completed:
                weekday_completed[row["isodow"]] += 1
        elif is_scheduled:
            scheduled_count += 1
            denominator_count += 1

    no_show_rate = (
        round((no_show_count / denominator_count) * 100, 1)
        if denominator_count > 0
        else 0.0
    )

    weekday_splits = [
        {
            "isodow": d,
            "label": WEEKDAY_NAMES[d - 1],
            "completed_count": weekday_completed[d],
        }
        for d in range(1, 6)
    ]

    return {
        "range_preset": resolved_preset,
        "week_start": range_start.isoformat(),
        "week_end": range_end.isoformat(),
        "total_scheduled_or_completed": completed_count + scheduled_count,
        "completed_count": completed_count,
        "scheduled_count": scheduled_count,
        "no_show_count": no_show_count,
        "denominator_count": denominator_count,
        "no_show_rate_pct": no_show_rate,
        "weekday_splits": weekday_splits,
        "denominator_explanation": (
            "No-show rate = No Show / (Completed + Scheduled + No Show) in the selected date range; "
            "only superseded 'No Show - Rescheduled' slots are deduplicated."
        ),
        "limitation_note": (
            "Superseded 'No Show - Rescheduled' records are excluded when a newer interview exists for the same "
            "(submission, round) in the range; all separate Completed attempts are preserved."
        ),
    }


def _build_near_closure_data(
    req_rows: Any,
    subs_by_req: dict[int, list[dict[str, Any]]],
    observed_rounds_by_req: dict[int, set[str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Shared Near-Closure Radar builder used by both summary counts and detail popups."""
    l3_plus_active = set(STAGE_STATUS_GROUPS["l3_plus"])
    near_closure_reqs: list[dict[str, Any]] = []
    near_closure_cands: list[dict[str, Any]] = []

    for r in req_rows:
        rid = r["id"]
        req_subs = subs_by_req.get(rid, [])
        late_round_cands = [s for s in req_subs if s["granular_status"] in l3_plus_active]
        offer_cands = [s for s in req_subs if s["granular_status"] in ("Final Select", "Yet To Join")]
        final_select_count = sum(1 for s in offer_cands if s["granular_status"] == "Final Select")
        yet_to_join_count = sum(1 for s in offer_cands if s["granular_status"] == "Yet To Join")
        joined_count = sum(1 for s in req_subs if s["granular_status"] == "Joined")

        obs = observed_rounds_by_req.get(rid, set())
        late_statuses_text = " ".join(s["granular_status"] for s in late_round_cands)
        if "L5" in obs or "L5 " in late_statuses_text:
            round_label = "L5 (Observed)"
        elif "L4" in obs or "L4 " in late_statuses_text:
            round_label = "L4 (Observed)"
        elif late_round_cands:
            round_label = "L3 (Observed)"
        else:
            round_label = "Offer Stage"

        counted_cands = late_round_cands + offer_cands
        radar_total = len(counted_cands)
        if radar_total > 0 or joined_count > 0:
            near_closure_reqs.append(
                {
                    "requirement_id": rid,
                    "req_id": r["req_id"],
                    "role_title": r["role_title"],
                    "client_name": r["client_name"] or "—",
                    "location_name": r["location_name"] or "—",
                    "final_round_label": round_label,
                    "final_round_count": len(late_round_cands),
                    "final_select_count": final_select_count,
                    "yet_to_join_count": yet_to_join_count,
                    "joined_count": joined_count,
                    "near_closure_total": radar_total,
                }
            )
            for s in counted_cands:
                ts = s.get("latest_status_ts")
                entered_d = ts.date().isoformat() if ts is not None else "Unknown"
                near_closure_cands.append(
                    {
                        "submission_id": s["submission_id"],
                        "candidate_name": s.get("candidate_name") or "—",
                        "requirement_id": rid,
                        "req_id": r["req_id"],
                        "role_title": r["role_title"],
                        "client_name": r["client_name"] or "—",
                        "current_status": s["granular_status"],
                        "interview_round": s.get("granular_level_name") or round_label,
                        "status_entered_date": entered_d,
                    }
                )

    near_closure_reqs.sort(
        key=lambda x: (x["near_closure_total"], x["joined_count"]), reverse=True
    )
    return near_closure_reqs, near_closure_cands


def get_cortex_summary(
    client: str | None = None,
    location: str | None = None,
    search: str | None = None,
    iv_range: str | None = None,
    iv_start: str | None = None,
    iv_end: str | None = None,
) -> dict[str, Any]:
    """Read-only Cortex Analytics summary reusable by HTTP API and future LangGraph tools."""
    with engine.connect() as conn:
        db_status_set = {
            r[0]
            for r in conn.execute(
                text("SELECT name FROM statuses WHERE is_active = TRUE")
            ).all()
        }

        # 1. Open requirements & Open Positions (no submission join to avoid multiplying positions)
        req_rows = conn.execute(
            text(
                """
                SELECT
                    r.id,
                    r.req_id,
                    r.role_title,
                    r.num_positions,
                    r.filled_positions,
                    c.name AS client_name,
                    l.name AS location_name
                FROM requirements r
                LEFT JOIN clients c ON c.id = r.client_id
                LEFT JOIN locations l ON l.id = r.location_id
                WHERE r.job_status = 'Open'
                ORDER BY r.id
                """
            )
        ).mappings().all()

        total_open_requirements = len(req_rows)
        open_positions = sum(
            max(0, int(r["num_positions"] or 0) - int(r["filled_positions"] or 0))
            for r in req_rows
        )

        # 2. Resolved granular statuses for all active submissions on Open requirements (single query)
        resolved_rows = conn.execute(
            text(
                f"""
                {RESOLVED_STATUS_CTE}
                SELECT
                    submission_id,
                    requirement_id,
                    candidate_id,
                    lifecycle_status,
                    granular_status,
                    granular_level_name
                FROM resolved_submissions
                """
            )
        ).mappings().all()

        # Observed interview rounds per requirement (for round usage display only)
        round_rows = conn.execute(
            text(
                """
                SELECT DISTINCT rc.requirement_id, lv.name AS level_name
                FROM interviews i
                JOIN requirement_candidates rc ON rc.id = i.requirement_candidate_id
                JOIN requirements r ON r.id = rc.requirement_id
                JOIN levels lv ON lv.id = i.round
                WHERE r.job_status = 'Open'
                  AND rc.deleted_at IS NULL
                  AND rc.is_archived = FALSE
                """
            )
        ).mappings().all()
        observed_rounds_by_req: dict[int, set[str]] = {}
        for rr in round_rows:
            observed_rounds_by_req.setdefault(rr["requirement_id"], set()).add(rr["level_name"])

        subs_by_req: dict[int, list[dict[str, Any]]] = {}
        for s in resolved_rows:
            subs_by_req.setdefault(s["requirement_id"], []).append(dict(s))

        # 3. Pipeline stage & rejection counts using resolved granular status
        stage_counts: dict[str, int] = {k: 0 for k in STAGE_STATUS_GROUPS}
        rejection_counts: dict[str, int] = {k: 0 for k in REJECTION_BRANCH_GROUPS}
        other_unresolved_count = 0

        status_to_stage = {
            st: stage for stage, statuses in STAGE_STATUS_GROUPS.items() for st in statuses
        }
        status_to_reject = {
            st: rej for rej, statuses in REJECTION_BRANCH_GROUPS.items() for st in statuses
        }

        l3_count = 0
        l4_count = 0
        l5_count = 0
        for s in resolved_rows:
            st = s["granular_status"]
            if st in status_to_stage:
                stage_key = status_to_stage[st]
                stage_counts[stage_key] += 1
                if stage_key == "l3_plus":
                    if st.startswith("L3 "):
                        l3_count += 1
                    elif st.startswith("L4 "):
                        l4_count += 1
                    elif st.startswith("L5 "):
                        l5_count += 1
            elif st in status_to_reject:
                rejection_counts[status_to_reject[st]] += 1
            else:
                other_unresolved_count += 1

        funnel_order = ["final_offers", "l3_plus", "l2", "l1", "screening"]
        reject_for_stage = {
            "final_offers": "final_reject",
            "l3_plus": "l3_plus_reject",
            "l2": "l2_reject",
            "l1": "l1_reject",
            "screening": "screening_reject",
        }

        funnel_stages = []
        for key in funnel_order:
            rej_key = reject_for_stage[key]
            stage_obj: dict[str, Any] = {
                "key": key,
                "label": STAGE_LABELS[key],
                "count": stage_counts[key],
                "statuses": [s for s in STAGE_STATUS_GROUPS[key] if s in db_status_set],
                "rejection_branch": {
                    "key": rej_key,
                    "label": STAGE_LABELS[rej_key],
                    "count": rejection_counts[rej_key],
                    "statuses": [
                        s for s in REJECTION_BRANCH_GROUPS[rej_key] if s in db_status_set
                    ],
                },
            }
            if key == "l3_plus":
                stage_obj["breakdown"] = {"L3": l3_count, "L4": l4_count, "L5": l5_count}
            funnel_stages.append(stage_obj)

        funnel_stages.append(
            {
                "key": "all_submissions",
                "label": STAGE_LABELS["all_submissions"],
                "count": len(resolved_rows),
                "statuses": [],
                "rejection_branch": None,
            }
        )

        near_closure_cards, near_closure_cands = _build_near_closure_data(
            req_rows, subs_by_req, observed_rounds_by_req
        )
        total_near_closure_candidates = len(near_closure_cands)

        # 5. Interview Velocity & Top Strip KPIs
        interview_velocity = _compute_interview_velocity(
            conn, range_preset=iv_range, start_date=iv_start, end_date=iv_end
        )
        selected_statuses = ("Final Select", "Yet To Join", "Joined")
        selected_count = sum(1 for s in resolved_rows if s["granular_status"] in selected_statuses)
        awaiting_screening_count = sum(
            1 for s in resolved_rows if s["granular_status"] == "Awaiting Screening Feedback"
        )
        business_screen_rejected_count = sum(
            1 for s in resolved_rows if s["granular_status"] == "Business Screen Reject"
        )
        post_biz_set = set(POST_BUSINESS_SCREEN_STATUSES) & db_status_set
        business_screen_selected_count = sum(
            1 for s in resolved_rows if s["granular_status"] in post_biz_set
        )
        total_interviews = int(
            conn.execute(
                text(
                    """
                    SELECT COUNT(i.id) AS total_interviews
                    FROM public.interviews i
                    JOIN public.requirement_candidates rc
                        ON i.requirement_candidate_id = rc.id
                    JOIN public.requirements r
                        ON rc.requirement_id = r.id
                    WHERE r.job_status = 'Open'
                        AND rc.deleted_at IS NULL
                        AND rc.is_archived = FALSE
                    """
                )
            ).scalar()
            or 0
        )
        l3_and_above_count = stage_counts["l3_plus"]

        return {
            "as_of_date": date.today().isoformat(),
            "total_open_requirements": total_open_requirements,
            "top_strip": {
                "open_positions": open_positions,
                "candidates_submitted": len(resolved_rows),
                "awaiting_screening": awaiting_screening_count,
                "business_screen_rejected": business_screen_rejected_count,
                "business_screen_selected": business_screen_selected_count,
                "business_screen_selected_status_exists": True,
                "business_screen_selected_note": "Counted from post-business-screen statuses (L1–L5 and Final/Offer/Joining/Drop/No Show).",
                "total_interviews": total_interviews,
                "total_interviews_scheduled": total_interviews,
                "l3_and_above": l3_and_above_count,
                "selected": selected_count,
                "selected_statuses": list(selected_statuses),
                "interviews_this_week": interview_velocity["denominator_count"],
            },
            "pipeline": {
                "stages": funnel_stages,
                "other_unresolved": {
                    "key": "other_unresolved",
                    "label": STAGE_LABELS["other_unresolved"],
                    "count": other_unresolved_count,
                },
                "l3_plus_breakdown": {"L3": l3_count, "L4": l4_count, "L5": l5_count},
                "note": "Funnel counts reflect latest resolved granular statuses from activity_timeline, not historical stage conversions.",
            },
            "near_closure": {
                "requirements_count": len(near_closure_cards),
                "candidates_count": total_near_closure_candidates,
                "items": near_closure_cards,
                "config_limitation_note": (
                    "Per-requirement configured final interview rounds are not stored in the database schema; "
                    "showing active L3+ round & offer-stage candidates with observed round labels."
                ),
            },
            "interview_velocity": interview_velocity,
            "diagnostics": {
                "interview_rounds_note": (
                    "Configured final interview round per requirement is not stored in `requirements`; "
                    "Near-Closure Radar displays observed active L3+ rounds and offer-stage candidates."
                ),
            },
        }


def get_pipeline_candidates(
    stage: str,
    status_filter: str | None = None,
    cand_search: str | None = None,
    page: int = 1,
    page_size: int = 10,
) -> dict[str, Any]:
    """Paginated candidate submissions for a clicked pipeline stage, rejection branch, or Other/Unresolved."""
    known_assigned = [
        st for grp in STAGE_STATUS_GROUPS.values() for st in grp
    ] + [
        st for grp in REJECTION_BRANCH_GROUPS.values() for st in grp
    ]

    params: dict[str, Any] = {
        "limit": page_size,
        "offset": max(0, (page - 1) * page_size),
    }

    if stage == "all_submissions":
        stage_clause = "TRUE"
        avail_statuses: list[str] = []
    elif stage in STAGE_STATUS_GROUPS:
        avail_statuses = STAGE_STATUS_GROUPS[stage]
        stage_clause = "rs.granular_status = ANY(:target_statuses)"
        params["target_statuses"] = avail_statuses
    elif stage in REJECTION_BRANCH_GROUPS:
        avail_statuses = REJECTION_BRANCH_GROUPS[stage]
        stage_clause = "rs.granular_status = ANY(:target_statuses)"
        params["target_statuses"] = avail_statuses
    elif stage == "other_unresolved":
        avail_statuses = []
        stage_clause = "NOT (rs.granular_status = ANY(:known_statuses))"
        params["known_statuses"] = known_assigned
    else:
        raise ValueError(f"Unknown pipeline stage: {stage}")

    extra_clauses = [stage_clause]
    if status_filter:
        extra_clauses.append("rs.granular_status = :status_filter")
        params["status_filter"] = status_filter
    if cand_search:
        extra_clauses.append(
            "(cand.full_name ILIKE :cand_q OR r.role_title ILIKE :cand_q OR COALESCE(c.name, '') ILIKE :cand_q)"
        )
        params["cand_q"] = f"%{cand_search.strip()}%"

    where_clause = " AND ".join(extra_clauses)

    with engine.connect() as conn:
        total = int(
            conn.execute(
                text(
                    f"""
                    {RESOLVED_STATUS_CTE}
                    SELECT COUNT(*)
                    FROM resolved_submissions rs
                    JOIN requirements r ON r.id = rs.requirement_id
                    JOIN candidates cand ON cand.id = rs.candidate_id
                    LEFT JOIN clients c ON c.id = r.client_id
                    WHERE {where_clause}
                    """
                ),
                params,
            ).scalar()
            or 0
        )

        rows = conn.execute(
            text(
                f"""
                {RESOLVED_STATUS_CTE}
                SELECT
                    rs.submission_id,
                    cand.full_name AS candidate_name,
                    r.id AS requirement_id,
                    r.req_id,
                    r.role_title,
                    c.name AS client_name,
                    rs.lifecycle_status,
                    rs.granular_status,
                    rs.granular_level_name,
                    rs.latest_status_ts
                FROM resolved_submissions rs
                JOIN requirements r ON r.id = rs.requirement_id
                JOIN candidates cand ON cand.id = rs.candidate_id
                LEFT JOIN clients c ON c.id = r.client_id
                WHERE {where_clause}
                ORDER BY rs.latest_status_ts DESC NULLS LAST, rs.submission_id DESC
                LIMIT :limit OFFSET :offset
                """
            ),
            params,
        ).mappings().all()

        breakdown = None
        if stage in ("l3_plus", "l3_plus_reject"):
            bd_rows = conn.execute(
                text(
                    f"""
                    {RESOLVED_STATUS_CTE}
                    SELECT
                        CASE
                            WHEN rs.granular_status LIKE 'L3 %' THEN 'L3'
                            WHEN rs.granular_status LIKE 'L4 %' THEN 'L4'
                            WHEN rs.granular_status LIKE 'L5 %' THEN 'L5'
                            ELSE 'Other'
                        END AS round_grp,
                        COUNT(*) AS cnt
                    FROM resolved_submissions rs
                    WHERE {stage_clause}
                    GROUP BY 1
                    """
                ),
                params,
            ).all()
            breakdown = {r[0]: int(r[1]) for r in bd_rows}

        today = date.today()
        items = []
        for row in rows:
            ts = row["latest_status_ts"]
            entered_d = ts.date() if ts is not None else None
            days_in = (today - entered_d).days if entered_d is not None else None
            items.append(
                {
                    "submission_id": row["submission_id"],
                    "candidate_name": row["candidate_name"],
                    "requirement_id": row["requirement_id"],
                    "req_id": row["req_id"],
                    "role_title": row["role_title"],
                    "client_name": row["client_name"] or "—",
                    "lifecycle_status": row["lifecycle_status"],
                    "current_status": row["granular_status"],
                    "interview_round": row["granular_level_name"] or "—",
                    "status_entered_date": _serialize(entered_d) if entered_d else "Unknown",
                    "days_in_status": days_in if days_in is not None else "Unknown",
                }
            )

        return {
            "stage": stage,
            "stage_label": STAGE_LABELS.get(stage, stage),
            "available_statuses": avail_statuses,
            "breakdown": breakdown,
            "total": total,
            "page": page,
            "page_size": page_size,
            "items": items,
        }


def get_interview_details(
    filter_type: str,
    weekday: int | None = None,
    range_preset: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    status_filter: str | None = None,
    mode_filter: str | None = None,
    cand_search: str | None = None,
    page: int = 1,
    page_size: int = 10,
) -> dict[str, Any]:
    """Paginated interview details for No-Shows or a clicked weekday bar (Mon–Fri)."""
    _, range_start, range_end = _resolve_interview_range(range_preset, start_date, end_date)
    params: dict[str, Any] = {
        "range_start": range_start,
        "range_end": range_end,
        "limit": page_size,
        "offset": max(0, (page - 1) * page_size),
    }

    extra_filters = []
    if filter_type == "no_show":
        extra_filters.append("(d.interview_status IN ('No Show', 'No Show - Rescheduled', 'No Show - Drop') OR d.rc_status = 'No Show')")
        title = f"No-Show Interviews ({range_start.isoformat()} to {range_end.isoformat()})"
    elif filter_type == "weekday":
        if weekday not in (1, 2, 3, 4, 5):
            raise ValueError("weekday must be 1 (Mon) through 5 (Fri)")
        params["target_dow"] = weekday
        extra_filters.append("d.isodow = :target_dow")
        title = f"{WEEKDAY_NAMES[weekday - 1]} Interviews ({range_start.isoformat()} to {range_end.isoformat()})"
    else:
        raise ValueError(f"Unknown interview filter_type: {filter_type}")

    if status_filter:
        extra_filters.append("d.interview_status = :status_filter")
        params["status_filter"] = status_filter
    if mode_filter:
        extra_filters.append("d.mode = :mode_filter")
        params["mode_filter"] = mode_filter
    if cand_search:
        extra_filters.append(
            "(d.candidate_name ILIKE :cand_q OR d.role_title ILIKE :cand_q OR COALESCE(d.client_name, '') ILIKE :cand_q)"
        )
        params["cand_q"] = f"%{cand_search.strip()}%"

    outer_where = " AND ".join(extra_filters)

    with engine.connect() as conn:
        total = int(
            conn.execute(
                text(f"{SELECTED_INTERVIEWS_CTE} SELECT COUNT(*) FROM selected_interviews d WHERE {outer_where}"),
                params,
            ).scalar()
            or 0
        )
        rows = conn.execute(
            text(
                f"""
                {SELECTED_INTERVIEWS_CTE}
                SELECT
                    interview_id, candidate_name, requirement_id, req_id, role_title,
                    client_name, interview_date, interview_time, round_label, mode,
                    platform, interview_status
                FROM selected_interviews d
                WHERE {outer_where}
                ORDER BY d.interview_date DESC, d.interview_id DESC
                LIMIT :limit OFFSET :offset
                """
            ),
            params,
        ).mappings().all()

        available_statuses = [
            r[0]
            for r in conn.execute(
                text(f"{SELECTED_INTERVIEWS_CTE} SELECT DISTINCT interview_status FROM selected_interviews d ORDER BY 1"),
                params,
            ).all()
        ]
        available_modes = [
            r[0]
            for r in conn.execute(
                text(f"{SELECTED_INTERVIEWS_CTE} SELECT DISTINCT mode FROM selected_interviews d WHERE mode IS NOT NULL ORDER BY 1"),
                params,
            ).all()
        ]

        items = [
            {
                "interview_id": r["interview_id"],
                "candidate_name": r["candidate_name"],
                "requirement_id": r["requirement_id"],
                "req_id": r["req_id"],
                "role_title": r["role_title"],
                "client_name": r["client_name"] or "—",
                "interview_date": _serialize(r["interview_date"]),
                "interview_time": r["interview_time"] or "—",
                "round_label": r["round_label"] or "—",
                "mode": r["mode"] or "—",
                "platform": r["platform"] or "—",
                "interview_status": r["interview_status"],
            }
            for r in rows
        ]

        return {
            "title": title,
            "total": total,
            "page": page,
            "page_size": page_size,
            "available_statuses": available_statuses,
            "available_modes": available_modes,
            "items": items,
        }


def resolve_requirement_id(req_identifier: str | int) -> int:
    """Resolve a numeric requirement ID or string req_id to `requirements.id`."""
    raw = str(req_identifier).strip()
    if not raw:
        raise ValueError("Requirement identifier must not be empty.")
    with engine.connect() as conn:
        if raw.lstrip("-").isdigit():
            row = conn.execute(
                text("SELECT id FROM requirements WHERE id = :rid OR req_id = :req_str LIMIT 1"),
                {"rid": int(raw), "req_str": raw},
            ).first()
        else:
            row = conn.execute(
                text("SELECT id FROM requirements WHERE req_id = :req_str LIMIT 1"),
                {"req_str": raw},
            ).first()
    if not row:
        raise ValueError(f"Requirement '{raw}' not found.")
    return int(row[0])


def get_requirement_details(requirement_id: int) -> dict[str, Any]:
    """Return requirement metadata and its active candidate submissions with resolved granular statuses."""
    with engine.connect() as conn:
        req = conn.execute(
            text(
                """
                SELECT
                    r.id AS requirement_id,
                    r.req_id,
                    r.role_title,
                    c.name AS client_name,
                    l.name AS location_name,
                    r.job_status,
                    r.hiring_manager
                FROM requirements r
                LEFT JOIN clients c ON c.id = r.client_id
                LEFT JOIN locations l ON l.id = r.location_id
                WHERE r.id = :rid
                """
            ),
            {"rid": requirement_id},
        ).mappings().first()

        if not req:
            raise ValueError(f"Requirement {requirement_id} not found")

        cands = conn.execute(
            text(
                f"""
                {RESOLVED_STATUS_CTE}
                SELECT
                    rs.submission_id,
                    cand.full_name AS candidate_name,
                    cand.current_company,
                    rs.lifecycle_status,
                    rs.granular_status,
                    rs.latest_status_ts
                FROM resolved_submissions rs
                JOIN candidates cand ON cand.id = rs.candidate_id
                WHERE rs.requirement_id = :rid
                ORDER BY rs.latest_status_ts DESC NULLS LAST, rs.submission_id DESC
                """
            ),
            {"rid": requirement_id},
        ).mappings().all()

        today = date.today()
        cand_list = []
        for c_row in cands:
            ts = c_row["latest_status_ts"]
            entered_d = ts.date() if ts is not None else None
            days_in = (today - entered_d).days if entered_d is not None else None
            cand_list.append(
                {
                    "submission_id": c_row["submission_id"],
                    "candidate_name": c_row["candidate_name"],
                    "current_company": c_row["current_company"] or "—",
                    "lifecycle_status": c_row["lifecycle_status"],
                    "current_status": c_row["granular_status"],
                    "status_entered_date": _serialize(entered_d) if entered_d else "Unknown",
                    "days_in_status": days_in if days_in is not None else "Unknown",
                }
            )

        return {
            "requirement": {
                "requirement_id": req["requirement_id"],
                "req_id": req["req_id"],
                "role_title": req["role_title"],
                "client_name": req["client_name"],
                "location_name": req["location_name"],
                "job_status": req["job_status"],
                "hiring_manager": req["hiring_manager"] or "Unknown",
            },
            "candidates": cand_list,
        }


def get_enterprise_hub_summary(
    high_reject_threshold_pct: float = HIGH_BIZ_REJECT_THRESHOLD_PCT,
) -> dict[str, Any]:
    """Read-only metrics and alert previews for Section 3: Enterprise Risk Analytics Hub."""
    with engine.connect() as conn:
        # 1. Critical Ageing (> 90 days open)
        critical_rows = conn.execute(
            text(
                """
                SELECT
                    r.id AS requirement_id,
                    r.req_id,
                    r.role_title,
                    c.name AS client_name,
                    r.hiring_manager,
                    (CURRENT_DATE - r.requirement_date) AS days_open,
                    COUNT(rc.id) AS submission_count
                FROM requirements r
                LEFT JOIN clients c ON c.id = r.client_id
                LEFT JOIN requirement_candidates rc
                    ON rc.requirement_id = r.id
                    AND rc.deleted_at IS NULL
                    AND rc.is_archived = FALSE
                WHERE r.job_status = 'Open'
                  AND r.requirement_date IS NOT NULL
                  AND (CURRENT_DATE - r.requirement_date) > 90
                GROUP BY r.id, c.name
                ORDER BY days_open DESC, r.id ASC
                """
            )
        ).mappings().all()

        # 2. Screen Rejects (resolved granular status = 'Screen Reject')
        screen_reject_count = int(
            conn.execute(
                text(
                    f"""
                    {RESOLVED_STATUS_CTE}
                    SELECT COUNT(*)
                    FROM resolved_submissions
                    WHERE granular_status = 'Screen Reject'
                    """
                )
            ).scalar()
            or 0
        )

        # 3. High Business-Screen Rejections (resolved granular status = 'Business Screen Reject')
        biz_reject_rows = conn.execute(
            text(
                f"""
                {RESOLVED_STATUS_CTE}
                SELECT
                    r.id AS requirement_id,
                    r.req_id,
                    r.role_title,
                    c.name AS client_name,
                    r.hiring_manager,
                    COUNT(rs.submission_id) FILTER (WHERE rs.granular_status = 'Business Screen Reject') AS reject_count,
                    COUNT(rs.submission_id) AS total_submissions
                FROM resolved_submissions rs
                JOIN requirements r ON r.id = rs.requirement_id
                LEFT JOIN clients c ON c.id = r.client_id
                GROUP BY r.id, c.name
                HAVING COUNT(rs.submission_id) FILTER (WHERE rs.granular_status = 'Business Screen Reject') > 0
                ORDER BY
                    (COUNT(rs.submission_id) FILTER (WHERE rs.granular_status = 'Business Screen Reject'))::float
                        / NULLIF(COUNT(rs.submission_id), 0) DESC,
                    reject_count DESC,
                    r.id ASC
                """
            )
        ).mappings().all()

        total_biz_rejects = sum(int(r["reject_count"]) for r in biz_reject_rows)
        high_biz_items = []
        for r in biz_reject_rows:
            tot = int(r["total_submissions"])
            rej = int(r["reject_count"])
            pct = round((rej / tot) * 100, 1) if tot > 0 else 0.0
            if pct >= high_reject_threshold_pct:
                high_biz_items.append(
                    {
                        "requirement_id": r["requirement_id"],
                        "req_id": r["req_id"],
                        "role_title": r["role_title"],
                        "client_name": r["client_name"] or "—",
                        "hiring_manager": r["hiring_manager"] or "Unknown",
                        "reject_count": rej,
                        "total_submissions": tot,
                        "reject_pct": round(pct),
                    }
                )

        # 4. Low Submissions (< 3 valid submissions; LEFT JOIN with filters in ON clause)
        low_sub_rows = conn.execute(
            text(
                """
                SELECT
                    r.id AS requirement_id,
                    r.req_id,
                    r.role_title,
                    c.name AS client_name,
                    r.hiring_manager,
                    COUNT(rc.id) AS submission_count
                FROM requirements r
                LEFT JOIN clients c ON c.id = r.client_id
                LEFT JOIN requirement_candidates rc
                    ON rc.requirement_id = r.id
                    AND rc.deleted_at IS NULL
                    AND rc.is_archived = FALSE
                WHERE r.job_status = 'Open'
                GROUP BY r.id, c.name
                HAVING COUNT(rc.id) < 3
                ORDER BY submission_count ASC, r.id ASC
                """
            )
        ).mappings().all()

        # 5. Feedback SLA Delays (resolved granular status = 'Awaiting Screening Feedback', > 3 days)
        sla_all_rows = conn.execute(
            text(
                f"""
                {RESOLVED_STATUS_CTE}
                SELECT
                    rs.submission_id,
                    cand.full_name AS candidate_name,
                    r.id AS requirement_id,
                    r.req_id,
                    r.role_title,
                    c.name AS client_name,
                    r.hiring_manager,
                    r.division_dept,
                    rs.period_entered_ts,
                    CASE
                        WHEN rs.period_entered_ts IS NOT NULL
                        THEN (CURRENT_DATE - rs.period_entered_ts::date)
                        ELSE NULL
                    END AS wait_days
                FROM resolved_submissions rs
                JOIN requirements r ON r.id = rs.requirement_id
                JOIN candidates cand ON cand.id = rs.candidate_id
                LEFT JOIN clients c ON c.id = r.client_id
                WHERE rs.granular_status = 'Awaiting Screening Feedback'
                ORDER BY wait_days DESC NULLS LAST, rs.submission_id ASC
                """
            )
        ).mappings().all()

        sla_breaches = [r for r in sla_all_rows if r["wait_days"] is not None and int(r["wait_days"]) > 3]
        sla_missing_ts = [r for r in sla_all_rows if r["wait_days"] is None]

        div_counts: dict[str, int] = {}
        for r in sla_breaches:
            if r["division_dept"]:
                div_counts[r["division_dept"]] = div_counts.get(r["division_dept"], 0) + 1
        div_parts = [f"{cnt} in {div}" for div, cnt in sorted(div_counts.items(), key=lambda x: -x[1])]
        sla_summary = f"{len(sla_breaches)} candidates waiting >3 days (of {len(sla_all_rows)} in ASF)"
        if div_parts:
            sla_summary += ": " + ", ".join(div_parts[:3])

        return {
            "cards": {
                "critical_ageing": len(critical_rows),
                "screen_rejects": screen_reject_count,
                "low_submissions": len(low_sub_rows),
                "feedback_sla_delays": len(sla_breaches),
            },
            "meta": {
                "total_business_screen_rejects": total_biz_rejects,
                "high_reject_threshold_pct": high_reject_threshold_pct,
                "asf_total": len(sla_all_rows),
                "asf_missing_entry_date": len(sla_missing_ts),
            },
            "feedback_sla_summary": sla_summary,
            "alerts": {
                "critical_ageing": [
                    {
                        "requirement_id": r["requirement_id"],
                        "req_id": r["req_id"],
                        "role_title": r["role_title"],
                        "client_name": r["client_name"] or "—",
                        "hiring_manager": r["hiring_manager"] or "Unknown",
                        "days_open": int(r["days_open"]),
                        "submission_count": int(r["submission_count"]),
                    }
                    for r in critical_rows[:3]
                ],
                "high_business_screen_rejects": high_biz_items[:3],
                "low_submissions": [
                    {
                        "requirement_id": r["requirement_id"],
                        "req_id": r["req_id"],
                        "role_title": r["role_title"],
                        "client_name": r["client_name"] or "—",
                        "hiring_manager": r["hiring_manager"] or "Unknown",
                        "submission_count": int(r["submission_count"]),
                    }
                    for r in low_sub_rows[:3]
                ],
                "feedback_sla_delays": [
                    {
                        "submission_id": r["submission_id"],
                        "candidate_name": r["candidate_name"],
                        "requirement_id": r["requirement_id"],
                        "req_id": r["req_id"],
                        "role_title": r["role_title"],
                        "client_name": r["client_name"] or "—",
                        "hiring_manager": r["hiring_manager"] or "Unknown",
                        "wait_days": int(r["wait_days"]),
                    }
                    for r in sla_breaches[:3]
                ],
            },
        }


def get_enterprise_hub_details(
    category: str,
    page: int = 1,
    page_size: int = 10,
    high_reject_threshold_pct: float = HIGH_BIZ_REJECT_THRESHOLD_PCT,
) -> dict[str, Any]:
    """Paginated detail records for Section 3 metric cards and alert rows."""
    offset = max(0, (page - 1) * page_size)
    params: dict[str, Any] = {"limit": page_size, "offset": offset}

    with engine.connect() as conn:
        if category == "critical_ageing":
            total = int(
                conn.execute(
                    text(
                        """
                        SELECT COUNT(*)
                        FROM requirements
                        WHERE job_status = 'Open'
                          AND requirement_date IS NOT NULL
                          AND (CURRENT_DATE - requirement_date) > 90
                        """
                    )
                ).scalar()
                or 0
            )
            rows = conn.execute(
                text(
                    """
                    SELECT
                        r.id AS requirement_id, r.req_id, r.role_title,
                        c.name AS client_name, r.hiring_manager,
                        (CURRENT_DATE - r.requirement_date) AS days_open,
                        COUNT(rc.id) AS submission_count
                    FROM requirements r
                    LEFT JOIN clients c ON c.id = r.client_id
                    LEFT JOIN requirement_candidates rc
                        ON rc.requirement_id = r.id
                        AND rc.deleted_at IS NULL
                        AND rc.is_archived = FALSE
                    WHERE r.job_status = 'Open'
                      AND r.requirement_date IS NOT NULL
                      AND (CURRENT_DATE - r.requirement_date) > 90
                    GROUP BY r.id, c.name
                    ORDER BY days_open DESC, r.id ASC
                    LIMIT :limit OFFSET :offset
                    """
                ),
                params,
            ).mappings().all()
            items = [
                {
                    "requirement_id": r["requirement_id"],
                    "req_id": r["req_id"],
                    "role_title": r["role_title"],
                    "client_name": r["client_name"] or "—",
                    "hiring_manager": r["hiring_manager"] or "Unknown",
                    "days_open": int(r["days_open"]),
                    "submission_count": int(r["submission_count"]),
                }
                for r in rows
            ]
            return {"category": category, "title": "Critical Ageing Requirements (> 90 days)", "total": total, "page": page, "page_size": page_size, "items": items}

        if category == "screen_rejects":
            total = int(
                conn.execute(
                    text(
                        f"""
                        {RESOLVED_STATUS_CTE}
                        SELECT COUNT(*)
                        FROM resolved_submissions
                        WHERE granular_status = 'Screen Reject'
                        """
                    )
                ).scalar()
                or 0
            )
            rows = conn.execute(
                text(
                    f"""
                    {RESOLVED_STATUS_CTE}
                    SELECT
                        rs.submission_id,
                        cand.full_name AS candidate_name,
                        r.id AS requirement_id, r.req_id, r.role_title,
                        c.name AS client_name,
                        rs.submission_date,
                        rs.granular_status AS status
                    FROM resolved_submissions rs
                    JOIN requirements r ON r.id = rs.requirement_id
                    JOIN candidates cand ON cand.id = rs.candidate_id
                    LEFT JOIN clients c ON c.id = r.client_id
                    WHERE rs.granular_status = 'Screen Reject'
                    ORDER BY rs.latest_status_ts DESC NULLS LAST, rs.submission_id DESC
                    LIMIT :limit OFFSET :offset
                    """
                ),
                params,
            ).mappings().all()
            items = [
                {
                    "submission_id": r["submission_id"],
                    "candidate_name": r["candidate_name"],
                    "requirement_id": r["requirement_id"],
                    "req_id": r["req_id"],
                    "role_title": r["role_title"],
                    "client_name": r["client_name"] or "—",
                    "submission_date": _serialize(r["submission_date"]) if r["submission_date"] else "Unknown",
                    "status": r["status"],
                }
                for r in rows
            ]
            return {"category": category, "title": "Screen Rejects (Resolved Granular Status)", "total": total, "page": page, "page_size": page_size, "items": items}

        if category == "business_screen_rejects":
            params["thresh"] = high_reject_threshold_pct
            base_biz = f"""
                {RESOLVED_STATUS_CTE},
                biz_grouped AS (
                    SELECT
                        r.id AS requirement_id, r.req_id, r.role_title,
                        c.name AS client_name, r.hiring_manager,
                        COUNT(rs.submission_id) FILTER (WHERE rs.granular_status = 'Business Screen Reject') AS reject_count,
                        COUNT(rs.submission_id) AS total_submissions,
                        ROUND(
                            (COUNT(rs.submission_id) FILTER (WHERE rs.granular_status = 'Business Screen Reject')::numeric
                            / NULLIF(COUNT(rs.submission_id), 0)) * 100,
                            1
                        ) AS reject_pct
                    FROM resolved_submissions rs
                    JOIN requirements r ON r.id = rs.requirement_id
                    LEFT JOIN clients c ON c.id = r.client_id
                    GROUP BY r.id, c.name
                    HAVING COUNT(rs.submission_id) FILTER (WHERE rs.granular_status = 'Business Screen Reject') > 0
                )
            """
            total = int(
                conn.execute(
                    text(f"{base_biz} SELECT COUNT(*) FROM biz_grouped WHERE reject_pct >= :thresh"),
                    params,
                ).scalar()
                or 0
            )
            rows = conn.execute(
                text(
                    f"""
                    {base_biz}
                    SELECT requirement_id, req_id, role_title, client_name, hiring_manager,
                           reject_count, total_submissions, reject_pct
                    FROM biz_grouped
                    WHERE reject_pct >= :thresh
                    ORDER BY reject_pct DESC, reject_count DESC, requirement_id ASC
                    LIMIT :limit OFFSET :offset
                    """
                ),
                params,
            ).mappings().all()
            items = [
                {
                    "requirement_id": r["requirement_id"],
                    "req_id": r["req_id"],
                    "role_title": r["role_title"],
                    "client_name": r["client_name"] or "—",
                    "hiring_manager": r["hiring_manager"] or "Unknown",
                    "reject_count": int(r["reject_count"]),
                    "total_submissions": int(r["total_submissions"]),
                    "reject_pct": float(r["reject_pct"] or 0),
                }
                for r in rows
            ]
            return {"category": category, "title": f"High Business-Screen Rejections (>= {high_reject_threshold_pct:g}%)", "total": total, "page": page, "page_size": page_size, "items": items}

        if category == "low_submissions":
            total = int(
                conn.execute(
                    text(
                        """
                        SELECT COUNT(*) FROM (
                            SELECT r.id
                            FROM requirements r
                            LEFT JOIN requirement_candidates rc
                                ON rc.requirement_id = r.id
                                AND rc.deleted_at IS NULL
                                AND rc.is_archived = FALSE
                            WHERE r.job_status = 'Open'
                            GROUP BY r.id
                            HAVING COUNT(rc.id) < 3
                        ) sub
                        """
                    )
                ).scalar()
                or 0
            )
            rows = conn.execute(
                text(
                    """
                    SELECT
                        r.id AS requirement_id, r.req_id, r.role_title,
                        c.name AS client_name, r.hiring_manager,
                        COUNT(rc.id) AS submission_count
                    FROM requirements r
                    LEFT JOIN clients c ON c.id = r.client_id
                    LEFT JOIN requirement_candidates rc
                        ON rc.requirement_id = r.id
                        AND rc.deleted_at IS NULL
                        AND rc.is_archived = FALSE
                    WHERE r.job_status = 'Open'
                    GROUP BY r.id, c.name
                    HAVING COUNT(rc.id) < 3
                    ORDER BY submission_count ASC, r.id ASC
                    LIMIT :limit OFFSET :offset
                    """
                ),
                params,
            ).mappings().all()
            items = [
                {
                    "requirement_id": r["requirement_id"],
                    "req_id": r["req_id"],
                    "role_title": r["role_title"],
                    "client_name": r["client_name"] or "—",
                    "hiring_manager": r["hiring_manager"] or "Unknown",
                    "submission_count": int(r["submission_count"]),
                }
                for r in rows
            ]
            return {"category": category, "title": "Low-Submission Requirements (< 3 submissions)", "total": total, "page": page, "page_size": page_size, "items": items}

        if category == "feedback_sla_delays":
            base_cte = f"""
                {RESOLVED_STATUS_CTE},
                asf_breaches AS (
                    SELECT
                        rs.submission_id,
                        cand.full_name AS candidate_name,
                        r.id AS requirement_id, r.req_id, r.role_title,
                        c.name AS client_name, r.hiring_manager,
                        rs.period_entered_ts,
                        (CURRENT_DATE - rs.period_entered_ts::date) AS wait_days
                    FROM resolved_submissions rs
                    JOIN requirements r ON r.id = rs.requirement_id
                    JOIN candidates cand ON cand.id = rs.candidate_id
                    LEFT JOIN clients c ON c.id = r.client_id
                    WHERE rs.granular_status = 'Awaiting Screening Feedback'
                      AND rs.period_entered_ts IS NOT NULL
                      AND (CURRENT_DATE - rs.period_entered_ts::date) > 3
                )
            """
            total = int(
                conn.execute(text(f"{base_cte} SELECT COUNT(*) FROM asf_breaches")).scalar() or 0
            )
            rows = conn.execute(
                text(
                    f"""
                    {base_cte}
                    SELECT
                        submission_id, candidate_name, requirement_id, req_id, role_title,
                        client_name, hiring_manager, period_entered_ts, wait_days
                    FROM asf_breaches
                    ORDER BY wait_days DESC, submission_id ASC
                    LIMIT :limit OFFSET :offset
                    """
                ),
                params,
            ).mappings().all()
            items = [
                {
                    "submission_id": r["submission_id"],
                    "candidate_name": r["candidate_name"],
                    "requirement_id": r["requirement_id"],
                    "req_id": r["req_id"],
                    "role_title": r["role_title"],
                    "client_name": r["client_name"] or "—",
                    "hiring_manager": r["hiring_manager"] or "Unknown",
                    "entered_at": _serialize(r["period_entered_ts"].date()) if r["period_entered_ts"] else "Unknown",
                    "wait_days": int(r["wait_days"]) if r["wait_days"] is not None else "Unknown",
                }
                for r in rows
            ]
            return {"category": category, "title": "Feedback SLA Delays (> 3 days)", "total": total, "page": page, "page_size": page_size, "items": items}

        raise ValueError(f"Unknown enterprise hub category: {category}")


def get_status_validation_summary() -> dict[str, Any]:
    """Return resolved status distribution and total check for validation."""
    with engine.connect() as conn:
        dist = fetch_resolved_status_distribution(conn)
        total = sum(d["count"] for d in dist)
        return {"total_submissions": total, "groups": len(dist), "statuses": dist}


def get_interviews_by_date_range(start_date: str, end_date: str) -> dict[str, Any]:
    """Read-only interview counts and round/status breakdown for open requirements in a date range."""
    try:
        start_d = date.fromisoformat(start_date.strip())
        end_d = date.fromisoformat(end_date.strip())
    except ValueError as exc:
        raise ValueError("start_date and end_date must be valid YYYY-MM-DD dates") from exc

    if start_d > end_d:
        raise ValueError("start_date must be on or before end_date")

    with engine.connect() as conn:
        rows = conn.execute(
            text(
                f"""
                {SELECTED_INTERVIEWS_CTE}
                SELECT
                    interview_status,
                    round_label,
                    COUNT(*) AS cnt
                FROM selected_interviews
                GROUP BY interview_status, round_label
                ORDER BY cnt DESC, round_label ASC
                """
            ),
            {"range_start": start_d, "range_end": end_d},
        ).mappings().all()

    total = sum(int(r["cnt"]) for r in rows)
    by_status: dict[str, int] = {}
    by_round: dict[str, int] = {}
    for r in rows:
        cnt = int(r["cnt"])
        st = r["interview_status"] or "Unknown"
        rnd = r["round_label"] or "Unspecified"
        by_status[st] = by_status.get(st, 0) + cnt
        by_round[rnd] = by_round.get(rnd, 0) + cnt

    return {
        "as_of_date": date.today().isoformat(),
        "start_date": start_d.isoformat(),
        "end_date": end_d.isoformat(),
        "total_interviews": total,
        "by_status": by_status,
        "by_round": by_round,
    }


def search_open_requirements(
    query: str | None = None,
    client_name: str | None = None,
    limit: int = 10,
) -> dict[str, Any]:
    """Read-only search for Open requirements with position counts, days open, and active submission counts."""
    safe_limit = max(1, min(int(limit), 20))
    clauses = ["r.job_status = 'Open'"]
    params: dict[str, Any] = {"limit": safe_limit}

    if query and query.strip():
        clauses.append(
            "(r.role_title ILIKE :q OR COALESCE(r.req_id, '') ILIKE :q OR COALESCE(c.name, '') ILIKE :q)"
        )
        params["q"] = f"%{query.strip()}%"
    if client_name and client_name.strip():
        clauses.append("c.name ILIKE :client_q")
        params["client_q"] = f"%{client_name.strip()}%"

    where_sql = " AND ".join(clauses)

    with engine.connect() as conn:
        total = int(
            conn.execute(
                text(
                    f"""
                    SELECT COUNT(*)
                    FROM public.requirements r
                    LEFT JOIN public.clients c ON c.id = r.client_id
                    WHERE {where_sql}
                    """
                ),
                params,
            ).scalar()
            or 0
        )

        rows = conn.execute(
            text(
                f"""
                SELECT
                    r.id AS requirement_id,
                    r.req_id,
                    r.role_title,
                    c.name AS client_name,
                    l.name AS location_name,
                    GREATEST(0, COALESCE(r.num_positions, 0) - COALESCE(r.filled_positions, 0)) AS open_positions,
                    r.requirement_date,
                    CASE
                        WHEN r.requirement_date IS NOT NULL
                        THEN (CURRENT_DATE - r.requirement_date)
                        ELSE NULL
                    END AS days_open,
                    COUNT(rc.id) AS submission_count
                FROM public.requirements r
                LEFT JOIN public.clients c ON c.id = r.client_id
                LEFT JOIN public.locations l ON l.id = r.location_id
                LEFT JOIN public.requirement_candidates rc
                    ON rc.requirement_id = r.id
                    AND rc.deleted_at IS NULL
                    AND rc.is_archived = FALSE
                WHERE {where_sql}
                GROUP BY r.id, c.name, l.name
                ORDER BY days_open DESC NULLS LAST, r.id DESC
                LIMIT :limit
                """
            ),
            params,
        ).mappings().all()

    items = [
        {
            "requirement_id": r["requirement_id"],
            "req_id": r["req_id"],
            "role_title": r["role_title"],
            "client_name": r["client_name"] or "—",
            "location_name": r["location_name"] or "—",
            "open_positions": int(r["open_positions"]),
            "requirement_date": _serialize(r["requirement_date"]) if r["requirement_date"] else "Unknown",
            "days_open": int(r["days_open"]) if r["days_open"] is not None else "Unknown",
            "submission_count": int(r["submission_count"]),
        }
        for r in rows
    ]

    return {
        "as_of_date": date.today().isoformat(),
        "total_matching": total,
        "returned": len(items),
        "items": items,
    }


def get_near_closure_details(
    mode: str,
    page: int = 1,
    page_size: int = 20,
) -> dict[str, Any]:
    """Return Near-Closure Radar requirement rows or candidate rows using the shared radar builder."""
    if mode not in ("requirements", "candidates"):
        raise ValueError("mode must be 'requirements' or 'candidates'")

    with engine.connect() as conn:
        req_rows = conn.execute(
            text(
                """
                SELECT
                    r.id,
                    r.req_id,
                    r.role_title,
                    c.name AS client_name,
                    l.name AS location_name
                FROM requirements r
                LEFT JOIN clients c ON c.id = r.client_id
                LEFT JOIN locations l ON l.id = r.location_id
                WHERE r.job_status = 'Open'
                ORDER BY r.id
                """
            )
        ).mappings().all()

        resolved_rows = conn.execute(
            text(
                f"""
                {RESOLVED_STATUS_CTE}
                SELECT
                    rs.submission_id,
                    rs.requirement_id,
                    rs.candidate_id,
                    cand.full_name AS candidate_name,
                    rs.granular_status,
                    rs.granular_level_name,
                    rs.latest_status_ts
                FROM resolved_submissions rs
                JOIN candidates cand ON cand.id = rs.candidate_id
                """
            )
        ).mappings().all()

        round_rows = conn.execute(
            text(
                """
                SELECT DISTINCT rc.requirement_id, lv.name AS level_name
                FROM interviews i
                JOIN requirement_candidates rc ON rc.id = i.requirement_candidate_id
                JOIN requirements r ON r.id = rc.requirement_id
                JOIN levels lv ON lv.id = i.round
                WHERE r.job_status = 'Open'
                  AND rc.deleted_at IS NULL
                  AND rc.is_archived = FALSE
                """
            )
        ).mappings().all()

    observed_rounds_by_req: dict[int, set[str]] = {}
    for rr in round_rows:
        observed_rounds_by_req.setdefault(rr["requirement_id"], set()).add(rr["level_name"])

    subs_by_req: dict[int, list[dict[str, Any]]] = {}
    for s in resolved_rows:
        subs_by_req.setdefault(s["requirement_id"], []).append(dict(s))

    near_reqs, near_cands = _build_near_closure_data(
        req_rows, subs_by_req, observed_rounds_by_req
    )

    all_items = near_reqs if mode == "requirements" else near_cands
    total = len(all_items)
    start = max(0, (page - 1) * page_size)
    end = start + page_size

    title = (
        "Open Requirements Near Closure"
        if mode == "requirements"
        else "Candidates at Final Required Round or Offer Stage"
    )

    return {
        "mode": mode,
        "title": title,
        "total": total,
        "page": page,
        "page_size": page_size,
        "items": all_items[start:end],
    }
