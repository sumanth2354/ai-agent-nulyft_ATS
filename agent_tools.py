"""
Bounded, read-only LangChain tools for the Cortex Analytics chat agent.

All tools call verified read-only functions in `analytics_service.py` and never
accept or execute raw SQL from the LLM.
"""

from typing import Literal

from langchain_core.tools import tool

from analytics_service import (
    get_cortex_summary,
    get_enterprise_hub_details,
    get_enterprise_hub_summary,
    get_interview_details,
    get_interviews_by_date_range,
    get_near_closure_details,
    get_pipeline_candidates,
    get_requirement_details,
    get_status_validation_summary,
    resolve_requirement_id,
    search_open_requirements,
)


@tool
def get_top_kpi_summary() -> dict:
    """Get the top ATS summary KPIs for currently Open requirements:
    Open Positions, Candidates Submitted, Awaiting Screening, Business Screen Rejected,
    Business Screen Selected, Total Interviews, L3 and Above, Selected, and Total Open Requirements.
    """
    summary = get_cortex_summary()
    return {
        "as_of_date": summary["as_of_date"],
        "total_open_requirements": summary["total_open_requirements"],
        "kpis": summary["top_strip"],
    }


@tool
def get_pipeline_breakdown() -> dict:
    """Get the Candidate Pipeline by Current Status (resolved from activity_timeline JSONB)
    for currently Open requirements, including stage counts, L3/L4/L5 breakdown,
    rejection side-branch counts, and Other/Unresolved count.
    """
    summary = get_cortex_summary()
    pipeline = summary["pipeline"]
    stages_compact = [
        {
            "stage": st["label"],
            "count": st["count"],
            "breakdown": st.get("breakdown"),
            "rejection_branch": (
                {
                    "label": st["rejection_branch"]["label"],
                    "count": st["rejection_branch"]["count"],
                }
                if st.get("rejection_branch")
                else None
            ),
        }
        for st in pipeline["stages"]
    ]
    return {
        "as_of_date": summary["as_of_date"],
        "stages": stages_compact,
        "other_unresolved": pipeline["other_unresolved"],
        "note": pipeline["note"],
    }


@tool
def get_near_closure_summary(
    mode: Literal["requirements", "candidates"] = "requirements",
    limit: int = 15,
) -> dict:
    """Get Near-Closure Radar metrics and details for Open requirements:
    - mode='requirements': count of open requirements near closure and matching requirement rows.
    - mode='candidates': count of candidates at final required round or offer stage and matching candidate submissions.
    """
    safe_limit = max(1, min(int(limit), 20))
    summary = get_cortex_summary()
    nc = summary["near_closure"]
    details = get_near_closure_details(mode=mode, page=1, page_size=safe_limit)
    return {
        "as_of_date": summary["as_of_date"],
        "requirements_count": nc["requirements_count"],
        "candidates_count": nc["candidates_count"],
        "config_limitation_note": nc["config_limitation_note"],
        "detail_mode": mode,
        "detail_total": details["total"],
        "items": details["items"],
    }


@tool
def get_interview_velocity_summary(
    range_preset: Literal["this_week", "last_week", "last_10_days", "month", "custom"] = "this_week",
    start_date: str = "",
    end_date: str = "",
) -> dict:
    """Get Interview Velocity & No-Show Radar for a preset or custom date range:
    - range_preset: 'this_week', 'last_week', 'last_10_days', 'month', or 'custom'
    - start_date / end_date: required in YYYY-MM-DD format when range_preset='custom'
    Returns completed, scheduled, no-show count, no-show rate percentage, and Mon-Fri completion split.
    """
    summary = get_cortex_summary(
        iv_range=range_preset,
        iv_start=start_date or None,
        iv_end=end_date or None,
    )
    return {
        "as_of_date": summary["as_of_date"],
        **summary["interview_velocity"],
    }


@tool
def get_interviews_in_date_range(start_date: str, end_date: str) -> dict:
    """Get the count and status/round breakdown of interviews on Open requirements
    between start_date and end_date (inclusive, YYYY-MM-DD format).
    Use this whenever the user asks about interviews in a specific date range, month, or past period.
    """
    return get_interviews_by_date_range(start_date=start_date, end_date=end_date)


@tool
def get_risk_analytics_hub(
    category: Literal[
        "all",
        "critical_ageing",
        "screen_rejects",
        "business_screen_rejects",
        "low_submissions",
        "feedback_sla_delays",
    ] = "all",
    limit: int = 10,
    include_candidate_names: bool = False,
) -> dict:
    """Get Enterprise Risk Analytics Hub counts and details for Open requirements:
    - critical_ageing (> 90 days open)
    - screen_rejects (resolved status Screen Reject)
    - business_screen_rejects (Business Screen Reject grouped by requirement, >= 25% threshold)
    - low_submissions (< 3 valid submissions)
    - feedback_sla_delays (Awaiting Screening Feedback > 3 days)
    Set include_candidate_names=True only when the user explicitly asks which candidates are waiting.
    """
    safe_limit = max(1, min(int(limit), 15))
    hub = get_enterprise_hub_summary()

    if category == "all":
        return {
            "cards": hub["cards"],
            "meta": hub["meta"],
            "feedback_sla_summary": hub["feedback_sla_summary"],
        }

    details = get_enterprise_hub_details(category=category, page=1, page_size=safe_limit)
    items = []
    for item in details["items"]:
        cleaned = dict(item)
        if not include_candidate_names and "candidate_name" in cleaned:
            cleaned.pop("candidate_name", None)
        items.append(cleaned)

    return {
        "category": details["category"],
        "title": details["title"],
        "total": details["total"],
        "returned": len(items),
        "meta": hub["meta"],
        "items": items,
    }


@tool
def search_open_requirements_tool(
    query: str = "",
    client_name: str = "",
    limit: int = 10,
) -> dict:
    """Search currently Open requirements by role title, req_id, or client name.
    Returns open positions, requirement shared date, days open, and active submission count.
    """
    return search_open_requirements(
        query=query or None,
        client_name=client_name or None,
        limit=max(1, min(int(limit), 15)),
    )


@tool
def get_pipeline_stage_candidates(
    stage: Literal[
        "all_submissions",
        "screening",
        "l1",
        "l2",
        "l3_plus",
        "final_offers",
        "screening_reject",
        "l1_reject",
        "l2_reject",
        "l3_plus_reject",
        "final_reject",
        "other_unresolved",
    ],
    status_filter: str = "",
    cand_search: str = "",
    page: int = 1,
    page_size: int = 15,
) -> dict:
    """Get paginated candidate submissions for a Candidate Pipeline stage, rejection branch,
    or Other/Unresolved on currently Open requirements.
    Use this for questions like:
    - 'Who is at L3 or above?' -> stage='l3_plus'
    - 'Who was rejected at L1?' -> stage='l1_reject'
    - 'Show candidates in Screening' -> stage='screening'
    - 'Who is in Other / Unresolved?' -> stage='other_unresolved'
    Returns candidate_name, requirement, client, current_status (granular), interview_round,
    and status_entered_date. Counts represent submissions (not unique people).
    """
    safe_page = max(1, int(page))
    safe_size = max(1, min(int(page_size), 25))
    return get_pipeline_candidates(
        stage=stage,
        status_filter=status_filter.strip() or None,
        cand_search=cand_search.strip() or None,
        page=safe_page,
        page_size=safe_size,
    )


@tool
def get_requirement_full_details(
    requirement_id_or_req_id: str,
    page: int = 1,
    page_size: int = 15,
) -> dict:
    """Get metadata and paginated candidate submissions for a specific requirement.
    Accepts either the numeric database `requirements.id` or string `req_id` (e.g. '194554').
    Returns requirement details and bounded candidate rows (current granular status,
    company, status_entered_date, days_in_status).
    """
    safe_page = max(1, int(page))
    safe_size = max(1, min(int(page_size), 25))
    rid = resolve_requirement_id(requirement_id_or_req_id)
    data = get_requirement_details(rid)
    all_cands = data["candidates"]
    total = len(all_cands)
    start = (safe_page - 1) * safe_size
    return {
        "requirement": data["requirement"],
        "total_submissions": total,
        "page": safe_page,
        "page_size": safe_size,
        "candidates": all_cands[start : start + safe_size],
    }


@tool
def get_exact_status_counts() -> dict:
    """Get exact counts for every resolved granular recruitment status (from activity_timeline JSONB)
    across all active candidate submissions on currently Open requirements.
    Use this for questions like 'How many candidates are in HM Screening Pending?',
    'How many are in Drop?', or 'What are the exact status counts?'.
    """
    return get_status_validation_summary()


@tool
def get_interview_detail_list(
    filter_type: Literal["no_show", "weekday"] = "no_show",
    weekday: int | None = None,
    range_preset: Literal["this_week", "last_week", "last_10_days", "month", "custom"] = "this_week",
    start_date: str = "",
    end_date: str = "",
    status_filter: str = "",
    mode_filter: str = "",
    cand_search: str = "",
    page: int = 1,
    page_size: int = 15,
) -> dict:
    """Get paginated interview details for No-Shows or a Mon-Fri weekday (weekday=1..5)
    matching the dashboard's Interview Velocity & No-Show Radar logic.
    Supports range_preset: 'this_week', 'last_week', 'last_10_days', 'month', or 'custom'
    (with start_date and end_date in YYYY-MM-DD format).
    """
    safe_page = max(1, int(page))
    safe_size = max(1, min(int(page_size), 25))
    return get_interview_details(
        filter_type=filter_type,
        weekday=weekday,
        range_preset=range_preset,
        start_date=start_date.strip() or None,
        end_date=end_date.strip() or None,
        status_filter=status_filter.strip() or None,
        mode_filter=mode_filter.strip() or None,
        cand_search=cand_search.strip() or None,
        page=safe_page,
        page_size=safe_size,
    )


ALL_ANALYTICS_TOOLS = [
    get_top_kpi_summary,
    get_pipeline_breakdown,
    get_pipeline_stage_candidates,
    get_near_closure_summary,
    get_requirement_full_details,
    get_exact_status_counts,
    get_interview_velocity_summary,
    get_interviews_in_date_range,
    get_interview_detail_list,
    get_risk_analytics_hub,
    search_open_requirements_tool,
]
