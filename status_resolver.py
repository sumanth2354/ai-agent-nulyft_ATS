"""
Reusable Granular Status Resolver for Cortex Analytics & future LangGraph tools.

Resolves each active `requirement_candidates` row's latest granular recruitment
status from `activity_timeline.status_activity` (nested JSONB arrays) joined
to `statuses.id`, while preserving `requirement_candidates.status` as the
original lifecycle status.
"""

from typing import Any

from sqlalchemy import text

# Reusable CTE that resolves one current granular status per submission
# (and tracks the entry timestamp of the current status period).
RESOLVED_STATUS_CTE = """
WITH flat_status_events AS (
    SELECT
        at.requirement_candidate_id,
        at.id AS timeline_id,
        (lvl.val->>'level_id')::int AS level_id,
        (st.val->>'status_id')::int AS status_id,
        CASE
            WHEN NULLIF(st.val->>'created_date', '') IS NOT NULL
            THEN (st.val->>'created_date')::timestamptz
            ELSE at.created_at
        END AS event_ts,
        lvl.ord AS lvl_ord,
        st.ord AS st_ord
    FROM activity_timeline at
    JOIN requirement_candidates rc_f ON rc_f.id = at.requirement_candidate_id
    JOIN requirements r_f ON r_f.id = rc_f.requirement_id
    CROSS JOIN LATERAL jsonb_array_elements(
        CASE
            WHEN jsonb_typeof(at.status_activity) = 'array' THEN at.status_activity
            ELSE '[]'::jsonb
        END
    ) WITH ORDINALITY AS lvl(val, ord)
    CROSS JOIN LATERAL jsonb_array_elements(
        CASE
            WHEN jsonb_typeof(lvl.val->'statusArray') = 'array' THEN lvl.val->'statusArray'
            ELSE '[]'::jsonb
        END
    ) WITH ORDINALITY AS st(val, ord)
    WHERE r_f.job_status = 'Open'
      AND rc_f.deleted_at IS NULL
      AND rc_f.is_archived = FALSE
      AND st.val->>'status_id' ~ '^[0-9]+$'
),
ordered_events AS (
    SELECT
        fe.*,
        ROW_NUMBER() OVER (
            PARTITION BY fe.requirement_candidate_id
            ORDER BY
                fe.event_ts DESC NULLS LAST,
                fe.timeline_id DESC,
                fe.lvl_ord DESC,
                fe.st_ord DESC
        ) AS rn_desc,
        LAG(fe.status_id) OVER (
            PARTITION BY fe.requirement_candidate_id
            ORDER BY
                fe.event_ts ASC NULLS FIRST,
                fe.timeline_id ASC,
                fe.lvl_ord ASC,
                fe.st_ord ASC
        ) AS prev_status_id
    FROM flat_status_events fe
),
latest_status AS (
    SELECT
        oe.requirement_candidate_id,
        oe.status_id,
        oe.level_id,
        oe.event_ts AS latest_status_ts
    FROM ordered_events oe
    WHERE oe.rn_desc = 1
),
period_entry AS (
    SELECT
        oe.requirement_candidate_id,
        MAX(oe.event_ts) AS period_entered_ts
    FROM ordered_events oe
    JOIN latest_status ls ON ls.requirement_candidate_id = oe.requirement_candidate_id
    WHERE oe.status_id = ls.status_id
      AND (oe.prev_status_id IS NULL OR oe.prev_status_id <> ls.status_id)
      AND oe.event_ts <= ls.latest_status_ts
    GROUP BY oe.requirement_candidate_id
),
resolved_submissions AS (
    SELECT
        rc.id AS submission_id,
        rc.requirement_id,
        rc.candidate_id,
        rc.status AS lifecycle_status,
        rc.current_stage,
        rc.submission_date,
        ls.status_id AS granular_status_id,
        ls.level_id AS granular_level_id,
        COALESCE(s.name, 'Unresolved') AS granular_status,
        lv.name AS granular_level_name,
        ls.latest_status_ts,
        pe.period_entered_ts
    FROM requirement_candidates rc
    JOIN requirements r ON r.id = rc.requirement_id
    LEFT JOIN latest_status ls ON ls.requirement_candidate_id = rc.id
    LEFT JOIN statuses s ON s.id = ls.status_id
    LEFT JOIN levels lv ON lv.id = ls.level_id
    LEFT JOIN period_entry pe ON pe.requirement_candidate_id = rc.id
    WHERE r.job_status = 'Open'
      AND rc.deleted_at IS NULL
      AND rc.is_archived = FALSE
)
"""


def fetch_resolved_status_distribution(conn: Any) -> list[dict[str, Any]]:
    """Return granular status counts across all active submissions on Open requirements."""
    rows = conn.execute(
        text(
            f"""
            {RESOLVED_STATUS_CTE}
            SELECT
                granular_status,
                COUNT(*) AS count
            FROM resolved_submissions
            GROUP BY granular_status
            ORDER BY count DESC, granular_status ASC
            """
        )
    ).mappings().all()
    return [{"granular_status": r["granular_status"], "count": int(r["count"])} for r in rows]
