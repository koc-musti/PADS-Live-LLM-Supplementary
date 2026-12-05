"""M5.1: scoped, read-only evidence tools for PADS-Live."""
import argparse
from contextlib import contextmanager
import json
import sqlite3
from pathlib import Path

from src.storage.session_storage import DEFAULT_DB, get_history
from src.storage.assessment_storage import get_latest_assessment

RAW = "PADS_RAW_ASSESSMENT"
SYN = "SYNTHETIC_PADS_TEMPLATE"
TOOLS = ("get_classification", "get_anomalies", "get_signal_quality",
         "get_personal_baseline", "get_longitudinal_trend", "get_session_history")
FEATURES = ("acc_dynamic_rms", "acc_difference_rms",
            "gyro_dynamic_rms", "gyro_difference_rms")


def leaf(value):
    # Explicit projections only: nested arbitrary dictionaries never pass.
    if value is None or type(value) in (str, int, float, bool):
        return value
    if isinstance(value, list) and all(
        v is None or type(v) in (str, int, float, bool) for v in value
    ):
        return list(value)
    raise ValueError("Unexpected nested value in evidence field")


def pick(obj, keys):
    return {k: leaf(obj[k]) for k in keys.split() if k in obj}


def feature_map(obj, fields=None):
    return {k: pick(obj[k], fields) if fields else leaf(obj[k])
            for k in FEATURES if k in obj}


def page(rows, limit, offset):
    if type(limit) is not int or not 1 <= limit <= 30:
        raise ValueError("limit must be an integer in 1..30")
    if type(offset) is not int or offset < 0:
        raise ValueError("offset must be a nonnegative integer")
    return {"total": len(rows), "offset": offset,
            "items": rows[offset:offset+limit],
            "next_offset": offset+limit if offset+limit < len(rows) else None}


def event_view(e, gate):
    out = pick(e, "event_id event_type category task wrist session_id start_time end_time detected_at finalized_at duration detection_delay severity status source")
    ev = e.get("evidence", {})
    out["evidence"] = pick(ev, "reference_type channels channel channel_count abnormal_families families passed_families max_score window_count score max_residual_z strongest_channel net_change abs_net_change q99 r2 direction_ratio start_sample end_sample time_reference")
    annotation = next((a for a in gate.get("annotations", [])
                       if a["event_id"] == e["event_id"]), {})
    out["annotation"] = pick(annotation, "interpretation_status motion_interpretation_allowed")
    out["annotation"]["possible_confounders"] = [
        pick(a, "event_id event_type overlap_seconds")
        for a in annotation.get("possible_confounders", [])]
    out["recording_motion_interpretation_allowed"] = gate.get("session_motion_interpretation_allowed", False)
    out["clinical_interpretation_allowed"] = False
    return out


def quality_view(gate):
    if gate is None:
        return None
    out = pick(gate, "quality_status event_count quality_event_count ambiguous_drift_count confounded_event_count motion_comparison_eligible session_motion_interpretation_allowed gate_version session_policy_version")
    screen = gate.get("session_screen") or {}
    out["screen"] = pick(screen, "status flagged window_count candidate_window_count max_consecutive_windows")
    out["relations"] = [pick(r, "first_event_id second_event_id first_event_type second_event_type overlap_start overlap_end overlap_seconds relation_type causal_relationship_established") for r in gate.get("relations", [])]
    return out


def episode_view(e):
    if not isinstance(e, dict):
        return None
    return pick(e, "episode_id direction first_deviation_session confirmed_at_session closed_at_session closure_reason episode_status")


def longitudinal_view(v):
    if not v:
        return None
    out = pick(v, "status comparison_status deviation_streak recovery_streak")
    out["active_episode"] = episode_view(v.get("active_episode"))
    out["closed_episode"] = episode_view(v.get("closed_episode"))
    if isinstance(v.get("trend"), dict):
        out["trend"] = pick(v["trend"], "status direction slope slope_per_session slope_z_per_session session_indices scores mean_absolute_z mean_abs_z mean_abs_scores z_scores")
    return out


def session_view(s):
    out = pick(s, "session_id session_index session_role status quality_status motion_comparison_eligible baseline_candidate sample_count window_count")
    out["features"] = feature_map(s.get("features") or {})
    c = s.get("personal_comparison") or {}
    out["comparison"] = pick(c, "status personal_deviation baseline_updated")
    out["comparison"]["family_scores"] = pick(c.get("family_scores") or {}, "ACC GYRO")
    out["comparison"]["feature_scores"] = feature_map(c.get("feature_scores") or {}, "current_value baseline_value robust_z relative_change_percent outside_reference_range")
    out["longitudinal"] = longitudinal_view(s.get("longitudinal"))
    return out


class EvidenceReader:
    """One trusted application scope and one read transaction per request.
    Not an authentication mechanism. Do not accept scope from model arguments.
    """
    def __init__(self, conn, subject, origin, run_id=None):
        self.conn = conn
        self.subject = str(subject).zfill(3)
        if not self.subject.isascii() or not self.subject.isdigit():
            raise ValueError("Invalid subject ID")
        self.origin = origin
        self.a = self.h = None
        self.ref = None
        if origin == RAW:
            if run_id is not None:
                raise ValueError("run_id is only for synthetic scope")
            self.a = get_latest_assessment(conn, self.subject)
            if self.a is not None:
                if self.a["subject_id"] != self.subject or self.a["data_origin"] != RAW:
                    raise ValueError("Assessment scope mismatch")
                self.ref = self.a["assessment_id"]
        elif origin == SYN:
            if not run_id:
                raise ValueError("Explicit synthetic run_id required")
            row = conn.execute("SELECT subject_id, data_origin FROM experiments WHERE run_id=?", (run_id,)).fetchone()
            if row is None or row["subject_id"] != self.subject or row["data_origin"] != SYN:
                raise ValueError("Synthetic run not found in selected scope")
            self.h = get_history(conn, run_id)
            self.ref = run_id
        else:
            raise ValueError("Invalid data origin")

    def wrap(self, tool, data=None, status="OK"):
        return {"schema_version": "1.0", "tool": tool,
                "status": status, "subject_id": self.subject,
                "data_origin": self.origin, "reference_id": self.ref,
                "clinical_interpretation_allowed": False,
                "limitations": [
                    "Research prototype; not a diagnosis.",
                    ("Synthetic sessions are engineering simulations, not actual patient history."
                     if self.origin == SYN else
                     "Recorded PADS assessment, not a current clinical measurement."),
                    "No detected anomaly does not guarantee signal integrity."],
                "data": data}

    def get_classification(self):
        tool = "get_classification"
        if self.origin != RAW:
            return self.wrap(tool, status="NOT_APPLICABLE")
        if self.a is None:
            return self.wrap(tool, status="NO_DATA")
        a = self.a
        data = pick(a, "assessment_id created_at_utc completed_at_utc model_name model_sha256 assessment_policy_version status quality_gate_applied input_feature_count selected_feature_count")
        data["quality_status"] = a["quality"]["status"]
        data["prediction"] = None
        if a["status"] == "SUCCESS":
            q = a["quality"]
            if (a.get("quality_gate_applied") is not True or q["blockers"]
                    or q["status"] != "NO_ISSUE_DETECTED"
                    or q["evaluated_recordings"] != q["required_recordings"]):
                raise ValueError("Inconsistent stored classification eligibility")
            data["prediction"] = pick(a["prediction"], "label class score_healthy score_parkinson decision_threshold score_type")
            data["score_margin_from_threshold"] = abs(a["prediction"]["score_parkinson"] - a["prediction"]["decision_threshold"])
        data["score_warning"] = "Uncalibrated model scores are not disease probabilities."
        return self.wrap(tool, data)

    def get_anomalies(self, limit=20, offset=0):
        tool = "get_anomalies"
        if self.a is None and self.h is None:
            return self.wrap(tool, status="NO_DATA")
        rows = self.a["quality"]["recordings"] if self.a else self.h["sessions"]
        if self.a and not rows:
            return self.wrap(tool, status="NO_DATA")
        events = []
        for r in rows:
            for e in r["events"]:
                if (e.get("status") != "FINALIZED"
                        or e.get("subject_id") != self.subject
                        or e.get("session_id") != r["session_id"]
                        or e.get("task") != (r["task"] if self.a else self.h["task"])
                        or e.get("wrist") != (r["wrist"] if self.a else self.h["wrist"])):
                    raise ValueError("Invalid event scope or lifecycle")
                item = event_view(e, r.get("quality_gate") or {})
                if "session_index" in r:
                    item["session_index"] = r["session_index"]
                events.append(item)
        data = page(events, limit, offset)
        data["evaluated_recordings"] = self.a["quality"]["evaluated_recordings"] if self.a else len(rows)
        data["required_recordings"] = self.a["quality"]["required_recordings"] if self.a else len(rows)
        data["coverage_complete"] = data["evaluated_recordings"] == data["required_recordings"]
        return self.wrap(tool, data, "OK" if data["coverage_complete"] else "PARTIAL_DATA")

    def get_signal_quality(self, limit=20, offset=0):
        tool = "get_signal_quality"
        if self.a is None and self.h is None:
            return self.wrap(tool, status="NO_DATA")
        rows = self.a["quality"]["recordings"] if self.a else self.h["sessions"]
        items = []
        for r in rows:
            item = pick(r, "session_id session_index session_role task wrist sample_count eligible")
            item["status"] = r["status"] if self.a else r["quality_status"]
            item["gate"] = quality_view(r.get("quality_gate"))
            items.append(item)
        data = page(items, limit, offset)
        if self.a:
            data.update(pick(self.a["quality"], "status required_recordings evaluated_recordings"))
            data["blockers"] = [pick(b, "task wrist status") for b in self.a["quality"]["blockers"]]
        else:
            data.update(pick(self.h, "task wrist"))
        if self.a:
            complete = data["evaluated_recordings"] == data["required_recordings"]
            return self.wrap(tool, data, "OK" if complete else ("PARTIAL_DATA" if data["evaluated_recordings"] else "NO_DATA"))
        return self.wrap(tool, data)

    def get_personal_baseline(self):
        tool = "get_personal_baseline"
        if self.origin != SYN:
            return self.wrap(tool, status="NOT_APPLICABLE")
        b = self.h["baseline"]
        if b is None:
            return self.wrap(tool, status="NO_DATA")
        data = pick(b, "baseline_version reference_type task wrist calibration_attempts accepted_calibration_sessions last_calibration_index z_threshold minimum_log_scale frozen")
        data["feature_statistics"] = feature_map(b.get("feature_statistics") or {}, "reference_value median_log mad_log robust_scale lower_reference_limit upper_reference_limit")
        data["automatic_update_authorized"] = False
        return self.wrap(tool, data)

    def get_longitudinal_trend(self, limit=20, offset=0, session_index=None):
        tool = "get_longitudinal_trend"
        if session_index is not None and (
                type(session_index) is not int or not 1 <= session_index <= 100000
                or type(offset) is not int or offset != 0):
            raise ValueError("Invalid exact monitoring session request")
        if self.origin != SYN:
            return self.wrap(tool, status="NOT_APPLICABLE")
        rows = [session_view(s) for s in self.h["sessions"] if s["session_role"] == "MONITORING"]
        if session_index is not None:
            rows = [r for r in rows if r["session_index"] == session_index]
        data = page(rows, limit, offset)
        data["selection"] = ("EXACT_MONITORING_SESSION" if session_index is not None
                             else "MONITORING_HISTORY")
        data["requested_session_index"] = session_index
        data.update(pick(self.h, "task wrist"))
        data["episodes"] = [episode_view(e) for e in self.h["episodes"]][:30]
        data["episode_count"] = len(self.h["episodes"])
        data["baseline_update_authorized"] = False
        return self.wrap(tool, data, "OK" if rows else "NO_DATA")

    def get_session_history(self, limit=20, offset=0):
        tool = "get_session_history"
        if self.origin == SYN:
            data = page([session_view(s) for s in self.h["sessions"]], limit, offset)
            data.update(pick(self.h, "task wrist"))
            return self.wrap(tool, data)
        # Assessment history, not a longitudinal measurement history.
        rows = self.conn.execute("""SELECT assessment_id, created_at_utc,
            completed_at_utc, status, quality_status FROM classification_assessments
            WHERE subject_id=? AND data_origin=? ORDER BY created_at_utc DESC, assessment_id DESC""",
            (self.subject, RAW)).fetchall()
        data = page([dict(r) for r in rows], limit, offset)
        data["history_type"] = "ASSESSMENT_PROCESSING_HISTORY"
        return self.wrap(tool, data, "OK" if rows else "NO_DATA")

    def call(self, tool, args=None):
        if tool not in TOOLS:
            raise ValueError("Unknown evidence tool")
        args = {} if args is None else args
        allowed = set() if tool in ("get_classification", "get_personal_baseline") else {"limit", "offset"}
        if tool == "get_longitudinal_trend":
            allowed = allowed | {"session_index"}
        if not isinstance(args, dict) or set(args) - allowed:
            raise ValueError("Unexpected tool arguments")
        result = getattr(self, tool)(**args)
        # Fail on non-finite values; never send invalid JSON to the model.
        json.dumps(result, allow_nan=False)
        return result


@contextmanager
def open_evidence(subject, origin=RAW, run_id=None, db=DEFAULT_DB):
    path = Path(db).resolve(strict=True)
    conn = sqlite3.connect(path.as_uri()+"?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA query_only=ON")
        conn.execute("BEGIN")
        yield EvidenceReader(conn, subject, origin, run_id)
    finally:
        conn.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--db", default=str(DEFAULT_DB))
    p.add_argument("--subject", required=True)
    p.add_argument("--origin", choices=("raw", "synthetic"), default="raw")
    p.add_argument("--run-id")
    p.add_argument("--tool", choices=TOOLS, required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--offset", type=int)
    p.add_argument("--session-index", type=int)
    a = p.parse_args()
    args = {k: v for k, v in (("limit", a.limit), ("offset", a.offset),
                              ("session_index", a.session_index)) if v is not None}
    with open_evidence(a.subject, RAW if a.origin == "raw" else SYN, a.run_id, a.db) as reader:
        print(json.dumps(reader.call(a.tool, args), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
