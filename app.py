import json
import os
import re
import uuid
from email.parser import BytesParser
from email.policy import default as email_default_policy
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from analytics_service import (
    get_cortex_summary,
    get_enterprise_hub_details,
    get_enterprise_hub_summary,
    get_interview_details,
    get_near_closure_details,
    get_pipeline_candidates,
    get_requirement_details,
    get_status_validation_summary,
)
from chat_agent import LLMConfigError, run_chat_turn
from speech_service import (
    MAX_AUDIO_BYTES,
    SpeechConfigError,
    SpeechTranscriptionError,
    SpeechValidationError,
    transcribe_audio,
)

MAX_CHAT_BODY_BYTES = 16 * 1024
MAX_CHAT_MESSAGE_CHARS = 2000
MAX_SPEECH_BODY_BYTES = MAX_AUDIO_BYTES + (256 * 1024)  # Audio limit + multipart overhead
THREAD_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

TEMPLATES_DIR = Path(__file__).parent / "templates"


def _qp(qs: dict[str, list[str]], key: str, default: str | None = None) -> str | None:
    vals = qs.get(key)
    if not vals:
        return default
    v = vals[0].strip()
    return v if v else default


def _qp_int(qs: dict[str, list[str]], key: str, default: int) -> int:
    val = _qp(qs, key)
    if val is None:
        return default
    try:
        return max(1, int(val))
    except ValueError:
        return default


class AnalyticsHandler(BaseHTTPRequestHandler):
    def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, html: str, status: int = HTTPStatus.OK) -> None:
        body = html.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path in ("/", "/analytics", "/cortex-analytics", "/reports"):
            html_path = TEMPLATES_DIR / "analytics.html"
            if not html_path.exists():
                self._send_html("<h1>analytics.html not found</h1>", HTTPStatus.NOT_FOUND)
                return
            self._send_html(html_path.read_text(encoding="utf-8"))
            return

        try:
            if path == "/api/analytics/summary":
                self._send_json(
                    get_cortex_summary(
                        iv_range=_qp(qs, "iv_range"),
                        iv_start=_qp(qs, "iv_start"),
                        iv_end=_qp(qs, "iv_end"),
                    )
                )
            elif path == "/api/analytics/status-validation":
                self._send_json(get_status_validation_summary())
            elif path == "/api/analytics/pipeline-candidates":
                stage = _qp(qs, "stage")
                if not stage:
                    self._send_json(
                        {"error": "Missing required query parameter: stage"},
                        HTTPStatus.BAD_REQUEST,
                    )
                    return
                self._send_json(
                    get_pipeline_candidates(
                        stage=stage,
                        status_filter=_qp(qs, "status"),
                        cand_search=_qp(qs, "cand_q"),
                        page=_qp_int(qs, "page", 1),
                        page_size=_qp_int(qs, "page_size", 10),
                    )
                )
            elif path == "/api/analytics/interviews":
                ftype = _qp(qs, "type", "no_show")
                wd_str = _qp(qs, "weekday")
                wd = int(wd_str) if wd_str and wd_str.isdigit() else None
                self._send_json(
                    get_interview_details(
                        filter_type=ftype,
                        weekday=wd,
                        range_preset=_qp(qs, "range"),
                        start_date=_qp(qs, "start_date"),
                        end_date=_qp(qs, "end_date"),
                        status_filter=_qp(qs, "status"),
                        mode_filter=_qp(qs, "mode"),
                        cand_search=_qp(qs, "cand_q"),
                        page=_qp_int(qs, "page", 1),
                        page_size=_qp_int(qs, "page_size", 10),
                    )
                )
            elif path == "/api/analytics/near-closure/details":
                mode = _qp(qs, "mode", "requirements")
                self._send_json(
                    get_near_closure_details(
                        mode=mode,
                        page=_qp_int(qs, "page", 1),
                        page_size=_qp_int(qs, "page_size", 20),
                    )
                )
            elif path == "/api/analytics/requirement-details":
                rid_str = _qp(qs, "requirement_id")
                if not rid_str or not rid_str.lstrip("-").isdigit():
                    self._send_json(
                        {"error": "Invalid or missing requirement_id"},
                        HTTPStatus.BAD_REQUEST,
                    )
                    return
                self._send_json(get_requirement_details(int(rid_str)))
            elif path == "/api/analytics/enterprise-hub":
                self._send_json(get_enterprise_hub_summary())
            elif path == "/api/analytics/enterprise-hub/details":
                category = _qp(qs, "category")
                if not category:
                    self._send_json(
                        {"error": "Missing required query parameter: category"},
                        HTTPStatus.BAD_REQUEST,
                    )
                    return
                self._send_json(
                    get_enterprise_hub_details(
                        category=category,
                        page=_qp_int(qs, "page", 1),
                        page_size=_qp_int(qs, "page_size", 10),
                    )
                )
            elif path == "/health":
                self._send_json({"status": "ok"})
            else:
                self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
        except ValueError as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except Exception:
            self._send_json(
                {"error": "An internal error occurred while retrieving analytics."},
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    def _extract_multipart_audio(
        self, content_type: str, raw_body: bytes
    ) -> tuple[bytes, str, str | None]:
        """Parse multipart/form-data and extract the 'audio' file part."""
        header_bytes = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
        msg = BytesParser(policy=email_default_policy).parsebytes(header_bytes + raw_body)
        if not msg.is_multipart():
            raise SpeechValidationError("Expected multipart/form-data payload.")
        for part in msg.iter_parts():
            if part.get_param("name", header="content-disposition") == "audio":
                filename = part.get_filename() or "recording.webm"
                part_ct = part.get_content_type()
                data = part.get_payload(decode=True) or b""
                return data, filename, part_ct
        raise SpeechValidationError("Missing 'audio' file field in multipart request.")

    def _handle_speech_to_text(self) -> None:
        try:
            content_type = self.headers.get("Content-Type", "")
            if "multipart/form-data" not in content_type.lower():
                self._send_json(
                    {"success": False, "message": "Content-Type must be multipart/form-data."},
                    HTTPStatus.BAD_REQUEST,
                )
                return

            length_hdr = self.headers.get("Content-Length", "0")
            try:
                content_length = int(length_hdr)
            except ValueError:
                self._send_json(
                    {"success": False, "message": "Invalid Content-Length header."},
                    HTTPStatus.BAD_REQUEST,
                )
                return

            if content_length <= 0 or content_length > MAX_SPEECH_BODY_BYTES:
                self._send_json(
                    {
                        "success": False,
                        "message": f"Audio upload must be between 1 byte and {MAX_AUDIO_BYTES // (1024 * 1024)} MB.",
                    },
                    HTTPStatus.BAD_REQUEST,
                )
                return

            raw_body = self.rfile.read(content_length)
            audio_bytes, filename, part_ct = self._extract_multipart_audio(content_type, raw_body)
            result = transcribe_audio(audio_bytes, filename=filename, content_type=part_ct)
            self._send_json(result, HTTPStatus.OK)
        except SpeechValidationError as exc:
            self._send_json({"success": False, "message": str(exc)}, HTTPStatus.BAD_REQUEST)
        except SpeechConfigError as exc:
            self._send_json({"success": False, "message": str(exc)}, HTTPStatus.SERVICE_UNAVAILABLE)
        except SpeechTranscriptionError as exc:
            self._send_json({"success": False, "message": str(exc)}, HTTPStatus.BAD_GATEWAY)
        except Exception:
            self._send_json(
                {"success": False, "message": "Unable to transcribe the audio. Please try again."},
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/speech-to-text":
            self._handle_speech_to_text()
            return
        if path != "/api/chat":
            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
            return

        try:
            length_hdr = self.headers.get("Content-Length", "0")
            try:
                content_length = int(length_hdr)
            except ValueError:
                self._send_json({"error": "Invalid Content-Length header."}, HTTPStatus.BAD_REQUEST)
                return

            if content_length <= 0 or content_length > MAX_CHAT_BODY_BYTES:
                self._send_json(
                    {"error": f"Request body must be between 1 and {MAX_CHAT_BODY_BYTES} bytes."},
                    HTTPStatus.BAD_REQUEST,
                )
                return

            raw_body = self.rfile.read(content_length)
            try:
                payload = json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json({"error": "Malformed JSON request body."}, HTTPStatus.BAD_REQUEST)
                return

            if not isinstance(payload, dict):
                self._send_json({"error": "JSON body must be an object."}, HTTPStatus.BAD_REQUEST)
                return

            message = payload.get("message")
            if not isinstance(message, str) or not message.strip():
                self._send_json({"error": "Field 'message' must be a non-empty string."}, HTTPStatus.BAD_REQUEST)
                return
            clean_msg = message.strip()
            if len(clean_msg) > MAX_CHAT_MESSAGE_CHARS:
                self._send_json(
                    {"error": f"Field 'message' exceeds maximum length of {MAX_CHAT_MESSAGE_CHARS} characters."},
                    HTTPStatus.BAD_REQUEST,
                )
                return

            raw_thread = payload.get("thread_id")
            if raw_thread is None or raw_thread == "":
                thread_id = uuid.uuid4().hex
            elif isinstance(raw_thread, str) and THREAD_ID_RE.match(raw_thread):
                thread_id = raw_thread
            else:
                self._send_json(
                    {"error": "Field 'thread_id' must be 1-64 alphanumeric, '-' or '_' characters."},
                    HTTPStatus.BAD_REQUEST,
                )
                return

            result = run_chat_turn(message=clean_msg, thread_id=thread_id)
            self._send_json(result, HTTPStatus.OK)
        except LLMConfigError as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.SERVICE_UNAVAILABLE)
        except ValueError as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except Exception:
            self._send_json(
                {"error": "Unable to process analytics chat request right now."},
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    def log_message(self, format: str, *args) -> None:
        return


def run_server(host: str = "127.0.0.1", port: int = 8050) -> None:
    server = ThreadingHTTPServer((host, port), AnalyticsHandler)
    print(f"Cortex Analytics server running at http://{host}:{port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8050"))
    run_server(port=port)
