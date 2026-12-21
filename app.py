import hashlib
import json
import os
import re
import secrets
import uuid
from email.parser import BytesParser
from email.policy import default as email_default_policy
from http import HTTPStatus
from http.cookies import CookieError, SimpleCookie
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
import chat_store
from chat_agent import (
    LLMConfigError,
    RequestConflictError,
    ThreadBusyError,
    is_thread_busy,
    run_chat_turn,
)
from migration import chat_tables_ready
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
MAX_TITLE_CHARS = 120
THREAD_PATH_RE = re.compile(r"^/api/chat/threads/([0-9a-fA-F-]{32,36})$")

TEMPLATES_DIR = Path(__file__).parent / "templates"

# --- Chat identity -----------------------------------------------------------
# The dashboard has no staff login yet. Until one is wired in, each browser gets
# an isolated development session: a random HttpOnly cookie whose SHA-256 hash is
# the chat owner id. User ids are NEVER read from request bodies or query strings.
# Set CHAT_AUTH_MODE to anything other than "dev_session" to disable chat history
# (e.g. on a shared deployment) until real authentication is integrated.
CHAT_AUTH_MODE = (os.getenv("CHAT_AUTH_MODE") or "dev_session").strip().lower()
SESSION_COOKIE = "ats_chat_sid"
SESSION_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{40,64}$")
SESSION_MAX_AGE = 365 * 24 * 3600
COOKIE_SECURE = (os.getenv("CHAT_COOKIE_SECURE") or "").strip().lower() in ("1", "true", "yes")

_CHAT_TABLES_READY = False


def _chat_tables_ready() -> bool:
    global _CHAT_TABLES_READY
    if not _CHAT_TABLES_READY:
        _CHAT_TABLES_READY = chat_tables_ready()
    return _CHAT_TABLES_READY


def _parse_uuid(value: object) -> uuid.UUID | None:
    if not isinstance(value, str):
        return None
    try:
        return uuid.UUID(value)
    except ValueError:
        return None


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
    _pending_cookie: str | None = None

    def _write_cookie_header(self) -> None:
        if self._pending_cookie:
            self.send_header("Set-Cookie", self._pending_cookie)
            self._pending_cookie = None

    def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self._write_cookie_header()
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, html: str, status: int = HTTPStatus.OK) -> None:
        body = html.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._write_cookie_header()
        self.end_headers()
        self.wfile.write(body)

    # ---------------------------------------------------------------- identity
    def _session_user_id(self) -> str:
        """Backend-derived chat owner id for this browser session (issues a cookie if needed)."""
        token = None
        raw = self.headers.get("Cookie")
        if raw:
            try:
                jar = SimpleCookie()
                jar.load(raw)
                if SESSION_COOKIE in jar:
                    token = jar[SESSION_COOKIE].value
            except CookieError:
                token = None
        if not token or not SESSION_TOKEN_RE.match(token):
            token = secrets.token_urlsafe(32)
            attrs = f"{SESSION_COOKIE}={token}; Path=/; Max-Age={SESSION_MAX_AGE}; HttpOnly; SameSite=Strict"
            self._pending_cookie = attrs + ("; Secure" if COOKIE_SECURE else "")
        return "dev:" + hashlib.sha256(token.encode("ascii")).hexdigest()

    def _chat_user_or_error(self) -> str | None:
        """Resolve the chat user, or send an error response and return None."""
        if CHAT_AUTH_MODE != "dev_session":
            self._send_json(
                {"error": "Chat history requires an authentication provider, which is not configured."},
                HTTPStatus.NOT_IMPLEMENTED,
            )
            return None
        if not _chat_tables_ready():
            self._send_json(
                {"error": "Chat history tables are missing. Run `python migration.py` first."},
                HTTPStatus.SERVICE_UNAVAILABLE,
            )
            return None
        return self._session_user_id()

    def _same_origin_or_error(self) -> bool:
        """Reject cross-site state-changing requests (defence in depth with SameSite=Strict)."""
        origin = self.headers.get("Origin")
        if origin and urlparse(origin).netloc != (self.headers.get("Host") or ""):
            self._send_json({"error": "Cross-origin request rejected."}, HTTPStatus.FORBIDDEN)
            return False
        return True

    def _read_json_body(self, max_bytes: int, required: bool = True) -> dict | None:
        """Read and parse a JSON object body. Sends a 400 and returns None on error."""
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json({"error": "Invalid Content-Length header."}, HTTPStatus.BAD_REQUEST)
            return None
        if content_length == 0 and not required:
            return {}
        if content_length <= 0 or content_length > max_bytes:
            self._send_json(
                {"error": f"Request body must be between 1 and {max_bytes} bytes."},
                HTTPStatus.BAD_REQUEST,
            )
            return None
        if "application/json" not in (self.headers.get("Content-Type") or "").lower():
            self._send_json({"error": "Content-Type must be application/json."}, HTTPStatus.BAD_REQUEST)
            return None
        try:
            payload = json.loads(self.rfile.read(content_length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json({"error": "Malformed JSON request body."}, HTTPStatus.BAD_REQUEST)
            return None
        if not isinstance(payload, dict):
            self._send_json({"error": "JSON body must be an object."}, HTTPStatus.BAD_REQUEST)
            return None
        return payload

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path in ("/", "/analytics", "/cortex-analytics", "/reports"):
            html_path = TEMPLATES_DIR / "analytics.html"
            if not html_path.exists():
                self._send_html("<h1>analytics.html not found</h1>", HTTPStatus.NOT_FOUND)
                return
            if CHAT_AUTH_MODE == "dev_session":
                self._session_user_id()  # issue the isolated chat session cookie early
            self._send_html(html_path.read_text(encoding="utf-8"))
            return

        if path == "/api/chat/threads" or THREAD_PATH_RE.match(path):
            self._handle_chat_get(path, qs)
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

    # ------------------------------------------------------------ chat APIs
    def _handle_chat_get(self, path: str, qs: dict[str, list[str]]) -> None:
        user_id = self._chat_user_or_error()
        if user_id is None:
            return
        try:
            if path == "/api/chat/threads":
                search = (_qp(qs, "q") or "")[:200] or None
                self._send_json(
                    chat_store.list_threads(
                        user_id,
                        page=_qp_int(qs, "page", 1),
                        page_size=min(_qp_int(qs, "page_size", 30), 100),
                        search=search,
                    )
                )
                return
            tid = _parse_uuid(THREAD_PATH_RE.match(path).group(1))
            if tid is None:
                self._send_json({"error": "Invalid thread id."}, HTTPStatus.BAD_REQUEST)
                return
            before = _qp(qs, "before_id")
            before_id = int(before) if before and before.isdigit() else None
            thread = chat_store.get_thread(user_id, tid)
            page = chat_store.list_messages(
                user_id, tid, limit=min(_qp_int(qs, "limit", 50), 200), before_id=before_id
            )
            thread.pop("context_summary", None)
            thread.pop("summary_through_message_id", None)
            self._send_json({"thread": thread, **page})
        except chat_store.ThreadNotFound:
            self._send_json({"error": "Conversation not found."}, HTTPStatus.NOT_FOUND)
        except Exception:
            self._send_json(
                {"error": "Unable to load conversation history."}, HTTPStatus.INTERNAL_SERVER_ERROR
            )

    def _handle_chat_post(self) -> None:
        if not self._same_origin_or_error():
            return
        user_id = self._chat_user_or_error()
        if user_id is None:
            return
        payload = self._read_json_body(MAX_CHAT_BODY_BYTES)
        if payload is None:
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

        thread_id = None
        if payload.get("thread_id") not in (None, ""):
            thread_id = _parse_uuid(payload.get("thread_id"))
            if thread_id is None:
                self._send_json({"error": "Field 'thread_id' must be a UUID."}, HTTPStatus.BAD_REQUEST)
                return
        request_id = None
        if payload.get("request_id") not in (None, ""):
            request_id = _parse_uuid(payload.get("request_id"))
            if request_id is None:
                self._send_json({"error": "Field 'request_id' must be a UUID."}, HTTPStatus.BAD_REQUEST)
                return

        try:
            result = run_chat_turn(
                user_id=user_id, message=clean_msg, thread_id=thread_id, request_id=request_id
            )
            self._send_json(result, HTTPStatus.OK)
        except chat_store.ThreadNotFound:
            self._send_json({"error": "Conversation not found."}, HTTPStatus.NOT_FOUND)
        except ThreadBusyError as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.CONFLICT)
        except RequestConflictError as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.CONFLICT)
        except LLMConfigError as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.SERVICE_UNAVAILABLE)
        except ValueError as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except Exception:
            self._send_json(
                {"error": "Unable to process analytics chat request right now."},
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/speech-to-text":
            self._handle_speech_to_text()
            return
        if path == "/api/chat":
            self._handle_chat_post()
            return
        if path == "/api/chat/threads":
            if not self._same_origin_or_error():
                return
            user_id = self._chat_user_or_error()
            if user_id is None:
                return
            if self._read_json_body(1024, required=False) is None:
                return
            try:
                self._send_json({"thread": chat_store.create_thread(user_id)}, HTTPStatus.CREATED)
            except Exception:
                self._send_json({"error": "Unable to create conversation."}, HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    def do_PATCH(self) -> None:
        match = THREAD_PATH_RE.match(urlparse(self.path).path)
        if not match:
            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
            return
        if not self._same_origin_or_error():
            return
        user_id = self._chat_user_or_error()
        if user_id is None:
            return
        tid = _parse_uuid(match.group(1))
        if tid is None:
            self._send_json({"error": "Invalid thread id."}, HTTPStatus.BAD_REQUEST)
            return
        payload = self._read_json_body(2048)
        if payload is None:
            return
        title = payload.get("title")
        if not isinstance(title, str) or not " ".join(title.split()):
            self._send_json({"error": "Field 'title' must be a non-empty string."}, HTTPStatus.BAD_REQUEST)
            return
        title = " ".join(title.split())
        if len(title) > MAX_TITLE_CHARS:
            self._send_json(
                {"error": f"Title must be at most {MAX_TITLE_CHARS} characters."}, HTTPStatus.BAD_REQUEST
            )
            return
        try:
            self._send_json({"thread": chat_store.rename_thread(user_id, tid, title)})
        except chat_store.ThreadNotFound:
            self._send_json({"error": "Conversation not found."}, HTTPStatus.NOT_FOUND)
        except Exception:
            self._send_json({"error": "Unable to rename conversation."}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_DELETE(self) -> None:
        match = THREAD_PATH_RE.match(urlparse(self.path).path)
        if not match:
            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
            return
        if not self._same_origin_or_error():
            return
        user_id = self._chat_user_or_error()
        if user_id is None:
            return
        tid = _parse_uuid(match.group(1))
        if tid is None:
            self._send_json({"error": "Invalid thread id."}, HTTPStatus.BAD_REQUEST)
            return
        if is_thread_busy(tid):
            self._send_json(
                {"error": "Wait for the current response to finish before deleting this conversation."},
                HTTPStatus.CONFLICT,
            )
            return
        try:
            chat_store.delete_thread(user_id, tid)
            self._send_json({"deleted": True, "thread_id": str(tid)})
        except chat_store.ThreadNotFound:
            self._send_json({"error": "Conversation not found."}, HTTPStatus.NOT_FOUND)
        except Exception:
            self._send_json({"error": "Unable to delete conversation."}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def log_message(self, format: str, *args) -> None:
        return


def run_server(host: str = "127.0.0.1", port: int = 8050) -> None:
    server = ThreadingHTTPServer((host, port), AnalyticsHandler)
    print(f"Cortex Analytics server running at http://{host}:{port}/")
    if CHAT_AUTH_MODE == "dev_session":
        print(
            "Chat history: development-session mode (per-browser cookie, no staff login). "
            "Not suitable for shared production use until authentication is integrated."
        )
    if not _chat_tables_ready():
        print("Chat history tables not found. Run `python migration.py` to create them.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8050"))
    run_server(port=port)
