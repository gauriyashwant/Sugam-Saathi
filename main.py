import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Literal, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, Field

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("sugam-saathi")

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "metro_data.json"
STATIC_DIR = BASE_DIR / "static"

with open(DATA_PATH, "r", encoding="utf-8") as f:
    METRO_DATA: dict[str, Any] = json.load(f)

GEMINI_MODEL = "gemini-3.5-flash-lite"

# Ordered station indices per line for deterministic direction inference
LINE_STATION_ORDER: dict[str, list[str]] = {
    "purple": ["pcmc", "shivajinagar", "civil_court", "mandai", "swargate"],
    "aqua": ["vanaz", "civil_court", "ramwadi"],
    "pink": ["civil_court", "shivajinagar", "hinjewadi", "maan"],
}

LINE_DIRECTION_LABELS: dict[str, tuple[str, str]] = {
    "purple": ("Towards PCMC", "Towards Swargate"),
    "aqua": ("Towards Vanaz", "Towards Ramwadi"),
    "pink": ("Towards Civil Court", "Towards Maan"),
}


class JourneyRequest(BaseModel):
    origin: str
    destination: str
    step_free: bool = False
    language: Literal["en", "mr", "hi"] = "en"


class AnalyzeResponse(BaseModel):
    item_type: Literal["signboard", "ticket", "notice", "question"]
    detected_text: str = Field(description="Text detected in the image, or summary of user query.")
    arrow_or_details: str = Field(description="Arrow direction, platform number, fare/validity, or key visual details.")
    matched_line: str = Field(description="Matched Pune Metro line (purple, aqua, pink, or none).")
    direction_status: Literal["correct", "wrong", "info_only"]
    headline: str = Field(description="Short, clear headline in the requested language.")
    explanation: str = Field(description="Clear explanation in the requested language.")
    next_steps: list[str] = Field(description="Exactly 3 practical follow-up steps in the requested language.")
    complaint_draft_en: str = Field(description="Ready-to-send formal English complaint draft if an issue/grievance/lost item is mentioned, else empty string.")
    complaint_draft_mr: str = Field(description="Ready-to-send plain Marathi complaint draft if an issue/grievance/lost item is mentioned, else empty string.")


def _get_station(station_id: str) -> dict[str, Any]:
    station = METRO_DATA["stations"].get(station_id)
    if not station:
        raise ValueError(f"Unknown station ID: '{station_id}'")
    return station


def _infer_direction_sign(line_id: str, origin_id: str, dest_id: str) -> str:
    order = LINE_STATION_ORDER.get(line_id, [])
    neg_dir, pos_dir = LINE_DIRECTION_LABELS[line_id]
    if origin_id in order and dest_id in order:
        if order.index(dest_id) < order.index(origin_id):
            return neg_dir
        return pos_dir
    return pos_dir


def _format_exit_step(dest: dict[str, Any], step_free: bool) -> str:
    gates = dest.get("gates", [])
    gate_info = f"{gates[0]['gate']} ({gates[0]['name']})" if gates else "the main exit gate"
    landmarks = ", ".join(dest.get("landmarks", [])[:2]) or dest["name"]
    access = "Take the station lift" if step_free else "Take the escalator, stairs, or lift"
    return (
        f"Destination Exit & Road Landmark: {access} from the platform to the concourse, "
        f"tap out at AFC gates, and exit via {gate_info} towards {landmarks}."
    )


def _format_entry_steps(orig: dict[str, Any], step_free: bool) -> list[str]:
    gates = orig.get("gates", [])
    gate_hint = f"{gates[0]['gate']} ({gates[0]['name']})" if gates else "the station entrance"
    access_note = "Step-free lift/ramp entrance available." if step_free else "Use entrance stairs, escalator, or lift."
    return [
        f"Entrance: Enter {orig['name']} station via {gate_hint}. {access_note}",
        "Security Check: Proceed through baggage X-ray and frisking security check (max baggage 25 kg).",
        "Ticket Counter: Purchase a QR ticket / Maha Metro card at the Ticket Counter or TVM (valid 60–120 mins).",
        f"Concourse: Tap your ticket at the AFC entry gates to enter the {orig['name']} concourse.",
    ]


def _build_direct_leg_steps(
    origin_id: str, dest_id: str, line_id: str, step_free: bool
) -> tuple[str, list[str]]:
    orig = _get_station(origin_id)
    dest = _get_station(dest_id)
    line_name = METRO_DATA["lines"][line_id]["name"]
    direction_sign = _infer_direction_sign(line_id, origin_id, dest_id)

    if origin_id == "civil_court":
        if line_id == "purple":
            lift_text = "Take Lift 1 or Lift 2 down to the Underground Purple Line platform."
            std_text = "Take the escalator or stairs down to the Underground Purple Line platform."
        elif line_id == "aqua":
            lift_text = "Take Lift 1, Lift 2, or Lift 3 up to the Elevated Aqua Line platform."
            std_text = "Take the escalator or stairs up to the Elevated Aqua Line platform."
        else:
            lift_text = "Take Lift 3 to the Pink Line platform."
            std_text = "Take the escalator or stairs to the Pink Line platform."
    else:
        level = orig.get("level", "")
        if step_free:
            lift_text = f"Follow accessible signs for {line_name} '{direction_sign}' and take the Lift to the {level} platform."
        else:
            lift_text = f"Follow signs for {line_name} '{direction_sign}' and take the Escalator or Stairs to the {level} platform."
        std_text = lift_text

    vertical_step = f"Lift/Escalator: {lift_text if step_free else std_text}"
    board_step = (
        f"Platform & Train Direction: Board the {line_name} train '{direction_sign}' "
        f"(Women's Coach is the front coach) and alight at {dest['name']}."
    )
    return direction_sign, [vertical_step, board_step]


def compute_journey(origin: str, destination: str, step_free: bool = False) -> dict[str, Any]:
    """Compute deterministic door-to-exit Pune Metro journey from metro_data.json."""
    origin_id = origin.strip().lower()
    dest_id = destination.strip().lower()

    orig_station = _get_station(origin_id)
    dest_station = _get_station(dest_id)

    if origin_id == dest_id:
        return {
            "origin": origin_id,
            "destination": dest_id,
            "origin_name": orig_station["name"],
            "destination_name": dest_station["name"],
            "step_free": step_free,
            "board_line": orig_station["lines"][0],
            "direction_sign": "Already at destination",
            "interchange_required": False,
            "steps": [
                f"You are already at {orig_station['name']} station.",
                _format_exit_step(dest_station, step_free),
            ],
        }

    entry_steps = _format_entry_steps(orig_station, step_free)
    exit_step = _format_exit_step(dest_station, step_free)
    route_key = f"{origin_id}->{dest_id}"

    # 1. Pre-verified route in metro_data.json
    if route_key in METRO_DATA.get("routes", {}):
        route = METRO_DATA["routes"][route_key]
        core_steps = route["step_free_steps"] if step_free else route["standard_steps"]
        return {
            "origin": origin_id,
            "destination": dest_id,
            "origin_name": orig_station["name"],
            "destination_name": dest_station["name"],
            "step_free": step_free,
            "board_line": route["board_line"],
            "direction_sign": route["direction_sign"],
            "interchange_required": route.get("interchange_required", False),
            "interchange_station": route.get("interchange_station"),
            "steps": entry_steps + core_steps + [exit_step],
        }

    # 2. Direct line shared between origin and destination
    shared_lines = [ln for ln in orig_station["lines"] if ln in dest_station["lines"]]
    if shared_lines:
        board_line = shared_lines[0]
        direction_sign, leg_steps = _build_direct_leg_steps(origin_id, dest_id, board_line, step_free)
        return {
            "origin": origin_id,
            "destination": dest_id,
            "origin_name": orig_station["name"],
            "destination_name": dest_station["name"],
            "step_free": step_free,
            "board_line": board_line,
            "direction_sign": direction_sign,
            "interchange_required": False,
            "steps": entry_steps + leg_steps + [exit_step],
        }

    # 3. Indirect journey via Civil Court Interchange Hub
    first_line = orig_station["lines"][0]
    second_line = dest_station["lines"][0]
    leg1_key = f"{origin_id}->civil_court"
    leg2_key = f"civil_court->{dest_id}"

    if leg1_key in METRO_DATA.get("routes", {}):
        r1 = METRO_DATA["routes"][leg1_key]
        dir1 = r1["direction_sign"]
        leg1_steps = r1["step_free_steps"] if step_free else r1["standard_steps"]
    else:
        dir1, leg1_steps = _build_direct_leg_steps(origin_id, "civil_court", first_line, step_free)

    if leg2_key in METRO_DATA.get("routes", {}):
        r2 = METRO_DATA["routes"][leg2_key]
        dir2 = r2["direction_sign"]
        leg2_steps = r2["step_free_steps"] if step_free else r2["standard_steps"]
    else:
        dir2, leg2_steps = _build_direct_leg_steps("civil_court", dest_id, second_line, step_free)

    second_line_name = METRO_DATA["lines"][second_line]["name"]
    interchange_note = (
        f"Interchange at Civil Court Concourse: Follow signs for {second_line_name} '{dir2}' "
        f"({'use Lifts 1-3' if step_free else 'use Escalators, Stairs, or Lifts 1-3'})."
    )

    return {
        "origin": origin_id,
        "destination": dest_id,
        "origin_name": orig_station["name"],
        "destination_name": dest_station["name"],
        "step_free": step_free,
        "board_line": first_line,
        "direction_sign": f"{dir1} (then interchange at Civil Court to {second_line_name} {dir2})",
        "interchange_required": True,
        "interchange_station": "civil_court",
        "steps": entry_steps + leg1_steps + [interchange_note] + leg2_steps + [exit_step],
    }


def _get_genai_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="GEMINI_API_KEY is not configured in environment.",
        )
    return genai.Client(api_key=api_key)


def _call_gemini_with_retry(
    client: genai.Client,
    contents: list[Any],
    system_instruction: str,
    max_retries: int = 2,
) -> AnalyzeResponse:
    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        response_mime_type="application/json",
        response_schema=AnalyzeResponse,
        temperature=0.2,
    )

    last_err: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=contents,
                config=config,
            )
            if response.parsed is not None:
                return response.parsed
            if response.text:
                return AnalyzeResponse.model_validate_json(response.text)
            raise ValueError("Empty response from Gemini.")
        except genai_errors.APIError as exc:
            last_err = exc
            if exc.code == 429 and attempt < max_retries:
                wait_s = 1.5 * (attempt + 1)
                logger.warning("Gemini 429 rate limit; retrying in %.1fs...", wait_s)
                time.sleep(wait_s)
                continue
            raise HTTPException(status_code=502, detail=f"Gemini API error: {exc.message}") from exc
        except Exception as exc:
            last_err = exc
            logger.exception("Unexpected error during Gemini analysis")
            raise HTTPException(status_code=500, detail=f"Analysis failed: {exc}") from exc

    raise HTTPException(status_code=429, detail=f"Rate limit exceeded: {last_err}")


app = FastAPI(title="Sugam Saathi — Pune Metro Accessibility Assistant")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR), check_dir=False), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="static/index.html not found.")
    return FileResponse(index_path)


@app.get("/health")
def health_check() -> dict[str, Any]:
    return {
        "status": "ok",
        "stations_loaded": len(METRO_DATA.get("stations", {})),
        "routes_loaded": len(METRO_DATA.get("routes", {})),
    }


@app.post("/journey")
def journey_endpoint(payload: JourneyRequest) -> dict[str, Any]:
    try:
        journey = compute_journey(payload.origin, payload.destination, payload.step_free)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    journey["language"] = payload.language
    return journey


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze_endpoint(
    image: Optional[UploadFile] = File(None),
    origin: Optional[str] = Form(None),
    destination: Optional[str] = Form(None),
    step_free: bool = Form(False),
    language: Literal["en", "mr", "hi"] = Form("en"),
    question: Optional[str] = Form(None),
) -> AnalyzeResponse:
    if image is None and not (question and question.strip()):
        raise HTTPException(
            status_code=400,
            detail="Provide either an image or a question to analyze.",
        )

    verified_route: Optional[dict[str, Any]] = None
    if origin and destination:
        try:
            verified_route = compute_journey(origin, destination, step_free)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    lang_map = {"en": "English", "mr": "Marathi (मराठी)", "hi": "Hindi (हिन्दी)"}
    target_lang = lang_map.get(language, "English")

    system_instruction = (
        "You are Sugam Saathi, an accessible Pune Metro assistant. "
        "STRICT GROUNDING: Never invent routes, stations, or rules outside the provided metro_data.json. "
        f"Respond in simple, clear {target_lang} for headline, explanation, and next_steps. "
        "If an uploaded signboard points to the wrong line or wrong direction for the user's verified route, "
        "set direction_status='wrong' and explain clearly which sign, floor/level, and lift/escalator to take instead. "
        "If it matches the user's route, set direction_status='correct'. Otherwise set direction_status='info_only'. "
        "If scanning a ticket or fare chart, verify validity (60-120 mins) and any interchange needs at Civil Court. "
        "Always populate exactly 3 practical follow-up next_steps. "
        "If an issue, grievance, broken lift, overcharge, or lost item is mentioned or photographed, "
        "populate both complaint_draft_en (formal English) and complaint_draft_mr (plain Marathi) addressed to Maha Metro Pune "
        f"(Helpline {METRO_DATA['rules']['helpline']}); otherwise set both complaint_draft_en and complaint_draft_mr to empty string ''."
    )

    context_payload = {
        "requested_language": target_lang,
        "step_free_mode": step_free,
        "user_question": question or "",
        "verified_route": verified_route,
        "metro_data": METRO_DATA,
    }

    contents: list[Any] = [json.dumps(context_payload, ensure_ascii=False)]

    if image is not None:
        image_bytes = await image.read()
        if not image_bytes:
            raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
        mime_type = image.content_type or "image/jpeg"
        contents.append(types.Part.from_bytes(data=image_bytes, mime_type=mime_type))

    client = _get_genai_client()
    return _call_gemini_with_retry(client, contents, system_instruction)
