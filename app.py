import hashlib
import json
import logging
import math
import os
import re
import secrets
import urllib.parse
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, TypedDict

from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph
from openai import OpenAI, OpenAIError
from bson import ObjectId
from bson.errors import InvalidId
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, EmailStr
from pymongo import MongoClient
from pymongo.errors import PyMongoError

load_dotenv(Path(__file__).with_name(".env"), override=False)

MONGO_URI = os.getenv("MONGODB_URI", "mongodb://127.0.0.1:27017")
MONGO_DB = os.getenv("MONGODB_DB", "tripdna")
GROQ_BASE_URL = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
GROQ_MODEL = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
JWT_SECRET = os.getenv("TRIPDNA_SECRET", "local-development-secret-change-me")
MAX_RECOMMENDED_BUDGET_MULTIPLIER = 1.5
logger = logging.getLogger("tripdna.groq")
INTERNAL_REASONING_PATTERN = re.compile(
    r"\b(?:the prompt (?:says|asks)|should i|if i must|let me think|"
    r"let'?s (?:reason|re-evaluate)|this suggests i|wait[, ]+let'?s)\b",
    re.I,
)
REDACTED_ASSISTANT_MESSAGE = (
    "I couldn't verify a reliable itinerary for those trip constraints. "
    "Please revise the budget or duration and try again."
)


def sanitize_assistant_content(role: str, content: str) -> str:
    if role == "assistant" and (
        len(content) > 600 or INTERNAL_REASONING_PATTERN.search(content)
    ):
        logger.warning("Replaced an assistant message that may expose internal reasoning")
        return REDACTED_ASSISTANT_MESSAGE
    return content

mongo = MongoClient(MONGO_URI, serverSelectionTimeoutMS=3000)
database = mongo[MONGO_DB]
users = database["users"]
sessions = database["chat_sessions"]
messages = database["chat_messages"]
itineraries = database["itineraries"]

try:
    users.create_index("email", unique=True)
    sessions.create_index([("user_id", 1), ("updated_at", -1)])
    messages.create_index([("session_id", 1), ("created_at", 1)])
    itineraries.create_index([("user_id", 1), ("created_at", -1)])
except PyMongoError:
    pass


class RegisterRequest(BaseModel):
    full_name: str
    email: EmailStr
    password: str


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class ChatRequest(BaseModel):
    message: str


app = FastAPI(title="TripDNA API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:4200", "http://127.0.0.1:4200"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(PyMongoError)
async def mongodb_error_handler(request, error: PyMongoError):
    logger.error("MongoDB operation failed: %s", type(error).__name__)
    return JSONResponse(
        status_code=503,
        content={
            "detail": "MongoDB is unavailable. Start MongoDB or verify MONGODB_URI, then retry."
        },
    )


def now() -> datetime:
    return datetime.now(timezone.utc)


def password_hash(password: str, salt: str | None = None) -> str:
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 100_000).hex()
    return f"{salt}${digest}"


def verify_password(password: str, encoded: str) -> bool:
    try:
        salt, digest = encoded.split("$", 1)
        candidate = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 100_000).hex()
        return secrets.compare_digest(candidate, digest)
    except ValueError:
        return False


def create_token(user_id: ObjectId) -> str:
    payload = json.dumps(
        {"sub": str(user_id), "exp": int((now() + timedelta(days=7)).timestamp())},
        separators=(",", ":"),
    )
    body = __import__("base64").urlsafe_b64encode(payload.encode()).decode().rstrip("=")
    signature = hashlib.sha256(f"{JWT_SECRET}.{body}".encode()).hexdigest()
    return f"{body}.{signature}"


def current_user(authorization: str | None = Header(default=None)) -> ObjectId:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Authentication required")
    token = authorization.split(" ", 1)[1]
    try:
        body, signature = token.split(".", 1)
        expected = hashlib.sha256(f"{JWT_SECRET}.{body}".encode()).hexdigest()
        if not secrets.compare_digest(signature, expected):
            raise ValueError()
        padding = "=" * (-len(body) % 4)
        payload = json.loads(__import__("base64").urlsafe_b64decode(body + padding))
        if payload["exp"] < int(now().timestamp()):
            raise ValueError()
        return ObjectId(payload["sub"])
    except Exception:
        raise HTTPException(status_code=401, detail="Invalid or expired token")


def object_id(value: str) -> ObjectId:
    try:
        return ObjectId(value)
    except (InvalidId, TypeError):
        raise HTTPException(status_code=404, detail="Resource not found")


def public_user(user_id: ObjectId) -> dict:
    row = users.find_one({"_id": user_id})
    if not row:
        raise HTTPException(status_code=404, detail="User not found")
    return {
        "id": str(row["_id"]),
        "full_name": row["full_name"],
        "email": row["email"],
        "is_verified": row.get("is_verified", False),
        "created_at": row["created_at"].isoformat(),
    }


@app.get("/api/v1/health")
def health():
    try:
        mongo.admin.command("ping")
        return {"status": "ok", "service": "TripDNA", "database": "mongodb"}
    except PyMongoError as error:
        raise HTTPException(status_code=503, detail=f"MongoDB unavailable: {error}")


@app.post("/api/v1/auth/register")
def register(request: RegisterRequest):
    if len(request.password) < 8:
        raise HTTPException(status_code=422, detail="Password must be at least 8 characters")
    email = str(request.email).lower()
    if users.find_one({"email": email}):
        raise HTTPException(status_code=409, detail="An account already exists with this email")
    try:
        result = users.insert_one({
            "full_name": request.full_name.strip(),
            "email": email,
            "password_hash": password_hash(request.password),
            "is_verified": True,
            "created_at": now(),
            "updated_at": now(),
        })
    except PyMongoError as error:
        raise HTTPException(status_code=503, detail=f"Database error: {error}")
    return {
        "access_token": create_token(result.inserted_id),
        "token_type": "bearer",
        "user": public_user(result.inserted_id),
    }


@app.post("/api/v1/auth/login")
def login(request: LoginRequest):
    row = users.find_one({"email": str(request.email).lower()})
    if not row or not verify_password(request.password, row["password_hash"]):
        raise HTTPException(status_code=401, detail="Invalid email or password")
    return {
        "access_token": create_token(row["_id"]),
        "token_type": "bearer",
        "user": public_user(row["_id"]),
    }


@app.get("/api/v1/users/me")
def me(user_id: ObjectId = Depends(current_user)):
    return public_user(user_id)


@app.post("/api/v1/chat/sessions")
def create_session(user_id: ObjectId = Depends(current_user)):
    timestamp = now()
    result = sessions.insert_one({
        "user_id": user_id,
        "title": "New trip",
        "requirements": {},
        "created_at": timestamp,
        "updated_at": timestamp,
    })
    return {"id": str(result.inserted_id), "title": "New trip", "requirements": {}, "messages": []}


@app.get("/api/v1/chat/sessions")
def list_sessions(user_id: ObjectId = Depends(current_user)):
    rows = sessions.find({"user_id": user_id}).sort("updated_at", -1)
    return [{
        "id": str(row["_id"]),
        "title": row["title"],
        "requirements": row.get("requirements", {}),
        "created_at": row["created_at"].isoformat(),
    } for row in rows]


@app.get("/api/v1/chat/sessions/{session_id}")
def get_session(session_id: str, user_id: ObjectId = Depends(current_user)):
    session_id_value = object_id(session_id)
    row = sessions.find_one({"_id": session_id_value, "user_id": user_id})
    if not row:
        raise HTTPException(status_code=404, detail="Chat session not found")
    chat_messages = list(messages.find({"session_id": session_id_value}).sort("created_at", 1))
    if "active_itinerary_id" in row:
        active_itinerary_id = row.get("active_itinerary_id")
        saved_itinerary = itineraries.find_one(
            {"_id": active_itinerary_id, "session_id": session_id_value, "user_id": user_id}
        ) if active_itinerary_id else None
    else:
        saved_itinerary = itineraries.find_one(
            {"session_id": session_id_value, "user_id": user_id},
            sort=[("created_at", -1)],
        )
    itinerary_data = None
    if saved_itinerary:
        itinerary_data = dict(saved_itinerary["data"])
        itinerary_data["id"] = str(saved_itinerary["_id"])
    return {
        "id": str(row["_id"]),
        "title": row["title"],
        "requirements": row.get("requirements", {}),
        "itinerary": itinerary_data,
        "messages": [{
            "id": str(message["_id"]),
            "role": message["role"],
            "content": sanitize_assistant_content(
                message["role"],
                message["content"],
            ),
            "created_at": message["created_at"].isoformat(),
        } for message in chat_messages],
    }


_NUMBER_WORD_VALUES = {
    "a": 1,
    "an": 1,
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
_NUMBER_WORD = r"(?:a|an|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred)"
_NUMBER_WORD_SEQUENCE = rf"{_NUMBER_WORD}(?:[\s-]+(?:and[\s-]+)?{_NUMBER_WORD})*"
_NUMBER_PATTERN = rf"(?:\d[\d,]*(?:\.\d+)?|{_NUMBER_WORD_SEQUENCE})"
_BUDGET_SUFFIX_PATTERN = (
    r"(?:k|thousands?|l|lakhs?|lacs?|m|mn|millions?|cr|crores?|b|bn|billions?)"
)
_BUDGET_TERM_PATTERN = rf"{_NUMBER_PATTERN}\s*{_BUDGET_SUFFIX_PATTERN}\b"
_BUDGET_COMPOUND_PATTERN = (
    rf"{_BUDGET_TERM_PATTERN}(?:\s*(?:and\s+)?{_BUDGET_TERM_PATTERN})+"
)
_BUDGET_UNIT_EXPRESSION_PATTERN = (
    rf"(?:{_BUDGET_COMPOUND_PATTERN}|{_BUDGET_TERM_PATTERN})"
)
_BUDGET_EXPRESSION_PATTERN = (
    rf"(?:{_BUDGET_COMPOUND_PATTERN}|"
    rf"{_NUMBER_PATTERN}\s*{_BUDGET_SUFFIX_PATTERN}?\b)"
)
_BUDGET_MULTIPLIERS = {
    "k": 1_000,
    "thousand": 1_000,
    "thousands": 1_000,
    "l": 100_000,
    "lakh": 100_000,
    "lakhs": 100_000,
    "lac": 100_000,
    "lacs": 100_000,
    "m": 1_000_000,
    "mn": 1_000_000,
    "million": 1_000_000,
    "millions": 1_000_000,
    "cr": 10_000_000,
    "crore": 10_000_000,
    "crores": 10_000_000,
    "b": 1_000_000_000,
    "bn": 1_000_000_000,
    "billion": 1_000_000_000,
    "billions": 1_000_000_000,
}


def parse_number(value: str) -> float:
    normalized = value.strip().lower().replace("-", " ")
    if re.fullmatch(r"\d[\d,]*(?:\.\d+)?", normalized):
        return float(normalized.replace(",", ""))

    current = 0
    for word in normalized.split():
        if word == "and":
            continue
        if word == "hundred":
            current = max(current, 1) * 100
        elif word in _NUMBER_WORD_VALUES:
            current += _NUMBER_WORD_VALUES[word]
        else:
            raise ValueError(f"Unsupported number word: {word}")
    return float(current)


def parse_budget_expression(expression: str) -> int:
    term_pattern = re.compile(
        rf"(?P<amount>{_NUMBER_PATTERN})\s*"
        rf"(?P<suffix>{_BUDGET_SUFFIX_PATTERN})?\b",
        re.I,
    )
    total = 0.0
    for term in term_pattern.finditer(expression):
        amount = parse_number(term.group("amount"))
        suffix = (term.group("suffix") or "").lower()
        total += amount * _BUDGET_MULTIPLIERS.get(suffix, 1)
    return int(total)


def extract_requirements(text: str, previous: dict) -> dict:
    requirements = dict(previous)
    previous_destination = requirements.get("destination")
    if isinstance(previous_destination, str):
        legacy_route = re.fullmatch(
            r"(?:go|travel|head|fly)\s+to\s+(.+)",
            previous_destination.strip(),
            re.I,
        )
        if legacy_route:
            requirements["destination"] = legacy_route.group(1).strip()
        elif re.fullmatch(
            r"(?:(?:a|an|the)\s+)?(?:south\s+)?korean\s+(?:trip|vacation|holiday)",
            previous_destination.strip(),
            re.I,
        ):
            requirements["destination"] = "South Korea"
    destination_patterns = (
        r"\b(?:go|travel|head|fly)\s+to\s+([A-Za-z][A-Za-z\s]{1,40}?)(?=\s+(?:for|with|and)\b|[,.]|$)",
        r"\bvisit\s+([A-Za-z][A-Za-z\s]{1,40}?)(?=\s+(?:for|with|and)\b|[,.]|$)",
        r"\b(?:to|in)\s+([A-Za-z][A-Za-z\s]{1,40}?)(?=\s+(?:for|with|and)\b|[,.]|$)",
    )
    destination = None
    for pattern in destination_patterns:
        destination_match = re.search(pattern, text, re.I)
        if destination_match:
            candidate_destination = destination_match.group(1).strip()
            if (
                len(candidate_destination) > 2
                and not re.fullmatch(r"(?:go|travel|head|fly|visit)", candidate_destination, re.I)
            ):
                destination = candidate_destination
                break
    if destination:
        requirements["destination"] = destination
    elif not requirements.get("destination"):
        candidate = re.sub(
            r"^(?:maybe|perhaps|probably|i think|i guess|how about|what about|"
            r"i(?:'d| would) like|i prefer|let'?s go with|we can go with|go with)\s+",
            "",
            text.strip(),
            flags=re.I,
        )
        candidate = re.sub(r"^(?:to|in)\s+", "", candidate, flags=re.I)
        candidate = re.sub(r"\s+(?:please|thanks|itself)$", "", candidate, flags=re.I)
        candidate = candidate.strip(" \t\r\n.,!?")
        words = candidate.split()
        if (
            1 <= len(words) <= 5
            and not re.search(r"\d", candidate)
            and not re.search(
                r"\b(?:day|days|night|nights|budget|trip|vacation|holiday|"
                r"itinerary|plan|need|want|destination|place|somewhere|anywhere|please)\b",
                candidate,
                re.I,
            )
        ):
            requirements["destination"] = candidate
    if (
        not requirements.get("destination")
        and re.search(r"\b(?:south\s+)?korean\s+(?:trip|vacation|holiday)\b", text, re.I)
    ):
        requirements["destination"] = "South Korea"
    day_match = re.search(
        rf"\b(?P<amount>{_NUMBER_PATTERN})[\s-]*(?P<unit>days?|nights?|weeks?|months?|years?)\b",
        text,
        re.I,
    )
    direct_days = None
    if day_match:
        duration = parse_number(day_match.group("amount"))
        unit = day_match.group("unit").lower()
        multiplier = (
            7 if unit.startswith("week")
            else 30 if unit.startswith("month")
            else 365 if unit.startswith("year")
            else 1
        )
        requirements["number_of_days"] = math.ceil(duration * multiplier)
    elif requirements.get("destination") and not requirements.get("number_of_days"):
        direct_days = re.fullmatch(
            rf"\s*(?P<amount>{_NUMBER_PATTERN})\s*(?:days?)?\s*",
            text,
            re.I,
        )
        if direct_days:
            requirements["number_of_days"] = math.ceil(parse_number(direct_days.group("amount")))

    amount_pattern = rf"(?P<expression>{_BUDGET_EXPRESSION_PATTERN})"
    currency_pattern = r"(?:₹|rs\.?|inr)\s*"
    budget_intro_pattern = (
        r"(?:(?:my\s+)?budget"
        r"(?:\s+(?:is|of|about|around|approximately|approx\.?|roughly)){0,2}\s+)"
    )
    budget_match = re.search(
        rf"(?:{budget_intro_pattern}|{currency_pattern})"
        rf"(?:{currency_pattern})?{amount_pattern}"
        r"(?=\s*(?:rupees?\b|only\b|for\b|inr\b|rs\.?|[,.;!?]|$))",
        text,
        re.I,
    )
    if not budget_match:
        budget_match = re.search(
            rf"(?P<expression>{_BUDGET_UNIT_EXPRESSION_PATTERN})",
            text,
            re.I,
        )
    if (
        not budget_match
        and not direct_days
        and requirements.get("destination")
        and requirements.get("number_of_days")
    ):
        budget_match = re.fullmatch(
            rf"\s*(?:{budget_intro_pattern})?"
            r"(?:(?:about|around|approximately|approx\.?|roughly)\s+)?"
            rf"(?:{currency_pattern})?{amount_pattern}"
            r"\s*(?:rupees?|₹|rs\.?|inr)?\s*",
            text,
            re.I,
        )
    if budget_match:
        try:
            requirements["budget"] = parse_budget_expression(
                budget_match.group("expression")
            )
        except ValueError:
            requirements.pop("budget", None)
            return requirements
        requirements["currency"] = "INR"
    return requirements


def missing_requirements(requirements: dict) -> list[str]:
    missing = []
    if not requirements.get("destination"):
        missing.append("destination")
    if not requirements.get("number_of_days") or requirements["number_of_days"] <= 0:
        missing.append("number_of_days")
    if not requirements.get("budget") or requirements["budget"] <= 0:
        missing.append("budget")
    return missing


def normalize_groq_itinerary(generated: Any, expected_days: int, expected_budget: int) -> dict:
    if not isinstance(generated, dict):
        raise ValueError("itinerary root must be an object")

    if isinstance(generated.get("itinerary"), dict):
        generated = {**generated, **generated["itinerary"]}

    feasibility_status = generated.get("feasibility_status")
    if feasibility_status not in {"feasible", "infeasible"}:
        raise ValueError("feasibility_status must be feasible or infeasible")

    def positive_number(value: Any) -> int | float | None:
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
            return value
        return None

    def positive_integer(value: Any) -> int | None:
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
        return None

    if feasibility_status == "infeasible":
        feasibility_reason = generated.get("feasibility_reason")
        if feasibility_reason not in {"budget", "duration", "budget_and_duration", "other"}:
            raise ValueError("infeasible response must include a valid feasibility_reason")
        recommended_budget = positive_number(generated.get("recommended_budget"))
        if (
            recommended_budget is not None
            and recommended_budget > expected_budget * MAX_RECOMMENDED_BUDGET_MULTIPLIER
        ):
            logger.warning("Ignored an unsupported Groq budget recommendation above the allowed range")
            recommended_budget = None
        return {
            "feasibility_status": "infeasible",
            "feasibility_reason": feasibility_reason,
            "recommended_budget": recommended_budget,
            "recommended_days": positive_integer(generated.get("recommended_days")),
            "days": [],
        }

    estimated_cost = positive_number(generated.get("estimated_cost"))
    if estimated_cost is None:
        raise ValueError("feasible response must include a positive estimated_cost")
    if estimated_cost > expected_budget:
        recommended_budget = (
            estimated_cost
            if estimated_cost <= expected_budget * MAX_RECOMMENDED_BUDGET_MULTIPLIER
            else None
        )
        return {
            "feasibility_status": "infeasible",
            "feasibility_reason": "budget",
            "recommended_budget": recommended_budget,
            "recommended_days": None,
            "days": [],
        }

    days = generated.get("days")
    if days is None:
        days = generated.get("daily_itinerary", generated.get("schedule"))
    if not isinstance(days, list) or len(days) != expected_days:
        raise ValueError("day count did not match requirements")

    def normalize_places(value: Any) -> list[dict]:
        if value is None:
            return []
        if isinstance(value, (str, dict)):
            value = [value]
        if not isinstance(value, list):
            raise ValueError("place list has an invalid type")
        if any(not isinstance(place, (str, dict)) for place in value):
            raise ValueError("place entry has an invalid type")
        return [{"name": place} if isinstance(place, str) else place for place in value]

    normalized_days = []
    for index, day in enumerate(days, start=1):
        if isinstance(day, str):
            day = {"activities": [day]}
        if not isinstance(day, dict):
            raise ValueError("day entry has an invalid type")
        activities = day.get(
            "activities",
            day.get("attractions", day.get("places", day.get("activity", []))),
        )
        restaurants = day.get("restaurants", day.get("dining", []))
        normalized_days.append({
            **day,
            "day": index,
            "title": day.get("title") or day.get("name") or f"Day {index}",
            "activities": normalize_places(activities),
            "restaurants": normalize_places(restaurants),
        })

    generated["days"] = normalized_days
    return generated


def groq_error_http_exception(error: OpenAIError) -> HTTPException:
    status_code = getattr(error, "status_code", None)
    if status_code in {401, 403}:
        detail = "Groq rejected the API credentials or account access. Check GROQ_API_KEY."
    elif status_code == 404:
        detail = f"Groq could not find model {GROQ_MODEL}. Check GROQ_MODEL availability."
    elif status_code == 429:
        detail = (
            "Groq's rate limit or usage quota has been reached. Your trip details are saved; "
            "retry after the limit resets or check your Groq account limits."
        )
    elif status_code and status_code >= 500:
        detail = "Groq is temporarily unavailable. Please retry shortly."
    elif status_code:
        detail = f"Groq rejected the request (HTTP {status_code}). Check model and request settings."
    else:
        detail = "Groq could not be reached. Check network access and provider availability."

    return HTTPException(
        status_code=429 if status_code == 429 else 502 if status_code else 503,
        detail=detail,
    )


def generate_with_groq(
    requirements: dict,
    conversation_history: list[dict],
    daily_budget: float | None = None,
) -> dict:
    if not GROQ_API_KEY:
        raise HTTPException(
            status_code=503,
            detail="Groq is not configured. Set GROQ_API_KEY in the backend environment.",
        )

    expected_days = requirements["number_of_days"]
    expected_budget = requirements["budget"]
    daily_budget = daily_budget or expected_budget / expected_days
    prompt = (
        "Assess feasibility before planning. Do not silently change, round, reinterpret, "
        "or exceed the user's requested trip duration or total budget. Treat the budget "
        "and currency in Requirements as authoritative and repeat them exactly in the "
        "budget and currency fields. Assume one traveler unless the user states otherwise. "
        "Plan a practical, value-conscious trip by default; do not assume luxury. "
        "Estimate realistic destination "
        "costs for lodging, meals, local transport, activities, and intercity transport; "
        "do not invent an international departure city or include international airfare "
        "unless the conversation provides an origin or explicitly asks for flights. "
        "Calculate the total budget per day (budget divided by number of days) before "
        "judging affordability. Do not mark a trip infeasible merely because it is long "
        "or unusual; judge the actual requested daily allowance and build a standard trip "
        "within it. For calibration, INR 1,000,000 for one traveler spending 60 days in "
        "Bali without international airfare is INR 16,667 per day and should be treated "
        "as feasible for a standard/value-conscious trip, not rejected with a multi-million "
        "rupee recommendation. Consider whether the requested number of days allows a "
        "sensible trip, including travel time. Mark the trip infeasible only when a "
        "reasonable trip cannot fit the "
        "requested days and budget; do not generate a pretend itinerary or claim it fits. "
        "If feasible, estimated_cost must be a positive numeric estimate in the requested "
        "currency and must not exceed the requested budget. If infeasible, set "
        "feasibility_reason to exactly one of budget, duration, budget_and_duration, or "
        "other. When possible, provide a realistic recommended_budget or recommended_days. "
        "A recommended budget must be grounded in the traveler count and trip length, "
        "must not exceed 1.5 times the user's budget, and must not assume luxury or "
        "international flights not requested. If more would be needed, recommend a shorter "
        "duration instead of an extreme budget. "
        "Do not provide chain-of-thought, internal deliberation, scratchpad, or free-form "
        "reasoning. The server will write the user-facing explanation from the reason code. "
        "Prices are estimates, never guaranteed or confirmed bookings. "
        "Return exactly one JSON object with keys feasibility_status (feasible or "
        "infeasible), feasibility_reason (one of the allowed codes or null), "
        "recommended_budget (number or null), "
        "recommended_days (integer or null), title, destination, number_of_days, budget, "
        "currency, estimated_cost, budget_status, travellers, days, and tips. For an "
        "infeasible result, days must be an empty array. For a feasible result, days must "
        f"contain exactly {expected_days} objects, one per trip day. Each day needs day "
        "(integer), title (string), activities and restaurants (arrays of objects); each "
        "place needs a name, and activities should include duration and type. "
        "Use empty arrays instead of omitting arrays. Return JSON only, no markdown. "
        f"Requirements: {json.dumps(requirements)}. The exact requested budget is "
        f"{expected_budget} {requirements.get('currency', 'INR')}. The calculated average "
        f"daily allowance is {daily_budget:.2f} {requirements.get('currency', 'INR')}."
    )
    chat_messages = [
        {
            "role": "system",
            "content": (
                "You are TripDNA, a careful travel feasibility assessor and itinerary "
                "planner. Never present an itinerary as affordable if its realistic total "
                "estimate exceeds the user's stated budget. Follow the latest explicit "
                "requirements in the conversation. Never reveal private reasoning or "
                "write a chain of thought; output only the requested structured result."
            ),
        }
    ]
    chat_messages.extend(
        {
            "role": item["role"],
            "content": sanitize_assistant_content(item["role"], item["content"]),
        }
        for item in conversation_history
        if item.get("role") in {"user", "assistant"} and isinstance(item.get("content"), str)
    )
    chat_messages.append({"role": "user", "content": prompt})

    generated = None
    for attempt in range(2):
        try:
            client = OpenAI(
                base_url=GROQ_BASE_URL,
                api_key=GROQ_API_KEY,
                timeout=60,
                max_retries=1,
            )
            with client.chat.completions.create(
                model=GROQ_MODEL,
                messages=chat_messages,
                temperature=0.5,
                response_format={"type": "json_object"},
                stream=True,
            ) as stream:
                chunks = []
                for chunk in stream:
                    if not chunk.choices:
                        continue
                    token = chunk.choices[0].delta.content
                    if isinstance(token, str):
                        chunks.append(token)
            raw_generated = json.loads("".join(chunks))
        except OpenAIError as error:
            status_code = getattr(error, "status_code", None)
            logger.error(
                "Groq request failed with status %s (%s)",
                status_code or "unavailable",
                type(error).__name__,
            )
            raise groq_error_http_exception(error) from error
        except json.JSONDecodeError as error:
            logger.exception("Groq returned invalid itinerary JSON")
            raise HTTPException(
                status_code=502,
                detail="Groq returned invalid itinerary JSON. Please retry.",
            ) from error

        try:
            generated = normalize_groq_itinerary(raw_generated, expected_days, expected_budget)
            break
        except ValueError as error:
            logger.warning(
                "Groq itinerary structure invalid on attempt %s of 2: %s",
                attempt + 1,
                error,
            )
            if attempt == 0:
                chat_messages.append({
                    "role": "user",
                    "content": (
                        "Correct the response to follow the required JSON schema. Include "
                        "feasibility_status and a valid feasibility_reason code. If infeasible, "
                        "return an empty days array and no free-form reasoning. If feasible, "
                        "include a positive estimated_cost "
                        f"no greater than {expected_budget} and exactly {expected_days} day "
                        "objects. Return JSON only."
                    ),
                })

    if generated is None:
        raise HTTPException(
            status_code=502,
            detail=(
                f"Groq returned an invalid itinerary structure for a "
                f"{expected_days}-day trip after retry. Try again or choose another Groq model."
            ),
        )

    if generated["feasibility_status"] == "infeasible":
        return generated

    generated["destination"] = requirements["destination"]
    generated["number_of_days"] = requirements["number_of_days"]
    generated["budget"] = requirements["budget"]
    generated["currency"] = requirements.get("currency", "INR")
    generated.setdefault("title", f"{requirements['destination']} trip")
    generated.setdefault("estimated_cost", requirements["budget"])
    generated["budget_status"] = (
        f"Estimated total ₹{generated['estimated_cost']:,.0f} is within your requested "
        f"budget of ₹{requirements['budget']:,.0f}; prices are estimates."
    )
    generated.setdefault("travellers", 1)
    generated.setdefault("tips", [])
    generated["ai_note"] = (
        f"Generated by Groq model {GROQ_MODEL}; prices and availability are estimates."
    )

    for day in generated["days"]:
        for place in day.get("activities", []):
            place.setdefault(
                "map_url",
                "https://www.google.com/maps/search/?api=1&query="
                + urllib.parse.quote_plus(f"{place.get('name', '')} {requirements['destination']}"),
            )
        for restaurant in day.get("restaurants", []):
            restaurant.setdefault(
                "map_url",
                "https://www.google.com/maps/search/?api=1&query="
                + urllib.parse.quote_plus(f"{restaurant.get('name', '')} {requirements['destination']}"),
            )
    return generated


def generate_itinerary(
    requirements: dict,
    conversation_history: list[dict],
    daily_budget: float | None = None,
) -> dict:
    return generate_with_groq(requirements, conversation_history, daily_budget)


class TripWorkflowState(TypedDict, total=False):
    session_id: ObjectId
    user_id: ObjectId
    user_message: str
    previous_requirements: dict
    requirements: dict
    conversation_history: list[dict]
    missing_fields: list[str]
    daily_budget: float
    planner_result: dict
    status: str
    answer: str
    itinerary: dict | None


def update_trip_state(state: TripWorkflowState) -> dict:
    requirements = extract_requirements(
        state["user_message"],
        state.get("previous_requirements", {}),
    )
    sessions.update_one(
        {"_id": state["session_id"], "user_id": state["user_id"]},
        {"$set": {"requirements": requirements, "updated_at": now()}},
    )
    return {
        "requirements": requirements,
        "missing_fields": missing_requirements(requirements),
    }


def route_trip_state(state: TripWorkflowState) -> str:
    return "ask_missing" if state["missing_fields"] else "calculate_daily_budget"


def ask_for_missing_trip_details(state: TripWorkflowState) -> dict:
    requirements = state["requirements"]
    prompts = {
        "destination": "Which destination would you like to visit?",
        "number_of_days": (
            f"How many days will you spend in {requirements.get('destination', 'your destination')}?"
        ),
        "budget": "What is your total trip budget?",
    }
    return {
        "status": "awaiting_input",
        "answer": prompts[state["missing_fields"][0]],
        "itinerary": None,
    }


def calculate_daily_budget(state: TripWorkflowState) -> dict:
    requirements = state["requirements"]
    return {
        "daily_budget": (
            requirements["budget"] / requirements["number_of_days"]
        )
    }


def generate_trip_plan(state: TripWorkflowState) -> dict:
    return {
        "planner_result": generate_itinerary(
            state["requirements"],
            state.get("conversation_history", []),
            state["daily_budget"],
        )
    }


def format_trip_plan_response(state: TripWorkflowState) -> dict:
    result = state["planner_result"]
    requirements = state["requirements"]
    if result["feasibility_status"] == "infeasible":
        feasibility_messages = {
            "budget": "That budget may not cover realistic costs for this trip.",
            "duration": "That duration may not allow a practical trip to this destination.",
            "budget_and_duration": (
                "The requested budget and duration may not support a practical itinerary."
            ),
            "other": "I couldn't confirm a reliable itinerary within those constraints.",
        }
        recommendations = []
        if result.get("recommended_budget"):
            recommendations.append(f"a budget around ₹{result['recommended_budget']:,.0f}")
        if result.get("recommended_days"):
            recommendations.append(f"{result['recommended_days']} days")
        answer = (
            f"I have your trip as {requirements['destination']} for "
            f"{requirements['number_of_days']} days with a total budget of "
            f"₹{requirements['budget']:,.0f}. "
            f"{feasibility_messages[result['feasibility_reason']]} "
        )
        if recommendations:
            answer += f"A more realistic option may be {' or '.join(recommendations)}. "
        answer += "Would you like to adjust your budget or trip duration?"
        return {
            "status": "needs_adjustment",
            "answer": answer,
            "itinerary": None,
        }

    answer = (
        f"I've drafted a {requirements['number_of_days']}-day plan for "
        f"{requirements['destination']} within your ₹{requirements['budget']:,.0f} budget, "
        f"with an estimated total of ₹{result['estimated_cost']:,.0f}. "
        "I've opened it beside our chat. What would you like to adjust?"
    )
    return {
        "status": "itinerary_ready",
        "answer": answer,
        "itinerary": result,
    }


def build_trip_workflow():
    workflow = StateGraph(TripWorkflowState)
    workflow.add_node("update_trip_state", update_trip_state)
    workflow.add_node("ask_missing", ask_for_missing_trip_details)
    workflow.add_node("calculate_daily_budget", calculate_daily_budget)
    workflow.add_node("generate_plan", generate_trip_plan)
    workflow.add_node("format_response", format_trip_plan_response)
    workflow.add_edge(START, "update_trip_state")
    workflow.add_conditional_edges(
        "update_trip_state",
        route_trip_state,
        {
            "ask_missing": "ask_missing",
            "calculate_daily_budget": "calculate_daily_budget",
        },
    )
    workflow.add_edge("ask_missing", END)
    workflow.add_edge("calculate_daily_budget", "generate_plan")
    workflow.add_edge("generate_plan", "format_response")
    workflow.add_edge("format_response", END)
    return workflow.compile()


trip_workflow = build_trip_workflow()


@app.post("/api/v1/chat/sessions/{session_id}/messages")
def send_message(session_id: str, request: ChatRequest, user_id: ObjectId = Depends(current_user)):
    session_id_value = object_id(session_id)
    row = sessions.find_one({"_id": session_id_value, "user_id": user_id})
    if not row:
        raise HTTPException(status_code=404, detail="Chat session not found")

    timestamp = now()
    latest_message = messages.find_one(
        {"session_id": session_id_value},
        sort=[("created_at", -1)],
    )
    if not (
        latest_message
        and latest_message.get("role") == "user"
        and latest_message.get("content") == request.message
    ):
        messages.insert_one({
            "session_id": session_id_value,
            "role": "user",
            "content": request.message,
            "created_at": timestamp,
        })
    recent_messages = list(
        messages.find(
            {"session_id": session_id_value},
            {"role": 1, "content": 1, "_id": 0},
        )
        .sort("created_at", -1)
        .limit(20)
    )
    workflow_result = trip_workflow.invoke({
        "session_id": session_id_value,
        "user_id": user_id,
        "user_message": request.message,
        "previous_requirements": row.get("requirements", {}),
        "conversation_history": list(reversed(recent_messages)),
    })
    requirements = workflow_result["requirements"]
    missing = workflow_result["missing_fields"]
    status = workflow_result["status"]
    answer = workflow_result["answer"]
    itinerary_result = workflow_result["itinerary"]

    if status == "needs_adjustment":
        sessions.update_one(
            {"_id": session_id_value, "user_id": user_id},
            {"$set": {
                "active_itinerary_id": None,
                "title": f"{requirements['destination']} · {requirements['number_of_days']} days",
                "updated_at": now(),
            }},
        )
    elif status == "itinerary_ready":
        insert_result = itineraries.insert_one({
            "user_id": user_id,
            "session_id": session_id_value,
            "title": itinerary_result["title"],
            "destination": requirements["destination"],
            "number_of_days": requirements["number_of_days"],
            "budget": requirements["budget"],
            "data": itinerary_result,
            "created_at": timestamp,
            "updated_at": timestamp,
        })
        itinerary_result["id"] = str(insert_result.inserted_id)
        sessions.update_one(
            {"_id": session_id_value, "user_id": user_id},
            {"$set": {
                "title": f"{requirements['destination']} · {requirements['number_of_days']} days",
                "active_itinerary_id": insert_result.inserted_id,
                "updated_at": now(),
            }},
        )

    messages.insert_one({
        "session_id": session_id_value,
        "role": "assistant",
        "content": answer,
        "created_at": now(),
    })
    return {
        "session_id": str(session_id_value),
        "status": status,
        "missing_fields": missing,
        "message": answer,
        "requirements": requirements,
        "itinerary": itinerary_result,
    }


@app.get("/api/v1/itineraries")
def list_itineraries(user_id: ObjectId = Depends(current_user)):
    rows = itineraries.find({"user_id": user_id}).sort("created_at", -1)
    return [{
        "id": str(row["_id"]),
        "title": row["title"],
        "destination": row.get("destination"),
        "number_of_days": row.get("number_of_days"),
        "budget": row.get("budget"),
        "created_at": row["created_at"].isoformat(),
    } for row in rows]


@app.get("/api/v1/itineraries/{itinerary_id}")
def get_itinerary(itinerary_id: str, user_id: ObjectId = Depends(current_user)):
    itinerary_id_value = object_id(itinerary_id)
    row = itineraries.find_one({"_id": itinerary_id_value, "user_id": user_id})
    if not row:
        raise HTTPException(status_code=404, detail="Itinerary not found")
    data = dict(row["data"])
    data["id"] = str(row["_id"])
    return data


@app.delete("/api/v1/itineraries/{itinerary_id}")
def delete_itinerary(itinerary_id: str, user_id: ObjectId = Depends(current_user)):
    itinerary_id_value = object_id(itinerary_id)
    result = itineraries.delete_one({"_id": itinerary_id_value, "user_id": user_id})
    if result.deleted_count == 0:
        raise HTTPException(status_code=404, detail="Itinerary not found")
    return {"deleted": True}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
