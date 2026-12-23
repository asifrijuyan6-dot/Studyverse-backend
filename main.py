"""STUDYVERSE 9 v2.0 — Complete Single-File Secure FastAPI Backend
Combines Pydantic v2 schemas and Gemini AI endpoints into one file.

Features & Security:
- Reads GEMINI_API_KEY exclusively from environment variables.
- Never logs or exposes API keys in responses.
- File type allowlist (JPG, JPEG, PNG, PDF) and upload size limits.
- Per-IP rate limiting via slowapi.
- Structured JSON outputs validated by Pydantic v2.
"""
import json
import logging
import os
from typing import Dict, List, Literal, Optional, Tuple

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from google import genai
from google.genai import types
from google.genai.errors import APIError
from pydantic import BaseModel, Field, ValidationError, field_validator
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

# Load environment variables from .env (for local development)
load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("studyverse9.backend")

# ==================== CONFIGURATION ====================
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
MAX_UPLOAD_MB = max(1, min(25, int(os.getenv("MAX_UPLOAD_MB", "10"))))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
RATE_LIMIT_EXAM = os.getenv("RATE_LIMIT_EXAM", "15/minute")
RATE_LIMIT_GRADE = os.getenv("RATE_LIMIT_GRADE", "10/minute")

ALLOWED_ORIGINS_RAW = os.getenv(
    "ALLOWED_ORIGINS",
    "https://localhost,http://localhost,capacitor://localhost,http://127.0.0.1:8000,http://localhost:8000",
)
ALLOWED_ORIGINS = [o.strip() for o in ALLOWED_ORIGINS_RAW.split(",") if o.strip()]

ALLOWED_MIME_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "application/pdf",
}
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".pdf"}

MARKS_BLUEPRINT: Dict[int, Tuple[int, int, int, str]] = {
    # total_marks: (mcq_1m, short_2m, desc_4m, duration)
    15: (5, 3, 1, "30 মিনিট / 30 min"),
    25: (5, 4, 3, "45 মিনিট / 45 min"),
    40: (8, 6, 5, "1 ঘণ্টা 15 মিনিট / 1 hr 15 min"),
    50: (10, 8, 6, "1 ঘণ্টা 30 মিনিট / 1 hr 30 min"),
}


# ==================== PYDANTIC SCHEMAS ====================
class ExamGenerationRequest(BaseModel):
    subject: str = Field(..., min_length=1, max_length=100)
    chapters: List[str] = Field(..., min_length=1, max_length=25)
    total_marks: Literal[15, 25, 40, 50] = 25
    difficulty: Literal["Easy", "Medium", "Hard"] = "Medium"
    language: Literal["Bengali", "English"] = "Bengali"
    previous_questions: List[str] = Field(default_factory=list, max_length=120)

    @field_validator("chapters")
    @classmethod
    def validate_chapters(cls, v: List[str]) -> List[str]:
        cleaned = [c.strip() for c in v if c and c.strip()]
        if not cleaned:
            raise ValueError("At least one non-empty chapter must be selected.")
        return cleaned


class ExamQuestion(BaseModel):
    id: str = Field(..., description="Unique question identifier such as Q1, Q2, etc.")
    section: Literal["MCQ", "Short", "Descriptive"]
    chapter: str = Field(..., description="Exact chapter name from the selected chapters.")
    marks: int = Field(..., ge=1, le=10)
    question: str = Field(..., min_length=3)
    options: Optional[List[str]] = Field(
        default=None,
        description="Exactly 4 options for MCQ questions; null for Short and Descriptive.",
    )
    answer: str = Field(..., min_length=1, description="Model correct answer.")
    explanation: str = Field(..., min_length=1, description="Brief marking rubric / explanation.")


class GeneratedExamResponse(BaseModel):
    exam_title: str
    subject: str
    chapters: List[str]
    difficulty: Literal["Easy", "Medium", "Hard"]
    language: Literal["Bengali", "English"]
    total_marks: int
    duration: str
    questions: List[ExamQuestion]


class GradedQuestionResult(BaseModel):
    question_id: str
    question_text: str
    max_marks: float = Field(..., ge=0)
    awarded_marks: float = Field(..., ge=0)
    status: Literal["Correct", "Partially Correct", "Incorrect", "Unanswered", "Manual Review Needed"]
    extracted_student_answer: str = Field(
        ...,
        description="Literal text transcribed from the answer sheet, or 'UNREADABLE' / 'NOT ATTEMPTED'.",
    )
    correct_answer: str
    explanation: str
    manual_review_reason: Optional[str] = None


class AnswerSheetGradeResponse(BaseModel):
    exam_title: str
    subject: str
    total_marks: float = Field(..., ge=0)
    obtained_marks: float = Field(..., ge=0)
    percentage: float = Field(..., ge=0, le=100)
    unanswered_question_ids: List[str]
    manual_review_question_ids: List[str]
    question_results: List[GradedQuestionResult]
    overall_feedback: str
    improvement_suggestions: List[str]


# ==================== FASTAPI APP SETUP ====================
limiter = Limiter(key_func=get_remote_address)
app = FastAPI(
    title="STUDYVERSE 9 AI Backend",
    version="2.0.0",
    description="Secure Gemini-powered Exam Generator and Answer Sheet Grader for WBBSE Class 9.",
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS if ALLOWED_ORIGINS != ["*"] else ["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Accept"],
)


def get_gemini_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Server is not configured with a valid GEMINI_API_KEY environment variable.",
        )
    return genai.Client(api_key=api_key)


# ==================== ENDPOINTS ====================
@app.get("/api/health")
async def health_check():
    """Health check endpoint (never exposes API key values)."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    key_configured = bool(api_key and api_key != "your_gemini_api_key_here")
    return {
        "status": "ok",
        "service": "STUDYVERSE 9 AI Backend",
        "version": "2.0.0",
        "model": GEMINI_MODEL,
        "gemini_configured": key_configured,
        "max_upload_mb": MAX_UPLOAD_MB,
    }


@app.post("/api/generate-exam", response_model=GeneratedExamResponse)
@limiter.limit(RATE_LIMIT_EXAM)
async def generate_exam(request: Request, payload: ExamGenerationRequest):
    """Generate a WBBSE Class 9 exam paper strictly from selected chapters using Gemini."""
    client = get_gemini_client()
    mcq_count, short_count, desc_count, duration = MARKS_BLUEPRINT[payload.total_marks]

    avoid_block = ""
    if payload.previous_questions:
        recent = payload.previous_questions[-40:]
        avoid_block = (
            "\nAVOID DUPLICATING OR REPHRASING THESE PREVIOUSLY ASKED QUESTIONS:\n"
            + "\n".join(f"- {q}" for q in recent)
        )

    lang_instruction = (
        "Write ALL questions, options, answers, explanations, and title in clear, standard Bengali (বাংলা) appropriate for WBBSE Class 9 Bengali-medium students."
        if payload.language == "Bengali"
        else "Write ALL questions, options, answers, explanations, and title in clear, standard English appropriate for WBBSE Class 9 students."
    )

    prompt = f"""You are an expert WBBSE (West Bengal Board of Secondary Education) Class 9 examiner.
Generate a high-quality examination question paper and separate answer key strictly following these rules:

Subject: {payload.subject}
Selected Chapters (ONLY generate questions from these chapters):
{json.dumps(payload.chapters, ensure_ascii=False)}

Total Marks: {payload.total_marks}
Difficulty: {payload.difficulty}
Language: {payload.language}
Duration: {duration}

EXACT QUESTION DISTRIBUTION (MUST SUM TO EXACTLY {payload.total_marks} MARKS):
1. MCQ section: exactly {mcq_count} questions, each worth 1 mark (total {mcq_count} marks). Each MCQ MUST have exactly 4 distinct options.
2. Short section: exactly {short_count} questions, each worth 2 marks (total {short_count * 2} marks). Set options to null.
3. Descriptive section: exactly {desc_count} questions, each worth 4 marks (total {desc_count * 4} marks). Set options to null.

STRICT RULES:
- {lang_instruction}
- Every single question MUST belong strictly to one of the Selected Chapters listed above. Do NOT include questions from unselected chapters.
- Every question must be unique with zero duplicates.
- Provide accurate, WBBSE-aligned model answers and concise marking rubric explanations.
- Use sequential IDs: Q1, Q2, Q3, ...
{avoid_block}
"""

    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.7,
                response_mime_type="application/json",
                response_json_schema=GeneratedExamResponse.model_json_schema(),
            ),
        )
        raw_text = response.text
        if not raw_text:
            raise HTTPException(status_code=502, detail="Gemini returned an empty response.")

        parsed = GeneratedExamResponse.model_validate_json(raw_text)

        # Deduplicate defensively and verify total marks
        seen_q = set()
        unique_questions = []
        for q in parsed.questions:
            norm = q.question.strip().lower()
            if norm not in seen_q:
                seen_q.add(norm)
                unique_questions.append(q)
        parsed.questions = unique_questions
        parsed.total_marks = sum(q.marks for q in parsed.questions)
        parsed.subject = payload.subject
        parsed.chapters = payload.chapters
        parsed.difficulty = payload.difficulty
        parsed.language = payload.language

        return parsed

    except APIError as exc:
        logger.warning("Gemini APIError during exam generation: code=%s", getattr(exc, "code", "unknown"))
        code = getattr(exc, "code", 502) or 502
        if code == 429:
            raise HTTPException(
                status_code=429,
                detail="Gemini API rate limit reached. Please wait a moment and try again.",
            )
        raise HTTPException(
            status_code=502,
            detail="AI service failed to generate the exam paper. Please try again.",
        )
    except (ValidationError, json.JSONDecodeError) as exc:
        logger.warning("Structured output validation failed: %s", type(exc).__name__)
        raise HTTPException(
            status_code=502,
            detail="AI generated an invalid question paper format. Please retry.",
        )
    except HTTPException:
        raise
    except Exception:
        logger.exception("Unexpected error in /api/generate-exam")
        raise HTTPException(status_code=500, detail="Internal server error during exam generation.")


@app.post("/api/grade-answer-sheet", response_model=AnswerSheetGradeResponse)
@limiter.limit(RATE_LIMIT_GRADE)
async def grade_answer_sheet(
    request: Request,
    file: UploadFile = File(...),
    exam_json: str = Form(...),
):
    """Evaluate a student's uploaded answer sheet (JPG/JPEG/PNG/PDF) against the generated exam."""
    client = get_gemini_client()

    # 1. Validate file extension & MIME type
    filename = (file.filename or "").lower()
    ext = os.path.splitext(filename)[1]
    content_type = (file.content_type or "").lower()

    if ext not in ALLOWED_EXTENSIONS and content_type not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file format. Please upload JPG, JPEG, PNG, or PDF.",
        )

    if content_type not in ALLOWED_MIME_TYPES:
        ext_to_mime = {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".pdf": "application/pdf",
        }
        content_type = ext_to_mime.get(ext, "application/octet-stream")
    if content_type == "image/jpg":
        content_type = "image/jpeg"

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(file_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds the {MAX_UPLOAD_MB} MB upload limit.",
        )

    # 2. Validate original exam JSON
    try:
        exam = GeneratedExamResponse.model_validate_json(exam_json)
    except (ValidationError, json.JSONDecodeError):
        raise HTTPException(status_code=400, detail="Invalid original exam paper data provided.")

    rubric_payload = {
        "exam_title": exam.exam_title,
        "subject": exam.subject,
        "language": exam.language,
        "total_marks": exam.total_marks,
        "questions": [q.model_dump() for q in exam.questions],
    }

    prompt = f"""You are a fair, strict, and encouraging WBBSE Class 9 teacher grading a student's uploaded answer sheet.

ORIGINAL QUESTION PAPER & MODEL ANSWER KEY:
{json.dumps(rubric_payload, ensure_ascii=False)}

GRADING INSTRUCTIONS (FOLLOW STRICTLY):
1. Carefully read the attached student answer sheet (image or PDF) and transcribe each readable answer verbatim into `extracted_student_answer`.
2. Match each student answer to the corresponding question ID from the original question paper. Evaluate EVERY question in the original paper.
3. CRITICAL ANTI-GUESSING RULE:
   - If handwriting is illegible, smudged, cropped, blurry, or ambiguous, DO NOT GUESS what the student wrote and DO NOT award guessed marks.
   - Set `status` to "Manual Review Needed", set `awarded_marks` to 0, set `extracted_student_answer` to "UNREADABLE", explain why in `manual_review_reason`, and include the question_id in `manual_review_question_ids`.
4. If a question was not attempted on the sheet:
   - Set `status` to "Unanswered", `awarded_marks` to 0, `extracted_student_answer` to "NOT ATTEMPTED", and include the question_id in `unanswered_question_ids`.
5. For clearly readable answers:
   - Grade fairly according to WBBSE step-marking standards (allow partial marks like 0.5, 1, 1.5, 2, 3 for Short and Descriptive questions).
   - Never award more than `max_marks` for any question.
6. Provide the correct answer, a clear explanation of why marks were awarded or deducted, overall constructive feedback, and 3-5 personalized improvement suggestions in {exam.language}.
"""

    try:
        file_part = types.Part.from_bytes(data=file_bytes, mime_type=content_type)
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[file_part, prompt],
            config=types.GenerateContentConfig(
                temperature=0.2,
                response_mime_type="application/json",
                response_json_schema=AnswerSheetGradeResponse.model_json_schema(),
            ),
        )
        raw_text = response.text
        if not raw_text:
            raise HTTPException(status_code=502, detail="Gemini returned an empty grading response.")

        graded = AnswerSheetGradeResponse.model_validate_json(raw_text)

        # Deterministic server-side arithmetic verification
        q_max_map = {q.id: float(q.marks) for q in exam.questions}
        unanswered_ids = []
        manual_review_ids = []
        obtained_total = 0.0

        for item in graded.question_results:
            expected_max = q_max_map.get(item.question_id, item.max_marks)
            item.max_marks = expected_max
            if item.status == "Manual Review Needed":
                item.awarded_marks = 0.0
                manual_review_ids.append(item.question_id)
            elif item.status == "Unanswered":
                item.awarded_marks = 0.0
                unanswered_ids.append(item.question_id)
            else:
                item.awarded_marks = max(0.0, min(expected_max, float(item.awarded_marks)))
                obtained_total += item.awarded_marks

        total_possible = float(sum(q.marks for q in exam.questions))
        graded.total_marks = total_possible
        graded.obtained_marks = round(obtained_total, 2)
        graded.percentage = round((obtained_total / total_possible) * 100, 2) if total_possible > 0 else 0.0
        graded.unanswered_question_ids = unanswered_ids
        graded.manual_review_question_ids = manual_review_ids
        graded.exam_title = exam.exam_title
        graded.subject = exam.subject

        return graded

    except APIError as exc:
        logger.warning("Gemini APIError during grading: code=%s", getattr(exc, "code", "unknown"))
        code = getattr(exc, "code", 502) or 502
        if code == 429:
            raise HTTPException(
                status_code=429,
                detail="Gemini API rate limit reached. Please wait and try again.",
            )
        raise HTTPException(
            status_code=502,
            detail="AI grading service failed to process the answer sheet.",
        )
    except (ValidationError, json.JSONDecodeError) as exc:
        logger.warning("Grading output validation failed: %s", type(exc).__name__)
        raise HTTPException(
            status_code=502,
            detail="AI returned an invalid grading structure. Please retry.",
        )
    except HTTPException:
        raise
    except Exception:
        logger.exception("Unexpected error in /api/grade-answer-sheet")
        raise HTTPException(status_code=500, detail="Internal server error during answer sheet grading.")


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled exception on %s", request.url.path)
    return JSONResponse(status_code=500, content={"detail": "An unexpected server error occurred."})


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)
