"""
NOPREPP — Module E: User Skill Calibration

3-question conversational calibration flow.
Measures: code literacy, AI interaction skill, project experience.
Composite scoring with majority rule, ties default down.
"""


CALIBRATION_QUESTIONS = [
    {
        "id": 1,
        "dimension": "code_literacy",
        "question": "Here's a small snippet of code. Does it look familiar?",
        "code_snippet": 'for item in shopping_list:\n    print(item)',
        "options": [
            {"label": "No idea what this is", "value": "beginner"},
            {"label": "I get the general idea", "value": "intermediate"},
            {"label": "I could write this", "value": "advanced"},
        ],
    },
    {
        "id": 2,
        "dimension": "ai_interaction",
        "question": "When you use AI tools like ChatGPT or Claude, how do you usually talk to them?",
        "code_snippet": None,
        "options": [
            {"label": "I just type what I want and see what happens", "value": "beginner"},
            {"label": "I've picked up some tricks for getting better answers", "value": "intermediate"},
            {"label": "I write detailed instructions with examples and formatting", "value": "advanced"},
        ],
    },
    {
        "id": 3,
        "dimension": "project_experience",
        "question": "Have you ever built an app, website, or automated tool — even with AI help?",
        "code_snippet": None,
        "options": [
            {"label": "Never", "value": "beginner"},
            {"label": "I've tried but didn't finish or needed lots of help", "value": "intermediate"},
            {"label": "Yes, I've shipped something that works", "value": "advanced"},
        ],
    },
]

SKILL_ORDER = ["beginner", "intermediate", "advanced"]


def get_calibration_questions() -> list[dict]:
    """Return the 3 calibration questions."""
    return CALIBRATION_QUESTIONS


def compute_skill_level(answers: list[dict]) -> dict:
    """
    Compute composite skill level from calibration answers.

    Args:
        answers: list of {"question_id": int, "answer": "beginner"|"intermediate"|"advanced"}

    Returns:
        dict with composite skill_level and per-dimension breakdown.

    Scoring: majority of 3 dimensions determines level.
    Ties default down (e.g., 1 beginner + 1 intermediate + 1 advanced = intermediate).
    """
    dimensions = {}
    for ans in answers:
        q_id = ans.get("question_id")
        value = ans.get("answer", "beginner")

        # Map question_id to dimension
        question = next((q for q in CALIBRATION_QUESTIONS if q["id"] == q_id), None)
        if question:
            dimensions[question["dimension"]] = value

    # Fill missing dimensions with beginner
    for q in CALIBRATION_QUESTIONS:
        if q["dimension"] not in dimensions:
            dimensions[q["dimension"]] = "beginner"

    # Count each level
    counts = {"beginner": 0, "intermediate": 0, "advanced": 0}
    for level in dimensions.values():
        if level in counts:
            counts[level] += 1

    # Majority rule
    if counts["advanced"] >= 2:
        composite = "advanced"
    elif counts["beginner"] >= 2:
        composite = "beginner"
    elif counts["intermediate"] >= 2:
        composite = "intermediate"
    else:
        # All different (one of each) — default down to intermediate
        composite = "intermediate"

    return {
        "skill_level": composite,
        "skill_dimensions": {
            "code_literacy": dimensions.get("code_literacy", "beginner"),
            "ai_interaction": dimensions.get("ai_interaction", "beginner"),
            "project_experience": dimensions.get("project_experience", "beginner"),
        },
    }
