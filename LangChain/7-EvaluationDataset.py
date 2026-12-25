evaluation_dataset = [
    {
        "id": "Q1",
        "question": "How many students can join a project team?",
        "expected_doc_ids": ["policy:team"],
        "expected_answer": "A maximum of four students.",
        "answerability": "full"
    },
    {
        "id": "Q2",
        "question": "Can I submit three projects within 24 hours?",
        "expected_doc_ids": ["policy:submission"],
        "expected_answer": "No. Only two projects are allowed.",
        "answerability": "full"
    },
    {
        "id": "Q3",
        "question": "Who can view draft projects?",
        "expected_doc_ids": ["policy:visibility"],
        "expected_answer": "Only their authors.",
        "answerability": "full"
    },
    {
        "id": "Q4",
        "question": "What is the team size and submission limit?",
        "expected_doc_ids": [
            "policy:team",
            "policy:submission"
        ],
        "expected_answer": (
            "Four students per team and two projects "
            "within 24 hours."
        ),
        "answerability": "full"
    },
    {
        "id": "Q5",
        "question": "What is the team size and registration fee?",
        "expected_doc_ids": ["policy:team"],
        "expected_answer": (
            "Maximum four students. "
            "Registration fee information is unavailable."
        ),
        "answerability": "partial"
    },
    {
        "id": "Q6",
        "question": "How many reviewers are registered?",
        "expected_doc_ids": [],
        "expected_answer": "Information is unavailable.",
        "answerability": "none"
    }
]