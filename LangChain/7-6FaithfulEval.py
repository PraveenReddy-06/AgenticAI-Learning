# Property	                    Claim extraction chain	            Claim verification chain

# Responsibility	            Extract factual statements	        Verify evidence support
# Input	                        Generated answer	                Individual claim and context
# Output	                    List of claims after parsing	    SUPPORTED or UNSUPPORTED
# Requires retrieved context	No	                                Yes
# Requires ground truth     	No	                                No

from Components.claimExtractor import extract_claims
from Components.claimVerifier import verify_claim


def calculate_faithfulness(answer, context):

    claims = extract_claims(answer)

    if not claims:
        return None

    supported = 0
    invalid = 0

    for claim in claims:

        verdict = verify_claim(claim, context)

        print("Claim:", claim)
        print("Verdict:", verdict)
        print("-" * 50)

        if verdict == "SUPPORTED":
            supported += 1

        elif verdict != "UNSUPPORTED":
            invalid += 1

    if invalid > 0:
        return None

    return supported / len(claims)

context = """
A project team may have at most four students.

Students may submit up to two projects
in a 24-hour period.
"""

answer = """
A project team may have at most four students.
Students can submit two projects within 24 hours.
The registration fee is ₹500.
"""

score = calculate_faithfulness(answer, context)

if score is not None:
    print(f"Faithfulness: {score:.2%}")
else:
    print("Faithfulness could not be calculated.")
