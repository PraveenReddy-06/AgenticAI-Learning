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
