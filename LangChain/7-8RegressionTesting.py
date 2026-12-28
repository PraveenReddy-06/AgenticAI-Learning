# What is regression testing?
# Regression testing is the process of verifying that new changes have not negatively affected previously working functionality or performance.
# Telugu: కొత్త changes చేసినప్పుడు, ఇంతకుముందు సరిగ్గా పనిచేసిన functionality ఇప్పుడు కూడా సరిగ్గా పనిచేస్తుందా అని check చేయడం.
# In RAG applications, regressions can occur when we change:
# - Embedding models or LLMs.
# - Chunk size and chunk overlap.
# - Top-K and similarity thresholds.
# - Retrieval and reranking strategies.
# - System prompts.
# - Vector database configurations.

# What is a baseline?
# A baseline is a previously measured set of results used as a reference for future experiments.
baseline = {
    "recall": 1.0,
    "precision": 0.50,
    "correctness": 1.0,
    "faithfulness": 0.95
}

# current >= baseline - tolerance  = reject
current = {
    "recall": 0.80,
    "precision": 0.70,
    "correctness": 0.75,
    "faithfulness": 0.85
}

# 5. What is tolerance?
# LLM responses and evaluation scores can vary slightly between executions.
tolerances = {
    "recall": 0.02,
    "precision": 0.05,
    "correctness": 0.02,
    "faithfulness": 0.02
}
# How companies use regression testing
# Regression tests can be integrated into CI/CD pipelines.
                            # Developer modifies RAG code
                            # Push code to GitHub
                            # GitHub Actions starts
                            # Run automated RAG evaluation
                            # Compare metrics with baseline
# Tests passed ->Continue release pipeline      Tests failed -> Block deployment    

def regression_test(baseline, current, tolerances):

    passed = True

    for metric, old_score in baseline.items():

        new_score = current.get(metric)
        tolerance = tolerances[metric]

        if new_score is None:
            print(metric, ": Missing evaluation result")
            passed = False
            continue

        difference = new_score - old_score
        minimum = old_score - tolerance

        if new_score >= minimum:
            status = "PASS"
        else:
            status = "FAIL"
            passed = False

        print("Metric:", metric)
        print(f"Baseline: {old_score:.2%}")
        print(f"Current: {new_score:.2%}")
        print(f"Change: {difference * 100:+.2f} pp")
        print("Status:", status)
        print("-" * 40)

    return passed


result = regression_test(
    baseline,
    current,
    tolerances
)

if result:
    print("Regression test PASSED")
else:
    print("Regression test FAILED")

