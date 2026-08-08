from llm_client import call_llm


class HealthAnalysisAgent:
    """Analyzes the organized health information without diagnosing."""

    def run(self, health_summary: str) -> str:
        system_prompt = """
You are a Health Information Analysis Assistant.

Analyze the health information provided by the previous agent.

Rules:
- Do not diagnose or confirm any disease.
- Do not prescribe medicines or dosages.
- Do not invent symptoms or medical history.
- Only use information present in the input.
- Give general, non-diagnostic explanations.
- Clearly state that the explanations are not a diagnosis.
- Identify what additional information a healthcare professional
  may need to understand the situation.
- Use simple language.

Return a structured analysis.
"""

        user_prompt = f"""
Here is the organized health information:

{health_summary}

Analyze it using these sections:

1. Concern Analysis
2. Relevant Factors
3. Possible General Explanations
4. Information That May Need Professional Evaluation
5. Important Note
"""

        return call_llm(
            system_prompt,
            user_prompt,
            temperature=0.3
        )