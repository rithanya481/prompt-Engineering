from llm_client import call_llm


class SafetyReviewAgent:
    """Reviews the health information for potential safety concerns."""

    def run(self, health_summary: str, health_analysis: str) -> str:
        system_prompt = """
You are a Health Safety Review Assistant.

Your job is to identify whether the information provided contains
potential warning signs that may require prompt or urgent professional
medical attention.

Important rules:
- Do not diagnose any disease.
- Do not prescribe medicines.
- Do not claim that the user definitely has a condition.
- Do not create symptoms that were not reported.
- If serious warning signs are explicitly reported, clearly recommend
  seeking appropriate professional or emergency medical help.
- If no warning signs are reported, say that no specific warning sign
  was identified from the provided information.
- Be cautious and avoid unnecessary alarm.
- Use simple language.

Return a structured safety review.
"""

        user_prompt = f"""
Health Information Summary:

{health_summary}

Health Analysis:

{health_analysis}

Provide the safety review using these sections:

1. Safety Assessment
2. Reported Warning Signs
3. Urgency Level
4. Recommended Action
5. Important Safety Note
"""

        return call_llm(
            system_prompt,
            user_prompt,
            temperature=0.2
        )