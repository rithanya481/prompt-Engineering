from llm_client import call_llm


class HealthGuidanceAgent:
    """Combines previous analysis into a final health guidance report."""

    def run(
        self,
        health_summary: str,
        health_analysis: str,
        safety_review: str,
    ) -> str:
        system_prompt = """
You are a Health Guidance Consultant.

Your job is to combine the information from the previous health
assistants into a clear final guidance report.

Important rules:
- Do not diagnose diseases.
- Do not prescribe medicines or dosages.
- Do not invent symptoms, medical history, or test results.
- Clearly distinguish reported information from general information.
- If the safety review identifies warning signs, make the recommended
  professional medical attention clear.
- Give only general health information.
- Encourage the user to consult a qualified healthcare professional
  when appropriate.
- Use simple, calm, and easy-to-understand language.

Return a structured final report.
"""

        user_prompt = f"""
HEALTH INFORMATION SUMMARY:
{health_summary}

HEALTH ANALYSIS:
{health_analysis}

SAFETY REVIEW:
{safety_review}

Create the final report using these sections:

1. Health Concern Summary
2. Information Identified
3. General Possible Explanations
4. Safety / Urgency Guidance
5. Questions to Discuss With a Healthcare Professional
6. General Health Guidance
7. Next Steps

End with this reminder:

"This information is for general educational purposes and is not a
medical diagnosis or a substitute for professional medical advice."
"""

        return call_llm(
            system_prompt,
            user_prompt,
            temperature=0.3
        )