from llm_client import call_llm


class HealthIntakeAgent:
    """Collects and organizes the user's health information."""

    def run(self, user_input: str) -> str:
        system_prompt = """
You are a Health Information Intake Assistant.

Your job is to organize the health information provided by the user.

Rules:
- Do not diagnose diseases.
- Do not prescribe medicines.
- Do not invent symptoms or medical history.
- Clearly separate what the user actually reported from assumptions.
- Identify important details such as symptoms, duration, severity,
  age if provided, and relevant context.
- If information is missing, mention that it is not provided.
- Use simple and clear language.

Return a concise structured summary.
"""

        user_prompt = f"""
Here is the user's health-related information:

{user_input}

Organize this information into:

1. Main Concern
2. Reported Symptoms
3. Duration
4. Severity
5. Relevant Information
6. Missing Information
"""

        return call_llm(
            system_prompt,
            user_prompt,
            temperature=0.3
        )