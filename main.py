"""
Main entry point for the AI Health Assistant.

Takes a user's health concern and processes it through
four sequential AI agents to produce a health guidance report.
"""

from __future__ import annotations

import sys
from pathlib import Path

from dotenv import load_dotenv

from health_intake_agent import HealthIntakeAgent
from health_analysis_agent import HealthAnalysisAgent
from safety_review_agent import SafetyReviewAgent
from health_guidance_agent import HealthGuidanceAgent


def run_workflow(user_input: str) -> str:
    """Run the health assistant workflow from start to finish."""

    intake_agent = HealthIntakeAgent()
    analysis_agent = HealthAnalysisAgent()
    safety_agent = SafetyReviewAgent()
    guidance_agent = HealthGuidanceAgent()

    print("\nStarting AI Health Assistant...\n")

    print("1. Collecting health information...")
    health_summary = intake_agent.run(user_input)

    print("2. Analyzing the information...")
    health_analysis = analysis_agent.run(health_summary)

    print("3. Performing safety review...")
    safety_review = safety_agent.run(
        health_summary,
        health_analysis
    )

    print("4. Preparing final health guidance...")
    final_report = guidance_agent.run(
        health_summary,
        health_analysis,
        safety_review
    )

    return final_report


def save_report(report: str) -> None:
    """Save the final report to the output folder."""

    output_folder = Path("output")
    output_folder.mkdir(exist_ok=True)

    output_file = output_folder / "health_guidance_report.md"

    output_file.write_text(
        report,
        encoding="utf-8"
    )

    print(f"\nReport saved to: {output_file}")


def main() -> int:
    """Start the AI Health Assistant."""

    load_dotenv()

    print("=" * 50)
    print("       AI HEALTH GUIDANCE ASSISTANT")
    print("=" * 50)

    user_input = input(
        "\nDescribe your health concern:\n> "
    ).strip()

    if not user_input:
        print("\nNo health information provided. Exiting.")
        return 1

    try:
        final_report = run_workflow(user_input)

        print("\n" + "=" * 50)
        print("             FINAL REPORT")
        print("=" * 50)
        print(final_report)

        save_report(final_report)

        return 0

    except Exception as error:
        print(f"\nError: {error}")
        return 1


if __name__ == "__main__":
    sys.exit(main())