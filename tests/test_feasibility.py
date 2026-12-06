import unittest
from types import SimpleNamespace
from unittest.mock import patch

from bson import ObjectId
from app import (
    extract_requirements,
    groq_error_http_exception,
    missing_requirements,
    normalize_groq_itinerary,
    sanitize_assistant_content,
    trip_workflow,
)


class TripFeasibilityTests(unittest.TestCase):
    def test_bare_duration_is_not_reused_as_budget(self):
        requirements = extract_requirements("3", {"destination": "Goa"})

        self.assertEqual(requirements["number_of_days"], 3)
        self.assertNotIn("budget", requirements)

    def test_bare_number_is_budget_after_duration_is_known(self):
        requirements = extract_requirements(
            "20000",
            {"destination": "Goa", "number_of_days": 3},
        )

        self.assertEqual(requirements["budget"], 20000)

    def test_korean_trip_phrase_resolves_country_and_duration(self):
        for message in (
            "I want to go for a Korean trip for 1 day",
            "I want a Korean trip for 1 day",
        ):
            with self.subTest(message=message):
                requirements = extract_requirements(message, {})

                self.assertEqual(requirements["destination"], "South Korea")
                self.assertEqual(requirements["number_of_days"], 1)
                self.assertEqual(missing_requirements(requirements), ["budget"])

    def test_go_to_destination_and_week_duration(self):
        requirements = extract_requirements("I want to go to Bali", {})

        self.assertEqual(requirements["destination"], "Bali")
        self.assertEqual(missing_requirements(requirements), ["number_of_days", "budget"])

        requirements = extract_requirements("1 week", requirements)

        self.assertEqual(requirements["number_of_days"], 7)
        self.assertEqual(missing_requirements(requirements), ["budget"])

        legacy_requirements = extract_requirements("1 week", {"destination": "go to Bali"})
        self.assertEqual(legacy_requirements["destination"], "Bali")
        self.assertEqual(legacy_requirements["number_of_days"], 7)

    def test_duration_units_include_weeks_months_and_years(self):
        cases = (
            ("1 week", 7),
            ("two weeks", 14),
            ("1 month", 30),
            ("2 months", 60),
            ("one month", 30),
            ("a month", 30),
            ("1 year", 365),
        )
        for message, expected_days in cases:
            with self.subTest(message=message):
                requirements = extract_requirements(message, {"destination": "Bali"})
                self.assertEqual(requirements["number_of_days"], expected_days)
                self.assertNotIn("budget", requirements)

    def test_budget_units_and_currency_formats(self):
        cases = (
            ("10k", 10_000),
            ("10 thousand", 10_000),
            ("10 thousands", 10_000),
            ("ten thousand", 10_000),
            ("2 lakhs", 200_000),
            ("1.5 lakh", 150_000),
            ("My budget is about 1.5 lakh", 150_000),
            ("₹ 10K", 10_000),
            ("Rs. 30,000", 30_000),
            ("1 lakh 50 thousand", 150_000),
            ("1 crore and 25 lakhs", 12_500_000),
            ("one hundred thousand", 100_000),
            ("₹1,50,000", 150_000),
            ("1.2 million", 1_200_000),
            ("2 millions", 2_000_000),
            ("2.5M", 2_500_000),
            ("3 crores", 30_000_000),
            ("budget is around 2.5 crores", 25_000_000),
            ("INR 2 crore", 20_000_000),
            ("1.5 billion", 1_500_000_000),
        )
        for message, expected_budget in cases:
            with self.subTest(message=message):
                requirements = extract_requirements(
                    message,
                    {"destination": "Bali", "number_of_days": 7},
                )
                self.assertEqual(requirements["budget"], expected_budget)

    def test_freeform_budget_revision_replaces_previous_amount(self):
        requirements = extract_requirements(
            "Ok I'm ready to give 4 lakhs",
            {
                "destination": "Bali",
                "number_of_days": 30,
                "budget": 200_000,
                "currency": "INR",
            },
        )

        self.assertEqual(requirements["budget"], 400_000)
        self.assertEqual(missing_requirements(requirements), [])

    def test_model_infeasibility_returns_no_itinerary(self):
        result = normalize_groq_itinerary(
            {
                "feasibility_status": "infeasible",
                "feasibility_reason": "budget",
                "recommended_budget": 25000,
                "recommended_days": None,
                "days": [],
            },
            expected_days=10,
            expected_budget=20000,
        )

        self.assertEqual(result["feasibility_status"], "infeasible")
        self.assertEqual(result["feasibility_reason"], "budget")
        self.assertEqual(result["recommended_budget"], 25000)
        self.assertEqual(result["days"], [])

    def test_groq_quota_error_returns_retryable_rate_limit_status(self):
        error = groq_error_http_exception(SimpleNamespace(status_code=429))

        self.assertEqual(error.status_code, 429)
        self.assertIn("trip details are saved", error.detail)
        self.assertIn("retry after the limit resets", error.detail)

    def test_extreme_budget_recommendation_is_omitted(self):
        result = normalize_groq_itinerary(
            {
                "feasibility_status": "infeasible",
                "feasibility_reason": "budget",
                "recommended_budget": 5_000_000,
                "recommended_days": 14,
                "days": [],
            },
            expected_days=60,
            expected_budget=1_000_000,
        )

        self.assertIsNone(result["recommended_budget"])
        self.assertEqual(result["recommended_days"], 14)

    def test_old_internal_reasoning_is_not_returned_as_chat_text(self):
        leaked_reasoning = (
            "The prompt says I should estimate the trip. Should I ignore airfare? "
            "This suggests I should think through the budget."
        )

        sanitized = sanitize_assistant_content("assistant", leaked_reasoning)

        self.assertNotEqual(sanitized, leaked_reasoning)
        self.assertNotIn("prompt says", sanitized)
        self.assertEqual(sanitize_assistant_content("user", leaked_reasoning), leaked_reasoning)

    def test_langgraph_routes_missing_trip_details_to_one_question(self):
        with patch("app.sessions.update_one") as update_session:
            result = trip_workflow.invoke({
                "session_id": ObjectId(),
                "user_id": ObjectId(),
                "user_message": "I want to go to Bali",
                "previous_requirements": {},
                "conversation_history": [],
            })

        self.assertEqual(result["status"], "awaiting_input")
        self.assertEqual(result["requirements"]["destination"], "Bali")
        self.assertEqual(result["missing_fields"], ["number_of_days", "budget"])
        self.assertEqual(result["answer"], "How many days will you spend in Bali?")
        update_session.assert_called_once()

    def test_langgraph_applies_budget_revision_and_routes_to_planner(self):
        feasible_plan = {
            "feasibility_status": "feasible",
            "estimated_cost": 350_000,
            "title": "Bali trip",
            "days": [],
        }
        with (
            patch("app.sessions.update_one"),
            patch("app.generate_itinerary", return_value=feasible_plan) as generate_plan,
        ):
            result = trip_workflow.invoke({
                "session_id": ObjectId(),
                "user_id": ObjectId(),
                "user_message": "I'm ready to give 4 lakhs",
                "previous_requirements": {
                    "destination": "Bali",
                    "number_of_days": 30,
                    "budget": 200_000,
                    "currency": "INR",
                },
                "conversation_history": [],
            })

        self.assertEqual(result["requirements"]["budget"], 400_000)
        self.assertEqual(result["daily_budget"], 400_000 / 30)
        self.assertEqual(result["status"], "itinerary_ready")
        generate_plan.assert_called_once()

    def test_langgraph_returns_adjustment_prompt_for_infeasible_trip(self):
        infeasible_plan = {
            "feasibility_status": "infeasible",
            "feasibility_reason": "budget",
            "recommended_budget": 500_000,
            "recommended_days": None,
            "days": [],
        }
        with (
            patch("app.sessions.update_one"),
            patch("app.generate_itinerary", return_value=infeasible_plan),
        ):
            result = trip_workflow.invoke({
                "session_id": ObjectId(),
                "user_id": ObjectId(),
                "user_message": "I want to go to Bali for 30 days with a budget of 4 lakhs",
                "previous_requirements": {},
                "conversation_history": [],
            })

        self.assertEqual(result["status"], "needs_adjustment")
        self.assertIsNone(result["itinerary"])
        self.assertIn("Would you like to adjust your budget or trip duration?", result["answer"])

    def test_feasible_response_over_budget_is_rejected(self):
        result = normalize_groq_itinerary(
            {
                "feasibility_status": "feasible",
                "estimated_cost": 30000,
                "days": [{"title": "Day 1", "activities": [], "restaurants": []}],
            },
            expected_days=1,
            expected_budget=20000,
        )

        self.assertEqual(result["feasibility_status"], "infeasible")
        self.assertEqual(result["recommended_budget"], 30000)
        self.assertEqual(result["days"], [])


if __name__ == "__main__":
    unittest.main()
