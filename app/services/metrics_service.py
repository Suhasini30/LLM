import json
from datetime import datetime, timezone

from litellm import completion_cost


class MetricsTracker:
    """
    Utility class for extracting and printing
    metrics from a LiteLLM response.
    """

    @staticmethod
    def log_metrics(response, model_name: str):
        """
        Extract metrics from the LiteLLM response.

        Args:
            response: Response returned by completion() or acompletion().
            model_name: Name of the model used.

        Returns:
            Dictionary containing all metrics.
        """

        # -----------------------------
        # Get token usage
        # -----------------------------
        usage = getattr(response, "usage", None)

        # -----------------------------
        # Get response headers
        # (Some providers return rate limits)
        # -----------------------------
        headers = getattr(response, "_response_headers", {}) or {}

        # -----------------------------
        # Calculate API cost
        # -----------------------------
        try:
            cost = completion_cost(
                completion_response=response,
                model=model_name
            )
        except Exception:
            cost = 0.0

        # -----------------------------
        # Store all metrics
        # -----------------------------
        metrics = {

            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),

            "model": model_name,

            "usage": {

                "prompt_tokens": getattr(
                    usage,
                    "prompt_tokens",
                    0
                ),

                "completion_tokens": getattr(
                    usage,
                    "completion_tokens",
                    0
                ),

                "total_tokens": getattr(
                    usage,
                    "total_tokens",
                    0
                ),
            },

            "cost": cost,

            "rate_limits": {

                "remaining_requests":
                    headers.get("x-ratelimit-remaining-requests")
                    or headers.get("x-goog-ratelimit-remaining-requests")
                    or headers.get("ratelimit-remaining")
                    or headers.get("x-ratelimit-remaining"),

                "remaining_tokens":
                    headers.get("x-ratelimit-remaining-tokens")
                    or headers.get("x-goog-ratelimit-remaining-tokens")
                    or headers.get("ratelimit-remaining-tokens")
                    or headers.get("x-ratelimit-remaining-tokens"),
            }
        }

        # -----------------------------
        # Print metrics
        # -----------------------------
        print("\n========== LLM Metrics ==========")
        print(json.dumps(metrics, indent=4))
        print("=================================\n")

        return metrics