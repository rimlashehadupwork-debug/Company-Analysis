import logging
import time

import pandas as pd
from google_play_scraper import Sort, reviews, search


LOG = logging.getLogger(__name__)
OUTPUT_COLUMNS = ["bank_name", "date", "rating", "review_text", "thumbs_up"]
PAGE_SIZE = 200
MAX_RATE_LIMIT_RETRIES = 5

APPS = [
    {
        "bank_name": "Meezan Bank",
        "search_query": "Meezan Mobile App",
        "fallback_id": "invo8.meezan.mb",
        "output_file": "meezan_reviews.csv",
    },
    {
        "bank_name": "HBL",
        "search_query": "HBL Mobile",
        "fallback_id": "com.hbl.android.hblmobilebanking",
        "output_file": "hbl_reviews.csv",
    },
    {
        "bank_name": "Bank Alfalah",
        "search_query": "Alfa by Bank Alfalah",
        "fallback_id": "com.base.bankalfalah",
        "output_file": "alfalah_reviews.csv",
    },
    {
        "bank_name": "Bank AL Habib",
        "search_query": "AL Habib Mobile",
        "fallback_id": "com.bankalhabib.netbanking",
        "output_file": "alhabib_reviews.csv",
    },
    {
        "bank_name": "SadaPay",
        "search_query": "SadaPay",
        "fallback_id": "com.sadapay.app",
        "output_file": "sadapay_reviews.csv",
    },
    {
        "bank_name": "NayaPay",
        "search_query": "NayaPay",
        "fallback_id": "com.nayapay.app",
        "output_file": "nayapay_reviews.csv",
    },
]


def resolve_app_id(search_query, fallback_id, bank_name):
    """Find the live Play Store package ID on Pakistan Play Store."""
    try:
        results = search(search_query, lang="en", country="pk")
        if results and results[0].get("appId"):
            found_id = results[0]["appId"]
            LOG.info("Resolved %s -> %s", bank_name, found_id)
            return found_id
    except Exception as error:
        LOG.warning("Search failed for %s (%s); using fallback ID.", bank_name, error)
    return fallback_id


def _is_rate_limit_error(error):
    """Recognize common HTTP and library representations of Google Play throttling."""
    response = getattr(error, "response", None)
    if getattr(error, "status_code", None) == 429 or getattr(
        response, "status_code", None
    ) == 429:
        return True

    message = "{} {}".format(type(error).__name__, error).lower()
    return "too many requests" in message or "rate limit" in message or "429" in message


def fetch_app_reviews(app_id, bank_name, target_count=500):
    collected = []
    continuation_token = None

    while len(collected) < target_count:
        page_count = min(PAGE_SIZE, target_count - len(collected))
        rate_limit_exhausted = False
        for attempt in range(MAX_RATE_LIMIT_RETRIES + 1):
            try:
                page, continuation_token = reviews(
                    app_id,
                    lang="en",
                    country="pk",
                    sort=Sort.NEWEST,
                    count=page_count,
                    continuation_token=continuation_token,
                )
                break
            except Exception as error:
                if not _is_rate_limit_error(error):
                    LOG.error("Error fetching %s (%s): %s", bank_name, app_id, error)
                    return []
                if attempt == MAX_RATE_LIMIT_RETRIES:
                    LOG.warning(
                        "Rate limit retries exhausted for %s; saving %d reviews collected so far.",
                        bank_name,
                        len(collected),
                    )
                    rate_limit_exhausted = True
                    break
                delay = min(2**attempt, 30)
                LOG.warning(
                    "Google Play rate limited %s; retrying in %d seconds (%d/%d).",
                    bank_name,
                    delay,
                    attempt + 1,
                    MAX_RATE_LIMIT_RETRIES,
                )
                time.sleep(delay)

        if rate_limit_exhausted:
            break
        collected.extend(page)
        if not page or continuation_token is None:
            break

    return [
        {
            "bank_name": bank_name,
            "date": review.get("at"),
            "rating": review.get("score"),
            "review_text": review.get("content") or "",
            "thumbs_up": review.get("thumbsUpCount", 0) or 0,
        }
        for review in collected[:target_count]
    ]


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    for app in APPS:
        app_id = resolve_app_id(
            app["search_query"], app["fallback_id"], app["bank_name"]
        )
        app_reviews = fetch_app_reviews(app_id, app["bank_name"])
        frame = pd.DataFrame(app_reviews, columns=OUTPUT_COLUMNS)
        frame.to_csv(app["output_file"], index=False, encoding="utf-8-sig")
        LOG.info("Saved %d reviews to %s", len(frame), app["output_file"])
        time.sleep(2)


if __name__ == "__main__":
    main()
