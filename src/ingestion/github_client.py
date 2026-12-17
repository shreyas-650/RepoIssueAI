import requests
import json
import os
import time

from pathlib import Path
from collections import Counter
from dotenv import load_dotenv

load_dotenv()

GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")

BASE_URL = "https://api.github.com"

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data" / "raw"

HEADERS = {
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28"
}

if GITHUB_TOKEN:
    HEADERS["Authorization"] = f"Bearer {GITHUB_TOKEN}"

session = requests.Session()
session.headers.update(HEADERS)


def fetch_issues(owner, repo, max_issues=100):

    url = f"{BASE_URL}/repos/{owner}/{repo}/issues"

    issues = []
    seen_ids = set()
    page = 1

    while len(issues) < max_issues:

        params = {
            "state": "closed",
            "per_page": 100,
            "page": page,
            "sort": "created",
            "direction": "desc"
        }

        print(f"[{repo}] Fetching page {page}...")

        try:
            response = session.get(
                url,
                params=params,
                timeout=30
            )

            # Handle primary rate limit
            if (
                response.status_code in (403, 429)
                and response.headers.get("X-RateLimit-Remaining") == "0"
            ):
                reset_time = int(
                    response.headers.get(
                        "X-RateLimit-Reset",
                        time.time() + 60
                    )
                )

                wait_time = max(reset_time - time.time(), 0) + 1

                print(
                    f"Rate limit reached. "
                    f"Waiting {wait_time:.0f} seconds."
                )

                time.sleep(wait_time)
                continue

            # Handle secondary rate limit
            if response.status_code in (403, 429):

                retry_after = response.headers.get("Retry-After")

                if retry_after:
                    print(f"Retrying after {retry_after} seconds...")
                    time.sleep(int(retry_after))
                    continue

            # Handle HTTP 422
            if response.status_code == 422:

                print(f"[{repo}] HTTP 422 encountered.")
                print(response.text)
                print(f"[{repo}] Stopping at page {page}.")
                print(f"[{repo}] Preserving {len(issues)} collected issues.")

                break

            response.raise_for_status()

            data = response.json()

        except requests.exceptions.RequestException as error:

            print(f"[{repo}] Request failed: {error}")
            print(f"[{repo}] Preserving {len(issues)} collected issues.")

            break

        if not data:
            break

        for issue in data:

            # Exclude pull requests
            if "pull_request" in issue:
                continue

            # Exclude duplicate issues
            if issue["id"] in seen_ids:
                continue

            seen_ids.add(issue["id"])

            issue["source_repository"] = f"{owner}/{repo}"

            issues.append(issue)

            if len(issues) >= max_issues:
                break

        print(f"[{repo}] Collected {len(issues)} issues")

        # Check whether another page exists
        if "next" not in response.links:
            break

        page += 1

    return issues


def save_issues(issues, repo):

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    file_path = DATA_DIR / f"{repo}_issues.json"

    with open(file_path, "w", encoding="utf-8") as file:

        json.dump(
            issues,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"Dataset saved: {file_path}")


def dataset_summary(issues):

    outcomes = Counter(
        issue.get("state_reason") for issue in issues
    )

    print("\n========== DATASET SUMMARY ==========")

    print(f"Total issues: {len(issues)}")

    for reason, count in outcomes.items():
        print(f"{reason}: {count}")

    print("=====================================\n")


def main():

    repositories = [
        ("huggingface", "transformers"),
        ("langchain-ai", "langchain"),
        ("run-llama", "llama_index"),
        ("vllm-project", "vllm"),
        ("deepset-ai", "haystack")
    ]

    # Maximum issues per repository
    max_issues = 1000

    all_issues = []

    for owner, repo in repositories:

        print(f"\nCollecting issues from {owner}/{repo}")

        file_path = DATA_DIR / f"{repo}_issues.json"

        # Skip previously completed datasets
        if file_path.exists():

            with open(file_path, "r", encoding="utf-8") as file:
                issues = json.load(file)

            if len(issues) >= max_issues:

                print(f"[{repo}] Dataset already exists. Skipping...")

                all_issues.extend(issues)
                dataset_summary(issues)

                continue

        issues = fetch_issues(
            owner,
            repo,
            max_issues
        )

        if issues:

            save_issues(issues, repo)
            dataset_summary(issues)

            all_issues.extend(issues)

        else:

            print(f"[{repo}] No issues collected.")

            # Preserve an existing dataset if collection failed
            if file_path.exists():
                with open(file_path, "r", encoding="utf-8") as file:
                    all_issues.extend(json.load(file))

    print("\n========== COMBINED DATASET ==========")

    dataset_summary(all_issues)


if __name__ == "__main__":
    main()