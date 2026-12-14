"""
Project 3 - House Price Prediction
Day 9 - Record Cloud Deployment

Records verified Streamlit Cloud deployment information.
"""

from pathlib import Path
from datetime import datetime, timezone
from urllib.parse import urlparse
import json


# --------------------------------------------------
# 1. Configure project paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"

REPORTS.mkdir(parents=True, exist_ok=True)

summary_path = REPORTS / "day9_deployment_summary.json"


# --------------------------------------------------
# 2. Verify the deployment summary exists
# --------------------------------------------------

if not summary_path.is_file():
    raise SystemExit(
        "Deployment summary not found.\n"
        "Run Section 11 of 09_application_deployment.ipynb first."
    )


# --------------------------------------------------
# 3. Load the existing deployment summary
# --------------------------------------------------

summary = json.loads(
    summary_path.read_text(encoding="utf-8")
)

print("=" * 60)
print("HOUSE PRICE PREDICTION - CLOUD DEPLOYMENT")
print("=" * 60)

print("\nExisting deployment summary:")
print(json.dumps(summary, indent=4))


# --------------------------------------------------
# 4. Record the actual Streamlit application URL
# --------------------------------------------------

app_url = input(
    "\nEnter your actual deployed Streamlit URL: "
).strip()

parsed = urlparse(app_url)

if not (
    parsed.scheme == "https"
    and parsed.hostname
    and parsed.hostname.endswith(".streamlit.app")
):
    raise SystemExit("Invalid Streamlit application URL.")


# --------------------------------------------------
# 5. Confirm actual deployment testing
# --------------------------------------------------

confirmation = input(
    "Have all six live pages and predictions "
    "been tested successfully? (yes/no): "
).strip().lower()

if confirmation != "yes":
    raise SystemExit(
        "Deployment verification remains pending."
    )


# --------------------------------------------------
# 6. Record verified cloud deployment
# --------------------------------------------------

deployment = {
    "cloud_deployed": True,
    "application_url": app_url,
    "verified_at": datetime.now(
        timezone.utc
    ).isoformat(),
    "manual_cloud_verification": True
}


# --------------------------------------------------
# 7. Save cloud deployment evidence
# --------------------------------------------------

deployment_path = REPORTS / "day9_cloud_deployment.json"

deployment_path.write_text(
    json.dumps(deployment, indent=4),
    encoding="utf-8"
)


# --------------------------------------------------
# 8. Display confirmation
# --------------------------------------------------

print("\n" + "=" * 60)
print("CLOUD DEPLOYMENT RECORDED SUCCESSFULLY")
print("=" * 60)

print("Application URL:", app_url)
print("Cloud deployment: VERIFIED")
print("Report saved:", deployment_path)
print("=" * 60)