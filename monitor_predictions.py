import os
import pandas as pd

LOG_FILE = "logs/prediction_log.csv"

if not os.path.exists(LOG_FILE):
    print("No prediction log found yet.")
    print("Run the API and inspect some images first.")
    exit()

df = pd.read_csv(LOG_FILE)

total = len(df)

pass_count = (df["inspection_result"] == "PASS").sum()
fail_count = (df["inspection_result"] == "FAIL").sum()
review_count = (df["inspection_result"] == "REVIEW").sum()

avg_confidence = df["confidence"].mean()
low_confidence_rate = (df["confidence"] < 85).mean() * 100

pass_rate = pass_count / total * 100
fail_rate = fail_count / total * 100
review_rate = review_count / total * 100

print("Production Monitoring Report")
print("----------------------------")
print("Total predictions:", total)
print("Average confidence:", round(avg_confidence, 2), "%")
print("PASS rate:", round(pass_rate, 2), "%")
print("FAIL rate:", round(fail_rate, 2), "%")
print("REVIEW rate:", round(review_rate, 2), "%")
print("Low-confidence rate:", round(low_confidence_rate, 2), "%")

print("\nDrift / Quality Warning")

if review_rate > 40:
    print("WARNING: Review rate is high. Model may be uncertain on recent images.")
elif avg_confidence < 85:
    print("WARNING: Average confidence is below expected threshold.")
else:
    print("System appears stable based on recent prediction logs.")