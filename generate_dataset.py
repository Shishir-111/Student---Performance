
import os
import numpy as np
import pandas as pd

# A fixed seed makes the generated data repeatable.
np.random.seed(42)

number_of_students = 600

study_hours = np.random.uniform(1, 10, number_of_students)
attendance = np.random.uniform(40, 100, number_of_students)
previous_marks = np.random.uniform(20, 95, number_of_students)
assignment_score = np.random.uniform(30, 100, number_of_students)
sleep_hours = np.random.uniform(4, 10, number_of_students)

# Create sample marks from a simple formula plus random noise.
noise = np.random.normal(0, 5, number_of_students)

final_marks = (
    3.0 * study_hours
    + 0.15 * attendance
    + 0.30 * previous_marks
    + 0.15 * assignment_score
    + 0.50 * sleep_hours
    + noise
)

# Keep marks within the 0 to 100 range.
final_marks = np.clip(final_marks, 0, 100)

df = pd.DataFrame({
    "study_hours": study_hours,
    "attendance": attendance,
    "previous_marks": previous_marks,
    "assignment_score": assignment_score,
    "sleep_hours": sleep_hours,
    "final_marks": final_marks
})

os.makedirs("dataset", exist_ok=True)

df.to_csv("dataset/student_data.csv", index=False)

print("Dataset created successfully!")
print("Dataset shape:", df.shape)
print(df.head())
