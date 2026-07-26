import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Read the dataset
data = pd.read_csv("diabetic_data.csv", na_values="?")

# Basic information about the dataset
print(data.head())
print("Rows and columns:", data.shape)

print("\nMissing values:")
print(data.isnull().sum())

print("\nStatistics:")
print(data.describe())

print("\nDuplicates:", data.duplicated().sum())


# Hospital stay histogram
plt.figure(figsize=(8, 5))
plt.hist(data["time_in_hospital"], bins=14)

plt.title("Time Spent in the Hospital")
plt.xlabel("Days")
plt.ylabel("Number of Patients")

plt.show()


# Lab procedures histogram
plt.figure(figsize=(8, 5))
plt.hist(data["num_lab_procedures"], bins=20)

plt.title("Number of Lab Procedures")
plt.xlabel("Lab Procedures")
plt.ylabel("Number of Patients")

plt.show()


# Gender bar chart
gender_counts = data["gender"].value_counts()

plt.figure(figsize=(7, 5))
gender_counts.plot(kind="bar")

plt.title("Patients by Gender")
plt.xlabel("Gender")
plt.ylabel("Number of Patients")
plt.xticks(rotation=0)

plt.show()


# Age group bar chart
age_counts = data["age"].value_counts().sort_index()

plt.figure(figsize=(10, 5))
age_counts.plot(kind="bar")

plt.title("Patients by Age Group")
plt.xlabel("Age Group")
plt.ylabel("Number of Patients")
plt.xticks(rotation=45)

plt.show()


# Race bar chart
race_counts = data["race"].value_counts()

plt.figure(figsize=(9, 5))
race_counts.plot(kind="bar")

plt.title("Patients by Race")
plt.xlabel("Race")
plt.ylabel("Number of Patients")
plt.xticks(rotation=45)

plt.show()


# Readmission bar chart
readmission_counts = data["readmitted"].value_counts()

plt.figure(figsize=(7, 5))
readmission_counts.plot(kind="bar")

plt.title("Patient Readmission")
plt.xlabel("Readmission")
plt.ylabel("Number of Patients")
plt.xticks(rotation=0)

plt.show()


# Lab procedures compared to medications
plt.figure(figsize=(8, 5))

plt.scatter(
    data["num_lab_procedures"],
    data["num_medications"],
    alpha=0.2
)

plt.title("Lab Procedures Compared to Medications")
plt.xlabel("Number of Lab Procedures")
plt.ylabel("Number of Medications")

plt.show()


# Time in hospital compared to medications
plt.figure(figsize=(8, 5))

plt.scatter(
    data["time_in_hospital"],
    data["num_medications"],
    alpha=0.2
)

plt.title("Hospital Stay Compared to Medications")
plt.xlabel("Days in Hospital")
plt.ylabel("Number of Medications")

plt.show()


# Average hospital stay for each readmission group
average_stay = data.groupby("readmitted")["time_in_hospital"].mean()

plt.figure(figsize=(7, 5))
average_stay.plot(kind="bar")

plt.title("Average Hospital Stay by Readmission")
plt.xlabel("Readmission")
plt.ylabel("Average Days in Hospital")
plt.xticks(rotation=0)

plt.show()


# Correlation heatmap
numbers = data.select_dtypes(include="number")
correlations = numbers.corr()

plt.figure(figsize=(14, 10))

sns.heatmap(
    correlations,
    cmap="coolwarm",
    center=0
)

plt.title("Correlation Between Numerical Columns")

plt.show()