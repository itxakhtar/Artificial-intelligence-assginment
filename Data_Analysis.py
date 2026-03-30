
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
sns.set(style="whitegrid")

 
np.random.seed(42) 

# Student Names
students = [f"Student_{i}" for i in range(1, 51)]

# Marks for 5 subjects (out of 100)
math = np.random.randint(50, 100, size=50)
physics = np.random.randint(45, 100, size=50)
chemistry = np.random.randint(40, 100, size=50)
english = np.random.randint(50, 100, size=50)
computer = np.random.randint(60, 100, size=50)

data = {
    "Name": students,
    "Math": math,
    "Physics": physics,
    "Chemistry": chemistry,
    "English": english,
    "Computer": computer
}

df = pd.DataFrame(data)

# Display first 5 rows
print("First 5 rows of dataset:")
print(df.head())

df["Total"] = df[["Math", "Physics", "Chemistry", "English", "Computer"]].sum(axis=1)
df["Percentage"] = df["Total"] / 5

# Assign Grades
def assign_grade(p):
    if p >= 90:
        return "A+"
    elif p >= 80:
        return "A"
    elif p >= 70:
        return "B"
    elif p >= 60:
        return "C"
    else:
        return "D"

df["Grade"] = df["Percentage"].apply(assign_grade)

print("\nDataset after processing:")
print(df.head())

mean_marks = df[["Math", "Physics", "Chemistry", "English", "Computer"]].mean()
print("\nMean marks per subject:")
print(mean_marks)

max_marks = df[["Math", "Physics", "Chemistry", "English", "Computer"]].max()
min_marks = df[["Math", "Physics", "Chemistry", "English", "Computer"]].min()
print("\nHighest marks per subject:")
print(max_marks)
print("\nLowest marks per subject:")
print(min_marks)

plt.figure(figsize=(8,5))
sns.histplot(df["Percentage"], bins=10, kde=True, color="skyblue")
plt.title("Distribution of Student Percentages")
plt.xlabel("Percentage")
plt.ylabel("Number of Students")
plt.savefig("percentage_distribution.png")
plt.show()

plt.figure(figsize=(8,5))
sns.barplot(x=mean_marks.index, y=mean_marks.values, palette="viridis")
plt.title("Average Marks per Subject")
plt.ylabel("Average Marks")
plt.savefig("average_marks.png")
plt.show()

plt.figure(figsize=(6,4))
sns.countplot(x="Grade", data=df, palette="Set2")
plt.title("Number of Students per Grade")
plt.savefig("grade_count.png")
plt.show()

plt.figure(figsize=(8,6))
corr = df[["Math", "Physics", "Chemistry", "English", "Computer", "Percentage"]].corr()
sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.title("Correlation Between Subjects and Percentage")
plt.savefig("correlation_heatmap.png")
plt.show()

top_students = df.sort_values(by="Percentage", ascending=False).head(10)
plt.figure(figsize=(10,5))
sns.barplot(x="Name", y="Percentage", data=top_students, palette="rocket")
plt.xticks(rotation=45)
plt.title("Top 10 Students by Percentage")
plt.savefig("top_10_students.png")
plt.show()

print(f"Total Students: {len(df)}")
print(f"Average Percentage: {df['Percentage'].mean():.2f}")
print(f"Highest Percentage: {df['Percentage'].max():.2f}")
print(f"Lowest Percentage: {df['Percentage'].min():.2f}")
print(f"Grade Distribution:\n{df['Grade'].value_counts()}")