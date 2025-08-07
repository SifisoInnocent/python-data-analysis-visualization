import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

sns.set(style="whitegrid")


def load_data():
    """Load the Iris dataset and return as a DataFrame."""
    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)
    print("Dataset loaded successfully.")
    return df


def explore_data(df):
    """Display basic information and missing values."""
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nDataset info:")
    print(df.info())
    print("\nMissing values per column:")
    print(df.isnull().sum())


def analyze_data(df):
    """Print descriptive statistics and grouped means."""
    print("\nBasic statistics:")
    print(df.describe())
    grouped = df.groupby('species').mean()
    print("\nMean values grouped by species:")
    print(grouped)
    return grouped


def plot_data(df, grouped):
    """Create and display the required visualizations."""

    # 1. Line chart - average sepal length by species
    plt.figure(figsize=(8, 5))
    grouped['sepal length (cm)'].plot(kind='line', marker='o')
    plt.title("Average Sepal Length by Species")
    plt.xlabel("Species")
    plt.ylabel("Sepal Length (cm)")
    plt.xticks(ticks=range(len(grouped.index)), labels=grouped.index)
    plt.grid(True)
    plt.show()

    # 2. Bar chart - average petal length per species
    plt.figure(figsize=(8, 5))
    sns.barplot(x='species', y='petal length (cm)', data=df)
    plt.title("Average Petal Length per Species")
    plt.xlabel("Species")
    plt.ylabel("Petal Length (cm)")
    plt.show()

    # 3. Histogram - distribution of sepal width
    plt.figure(figsize=(8, 5))
    plt.hist(df['sepal width (cm)'], bins=15, color='skyblue', edgecolor='black')
    plt.title("Distribution of Sepal Width")
    plt.xlabel("Sepal Width (cm)")
    plt.ylabel("Frequency")
    plt.show()

    # 4. Scatter plot - sepal length vs petal length by species
    plt.figure(figsize=(8, 5))
    sns.scatterplot(x='sepal length (cm)', y='petal length (cm)', hue='species', data=df)
    plt.title("Sepal Length vs. Petal Length by Species")
    plt.xlabel("Sepal Length (cm)")
    plt.ylabel("Petal Length (cm)")
    plt.legend(title="Species")
    plt.show()


def main():
    try:
        df = load_data()
        explore_data(df)
        grouped = analyze_data(df)

        print("\nObservations:")
        print("- Species show distinct average feature measurements useful for classification.")
        print("- Sepal length and petal length vary notably among species.\n")

        plot_data(df, grouped)

    except Exception as e:
        print(f"An error occurred: {e}")


if __name__ == "__main__":
    main()
