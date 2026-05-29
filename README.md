# Data_cleaning_titanic_dataset
## Data Cleaning and Preprocessing

## Dataset
Titanic Train Dataset  
Source: Kaggle Titanic Competition  
Rows: 891 | Columns: 12

## Objective
Learn to clean and prepare raw data for Machine Learning by handling missing values, encoding categorical variables, scaling features, and removing outliers.

## Tools Used
- Python 3.x
- Pandas, NumPy - Data manipulation
- Matplotlib, Seaborn - Data visualization
- Scikit-learn - Preprocessing (StandardScaler, LabelEncoder)

## Data Cleaning Steps

### 1. Data Exploration
- Checked data types using df.info()
- Identified missing values using df.isnull().sum()
- Found missing values in: Age(177), Cabin(687), Embarked(2)

### 2. Handling Missing Values
- Age: Filled with median age to avoid skew from outliers
- Embarked: Filled with mode (most frequent value: 'S')
- Cabin: Dropped column due to 77% missing values

### 3. Outlier Detection and Removal
- Visualized Age and Fare using Seaborn boxplots
- Removed outliers using IQR method: Q1 - 1.5*IQR to Q3 + 1.5*IQR
- Applied to both Age and Fare columns

### 4. Categorical Encoding
- Sex: Label Encoding using LabelEncoder
- Embarked: One-Hot Encoding using pd.get_dummies(drop_first=True)

### 5. Feature Scaling
- Standardized Age and Fare using StandardScaler
- Mean=0, Std=1 for better ML model performance

## Results
- Final dataset shape: XXX rows, 10 columns
- Missing values: 0
- Outliers removed: Age and Fare
- Data ready for ML modeling

## Files in this Repo
- titanic.csv - Original dataset
- titanic_cleaned.csv - Cleaned and preprocessed dataset

## How to Run
pip install pandas numpy matplotlib seaborn scikit-learn
python cleaning_code.py

## Key Learnings
- Importance of checking missing data before modeling
- Difference between Label Encoding and One-Hot Encoding
- How outliers impact feature scaling
- Why preprocessing improves ML model accuracy
