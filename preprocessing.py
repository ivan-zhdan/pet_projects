import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def clean_outliers(df):
    df = df[df['person_age'] <= 100]
    df = df[df['person_emp_length'] <= 60]
    return df


def handle_missing_values(df):
    df['loan_int_rate'] = df['loan_int_rate'].fillna(df['loan_int_rate'].median())
    df['person_emp_length'] = df['person_emp_length'].fillna(df['person_emp_length'].median())
    return df


def encode_categorical(df):
    cat_cols = df.select_dtypes(include=['object']).columns
    if 'cb_person_default_on_file' in df.columns:
        le = LabelEncoder()
        df['cb_person_default_on_file'] = le.fit_transform(df['cb_person_default_on_file'])
        cat_cols = cat_cols.drop('cb_person_default_on_file')
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)
    return df


def preprocess_data(file_path, target_col='loan_status', test_size=0.2, random_state=42):
    df = pd.read_csv(file_path)
    df = clean_outliers(df)
    df = handle_missing_values(df)
    df = encode_categorical(df)

    X = df.drop(columns=[target_col])
    y = df[target_col]

    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)