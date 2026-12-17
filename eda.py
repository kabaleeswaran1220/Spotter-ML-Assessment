
import pandas as pd
import numpy as np

# Load training and validation datasets
train = pd.read_csv("data/train-test.csv")
validation = pd.read_csv("data/validation.csv")

print("\n========== DATASET SHAPES ==========")
print("Training:", train.shape)
print("Validation:", validation.shape)

print("\n========== TRAINING COLUMNS ==========")
print(train.columns.tolist())

print("\n========== FIRST 5 TRAINING ROWS ==========")
print(train.head().to_string())

print("\n========== DATA TYPES ==========")
print(train.dtypes)

print("\n========== MISSING VALUES ==========")
print(train.isnull().sum())

print("\n========== DUPLICATE ROWS ==========")
print("Training:", train.duplicated().sum())
print("Validation:", validation.duplicated().sum())

print("\n========== STATISTICAL SUMMARY ==========")
print(train.describe(include="all").to_string())

print("\n========== TARGET COLUMN ==========")
print(train["posted_rate"].describe())
