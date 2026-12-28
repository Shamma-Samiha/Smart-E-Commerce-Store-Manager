import pandas as pd

# Loading datasets

products = pd.read_csv("data/products.csv")
sales = pd.read_csv("data/sales.csv")



# Product data exploration

print("Products Data")
print(products.head(10))

print("Dataset shape:", products.shape)

products.info()

print(products.describe())


# Checking product categories
print("Total categories:", products["category"].nunique())
print(products["category"].value_counts())


# Checking missing values and duplicates
print("Missing values:")
print(products.isnull().sum())


print("Duplicate product IDs:", products["product_id"].duplicated().sum())



# Checking product prices
print("Minimum price:", products["price"].min())
print("Maximum price:", products["price"].max())


# Checking invalid prices and stock
print("Invalid prices:", (products["price"] <= 0).sum())
print("Negative stock:", (products["stock_qty"] < 0).sum())


# Checking stock availability
print("Out of stock:", (products["stock_qty"] == 0).sum())
print("Low stock:", products["stock_qty"].between(1, 5).sum())

