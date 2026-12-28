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


# -------------------------------------



# Sales data exploration
print("Sales Data")
print(sales.head(10))

print("Dataset shape:", sales.shape)

sales.info()


# Convert date column to datetime
sales["date"] = pd.to_datetime(sales["date"], errors="coerce") # All invalid dates turns into NaT



# Check sales period

print("Start date:", sales["date"].min())
print("End date:", sales["date"].max())


# Check missing values and duplicates
print("Missing values:")
print(sales.isnull().sum())




# Check sales quantity

print("Total units sold:", sales["units_sold"].sum())
print("Negative sales:", (sales["units_sold"] < 0).sum())



# Check invalid product IDs
sales_ids = set(sales["product_id"])
product_ids = set(products["product_id"])

invalid_ids = sales_ids - product_ids

print("Invalid product IDs:", len(invalid_ids))

