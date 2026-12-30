from backend.recommender import ProductRecommender


class StoreAssistant:

    def __init__(self, recommender):

        # Reuse the existing search engine
        self.recommender = recommender

        # Use product IDs as index
        self.catalog = recommender.products.set_index(
            "product_id", drop=False
        )

    def _get_products(self, question):

        # Search for matching products
        result = self.recommender.search(question)

        # Collect product IDs
        product_ids = [
            item["product_id"] for item in result["products"]
        ]

        # Handle empty results
        if not product_ids:
            return []

        # Get product details in the same ranking order
        columns = ["product_id", "name", "price", "color", "stock_qty"]

        matched = self.catalog.loc[product_ids, columns]

        return matched.to_dict(orient="records")


# Testing
if __name__ == "__main__":

    recommender = ProductRecommender()
    assistant = StoreAssistant(recommender)

    question = input("Ask a question: ")

    products = assistant._get_products(question)

    if not products:
        print("No matching products found.")

    for product in products:
        print(product)