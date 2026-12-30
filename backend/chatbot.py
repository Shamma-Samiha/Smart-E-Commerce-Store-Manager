import re
from backend.recommender import ProductRecommender


class StoreAssistant:

    def __init__(self, recommender):

        # Reuse the existing search engine
        self.recommender = recommender

        # Use product IDs as index
        self.catalog = recommender.products.set_index(
            "product_id", drop=False
        )

    def _extract_filters(self, question):

        text = question.lower()

        max_price = None
        color = None
        category = None

        # Extract price limit
        pattern = r"\b(under|below|less than|up to|within)\s*(?:৳|bdt|tk)?\s*([\d,]+)\b"

        match = re.search(pattern, text)

        if match:
            max_price = int(match.group(2).replace(",", ""))

            if match.group(1) in ("under", "below", "less than"):
                max_price -= 1

            text = text.replace(match.group(0), " ")

        # Remove unnecessary words
        text = re.sub(
            r"\b(do|you|have|any|which|are|is|there|show|me|available|in|stock|taka|tk|bdt)\b",
            " ",
            text
        )

        words = re.findall(r"\w+", text)

        # Extract color from the question
        for value in self.catalog["color"].unique():

            if value.lower() in words:
                color = value
                words.remove(value.lower())
                break

        # Identify footwear category
        if "shoe" in words or "shoes" in words:
            category = "Footwear"

        return " ".join(words), max_price, color, category

    def _get_products(self, question):

        # Get search keywords and filters
        query, max_price, color, category = self._extract_filters(question)

        if not query:
            return []

        # Search using extracted filters
        result = self.recommender.search(
            query,
            max_price=max_price,
            category=category,
            top_k=len(self.catalog)
        )

        # Collect product IDs
        product_ids = [
            item["product_id"] for item in result["products"]
        ]

        if not product_ids:
            return []

        matched = self.catalog.loc[product_ids]

        # Filter by color
        if color:
            matched = matched[matched["color"] == color]

        # Check whether all keywords are present
        for word in query.split():

            pattern = rf"\b{re.escape(word)}\b"

            mask = matched["combined_text"].str.contains(
                pattern, case=False, na=False
            )

            matched = matched[mask]

        # Return the top five matching products
        columns = ["product_id", "name", "price", "color", "stock_qty"]

        return matched[columns].head(5).to_dict(orient="records")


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