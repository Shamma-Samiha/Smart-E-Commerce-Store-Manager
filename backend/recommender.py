import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class ProductRecommender:

    def __init__(self):

        # Loading product data
        file_path = Path(__file__).resolve().parent.parent / "data" / "products.csv"
        self.products = pd.read_csv(file_path)

        # Combining product information
        columns = ["name", "category", "color", "tags", "description"]

        self.products["combined_text"] = (
            self.products[columns].fillna("").agg(" ".join, axis=1) # row-wise kaj korte axis=1, fillna("") = missing value thakle empty string boshae 
        )



        # Generate TF-IDF matrix
        self.vectorizer = TfidfVectorizer()

        self.tfidf_matrix = self.vectorizer.fit_transform(
            self.products["combined_text"]
        )





    def search(self, query, max_price=None, category=None, top_k=5):

        # Convert search query into a vector
        query_vector = self.vectorizer.transform([query])

        # Calculate similarity scores
        scores = cosine_similarity(
            query_vector, self.tfidf_matrix
        ).flatten()

        return self._rank_products(scores, max_price, category, top_k)

    def similar(self, product_id, max_price=None, category=None, top_k=5):

        # Find the selected product
        selected = self.products[self.products["product_id"] == product_id]

        if selected.empty:
            raise ValueError("Product not found.")

        # Get the selected product vector
        index = selected.index[0]
        product_vector = self.tfidf_matrix[index]

        # Calculate similarity scores
        scores = cosine_similarity(
            product_vector, self.tfidf_matrix
        ).flatten()

        return self._rank_products(
            scores, max_price, category, top_k, exclude_id=product_id
        )



    def _rank_products(self, scores, max_price, category, top_k, exclude_id=None):    


        # Add scores to a copy of the product data
        results = self.products.copy()
        results["similarity_score"] = scores

        # Exclude the selected product
        if exclude_id is not None:
            results = results[results["product_id"] != exclude_id]

        # Remove products with no matching terms
        results = results[results["similarity_score"] > 0]

        # Filtering
        # Filter by price
        if max_price is not None:

            results = results[results["price"] <= max_price]

        # Filter by category
        if category is not None:
            results = results[
                results["category"].str.lower() == category.lower()
            ]

        # Handle empty results
        if results.empty:
            return {
                "message": "No matching products found.",
                "products": []
            }

        # Get the highest ranked products
        results = results.sort_values(
            by="similarity_score", ascending=False
        ).head(top_k)

        columns = ["product_id", "name", "price", "similarity_score"]

        return {
            "message": "Products found.",
            "products": results[columns].to_dict(orient="records")
        }


#   Testing

if __name__ == "__main__":
     recommender = ProductRecommender()

     result = recommender.search("black leather shoe", category="Footwear")
    # result = recommender.search("black shoe", max_price=3000)

    # Searching with multiple conditions
    # result = recommender.search(
    # "black shoe",
    # max_price=3000,
    # category="Footwear",
    # top_k=3
    # )

    # result = recommender.search("spaceship")
    # result = recommender.search("wireless earbuds")



    # Find similar products
    # result = recommender.similar("P101")
    
    # Similar Products with Filters
    # result = recommender.similar(
    # "P101",
    # max_price=3000,
    # category="Footwear",
    # top_k=3
    # )

    # result = recommender.similar("P999")


     print(result["message"])

     for product in result["products"]:
        print(product)