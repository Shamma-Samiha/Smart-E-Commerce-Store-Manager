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

