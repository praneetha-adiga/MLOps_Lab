import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import joblib
import logging
from typing import Tuple, List, Dict
import os

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class RatingFeatures:
    """
    Compute user-to-user similarity features from ratings matrix.
    """

    def __init__(self):
        self.ratings_matrix = None
        self.similarity_matrix = None
        self.user_ids = None
        self.movie_ids = None
        self.fitted = False

    def fit(self, ratings_df: pd.DataFrame) -> 'RatingFeatures':
        try:
            if ratings_df.empty:
                raise ValueError("ratings_df cannot be empty")

            required_cols = {'user_id', 'movie_id', 'rating'}
            if not required_cols.issubset(ratings_df.columns):
                missing = required_cols - set(ratings_df.columns)
                raise ValueError(f"Missing required columns: {missing}")

            logger.info("Creating user × movie rating matrix...")

            self.ratings_matrix = ratings_df.pivot_table(
                index='user_id',
                columns='movie_id',
                values='rating',
                fill_value=0.0
            )

            self.user_ids = self.ratings_matrix.index.values
            self.movie_ids = self.ratings_matrix.columns.values

            logger.info(f"Shape: {self.ratings_matrix.shape}")

            # Sparsity
            n_ratings = (self.ratings_matrix != 0).sum().sum()
            max_possible = self.ratings_matrix.shape[0] * self.ratings_matrix.shape[1]
            sparsity = 1 - (n_ratings / max_possible)
            logger.info(f"Density: {1 - sparsity:.2%}")

            logger.info("Computing cosine similarity...")
            self.similarity_matrix = cosine_similarity(self.ratings_matrix)

            np.fill_diagonal(self.similarity_matrix, 0)

            self.fitted = True
            logger.info("Feature engineering complete!")

            return self

        except Exception as e:
            logger.error(f"Failed to fit features: {str(e)}")
            raise

    def get_similar_users(self, user_id: int, n: int = 5) -> List[Tuple[int, float]]:
        if not self.fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        user_indices = np.where(self.user_ids == user_id)[0]

        if len(user_indices) == 0:
            logger.warning(f"User {user_id} not found")
            return []

        user_idx = user_indices[0]
        similarities = self.similarity_matrix[user_idx]

        top_indices = np.argsort(similarities)[-n:][::-1]
        valid_indices = top_indices[similarities[top_indices] > 0]

        return list(zip(self.user_ids[valid_indices], similarities[valid_indices]))

    def get_user_ratings_vector(self, user_id: int) -> np.ndarray:
        if user_id not in self.user_ids:
            raise ValueError(f"User {user_id} not found")

        idx = np.where(self.user_ids == user_id)[0][0]
        return self.ratings_matrix.iloc[idx].values

    def get_movie_rating_stats(self) -> Dict[str, float]:
        rated_values = self.ratings_matrix[self.ratings_matrix > 0].values.flatten()

        return {
            'mean_rating': float(np.mean(rated_values)),
            'std_rating': float(np.std(rated_values)),
            'min_rating': float(np.min(rated_values)),
            'max_rating': float(np.max(rated_values)),
            'n_rated': int(len(rated_values))
        }

    def save(self, filepath: str) -> None:
        os.makedirs(os.path.dirname(filepath) or '.', exist_ok=True)
        joblib.dump(self, filepath)
        logger.info(f"Saved model to {filepath}")

    @staticmethod
    def load(filepath: str) -> 'RatingFeatures':
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"{filepath} not found")

        return joblib.load(filepath)


# ============================
# ✅ MAIN EXECUTION BLOCK
# ============================
if __name__ == "__main__":

    file_path = "data/ratings_clean.csv"

    # 🔥 Safety check (prevents your earlier error)
    if not os.path.exists(file_path):
        print(f"❌ File not found: {file_path}")
        print("👉 Fix: Place your CSV inside 'data/' folder or update path.")
        exit()

    # Load dataset
    ratings_df = pd.read_csv(file_path)

    # Initialize & fit model
    features = RatingFeatures()
    features.fit(ratings_df)

    # Example usage
    user_id = ratings_df['user_id'].iloc[0]
    similar_users = features.get_similar_users(user_id, n=3)

    print(f"\nTop similar users for user {user_id}:")
    print(similar_users)

    # Stats
    stats = features.get_movie_rating_stats()
    print("\nRating stats:", stats)

    # Save model
    features.save("models/rating_features.pkl")