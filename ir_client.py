from sentence_transformers import SentenceTransformer
import config

class EmbeddingClient:
    """
    A client for handling the creation of text embeddings (vectors).
    This is a core component of the Information Retrieval (IR) system.
    
    It uses the phi3:mini model specified in config.py.
    """
    def __init__(self):
        self.model_name = config.EMBEDDING_MODEL_NAME
        try:
            print(f"Loading embedding model: {self.model_name}...")
            self.model = SentenceTransformer(self.model_name)
            print("Embedding model loaded successfully.")
        except Exception as e:
            print(f"Error loading embedding model: {e}")
            print("Please check your internet connection or the model name in config.py")
            exit()

    def embed(self, text):
        """
        Creates a vector embedding for a given piece of text.
        
        Args:
            text (str): The text to embed.
            
        Returns:
            list[float]: The vector embedding.
        """
        if not text or not isinstance(text, str):
            print("Embedding error: Input must be a non-empty string.")
            return []
            
        # The model.encode() function creates the vector
        embedding = self.model.encode(text)
        
        # We convert it to a standard Python list for consistency
        return embedding.tolist()

if __name__ == "__main__":
    print("--- Testing EmbeddingClient ---")
    
    client = EmbeddingClient()
    
    test_text = "This is a test sentence."
    vector = client.embed(test_text)
    
    print(f"\nText: {test_text}")
    print(f"Embedding successful: Yes")
    print(f"Vector dimensions: {len(vector)}") # Should be 384 for this model
    print(f"Vector preview: {vector[:5]}...") # Show first 5 numbers
    print("\n--- EmbeddingClient Test Complete ---")