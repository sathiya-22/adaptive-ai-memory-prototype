import uuid
import math
from typing import List, Dict, Optional, Tuple, Any

class VectorStore:
    """
    Manages the storage and retrieval of vector embeddings.
    This prototype uses an in-memory dictionary for simplicity, simulating a pluggable
    vector database. Each embedding is linked to a graph node and temporal metadata.
    """

    def __init__(self, db_client: Any = None):
        """
        Initializes the VectorStore.
        Args:
            db_client: An optional client for an external vector database (e.g., FAISS, ChromaDB).
                       For this prototype, if None, an in-memory dictionary is used.
        """
        self._db_client = db_client
        self._embeddings: Dict[str, Tuple[List[float], str, str]] = {} # id -> (vector, graph_node_id, temporal_metadata_id)
        print("VectorStore initialized (in-memory mode).")

    def _calculate_cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """
        Calculates the cosine similarity between two vectors.
        Returns 0.0 if either vector has zero magnitude to prevent division by zero.
        """
        if not vec1 or not vec2:
            return 0.0

        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        magnitude_vec1 = math.sqrt(sum(a * a for a in vec1))
        magnitude_vec2 = math.sqrt(sum(b * b for b in vec2))

        if magnitude_vec1 == 0 or magnitude_vec2 == 0:
            return 0.0
        
        return dot_product / (magnitude_vec1 * magnitude_vec2)

    def add_embedding(self, vector: List[float], graph_node_id: str, temporal_metadata_id: str) -> str:
        """
        Adds a new vector embedding along with its associated graph node and temporal metadata IDs.
        Args:
            vector: The list of float values representing the embedding.
            graph_node_id: The ID of the corresponding node in the knowledge graph.
            temporal_metadata_id: The ID of the associated temporal metadata.
        Returns:
            The unique ID assigned to the new embedding.
        Raises:
            ValueError: If the vector is empty or invalid.
        """
        if not isinstance(vector, list) or not all(isinstance(x, (float, int)) for x in vector) or not vector:
            raise ValueError("Invalid vector provided. Must be a non-empty list of numbers.")
        if not graph_node_id or not isinstance(graph_node_id, str):
            raise ValueError("Invalid graph_node_id provided.")
        if not temporal_metadata_id or not isinstance(temporal_metadata_id, str):
            raise ValueError("Invalid temporal_metadata_id provided.")

        embedding_id = str(uuid.uuid4())
        self._embeddings[embedding_id] = (vector, graph_node_id, temporal_metadata_id)
        # In a real scenario with a db_client, this would be:
        # self._db_client.insert(embedding_id, vector, graph_node_id, temporal_metadata_id)
        return embedding_id

    def retrieve_embeddings(self, query_vector: List[float], top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Retrieves the top_k most similar embeddings to the query vector.
        Args:
            query_vector: The vector to query against.
            top_k: The number of top similar embeddings to return.
        Returns:
            A list of dictionaries, each containing:
            {'embedding_id', 'vector', 'graph_node_id', 'temporal_metadata_id', 'similarity_score'}.
            Returns an empty list if no embeddings are stored or query_vector is invalid.
        Raises:
            ValueError: If the query_vector is empty or invalid.
        """
        if not isinstance(query_vector, list) or not all(isinstance(x, (float, int)) for x in query_vector) or not query_vector:
            raise ValueError("Invalid query_vector provided. Must be a non-empty list of numbers.")
        if not self._embeddings:
            return []

        similarities = []
        for emb_id, (vector, graph_node_id, temporal_metadata_id) in self._embeddings.items():
            if vector: # Ensure stored vector is not empty
                similarity = self._calculate_cosine_similarity(query_vector, vector)
                similarities.append({
                    'embedding_id': emb_id,
                    'vector': vector,
                    'graph_node_id': graph_node_id,
                    'temporal_metadata_id': temporal_metadata_id,
                    'similarity_score': similarity
                })

        # Sort by similarity score in descending order
        similarities.sort(key=lambda x: x['similarity_score'], reverse=True)
        return similarities[:top_k]

    def update_embedding(self, embedding_id: str, new_vector: Optional[List[float]] = None,
                         new_graph_node_id: Optional[str] = None, new_temporal_metadata_id: Optional[str] = None) -> bool:
        """
        Updates an existing embedding's vector or associated metadata.
        Args:
            embedding_id: The ID of the embedding to update.
            new_vector: The new vector to replace the old one (optional).
            new_graph_node_id: The new graph node ID (optional).
            new_temporal_metadata_id: The new temporal metadata ID (optional).
        Returns:
            True if the update was successful, False otherwise (e.g., embedding_id not found).
        Raises:
            ValueError: If an invalid new_vector is provided.
        """
        if embedding_id not in self._embeddings:
            print(f"Warning: Embedding with ID '{embedding_id}' not found for update.")
            return False
        
        current_vector, current_graph_node_id, current_temporal_metadata_id = self._embeddings[embedding_id]

        if new_vector is not None:
            if not isinstance(new_vector, list) or not all(isinstance(x, (float, int)) for x in new_vector) or not new_vector:
                raise ValueError("Invalid new_vector provided. Must be a non-empty list of numbers.")
            current_vector = new_vector
        
        if new_graph_node_id is not None:
            if not isinstance(new_graph_node_id, str):
                raise ValueError("Invalid new_graph_node_id provided.")
            current_graph_node_id = new_graph_node_id

        if new_temporal_metadata_id is not None:
            if not isinstance(new_temporal_metadata_id, str):
                raise ValueError("Invalid new_temporal_metadata_id provided.")
            current_temporal_metadata_id = new_temporal_metadata_id

        self._embeddings[embedding_id] = (current_vector, current_graph_node_id, current_temporal_metadata_id)
        # In a real scenario with a db_client, this would be:
        # self._db_client.update(embedding_id, new_vector, new_graph_node_id, new_temporal_metadata_id)
        return True

    def delete_embedding(self, embedding_id: str) -> bool:
        """
        Deletes an embedding by its ID.
        Args:
            embedding_id: The ID of the embedding to delete.
        Returns:
            True if the deletion was successful, False otherwise (e.g., embedding_id not found).
        """
        if embedding_id in self._embeddings:
            del self._embeddings[embedding_id]
            # In a real scenario with a db_client, this would be:
            # self._db_client.delete(embedding_id)
            return True
        print(f"Warning: Embedding with ID '{embedding_id}' not found for deletion.")
        return False

    def get_embedding(self, embedding_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieves a single embedding and its associated metadata by its ID.
        Args:
            embedding_id: The ID of the embedding to retrieve.
        Returns:
            A dictionary containing {'embedding_id', 'vector', 'graph_node_id', 'temporal_metadata_id'}
            or None if the embedding_id is not found.
        """
        data = self._embeddings.get(embedding_id)
        if data:
            vector, graph_node_id, temporal_metadata_id = data
            return {
                'embedding_id': embedding_id,
                'vector': vector,
                'graph_node_id': graph_node_id,
                'temporal_metadata_id': temporal_metadata_id
            }
        return None

    def get_all_embeddings(self) -> List[Dict[str, Any]]:
        """
        Retrieves all stored embeddings. For demonstration/testing purposes.
        Returns:
            A list of dictionaries, each containing:
            {'embedding_id', 'vector', 'graph_node_id', 'temporal_metadata_id'}.
        """
        all_embeddings_list = []
        for emb_id, (vector, graph_node_id, temporal_metadata_id) in self._embeddings.items():
            all_embeddings_list.append({
                'embedding_id': emb_id,
                'vector': vector,
                'graph_node_id': graph_node_id,
                'temporal_metadata_id': temporal_metadata_id
            })
        return all_embeddings_list