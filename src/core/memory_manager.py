import uuid
import logging
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple

from .vector_store import VectorStore
from .knowledge_graph import KnowledgeGraph
from .temporal_layer import TemporalLayer
from ..models.embedding_models import EmbeddingModel

logger = logging.getLogger(__name__)

class MemoryManager:
    """
    The central orchestrator for all memory operations in the adaptive AI memory system.
    It provides a unified API for adding, retrieving, updating, and deleting knowledge,
    abstracting the underlying storage mechanisms (vector store, knowledge graph, temporal layer).
    """

    def __init__(self,
                 vector_store: VectorStore,
                 knowledge_graph: KnowledgeGraph,
                 temporal_layer: TemporalLayer,
                 embedding_model: EmbeddingModel):
        """
        Initializes the MemoryManager with instances of the core memory components.

        Args:
            vector_store: An instance of VectorStore for managing vector embeddings.
            knowledge_graph: An instance of KnowledgeGraph for managing semantic relationships.
            temporal_layer: An instance of TemporalLayer for managing temporal metadata and versions.
            embedding_model: An instance of EmbeddingModel for generating embeddings.
        """
        if not all([vector_store, knowledge_graph, temporal_layer, embedding_model]):
            raise ValueError("All core memory components (VectorStore, KnowledgeGraph, TemporalLayer, EmbeddingModel) must be provided.")

        self.vs = vector_store
        self.kg = knowledge_graph
        self.tl = temporal_layer
        self.embedder = embedding_model
        logger.info("MemoryManager initialized successfully.")

    def add_knowledge(self, content: str, metadata: Optional[Dict[str, Any]] = None) -> Optional[Tuple[str, str]]:
        """
        Adds a new piece of knowledge to the memory system.

        This involves:
        1. Creating a new node in the Knowledge Graph to store the content.
        2. Generating an embedding for the content.
        3. Adding the embedding to the Vector Store, linked to the KG node.
        4. Updating the KG node with the Vector Store ID.
        5. Recording creation events in the Temporal Layer for both KG node and vector embedding.

        Args:
            content: The raw text content of the knowledge.
            metadata: Optional dictionary of additional metadata for the knowledge item.

        Returns:
            A tuple (graph_node_id, vector_id) if successful, None otherwise.
        """
        if not content:
            logger.warning("Attempted to add empty content to memory.")
            return None

        graph_node_id = None
        vector_id = None
        try:
            # 1. Generate a unique ID for the content item (will be used as graph_node_id)
            content_uuid = str(uuid.uuid4())

            # 2. Add node to Knowledge Graph
            kg_properties = {"content": content, "type": "text_chunk", "status": "active", **(metadata or {})}
            graph_node_id = self.kg.add_node(node_id=content_uuid, properties=kg_properties)
            if not graph_node_id:
                raise RuntimeError("Failed to add node to KnowledgeGraph.")

            # 3. Generate embedding
            embedding = self.embedder.generate_embedding(content)
            if not embedding:
                raise RuntimeError("Failed to generate embedding.")

            # 4. Add embedding to Vector Store
            # Link vector embedding metadata to its corresponding graph node ID
            vector_metadata = {
                "graph_node_id": graph_node_id,
                "content_preview": content[:200] + "..." if len(content) > 200 else content,
                "created_at": datetime.utcnow().isoformat()
            }
            vector_id = self.vs.add_embedding(embedding, metadata=vector_metadata)
            if not vector_id:
                raise RuntimeError("Failed to add embedding to VectorStore.")

            # 5. Update Knowledge Graph node with the vector_id
            self.kg.update_node(graph_node_id, {"vector_id": vector_id})

            # 6. Record creation events in the Temporal Layer
            self.tl.record_creation("graph_node", graph_node_id,
                                    {"source": "MemoryManager.add_knowledge", "vector_id": vector_id})
            self.tl.record_creation("vector_embedding", vector_id,
                                    {"source": "MemoryManager.add_knowledge", "graph_node_id": graph_node_id})

            logger.info(f"Successfully added knowledge item {graph_node_id} (vector_id: {vector_id}).")
            return graph_node_id, vector_id

        except Exception as e:
            logger.error(f"Error adding knowledge: {e}", exc_info=True)
            # Basic rollback logic: attempt to delete partially created entities if an error occurs
            if graph_node_id:
                try:
                    self.kg.delete_node(graph_node_id)
                    self.tl.record_deletion("graph_node", graph_node_id, {"reason": "add_failure_rollback"})
                except Exception as del_e:
                    logger.error(f"Failed to rollback graph node {graph_node_id}: {del_e}")
            if vector_id:
                try:
                    self.vs.delete_embedding(vector_id)
                    self.tl.record_deletion("vector_embedding", vector_id, {"reason": "add_failure_rollback"})
                except Exception as del_e:
                    logger.error(f"Failed to rollback vector embedding {vector_id}: {del_e}")
            return None

    def retrieve_knowledge(self,
                           query: str,
                           top_k: int = 5,
                           time_filter: Optional[Dict[str, Any]] = None,
                           graph_query_params: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Retrieves relevant knowledge from the memory system.

        This combines vector similarity search with graph-based contextual retrieval
        and temporal filtering.

        Args:
            query: The natural language query.
            top_k: The maximum number of relevant items to retrieve from the vector store.
            time_filter: Optional dictionary with 'start_time' and 'end_time' (datetime objects)
                         to filter results by recency/temporal validity.
            graph_query_params: Optional dictionary for specific graph query parameters
                                (e.g., relationship types, node properties to prioritize).

        Returns:
            A list of dictionaries, where each dictionary represents a retrieved knowledge item
            and includes its content, metadata, and temporal information.
        """
        if not query:
            logger.warning("Attempted to retrieve knowledge with an empty query.")
            return []

        retrieved_items = []
        try:
            # 1. Generate query embedding
            query_embedding = self.embedder.generate_embedding(query)
            if not query_embedding:
                logger.warning("Failed to generate embedding for query.")
                return []

            # 2. Retrieve similar embeddings from Vector Store
            # Returns list of (vector_id, metadata), where metadata includes graph_node_id
            vector_results = self.vs.retrieve_similar(query_embedding, top_k=top_k)
            logger.debug(f"Vector store retrieved {len(vector_results)} initial results.")

            # Collect graph_node_ids for further processing and filtering
            candidate_graph_node_ids = []
            vector_id_to_metadata_map = {}
            for vec_id, vec_meta in vector_results:
                graph_node_id = vec_meta.get("graph_node_id")
                if graph_node_id:
                    candidate_graph_node_ids.append(graph_node_id)
                    vector_id_to_metadata_map[vec_id] = vec_meta

            # 3. Apply temporal filtering if specified
            if time_filter and candidate_graph_node_ids:
                start_time = time_filter.get("start_time")
                end_time = time_filter.get("end_time")
                if start_time or end_time:
                    candidate_graph_node_ids = self.tl.filter_by_time(
                        candidate_graph_node_ids, start_time=start_time, end_time=end_time
                    )
                logger.debug(f"After temporal filtering, {len(candidate_graph_node_ids)} graph nodes remain.")

            # 4. Fetch full content and enrich with graph & temporal data
            for graph_node_id in candidate_graph_node_ids:
                node_data = self.kg.get_node(graph_node_id)
                if not node_data:
                    logger.warning(f"KnowledgeGraph node {graph_node_id} not found after retrieval stages.")
                    continue

                # Get associated vector_id to link back to vector_results metadata if needed
                associated_vector_id = node_data.get("vector_id")
                
                # Get temporal metadata for the current state of the node
                temporal_records = self.tl.get_temporal_metadata("graph_node", graph_node_id)
                latest_temporal_info = {}
                if temporal_records:
                    # Sort by timestamp to get the latest state
                    latest_record = sorted(temporal_records, key=lambda x: x['timestamp'], reverse=True)[0]
                    latest_temporal_info = {
                        "last_updated_at": latest_record['timestamp'].isoformat(),
                        "status": latest_record['event_type'],
                        "temporal_metadata": latest_record['metadata']
                    }

                # Combine information
                item = {
                    "id": graph_node_id,
                    "content": node_data.get("content"),
                    "type": node_data.get("type", "unknown"),
                    "kg_properties": node_data,
                    "vector_metadata": vector_id_to_metadata_map.get(associated_vector_id, {}),
                    "temporal_info": latest_temporal_info,
                }
                retrieved_items.append(item)
            
            # 5. Potentially add graph-specific contextual expansion (e.g., neighbor nodes)
            # This logic depends heavily on desired retrieval strategy and KnowledgeGraph's query capabilities.
            if graph_query_params:
                # Example: Query graph for nodes semantically related to initial results
                for item in retrieved_items:
                    contextual_nodes = self.kg.query_graph(item["content"], filters=graph_query_params)
                    item["contextual_kg_results"] = contextual_nodes
            
            logger.info(f"Retrieved {len(retrieved_items)} knowledge items for query '{query}'.")
            return retrieved_items

        except Exception as e:
            logger.error(f"Error retrieving knowledge for query '{query}': {e}", exc_info=True)
            return []

    def update_knowledge(self,
                         graph_node_id: str,
                         new_content: Optional[str] = None,
                         new_metadata: Optional[Dict[str, Any]] = None) -> bool:
        """
        Updates an existing piece of knowledge identified by its graph_node_id.

        This involves:
        1. Fetching current node properties to get the associated vector ID.
        2. Updating the content and/or metadata in the Knowledge Graph.
        3. Re-embedding the new content (if provided) and updating the Vector Store.
        4. Recording an update event in the Temporal Layer for both KG node and vector embedding.

        Args:
            graph_node_id: The ID of the knowledge item (KG node) to update.
            new_content: The new text content for the knowledge item. If None, content is not updated.
            new_metadata: A dictionary of new metadata to merge with existing metadata.

        Returns:
            True if the update was successful, False otherwise.
        """
        if not graph_node_id:
            logger.warning("Attempted to update knowledge with an empty graph_node_id.")
            return False

        try:
            current_node_properties = self.kg.get_node(graph_node_id)
            if not current_node_properties:
                logger.warning(f"Knowledge item with graph_node_id '{graph_node_id}' not found for update.")
                return False

            current_content = current_node_properties.get("content", "")
            old_vector_id = current_node_properties.get("vector_id")

            updated_content = new_content if new_content is not None else current_content
            updated_kg_properties = current_node_properties.copy()
            updated_kg_properties.update(new_metadata or {})
            updated_kg_properties["content"] = updated_content # Ensure content is updated
            updated_kg_properties["status"] = "active" # Mark as active upon update

            # 1. Update Knowledge Graph node
            self.kg.update_node(graph_node_id, updated_kg_properties)
            logger.debug(f"KnowledgeGraph node {graph_node_id} updated.")

            # 2. Re-embed and update Vector Store if content changed or if forced by strategy
            # A common strategy would be to re-encode if new_content is provided OR if a flag in new_metadata suggests it (e.g., from drift_detector)
            if new_content is not None or new_metadata and new_metadata.get("re_encode_required"):
                new_embedding = self.embedder.generate_embedding(updated_content)
                if not new_embedding:
                    raise RuntimeError("Failed to generate new embedding for updated content.")

                vector_update_metadata = {
                    "graph_node_id": graph_node_id,
                    "content_preview": updated_content[:200] + "..." if len(updated_content) > 200 else updated_content,
                    "last_updated_at": datetime.utcnow().isoformat()
                }
                
                if old_vector_id:
                    self.vs.update_embedding(old_vector_id, new_embedding, new_metadata=vector_update_metadata)
                else:
                    # If somehow vector_id was lost, add a new one and link it
                    new_vector_id = self.vs.add_embedding(new_embedding, metadata=vector_update_metadata)
                    self.kg.update_node(graph_node_id, {"vector_id": new_vector_id}) # Re-establish link
                    old_vector_id = new_vector_id # Use the new ID for temporal logging
                logger.debug(f"VectorStore embedding {old_vector_id} updated.")

            # 3. Record update events in the Temporal Layer
            self.tl.record_update("graph_node", graph_node_id,
                                  metadata={"old_content_preview": current_content[:100],
                                            "new_content_preview": updated_content[:100],
                                            "vector_id": old_vector_id,
                                            "metadata_changed": bool(new_metadata)})
            if old_vector_id: # Only record if a vector ID was actually involved
                self.tl.record_update("vector_embedding", old_vector_id,
                                      metadata={"graph_node_id": graph_node_id})

            logger.info(f"Successfully updated knowledge item {graph_node_id}.")
            return True

        except Exception as e:
            logger.error(f"Error updating knowledge item {graph_node_id}: {e}", exc_info=True)
            return False

    def delete_knowledge(self, graph_node_id: str) -> bool:
        """
        Deletes a piece of knowledge identified by its graph_node_id from the memory system.

        This involves:
        1. Fetching the node to get its associated vector ID.
        2. Deleting the embedding from the Vector Store.
        3. Deleting the node (and its associated edges) from the Knowledge Graph.
        4. Recording deletion events in the Temporal Layer for both KG node and vector embedding.

        Args:
            graph_node_id: The ID of the knowledge item (KG node) to delete.

        Returns:
            True if the deletion was successful, False otherwise.
        """
        if not graph_node_id:
            logger.warning("Attempted to delete knowledge with an empty graph_node_id.")
            return False

        try:
            current_node_properties = self.kg.get_node(graph_node_id)
            if not current_node_properties:
                logger.warning(f"Knowledge item with graph_node_id '{graph_node_id}' not found for deletion. Skipping.")
                return True # Already gone or never existed, consider it "deleted"

            vector_id_to_delete = current_node_properties.get("vector_id")

            # 1. Delete from Vector Store
            if vector_id_to_delete:
                self.vs.delete_embedding(vector_id_to_delete)
                self.tl.record_deletion("vector_embedding", vector_id_to_delete,
                                        {"source": "MemoryManager.delete_knowledge", "graph_node_id": graph_node_id})
                logger.debug(f"VectorStore embedding {vector_id_to_delete} deleted.")
            else:
                logger.warning(f"No associated vector_id found for graph_node_id {graph_node_id} during deletion.")

            # 2. Delete from Knowledge Graph
            self.kg.delete_node(graph_node_id)
            self.tl.record_deletion("graph_node", graph_node_id,
                                    {"source": "MemoryManager.delete_knowledge", "vector_id": vector_id_to_delete})
            logger.debug(f"KnowledgeGraph node {graph_node_id} deleted.")

            logger.info(f"Successfully deleted knowledge item {graph_node_id}.")
            return True

        except Exception as e:
            logger.error(f"Error deleting knowledge item {graph_node_id}: {e}", exc_info=True)
            return False

    def add_relationship(self, source_node_id: str, target_node_id: str, relationship_type: str, properties: Optional[Dict] = None) -> Optional[str]:
        """Adds a relationship between two existing knowledge graph nodes."""
        if not all([source_node_id, target_node_id, relationship_type]):
            logger.warning("Attempted to add relationship with missing source, target, or type.")
            return None
        try:
            edge_id = self.kg.add_edge(source_node_id, target_node_id, relationship_type, properties)
            if edge_id:
                self.tl.record_creation("graph_edge", edge_id, {"source": source_node_id, "target": target_node_id, "type": relationship_type, "properties": properties})
                logger.info(f"Added relationship {relationship_type} between {source_node_id} and {target_node_id}.")
            return edge_id
        except Exception as e:
            logger.error(f"Error adding relationship: {e}", exc_info=True)
            return None

    def get_knowledge_item(self, graph_node_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieves a single knowledge item by its graph_node_id, including full KG properties
        and temporal metadata.
        """
        if not graph_node_id:
            logger.warning("Attempted to get knowledge item with an empty graph_node_id.")
            return None
        try:
            node_data = self.kg.get_node(graph_node_id)
            if not node_data:
                logger.info(f"Knowledge item with graph_node_id '{graph_node_id}' not found.")
                return None
            
            temporal_records = self.tl.get_temporal_metadata("graph_node", graph_node_id)
            latest_temporal_info = {}
            if temporal_records:
                # Sort by timestamp to get the latest state
                latest_record = sorted(temporal_records, key=lambda x: x['timestamp'], reverse=True)[0]
                latest_temporal_info = {
                    "last_updated_at": latest_record['timestamp'].isoformat(),
                    "status": latest_record['event_type'],
                    "temporal_metadata": latest_record['metadata']
                }
            
            # Optionally, retrieve vector metadata if the link exists
            vector_id = node_data.get("vector_id")
            vector_metadata = {}
            if vector_id:
                # In a real VectorStore, you might have a method like get_embedding_metadata(vector_id)
                # For this prototype, we'll assume metadata is sufficient from initial vector_store.add_embedding.
                # If vector_store.retrieve_similar returns metadata, a direct fetch method would be needed here.
                pass 

            return {
                "id": graph_node_id,
                "content": node_data.get("content"),
                "type": node_data.get("type", "unknown"),
                "kg_properties": node_data,
                "vector_metadata": vector_metadata, # This would be populated by a real VS metadata fetch
                "temporal_info": latest_temporal_info,
            }
        except Exception as e:
            logger.error(f"Error retrieving single knowledge item {graph_node_id}: {e}", exc_info=True)
            return None