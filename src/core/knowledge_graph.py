```python
import networkx as nx
from typing import Dict, Any, List, Optional

class KnowledgeGraph:
    """
    Implements a dynamic graph structure using NetworkX for entities and relationships.
    Graph nodes and edges are designed to be linked to temporal metadata,
    typically through a 'temporal_layer_id' property.
    """

    def __init__(self):
        """
        Initializes an empty directed knowledge graph.
        """
        self.graph = nx.DiGraph()

    def add_node(self, node_id: str, properties: Optional[Dict[str, Any]] = None) -> bool:
        """
        Adds a node to the graph. If the node already exists, its properties are updated.
        Properties can include a 'temporal_layer_id' to link to the TemporalLayer.

        Args:
            node_id (str): Unique identifier for the node.
            properties (Optional[Dict[str, Any]]): Dictionary of properties for the node.

        Returns:
            bool: True if the node was added/updated, False otherwise.

        Raises:
            TypeError: If node_id is not a string or properties is not a dictionary.
        """
        if properties is None:
            properties = {}

        if not isinstance(node_id, str):
            raise TypeError("node_id must be a string.")
        if not isinstance(properties, dict):
            raise TypeError("properties must be a dictionary.")

        try:
            if self.graph.has_node(node_id):
                # Update existing node's properties
                self.graph.nodes[node_id].update(properties)
            else:
                # Add new node with properties
                self.graph.add_node(node_id, **properties)
            return True
        except Exception as e:
            print(f"KnowledgeGraph Error: Failed to add/update node '{node_id}'. Details: {e}")
            return False

    def get_node(self, node_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieves a node's properties.

        Args:
            node_id (str): Unique identifier for the node.

        Returns:
            Optional[Dict[str, Any]]: A dictionary of the node's properties, or None if not found.

        Raises:
            TypeError: If node_id is not a string.
        """
        if not isinstance(node_id, str):
            raise TypeError("node_id must be a string.")

        return self.graph.nodes.get(node_id)

    def update_node(self, node_id: str, new_properties: Dict[str, Any]) -> bool:
        """
        Updates properties of an existing node.

        Args:
            node_id (str): Unique identifier for the node.
            new_properties (Dict[str, Any]): Dictionary of new properties to update.

        Returns:
            bool: True if the node was updated, False if not found or an error occurred.

        Raises:
            TypeError: If node_id is not a string or new_properties is not a dictionary.
        """
        if not isinstance(node_id, str):
            raise TypeError("node_id must be a string.")
        if not isinstance(new_properties, dict):
            raise TypeError("new_properties must be a dictionary.")

        if self.graph.has_node(node_id):
            try:
                self.graph.nodes[node_id].update(new_properties)
                return True
            except Exception as e:
                print(f"KnowledgeGraph Error: Failed to update node '{node_id}'. Details: {e}")
                return False
        return False  # Node not found

    def delete_node(self, node_id: str) -> bool:
        """
        Deletes a node and all its incident edges from the graph.

        Args:
            node_id (str): Unique identifier for the node.

        Returns:
            bool: True if the node was deleted, False if not found or an error occurred.

        Raises:
            TypeError: If node_id is not a string.
        """
        if not isinstance(node_id, str):
            raise TypeError("node_id must be a string.")

        if self.graph.has_node(node_id):
            try:
                self.graph.remove_node(node_id)
                return True
            except Exception as e:
                print(f"KnowledgeGraph Error: Failed to delete node '{node_id}'. Details: {e}")
                return False
        return False  # Node not found

    def add_edge(self, source_id: str, target_id: str, relation_type: str, properties: Optional[Dict[str, Any]] = None) -> bool:
        """
        Adds an edge (relationship) between two nodes. If the edge already exists,
        its properties are updated. Nodes must exist before adding an edge between them,
        or they will be added automatically without specific properties.
        Properties can include a 'temporal_layer_id'.

        Args:
            source_id (str): Identifier for the source node.
            target_id (str): Identifier for the target node.
            relation_type (str): The type of relationship (e.g., "HAS_PROPERTY", "RELATED_TO").
            properties (Optional[Dict[str, Any]]): Dictionary of properties for the edge.

        Returns:
            bool: True if the edge was added/updated, False otherwise.

        Raises:
            TypeError: If source_id, target_id, relation_type are not strings, or properties is not a dictionary.
        """
        if properties is None:
            properties = {}
        
        # Add relation_type as a primary edge property
        properties['type'] = relation_type 

        if not all(isinstance(arg, str) for arg in [source_id, target_id, relation_type]):
            raise TypeError("source_id, target_id, and relation_type must be strings.")
        if not isinstance(properties, dict):
            raise TypeError("properties must be a dictionary.")

        # Ensure nodes exist, adding them without properties if they don't
        if not self.graph.has_node(source_id):
            self.add_node(source_id)
        if not self.graph.has_node(target_id):
            self.add_node(target_id)

        try:
            # NetworkX add_edge automatically updates attributes if the edge exists
            self.graph.add_edge(source_id, target_id, **properties)
            return True
        except Exception as e:
            print(f"KnowledgeGraph Error: Failed to add/update edge ({source_id}-{relation_type}->{target_id}). Details: {e}")
            return False

    def get_edge(self, source_id: str, target_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieves an edge's properties.

        Args:
            source_id (str): Identifier for the source node.
            target_id (str): Identifier for the target node.

        Returns:
            Optional[Dict[str, Any]]: A dictionary of the edge's properties, or None if not found.

        Raises:
            TypeError: If source_id or target_id are not strings.
        """
        if not all(isinstance(arg, str) for arg in [source_id, target_id]):
            raise TypeError("source_id and target_id must be strings.")

        return self.graph.get_edge_data(source_id, target_id)

    def update_edge(self, source_id: str, target_id: str, new_properties: Dict[str, Any]) -> bool:
        """
        Updates properties of an existing edge.

        Args:
            source_id (str): Identifier for the source node.
            target_id (str): Identifier for the target node.
            new_properties (Dict[str, Any]): Dictionary of new properties to update.

        Returns:
            bool: True if the edge was updated, False if not found or an error occurred.

        Raises:
            TypeError: If source_id or target_id are not strings, or new_properties is not a dictionary.
        """
        if not all(isinstance(arg, str) for arg in [source_id, target_id]):
            raise TypeError("source_id and target_id must be strings.")
        if not isinstance(new_properties, dict):
            raise TypeError("new_properties must be a dictionary.")

        if self.graph.has_edge(source_id, target_id):
            try:
                self.graph[source_id][target_id].update(new_properties)
                return True
            except Exception as e:
                print(f"KnowledgeGraph Error: Failed to update edge ({source_id}-{target_id}). Details: {e}")
                return False
        return False  # Edge not found

    def delete_edge(self, source_id: str, target_id: str) -> bool:
        """
        Deletes an edge from the graph.

        Args:
            source_id (str): Identifier for the source node.
            target_id (str): Identifier for the target node.

        Returns:
            bool: True if the edge was deleted, False if not found or an error occurred.

        Raises:
            TypeError: If source_id or target_id are not strings.
        """
        if not all(isinstance(arg, str) for arg in [source_id, target_id]):
            raise TypeError("source_id and target_id must be strings.")

        if self.graph.has_edge(source_id, target_id):
            try:
                self.graph.remove_edge(source_id, target_id)
                return True
            except Exception as e:
                print(f"KnowledgeGraph Error: Failed to delete edge ({source_id}-{target_id}). Details: {e}")
                return False
        return False  # Edge not found

    def get_neighbors(self, node_id: str) -> List[Dict[str, Any]]:
        """
        Retrieves all immediate neighbors of a node, including direction and edge properties.

        Args:
            node_id (str): The ID of the central node.

        Returns:
            List[Dict[str, Any]]: A list of dictionaries, each containing
                                  'neighbor_id', 'direction' (in/out), 'edge_properties',
                                  and 'neighbor_properties'.
                                  Returns an empty list if the node doesn't exist or has no neighbors.

        Raises:
            TypeError: If node_id is not a string.
        """
        if not isinstance(node_id, str):
            raise TypeError("node_id must be a string.")

        neighbors_info = []
        if not self.graph.has_node(node_id):
            return neighbors_info

        # Outgoing edges (from node_id to target_id)
        for target_id, edge_attrs in self.graph[node_id].items():
            neighbors_info.append({
                'neighbor_id': target_id,
                'direction': 'out',
                'edge_properties': edge_attrs,
                'neighbor_properties': self.get_node(target_id)
            })

        # Incoming edges (from source_id to node_id)
        for source_id, _, edge_attrs in self.graph.in_edges(node_id, data=True):
            neighbors_info.append({
                'neighbor_id': source_id,
                'direction': 'in',
                'edge_properties': edge_attrs,
                'neighbor_properties': self.get_node(source_id)
            })
        return neighbors_info

    def find_paths(self, source_id: str, target_id: str, max_length: Optional[int] = None) -> List[List[str]]:
        """
        Finds all simple paths between a source and a target node.

        Args:
            source_id (str): The ID of the source node.
            target_id (str): The ID of the target node.
            max_length (Optional[int]): The maximum length of paths to find.

        Returns:
            List[List[str]]: A list of paths, where each path is a list of node IDs.
                             Returns an empty list if no paths are found or nodes don't exist.

        Raises:
            TypeError: If source_id or target_id are not strings, or max_length is not an int or None.
        """
        if not all(isinstance(arg, str) for arg in [source_id, target_id]):
            raise TypeError("source_id and target_id must be strings.")
        if max_length is not None and not isinstance(max_length, int):
            raise TypeError("max_length must be an integer or None.")

        if not self.graph.has_node(source_id) or not self.graph.has_node(target_id):
            return []

        try:
            # nx.all_simple_paths returns a generator
            paths_generator = nx.all_simple_paths(self.graph, source_id, target_id, cutoff=max_length)
            return list(paths_generator)
        except nx.NetworkXNoPath:
            return [] # No path found is not an error for this function
        except Exception as e:
            print(f"KnowledgeGraph Error: Failed to find paths between '{source_id}' and '{target_id}'. Details: {e}")
            return []

    def search_nodes(self, property_key: str, property_value: Any) -> List[Dict[str, Any]]:
        """
        Searches for nodes that have a specific property key-value pair.

        Args:
            property_key (str): The key of the property to search for.
            property_value (Any): The value of the property to match.

        Returns:
            List[Dict[str, Any]]: A list of dictionaries, each containing 'node_id' and 'properties'.

        Raises:
            TypeError: If property_key is not a string.
        """
        if not isinstance(property_key, str):
            raise TypeError("property_key must be a string.")

        found_nodes = []
        for node_id, properties in self.graph.nodes(data=True):
            if property_key in properties and properties[property_key] == property_value:
                found_nodes.append({'node_id': node_id, 'properties': properties})
        return found_nodes

    def search_edges(self, property_key: str, property_value: Any) -> List[Dict[str, Any]]:
        """
        Searches for edges that have a specific property key-value pair.

        Args:
            property_key (str): The key of the property to search for.
            property_value (Any): The value of the property to match.

        Returns:
            List[Dict[str, Any]]: A list of dictionaries, each containing 'source_id', 'target_id', and 'properties'.

        Raises:
            TypeError: If property_key is not a string.
        """
        if not isinstance(property_key, str):
            raise TypeError("property_key must be a string.")

        found_edges = []
        for source, target, properties in self.graph.edges(data=True):
            if property_key in properties and properties[property_key] == property_value:
                found_edges.append({'source_id': source, 'target_id': target, 'properties': properties})
        return found_edges

    def get_all_nodes(self) -> List[Dict[str, Any]]:
        """
        Retrieves all nodes in the graph with their properties.

        Returns:
            List[Dict[str, Any]]: A list of dictionaries, each containing 'node_id' and 'properties'.
        """
        return [{'node_id': node_id, 'properties': properties} for node_id, properties in self.graph.nodes(data=True)]

    def get_all_edges(self) -> List[Dict[str, Any]]:
        """
        Retrieves all edges in the graph with their properties.

        Returns:
            List[Dict[str, Any]]: A list of dictionaries, each containing 'source_id', 'target_id', and 'properties'.
        """
        return [{'source_id': source, 'target_id': target, 'properties': properties} for source, target, properties in self.graph.edges(data=True)]

```