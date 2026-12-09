import json
import time
import warnings
from collections import defaultdict
from typing import Dict, List

import networkx as nx
import numpy as np
import scipy.sparse as sp
import torch
import json_repair
from sentence_transformers import SentenceTransformer
from scipy.spatial.distance import cdist
from sklearn.metrics.pairwise import cosine_similarity

from utils import call_llm_api
from utils.logger import logger


warnings.filterwarnings('ignore')

try:
    from config import get_config
except ImportError:
    get_config = None


def deterministic_kmeans(points, count):
    """Use the same center initialization and assignment order as the JVM port."""
    best_labels, best_loss = None, float("inf")
    stride = (len(points) + 4) // 5
    def assign(centers, measure_loss=False):
        labels = np.empty(len(points), dtype=np.intp)
        loss = 0.0
        batch_size = max(1, min(1024, 1_000_000 // len(centers)))
        for start in range(0, len(points), batch_size):
            distances = cdist(points[start:start + batch_size], centers, "sqeuclidean")
            closest = distances.argmin(axis=1)
            labels[start:start + len(closest)] = closest
            if measure_loss:
                for distance in distances[np.arange(len(closest)), closest]:
                    loss += float(distance)
        return labels, loss

    for attempt in range(5):
        seeds = [(42 + attempt * stride) % len(points)]
        nearest = cdist(points, points[seeds], "sqeuclidean")[:, 0]
        while len(seeds) < count:
            seeds.append(int(nearest.argmax()))
            nearest = np.minimum(nearest, cdist(points, points[seeds[-1:]], "sqeuclidean")[:, 0])

        centers = points[seeds].copy()
        previous = None
        for _ in range(300):
            labels, _ = assign(centers)
            if previous is not None and np.array_equal(previous, labels):
                break
            previous = labels
            sums = np.zeros_like(centers)
            np.add.at(sums, labels, points)
            sizes = np.bincount(labels, minlength=count)
            active = sizes > 0
            centers[active] = sums[active] / sizes[active, None]

        labels, loss = assign(centers, measure_loss=True)
        if loss < best_loss:
            best_labels, best_loss = labels, loss
    return best_labels


class FastTreeComm:
    def __init__(self, graph, embedding_model="all-MiniLM-L6-v2", struct_weight=0.3, config=None):
        """
        :param graph: Input graph (NetworkX DiGraph)
        :param embedding_model: Sentence embedding model
        :param struct_weight: Structural similarity weight (float between 0 and 1)
        :param config: Configuration object (optional)
        """
        if config is None and get_config is not None:
            try:
                config = get_config()
            except Exception:
                config = None
        self.config = config
        self.graph = graph

        if config:
            embedding_model = embedding_model or config.tree_comm.embedding_model
            struct_weight = struct_weight if struct_weight != 0.3 else config.tree_comm.struct_weight
        
        self.model = SentenceTransformer(embedding_model)
        self.semantic_cache = {}
        self.struct_weight = struct_weight
        self.node_list = list(graph.nodes())
        self.node_names = {n: graph.nodes[n]["properties"]["name"] for n in graph.nodes()}
        self.neighbor_cache = {n: set(graph.neighbors(n)) for n in graph.nodes()}
        self.edge_relations = {(u, v): data.get("relation", "related_to") 
                          for u, v, data in graph.edges(data=True)}
        
        self.triple_strings_cache = {}
        self.degree_cache = {n: self.graph.degree(n) for n in self.node_list}

        self.adjacency_sparse = self._build_sparse_adjacency()

        self._precompute_all_triples()
        
        self.llm_client = call_llm_api.LLMCompletionCall()

    def _build_sparse_adjacency(self):
        n = len(self.node_list)
        node_to_idx = {node: i for i, node in enumerate(self.node_list)}
        row, col = [], []
        
        for node in self.node_list:
            i = node_to_idx[node]
            for neighbor in self.graph.neighbors(node):
                if neighbor in node_to_idx:
                    j = node_to_idx[neighbor]
                    row.append(i)
                    col.append(j)
        
        data = [1] * len(row)
        return sp.csr_matrix((data, (row, col)), shape=(n, n))

    def _precompute_all_triples(self):
        for node_id in self.node_list:
            self.triple_strings_cache[node_id] = self._get_triple_strings(node_id)
        
        return

    def _get_triple_strings(self, node_id):
        """extract all neighbors for one node, enhance the structural perception with 1-hop neighbors"""
        if node_id in self.triple_strings_cache:
            return self.triple_strings_cache[node_id]
            
        node_name = self.graph.nodes[node_id]["properties"]["name"]
        triples = []
        
        for neighbor in self.graph.neighbors(node_id):
            rel = self.graph.edges[node_id, neighbor, 0].get("relation", "related_to")
            neighbor_name = self.graph.nodes[neighbor]["properties"]["name"]
            triples.append(f"{node_name} {rel} {neighbor_name}")
            
        result = list(dict.fromkeys(triples))
        self.triple_strings_cache[node_id] = result
        return result

    def get_triple_embedding(self, node_id):
        """leverage triple-level embedding to represent one node"""
        if node_id not in self.semantic_cache:
            triples = self.triple_strings_cache.get(node_id, [])
            text = ", ".join(triples) if triples else self.graph.nodes[node_id]["properties"]["name"]
            self.semantic_cache[node_id] = self.model.encode(text)
        return self.semantic_cache[node_id]
    
    def get_triple_embeddings_batch(self, node_ids):
        """Batch processing for GPU acceleration with optimized caching"""
        uncached_ids = [nid for nid in node_ids if nid not in self.semantic_cache]
        
        if uncached_ids:
            texts = []
            for nid in uncached_ids:
                triples = self.triple_strings_cache.get(nid, [])
                text = " ".join(triples) if triples else self.node_names[nid]
                texts.append(text)
            
            with torch.no_grad():
                embeddings = self.model.encode(texts, convert_to_tensor=True, batch_size=128)
                
            for nid, emb in zip(uncached_ids, embeddings):
                self.semantic_cache[nid] = emb.cpu().numpy()
        return np.array([self.semantic_cache[nid] for nid in node_ids])

    def _compute_jaccard_matrix_vectorized(self, level_nodes):

        node_to_idx = {node: i for i, node in enumerate(self.node_list)}
        level_indices = [node_to_idx[node] for node in level_nodes if node in node_to_idx]

        if not level_indices:
            return np.zeros((len(level_nodes), len(level_nodes)))

        sub_adj = self.adjacency_sparse[level_indices][:, level_indices]
        intersection = sub_adj.dot(sub_adj.T).toarray()
        row_sums = np.array(sub_adj.sum(axis=1)).flatten()

        union = row_sums[:, None] + row_sums - intersection
        jaccard_matrix = intersection / (union + 1e-9)
        np.fill_diagonal(jaccard_matrix, 1.0)

        return jaccard_matrix

    def _compute_sim_matrix(self, level_nodes):
        start_time = time.time()
        
        node_count = len(level_nodes)
        if node_count <= 1:
            return np.eye(node_count)

        embeddings = self.get_triple_embeddings_batch(level_nodes).astype(np.float64)
        norms = np.linalg.norm(embeddings, axis=1)
        semantic_sim_matrix = (embeddings @ embeddings.T) / (np.outer(norms, norms) + 1e-9)

        structural_sim_matrix = self._compute_jaccard_matrix_vectorized(level_nodes)
        
        sim_matrix = (self.struct_weight * structural_sim_matrix + 
                     (1 - self.struct_weight) * semantic_sim_matrix)
        return sim_matrix

    def _fast_clustering(self, level_nodes, n_clusters=None):
        if len(level_nodes) <= 2 or n_clusters == 1:
            return {0: level_nodes}

        points = self.get_triple_embeddings_batch(level_nodes).astype(np.float64)
        if n_clusters is None:
            n_clusters = min(max(2, len(level_nodes) // 10), len(level_nodes) // 2, 200)
        n_clusters = min(n_clusters, len(np.unique(points, axis=0)))
        if n_clusters <= 1:
            return {0: level_nodes}

        groups = defaultdict(list)
        for node, label in zip(level_nodes, deterministic_kmeans(points, n_clusters)):
            groups[int(label)].append(node)
        return dict(groups)

    def detect_communities(self, level_nodes, max_iter=1, merge_threshold=0.5, max_total_communities=None):
        if not level_nodes:
            return {}
        if max_total_communities is None:
            configured = getattr(getattr(self.config, "tree_comm", None), "max_total_communities", None)
            max_total_communities = configured if configured is not None else min(max(5, len(level_nodes) // 3), 200)

        count = min(max(2, len(level_nodes) // 10), max(1, len(level_nodes) // 2), 200, max_total_communities)
        initial_clusters = sorted(self._fast_clustering(level_nodes, count).values(), key=len, reverse=True)
        communities = []
        for index, cluster in enumerate(initial_clusters):
            slots = max_total_communities - len(communities) - (len(initial_clusters) - index - 1)
            refined = self._refine_cluster(cluster, max_iter, merge_threshold) if len(cluster) > 3 and slots > 1 else [cluster]
            communities.extend(refined if len(refined) <= slots else [cluster])
        communities.sort(key=lambda members: (-len(members), self.node_names[members[0]]))
        return dict(enumerate(communities))

    def _refine_cluster(self, cluster_nodes, max_iter, merge_threshold):
        clusters = list(self._fast_clustering(cluster_nodes).values())
        threshold = max(0.5, merge_threshold)

        for _ in range(max_iter):
            if len(clusters) <= 1:
                break
            centers = [self._compute_community_center(cluster) for cluster in clusters]
            similarities = self._compute_sim_matrix(centers)
            candidates = [
                (similarities[left, right], left, right)
                for left in range(len(clusters))
                for right in range(left + 1, len(clusters))
                if similarities[left, right] >= threshold and len(clusters[left]) + len(clusters[right]) <= 100
            ]
            if not candidates:
                break
            merged = set()
            next_clusters = []
            for _, left, right in sorted(candidates, key=lambda item: item[0], reverse=True):
                if left not in merged and right not in merged:
                    next_clusters.append(clusters[left] + clusters[right])
                    merged.update((left, right))
            next_clusters.extend(cluster for index, cluster in enumerate(clusters) if index not in merged)
            clusters = next_clusters
        return clusters

    def _compute_community_center(self, community_nodes):
        """Compute community center using the top keyword as the center node"""
        if len(community_nodes) == 1:
            return community_nodes[0]
        return self.extract_keywords_from_community(community_nodes)[0]

    def _build_batch_prompt(self, community_batch):
        batch_data = []
        for comm_id, members in community_batch:
            member_names = [self.node_names[n] for n in members]
            center_node = self._compute_community_center(members)
            center_name = self.node_names[center_node]
            
            comm_info = {
                "id": comm_id,
                "center": center_name,
                "members": member_names[:10], 
                "size": len(members)
            }
            batch_data.append(comm_info)
        
        data = json.dumps(batch_data, ensure_ascii=False, separators=(",", ":"))
        max_words = self.config.tree_comm.summary_max_words if self.config else 99
        return (
            f"Generate names and summaries for the following {len(batch_data)} communities.\n"
            f"Communities data: {data}\n\n"
            "For each community, follow these guidelines:\n"
            "1. Reflect geographic, cultural, or member traits in the name. Use hyphens if needed.\n"
            f"2. Highlight key attributes in at most {max_words} words, in the language of the center node.\n"
            "3. Return a JSON array of objects with id, name, and summary."
        )

    def _call_llm_api_batch(self, content: str) -> List[Dict]:
        if not self.llm_client:
            return []
        response_text = self.llm_client.call_api(content)
        response_json = json_repair.loads(response_text)

        return response_json
        

    def create_super_nodes(self, comm_to_nodes: Dict[str, List[str]], level: int = 4, batch_size: int = 5):
        super_nodes = {}
        communities = [(comm_id, members) for comm_id, members in comm_to_nodes.items() 
                      if len(members) >= 2]
        
        for i in range(0, len(communities), batch_size):
            batch = communities[i:i+batch_size]
            
            if self.llm_client and (not self.config or self.config.tree_comm.enable_summary):
                try:
                    batch_prompt = self._build_batch_prompt(batch)
                    llm_results = self._call_llm_api_batch(batch_prompt)
                    
                    llm_dict = {str(item.get("id", "")): item for item in llm_results}
                except Exception as e:
                    logger.error(f"Batch LLM processing failed: {e}")
                    llm_dict = {}
            else:
                llm_dict = {}
            
            for comm_id, members in batch:
                try:
                    llm_info = llm_dict.get(str(comm_id), {})
                    name = llm_info.get("name")
                    summary = llm_info.get("summary")
                    max_words = self.config.tree_comm.summary_max_words if self.config else 99
                    comm_name = (name.strip() if isinstance(name, str) else "") or f"Community_{comm_id}"
                    comm_summary = (" ".join(summary.split()[:max_words]) if isinstance(summary, str) else "") or f"Community of {len(members)} members"
                    edge_count = self.graph.subgraph(members).number_of_edges()

                    super_node_id = f"comm_{level}_{comm_id}"
                    member_names = [self.node_names[n] for n in members]
                    
                    self.graph.add_node(
                        super_node_id,
                        label="community",
                        level=level,
                        properties={
                            "name": comm_name,
                            "description": comm_summary,
                            "community_id": f"community_{comm_id + 1 if isinstance(comm_id, (int, np.integer)) else comm_id}",
                            "node_count": str(len(members)),
                            "edge_count": str(edge_count),
                            "members": member_names
                        }
                    )
                    
                    for node in members:
                        self.graph.add_edge(node, super_node_id, relation="member_of")
                    
                    super_nodes[super_node_id] = member_names
                    
                except Exception as e:
                    logger.error(f"Error creating super node for community {comm_id}: {e}")
        
        logger.info(f"Created {len(super_nodes)} super nodes")
        return super_nodes

    def extract_keywords_from_community(self, community_nodes: List[str], top_k: int = 5) -> List[str]:
        if len(community_nodes) <= top_k:
            return community_nodes

        structural_scores = {node: self.degree_cache.get(node, 0) for node in community_nodes}
        
        node_embeddings = self.get_triple_embeddings_batch(community_nodes)
        avg_embedding = np.mean(node_embeddings, axis=0)
        
        semantic_scores = cosine_similarity(node_embeddings, [avg_embedding]).flatten()
        
        max_degree = max(structural_scores.values()) if structural_scores else 1
        norm_structural = {n: s / max_degree for n, s in structural_scores.items()}
        norm_semantic = dict(zip(community_nodes, semantic_scores))
        
        combined_scores = {
            node: (self.struct_weight * norm_structural[node] +
                   (1 - self.struct_weight) * norm_semantic[node])
            for node in community_nodes
        }
        
        top_nodes = sorted(community_nodes, key=lambda x: combined_scores[x], reverse=True)[:top_k]
        return top_nodes

    def create_super_nodes_with_keywords(self, comm_to_nodes: Dict[str, List[str]], level: int = 4, batch_size: int = 5):
        super_nodes = self.create_super_nodes(comm_to_nodes, level, batch_size)
        
        keyword_mapping = {}
        for comm_id, members in comm_to_nodes.items():
            if len(members) < 2:
                continue
                
            try:
                keywords = self.extract_keywords_from_community(members)
                super_node_id = f"comm_{level}_{comm_id}"
                
                for keyword in keywords:
                    keyword_node_id = f"kw_{comm_id}_{keyword}"
                    keyword_name = self.node_names[keyword]
                    
                    self.graph.add_node(
                        keyword_node_id,
                        label="keyword",
                        level=3,
                        properties={"name": keyword_name}
                    )
                    
                    self.graph.add_edge(keyword, keyword_node_id, relation="represented_by")
                    self.graph.add_edge(keyword_node_id, super_node_id, relation="keyword_of")
                    
                    for member in members:
                        if member == keyword:
                            self.graph.add_edge(member, keyword_node_id, relation="kw_filter_by")
                    
                    keyword_mapping[keyword_node_id] = keyword
                    
            except Exception as e:
                logger.error(f"Error creating keywords for community {comm_id}: {e}")
        
        return super_nodes, keyword_mapping

    