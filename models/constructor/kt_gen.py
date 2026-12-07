import base64
import hashlib
import fcntl
import json
import os
import threading
import tempfile
import time
from concurrent import futures
from typing import Any, Dict, List, Tuple

import networkx as nx
import tiktoken
import json_repair

from config import get_config
from utils import call_llm_api, graph_processor, tree_comm
from utils.logger import logger

class KTBuilder:
    def __init__(self, dataset_name, schema_path=None, mode=None, config=None, evolve_schema=True):
        if config is None:
            config = get_config()
        
        self.config = config
        self.dataset_name = dataset_name
        self.schema_path = schema_path or config.get_dataset_config(dataset_name).schema_path
        self.schema = self.load_schema(self.schema_path)
        self.evolve_schema = evolve_schema
        self.graph = nx.MultiDiGraph()
        self.node_counter = 0
        self.datasets_no_chunk = config.construction.datasets_no_chunk
        self.token_len = 0
        self.lock = threading.Lock()
        self.llm_client = call_llm_api.LLMCompletionCall()
        self.all_chunks = {}
        self.mode = mode or config.construction.mode

    def load_schema(self, schema_path) -> Dict[str, Any]:
        try:
            with open(schema_path, 'r', encoding='utf-8') as f:
                schema = json.load(f)
                return schema
        except FileNotFoundError:
            return dict()


    def _split_text_with_overlap(
        self,
        text: str,
        chunk_size: int = 1000,
        overlap: int = 200,
        min_tail_tokens: int = 100,
    ) -> List[str]:
        """Split text into chunks with overlap using token count."""
        try:
            encoding = tiktoken.get_encoding("cl100k_base")
        except Exception:
            encoding = tiktoken.get_encoding("gpt2")
            
        tokens = encoding.encode(text)
        if len(tokens) <= chunk_size:
            return [text]

        windows = []
        start = 0
        step = chunk_size - overlap
        if step <= 0:
            step = chunk_size  # Prevent infinite loop if overlap >= chunk_size

        while start < len(tokens):
            end = min(start + chunk_size, len(tokens))
            windows.append([start, end])
            start += step

        if len(windows) >= 2:
            idx = 0
            while idx < len(windows):
                cur_len = windows[idx][1] - windows[idx][0]
                if cur_len < min_tail_tokens:
                    if idx > 0:
                        windows[idx - 1][1] = windows[idx][1]
                        windows.pop(idx)
                        continue
                    elif idx + 1 < len(windows):
                        windows[idx + 1][0] = windows[idx][0]                                     
                        windows.pop(idx)
                        continue
                idx += 1

        chunks = []
        for s, e in windows:
            decoded_chunk = encoding.decode(tokens[s:e])
            if (e - s < 5) or (len(decoded_chunk.strip()) < 5):
                continue
            chunks.append(decoded_chunk)
        return chunks

    def chunk_text(self, text, document_index=0) -> Tuple[List[str], Dict[str, str]]:
        if isinstance(text, dict):
            title = text.get("title")
            body = text.get("text")
            raw_text = f"{title if isinstance(title, str) else ''} {body if isinstance(body, str) else ''}".strip()
        elif isinstance(text, str):
            raw_text = text
        else:
            raw_text = ""
        if not raw_text.strip():
            return [], {}

        if self.dataset_name in self.datasets_no_chunk:
            chunks = [raw_text]
        else:
            chunks = self._split_text_with_overlap(
                raw_text,
                getattr(self.config.construction, "chunk_size", 1000),
                getattr(self.config.construction, "overlap", 200),
                getattr(self.config.construction, "min_tail_tokens", 100),
            )
        chunk_to_text = {}
        for index, chunk in enumerate(chunks):
            digest = hashlib.sha256(f"{self.dataset_name}|{document_index}|{index}|{chunk}".encode("utf-8")).digest()
            chunk_id = base64.urlsafe_b64encode(digest).decode("ascii")[:8]
            chunk_to_text[chunk_id] = chunk
        return chunks, chunk_to_text

    def _clean_text(self, text: str) -> str:
        if not text:
            return "[EMPTY_TEXT]"
        
        if self.dataset_name == "graphrag-bench":
            safe_chars = {
                *" .:,!?()-+=[]{}()\\/|_^~<>*&%$#@!;\"'`"
            }
            cleaned = "".join(
                char for char in text 
                if char.isalnum() or char.isspace() or char in safe_chars
            ).strip()
        else:
            safe_chars = {
                *" .:,!?()-+="  
            }
            cleaned = "".join(
                char for char in text 
                if char.isalnum() or char.isspace() or char in safe_chars
            ).strip()
        
        return cleaned if cleaned else "[EMPTY_AFTER_CLEANING]"
    
    def save_chunks_to_file(self):
        os.makedirs("output/chunks", exist_ok=True)
        chunk_file = f"output/chunks/{self.dataset_name}.txt"
        
        # When reconstructing, we want a fresh start, not appending to old data
        all_data = self.all_chunks
        
        with open(chunk_file, "w", encoding="utf-8") as f:
            for chunk_id, chunk_text in all_data.items():
                escaped = chunk_text.replace('\r', '\\r').replace('\n', '\\n').replace('\t', '\\t')
                f.write(f"id: {chunk_id}\tChunk: {escaped}\n")
        
        logger.info(f"Chunk data saved to {chunk_file} ({len(all_data)} chunks)")
    
    def extract_with_llm(self, prompt: str):
        response = self.llm_client.call_api(prompt)
        parsed_dict = json_repair.loads(response)
        parsed_json = json.dumps(parsed_dict, ensure_ascii=False)
        return parsed_json 

    def token_cal(self, text: str):
        encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(text))
    
    def _get_construction_prompt(self, chunk: str) -> str:
        """Get the appropriate construction prompt based on dataset name and mode (agent/noagent)."""
        recommend_schema = json.dumps(self.schema, ensure_ascii=False)
        
        # Base prompt type mapping
        prompt_type_map = {
            "novel": "novel",
            "novel_eng": "novel_eng"
        }
        
        base_prompt_type = prompt_type_map.get(self.dataset_name, "general")
        
        # Add agent suffix if in agent mode
        if self.mode == "agent":
            prompt_type = f"{base_prompt_type}_agent"
        else:
            prompt_type = base_prompt_type
        
        return self.config.get_prompt_formatted("construction", prompt_type, schema=recommend_schema, chunk=chunk)
    
    def _validate_and_parse_llm_response(self, prompt: str, llm_response: str) -> dict:
        """Validate and parse LLM response, returning None if invalid."""
        if llm_response is None:
            return None
            
        try:
            token_count = self.token_cal(prompt + llm_response)
            with self.lock:
                self.token_len += token_count
            return json_repair.loads(llm_response)
        except Exception as e:
            llm_response_str = str(llm_response) if llm_response is not None else "None"
            return None
    
    def _find_or_create_entity(self, entity_name: str, chunk_id: int, nodes_to_add: list, entity_type: str = None) -> str:
        """Find existing entity or create a new one, returning the entity node ID."""
        with self.lock:
            entity_node_id = next(
                (
                    n
                    for n, d in self.graph.nodes(data=True)
                    if d.get("label") == "entity" and d["properties"]["name"] == entity_name
                ),
                None,
            )
            
            if not entity_node_id:
                entity_node_id = f"entity_{self.node_counter}"
                properties = {"name": entity_name, "chunk id": chunk_id}
                if entity_type:
                    properties["schema_type"] = entity_type
                
                nodes_to_add.append((
                    entity_node_id,
                    {
                        "label": "entity", 
                        "properties": properties, 
                        "level": 2
                    }
                ))
                self.node_counter += 1
                
        return entity_node_id
    
    def _validate_triple_format(self, triple: list) -> tuple:
        """Validate and normalize triple format, returning (subject, predicate, object) or None."""
        try:
            if len(triple) > 3:
                triple = triple[:3]
            elif len(triple) < 3:
                return None
            
            return tuple(triple)
        except Exception as e:
            return None
    
    def _process_attributes(self, extracted_attr: dict, chunk_id: int, entity_types: dict = None) -> tuple[list, list]:
        """Process extracted attributes and return nodes and edges to add."""
        nodes_to_add = []
        edges_to_add = []
        
        for entity, attributes in extracted_attr.items():
            for attr in attributes:
                # Create attribute node
                attr_node_id = f"attr_{self.node_counter}"
                nodes_to_add.append((
                    attr_node_id,
                    {
                        "label": "attribute",
                        "properties": {"name": attr, "chunk id": chunk_id},
                        "level": 1,
                    }
                ))
                self.node_counter += 1

                entity_type = entity_types.get(entity) if entity_types else None
                entity_node_id = self._find_or_create_entity(entity, chunk_id, nodes_to_add, entity_type)
                edges_to_add.append((entity_node_id, attr_node_id, "has_attribute"))
        
        return nodes_to_add, edges_to_add
    
    def _process_triples(self, extracted_triples: list, chunk_id: int, entity_types: dict = None) -> tuple[list, list]:
        """Process extracted triples and return nodes and edges to add."""
        nodes_to_add = []
        edges_to_add = []
        
        for triple in extracted_triples:
            validated_triple = self._validate_triple_format(triple)
            if not validated_triple:
                continue
                
            subj, pred, obj = validated_triple
            
            subj_type = entity_types.get(subj) if entity_types else None
            obj_type = entity_types.get(obj) if entity_types else None
            
            subj_node_id = self._find_or_create_entity(subj, chunk_id, nodes_to_add, subj_type)
            obj_node_id = self._find_or_create_entity(obj, chunk_id, nodes_to_add, obj_type)
            
            edges_to_add.append((subj_node_id, obj_node_id, pred))
        
        return nodes_to_add, edges_to_add

    def _extract_chunk(self, chunk):
        try:
            prompt = self._get_construction_prompt(chunk)
            parsed = self._validate_and_parse_llm_response(prompt, self.extract_with_llm(prompt))
            if not isinstance(parsed, dict):
                return {}
            attributes = parsed.get("attributes")
            entity_types = parsed.get("entity_types")
            triples = parsed.get("triples")
            new_types = parsed.get("new_schema_types")
            if (
                (attributes is not None and (
                    not isinstance(attributes, dict)
                    or any(not isinstance(values, list) or not all(isinstance(value, str) for value in values)
                           for values in attributes.values())
                ))
                or (entity_types is not None and (
                    not isinstance(entity_types, dict) or not all(isinstance(value, str) for value in entity_types.values())
                ))
                or (triples is not None and not isinstance(triples, list))
                or (new_types is not None and not isinstance(new_types, dict))
            ):
                logger.warning(f"Skipping malformed extraction in {self.dataset_name}")
                return {}
            if triples is not None:
                parsed["triples"] = [
                    triple for triple in triples
                    if isinstance(triple, list) and len(triple) >= 3
                    and all(isinstance(value, str) for value in triple[:3])
                ]
            return parsed
        except Exception as error:
            logger.warning(f"LLM extraction failed for a chunk in {self.dataset_name}: {error}")
            return {}

    def process_level1_level2(self, chunk: str, id: int):
        self._apply_extraction(self._extract_chunk(chunk), id, agent=False)

    def _apply_extraction(self, parsed, chunk_id, agent):
        if not parsed:
            return
        attributes = parsed.get("attributes") or {}
        triples = parsed.get("triples") or []
        entity_types = parsed.get("entity_types") or {}
        if agent:
            if self.evolve_schema and parsed.get("new_schema_types"):
                self._update_schema_with_new_types(parsed["new_schema_types"])
            self._process_attributes_agent(attributes, chunk_id, entity_types)
            self._process_triples_agent(triples, chunk_id, entity_types)
        else:
            attr_nodes, attr_edges = self._process_attributes(attributes, chunk_id, entity_types)
            triple_nodes, triple_edges = self._process_triples(triples, chunk_id, entity_types)
            for node_id, data in attr_nodes + triple_nodes:
                self.graph.add_node(node_id, **data)
            for source, target, relation in attr_edges + triple_edges:
                self.graph.add_edge(source, target, relation=relation)

    def _find_or_create_entity_direct(self, entity_name: str, chunk_id: int, entity_type: str = None) -> str:
        """Find existing entity or create a new one directly in graph (for agent mode)."""
        entity_node_id = next(
            (
                n
                for n, d in self.graph.nodes(data=True)
                if d.get("label") == "entity" and d["properties"]["name"] == entity_name
            ),
            None,
        )
        
        if not entity_node_id:
            entity_node_id = f"entity_{self.node_counter}"
            properties = {"name": entity_name, "chunk id": chunk_id}
            if entity_type:
                properties["schema_type"] = entity_type
                
            self.graph.add_node(
                entity_node_id, 
                label="entity", 
                properties=properties, 
                level=2
            )
            self.node_counter += 1
            
        return entity_node_id
    
    def _process_attributes_agent(self, extracted_attr: dict, chunk_id: int, entity_types: dict = None):
        """Process extracted attributes in agent mode (direct graph operations)."""
        for entity, attributes in extracted_attr.items():
            for attr in attributes:
                # Create attribute node
                attr_node_id = f"attr_{self.node_counter}"
                self.graph.add_node(
                    attr_node_id,
                    label="attribute",
                    properties={
                        "name": attr,
                        "chunk id": chunk_id
                    },
                    level=1,
                )
                self.node_counter += 1

                entity_type = entity_types.get(entity) if entity_types else None
                entity_node_id = self._find_or_create_entity_direct(entity, chunk_id, entity_type)
                self.graph.add_edge(entity_node_id, attr_node_id, relation="has_attribute")
    
    def _process_triples_agent(self, extracted_triples: list, chunk_id: int, entity_types: dict = None):
        """Process extracted triples in agent mode (direct graph operations)."""
        for triple in extracted_triples:
            validated_triple = self._validate_triple_format(triple)
            if not validated_triple:
                continue
                
            subj, pred, obj = validated_triple
            
            subj_type = entity_types.get(subj) if entity_types else None
            obj_type = entity_types.get(obj) if entity_types else None
            
            # Find or create subject and object entities
            subj_node_id = self._find_or_create_entity_direct(subj, chunk_id, subj_type)
            obj_node_id = self._find_or_create_entity_direct(obj, chunk_id, obj_type)
            
            self.graph.add_edge(subj_node_id, obj_node_id, relation=pred)

    def process_level1_level2_agent(self, chunk: str, id: int):
        self._apply_extraction(self._extract_chunk(chunk), id, agent=True)

    def _update_schema_with_new_types(self, new_schema_types: Dict[str, List[str]]):
        if not isinstance(new_schema_types, dict):
            return
        try:
            schema_path = os.path.realpath(self.schema_path)
            os.makedirs(os.path.dirname(schema_path), exist_ok=True)
            with open(f"{schema_path}.lock", "a", encoding="utf-8") as lock_file:
                fcntl.flock(lock_file, fcntl.LOCK_EX)
                current = self.load_schema(schema_path)
                updated = False
                proposals = {key.lower(): values for key, values in new_schema_types.items()}
                for key in ("Nodes", "Relations", "Attributes"):
                    additions = proposals.get(key.lower(), [])
                    if isinstance(additions, str):
                        additions = [additions]
                    if not isinstance(additions, list):
                        continue
                    target = key.lower() if key not in current and key.lower() in current else key
                    existing = current.get(target)
                    existing = list(existing) if isinstance(existing, list) else []
                    for candidate in additions:
                        if isinstance(candidate, str) and candidate.strip() and candidate.strip() not in existing:
                            existing.append(candidate.strip())
                            current[target] = existing
                            updated = True
                if updated:
                    directory = os.path.dirname(schema_path)
                    os.makedirs(directory, exist_ok=True)
                    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as staged:
                        try:
                            json.dump(current, staged, ensure_ascii=False, indent=2)
                            staged.close()
                            os.replace(staged.name, schema_path)
                        finally:
                            if os.path.exists(staged.name):
                                os.unlink(staged.name)
                self.schema = current
        except Exception as error:
            logger.error(f"Failed to update schema for dataset {self.dataset_name}: {error}")

    def process_level4(self):
        """Process communities using Tree-Comm algorithm"""
        level2_nodes = [n for n, d in self.graph.nodes(data=True) if d['level'] == 2]
        start_comm = time.time()
        _tree_comm = tree_comm.FastTreeComm(
            self.graph, 
            embedding_model=self.config.tree_comm.embedding_model,
            struct_weight=self.config.tree_comm.struct_weight,
            config=self.config,
        )
        comm_to_nodes = _tree_comm.detect_communities(
            level2_nodes,
            max_iter=self.config.tree_comm.max_iterations,
            merge_threshold=self.config.tree_comm.merge_threshold,
            max_total_communities=self.config.tree_comm.max_total_communities,
        )

        # create super nodes (level 4 communities)
        _tree_comm.create_super_nodes_with_keywords(comm_to_nodes, level=4)
        # _tree_comm.add_keywords_to_level3(comm_to_nodes)
        # connect keywords to communities (optional)
        # self._connect_keywords_to_communities()
        end_comm = time.time()
        logger.info(f"Community Indexing Time: {end_comm - start_comm}s")
    
    def _connect_keywords_to_communities(self):
        """Connect relevant keywords to communities"""
        # comm_names = [self.graph.nodes[n]['properties']['name'] for n, d in self.graph.nodes(data=True) if d['level'] == 4]
        comm_nodes = [n for n, d in self.graph.nodes(data=True) if d['level'] == 4]
        kw_nodes = [n for n, d in self.graph.nodes(data=True) if d['label'] == 'keyword']
        with self.lock:
            for comm in comm_nodes:
                comm_name = self.graph.nodes[comm]['properties']['name'].lower()
                for kw in kw_nodes:
                    kw_name = self.graph.nodes[kw]['properties']['name'].lower()
                    if kw_name in comm_name or comm_name in kw_name:
                        self.graph.add_edge(kw, comm, relation="describes")

    def process_document(self, doc: Dict[str, Any], document_index=0) -> None:
        _, chunks = self.chunk_text(doc, document_index)
        self.all_chunks.update(chunks)
        for chunk_id, chunk in chunks.items():
            self._apply_extraction(self._extract_chunk(chunk), chunk_id, self.mode == "agent")

    def process_all_documents(self, documents: List[Dict[str, Any]]) -> None:
        """Apply extraction results in corpus order so entity provenance is stable."""
        if not isinstance(documents, list):
            documents = [documents] if isinstance(documents, (dict, str)) else []
        workers = min(len(documents), self.config.construction.max_workers, (os.cpu_count() or 1) + 4)

        # Schema evolution changes the next extraction prompt, so apply each result before that prompt is built.
        if workers <= 1 or (self.mode == "agent" and self.evolve_schema):
            for index, document in enumerate(documents):
                self.process_document(document, index)
        else:
            def extract_document(indexed_document):
                index, document = indexed_document
                _, chunks = self.chunk_text(document, index)
                return [(chunk_id, chunk, self._extract_chunk(chunk)) for chunk_id, chunk in chunks.items()]

            with futures.ThreadPoolExecutor(max_workers=workers) as executor:
                for result in executor.map(extract_document, enumerate(documents)):
                    for chunk_id, chunk, extracted in result:
                        self.all_chunks[chunk_id] = chunk
                        self._apply_extraction(extracted, chunk_id, self.mode == "agent")

        self.triple_deduplicate()
        self.process_level4()

    def triple_deduplicate(self):
        """deduplicate triples in lv1 and lv2"""
        new_graph = nx.MultiDiGraph()

        for node, node_data in self.graph.nodes(data=True):
            new_graph.add_node(node, **node_data)

        seen_triples = set()
        for u, v, key, data in self.graph.edges(keys=True, data=True):
            relation = data.get('relation') 
            if (u, v, relation) not in seen_triples:
                seen_triples.add((u, v, relation))
                new_graph.add_edge(u, v, **data)
        self.graph = new_graph

    def format_output(self) -> List[Dict[str, Any]]:
        """convert graph to specified output format"""
        output = []

        for u, v, data in self.graph.edges(data=True):
            u_data = self.graph.nodes[u]
            v_data = self.graph.nodes[v]

            relationship = {
                "start_node": {
                    "label": u_data["label"],
                    "properties": u_data["properties"],
                },
                "relation": data["relation"],
                "end_node": {
                    "label": v_data["label"],
                    "properties": v_data["properties"],
                },
            }
            output.append(relationship)

        return output
    
    def save_graphml(self, output_path: str):
        graph_processor.save_graph(self.graph, output_path)
    
    def build_knowledge_graph(self, corpus):
        logger.info(f"========{'Start Building':^20}========")
        logger.info(f"{'➖' * 30}")
        
        self.graph = nx.MultiDiGraph()
        self.node_counter = 0
        self.token_len = 0
        self.all_chunks = {}
        self.schema = self.load_schema(self.schema_path)

        with open(corpus, 'r', encoding='utf-8') as f:
            documents = json_repair.load(f)
        
        self.process_all_documents(documents)
        
        logger.info(f"All Process finished, token cost: {self.token_len}")
        
        self.save_chunks_to_file()
        
        output = self.format_output()
        
        json_output_path = f"output/graphs/{self.dataset_name}_new.json"
        os.makedirs("output/graphs", exist_ok=True)
        with open(json_output_path, 'w', encoding='utf-8') as f:
            json.dump(output, f, ensure_ascii=False, indent=2)
        logger.info(f"Graph saved to {json_output_path}")
        
        return output
