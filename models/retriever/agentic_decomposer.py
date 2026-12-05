import json_repair
from  utils import call_llm_api

try:
    from config import get_config
except ImportError:
    get_config = None

class GraphQ:
    def __init__(self, dataset_name, config=None):
        if config is None and get_config is not None:
            try:
                self.config = get_config()
            except Exception:
                self.config = None
        else:
            self.config = config
        self.llm_client = call_llm_api.LLMCompletionCall()
        self.dataset_name = dataset_name
            
    def read_schema(self, schema_path: str) -> str:
        try:
            with open(schema_path, "r", encoding="utf-8") as f:
                return f.read()
        except OSError:
            return ""
    
    def prompt_format(self, schema: str, question: str) -> str:
        if self.config:
            templates = self.config.prompts.get("decomposition", {})
            candidates = ("anony_chs", "novel", "general") if self.dataset_name.lower() == "anony_chs" else ("general",)
            for key in candidates:
                if key in templates:
                    return self.config.get_prompt_formatted("decomposition", key, ontology=schema, question=question)
        if self.dataset_name.lower() == "anony_chs":
            return (
                "你是一个专业的问题分解大师，请根据以下问题和图本体模式，将问题分解为2-3个子问题。\n"
                f"问题：{question}\n"
                f"图本体模式：{schema}\n"
                "返回JSON对象，格式如下：\n"
                "{\n"
                '  "sub_questions": [{"sub-question": "..."}],\n'
                '  "involved_types": {"nodes": [], "relations": [], "attributes": []}\n'
                "}"
            )
        return (
            "You are a professional question decomposition expert specializing in multi-hop reasoning.\n"
            "Given the following ontology and question, decompose the question and return a concise JSON object:\n"
            "{\n"
            '  "sub_questions": [{"sub-question": "..."}],\n'
            '  "involved_types": {"nodes": [], "relations": [], "attributes": []}\n'
            "}\n"
            f"Ontology:\n{schema}\nQuestion: {question}"
        )

    def decompose(self, question: str, schema_path: str) -> dict:
        question = question.strip()
        prompt = self.prompt_format(self.read_schema(schema_path), question)
        content = json_repair.loads(self.llm_client.call_api(prompt))
        if isinstance(content, list):
            content = {"sub_questions": content}
        if not isinstance(content, dict):
            content = {}

        sub_questions = []
        items = content.get("sub_questions")
        if isinstance(items, list):
            for item in items:
                text = item.get("sub-question") if isinstance(item, dict) else item
                if text is None and isinstance(item, dict):
                    text = item.get("sub_question")
                if isinstance(text, str) and text.strip():
                    sub_questions.append({"sub-question": text.strip()})

        types = content.get("involved_types")
        involved_types = {}
        for key in ("nodes", "relations", "attributes"):
            values = types.get(key, []) if isinstance(types, dict) else []
            if isinstance(values, str):
                values = [values]
            involved_types[key] = [
                value.strip() for value in values if isinstance(value, str) and value.strip()
            ] if isinstance(values, list) and sub_questions else []

        return {
            "sub_questions": sub_questions or [{"sub-question": question}],
            "involved_types": involved_types,
        }
