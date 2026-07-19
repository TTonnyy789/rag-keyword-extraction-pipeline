import re
import os
import pandas as pd
import json
import time
from openai import OpenAI
import json
from pydantic import BaseModel, Field
from .prompt import Prompt as p


# Optional outbound proxy (only set if your network requires one to reach the LLM host)
_proxy = os.getenv("CORPORATE_PROXY_URL")
if _proxy:
    os.environ['HTTP_PROXY'] = _proxy
    os.environ['HTTPS_PROXY'] = _proxy
    os.environ['http_proxy'] = _proxy
    os.environ['https_proxy'] = _proxy
    _no_proxy = os.getenv("CORPORATE_NO_PROXY", "localhost,127.0.0.1")
    os.environ['no_proxy'] = _no_proxy
    os.environ['NO_PROXY'] = _no_proxy


# === gpt-oss's prompts/function
class UMKeySentence(BaseModel):
    key_sentence: list[str] = Field(..., description="key sentence UM version")

class QAKeySentence(BaseModel):
    key_sentence: list[str] = Field(..., description="key sentence QA version")

class KeyWords(BaseModel):
    keyword: list[str] = Field(..., description="keywords list")

class DedupResponse(BaseModel):
    deduplicated_list: list[str] = Field(..., description="keywords list deduplicate")

class SynonymExpansionResponse(BaseModel):
    expansions: dict[str, list[str]] = Field(..., description="keyword -> synonym list mapping")


class LocalLLMOperator(object):
    def __init__(self, model="openai/gpt-oss-safeguard-20b"):
        self.model = model
        # self.top_p = top_p
        # self.temp = temp
        self.timeout = None
        self.client = OpenAI(
            api_key="EMPTY",
            base_url=os.getenv("LOCAL_LLM_BASE_URL", "http://localhost:8000/v1"),
        )

    @staticmethod
    def error_handler(func):
        def wrapper(*args, **kwargs):
            try:
                START = time.perf_counter()
                content = func(*args, **kwargs)
                END = time.perf_counter()
                time_cost = round(END - START, 2)
                content["time"] = time_cost
                return content

            except Exception as e:
                print(f"An error occurred in {func.__name__}:\nError type: {type(e).__name__}\nMessage: {e}")
                return None

        return wrapper

    @error_handler
    def get_completion(
            self, query, system_prompt=None,
            model=None,
            timeout=None,
            iteration_prompts=None,
            response_format=None
        ) -> dict:

        self.model = model if model else self.model
        self.timeout = timeout if timeout else self.timeout

        message = self._format_message(
            system_prompt,
            query,
            iteration_prompts=iteration_prompts,
        )

        completion = self._format_completion_future(message, response_format)
        text = completion.choices[0].message.content

        return {
            "content": text,
            "model": self.model,
        }

    def _format_completion_future(self, message, response_format):
        '''Output: json format structure'''

        if response_format:
            return self.client.beta.chat.completions.parse(
                model=self.model,
                messages=message,
                temperature=0,
                response_format=response_format,
                timeout=self.timeout
            )
        else:
          return self.client.chat.completions.create(
                model=self.model,
                messages=message,
                temperature=0,
                timeout=self.timeout
            )


    @staticmethod
    def _format_message(system_prompt, query, iteration_prompts):
        message = []
        if system_prompt:
            message.append({"role": "system", "content": system_prompt})
        if iteration_prompts:
            '''
            [{ role: "user", content: "..."},
            { role: "assistant", content: "..."},]
            '''
            message.extend(iteration_prompts)
        if query:
            message.append({"role": "user", "content": query})

        return message


class LLMTaskProcessor(LocalLLMOperator):
    def __init__(self, task, query=None, document=None, temp=None, top_p=None, response_format='json', **kwargs):
        super().__init__()
        self.task = task
        self.kwargs = kwargs
        self.query = query
        self.document = document
        self.response_format = response_format

    def run(self):
        task_info = getattr(p, self.task)
        iterations = self.kwargs.get("iterations")
        self.model = task_info.llm_model

        try:
            system_prompt, query_prompt = getattr(self, f"_format_{self.task}_prompt")(task_info)
        except AttributeError:
            print(f"Task {self.task} not found.")
            raise ValueError(f"Task {self.task} not found.")

        print(f"\n --- Start `{self.task}` gpt task ---")

        completion = self.get_completion(
            query_prompt,
            system_prompt,
            iteration_prompts=iterations,
            response_format=self.response_format
        )

        print(
            f"[{self.task}] System: {repr(system_prompt)}",
            f"[{self.task}] Prompt: {repr(query_prompt)}",
            f"[{self.task}] Iteration: {repr(iterations)}",
            f"[{self.task}] Model: {self.model}",
            f"[{self.task}] Time: {completion.get('time')}",
            f"{'-' * 40}",
            sep="\n"
        )

        return {
            "prompt": query_prompt,
            "result_text": completion['content']
        }

    # Task
    def _format_UMKeySentenceExtraction_prompt(self, task_info):
        system = task_info.system
        prompt = task_info.prompt.format(document=self.document)
        return system, prompt

    def _format_QAKeySentenceExtraction_prompt(self, task_info):
        system = task_info.system
        prompt = task_info.prompt.format(document=self.document)
        return system, prompt

    def _format_KeywordListExtraction_prompt(self, task_info):
        system = task_info.system.format(product_overview=p.get_product_overview())
        prompt = task_info.prompt.format(document=self.document)
        return system, prompt

    def _format_KeywordListDeduplicate_prompt(self, task_info):
        system = task_info.system
        keyword_list = self.kwargs.get("keyword_list")
        prompt = task_info.prompt.format(keyword_list=keyword_list)
        return system, prompt

    def _format_KeywordListCluster_prompt(self, task_info):
        system = task_info.system.format(product_overview=p.get_product_overview())
        keyword_list = self.kwargs.get("keyword_list")
        prompt = task_info.prompt.format(keyword_list=keyword_list)
        return system, prompt

    def _format_KeywordSynonymExpansion_prompt(self, task_info):
        system = task_info.system.format(product_overview=p.get_product_overview())
        keyword_list = self.kwargs.get("keyword_list")
        prompt = task_info.prompt.format(keyword_list=keyword_list)
        return system, prompt


def um_key_sentence_extraction(document=None):
    res_ctx = LLMTaskProcessor(
        task="UMKeySentenceExtraction",
        document=document,
        response_format=UMKeySentence
    ).run()

    result = res_ctx.get('result_text')
    print(result)

    key_sentence_list = json.loads(result).get('key_sentence')

    return key_sentence_list


def qa_key_sentence_extraction(document=None):
    res_ctx = LLMTaskProcessor(
        task="QAKeySentenceExtraction",
        document=document,
        response_format=QAKeySentence
    ).run()

    result = res_ctx.get('result_text')
    print(result)

    key_sentence_list = json.loads(result).get('key_sentence')

    return key_sentence_list


def keyword_extraction(sentence=None):
    res_ctx = LLMTaskProcessor(
        task="KeywordListExtraction",
        document=sentence,
        response_format=KeyWords
    ).run()

    result = res_ctx.get('result_text')
    print(result)

    keyword_list = json.loads(result).get('keyword')

    return keyword_list


def keyword_deduplicating(keyword_list=None):
    res_ctx = LLMTaskProcessor(
        task="KeywordListDeduplicate",
        keyword_list=keyword_list,
        response_format=DedupResponse
    ).run()

    result = res_ctx.get('result_text')
    print(result)

    keyword_list = json.loads(result).get('deduplicated_list')

    return keyword_list


def keyword_cluster_level(keyword_list=None):
    res_ctx = LLMTaskProcessor(
        task="KeywordListCluster",
        keyword_list=keyword_list,
        response_format=DedupResponse
    ).run()

    result = res_ctx.get('result_text')
    print(result)

    keyword_list = json.loads(result).get('cluster_keyword')

    return keyword_list


def keyword_synonym_expansion(keyword_list: list) -> dict:
    """
    Given a list of keywords, returns {keyword: [synonym, ...]} mapping.
    Batches up to 30 keywords per LLM call. Falls back to empty dict on error.
    """
    BATCH_SIZE = 30
    result = {}
    for i in range(0, len(keyword_list), BATCH_SIZE):
        batch = keyword_list[i:i + BATCH_SIZE]
        try:
            res_ctx = LLMTaskProcessor(
                task="KeywordSynonymExpansion",
                keyword_list=batch,
                response_format=SynonymExpansionResponse
            ).run()
            parsed = json.loads(res_ctx.get('result_text', '{}')).get('expansions', {})
            result.update(parsed)
        except Exception as e:
            print(f"[keyword_synonym_expansion] batch starting at index {i} failed: {e}")
    return result
