import re
import os
import ast
import json
import umap
import time
import socket
import joblib
import hdbscan
import itertools
from concurrent.futures import ThreadPoolExecutor, as_completed

from databricks import sql as databricks_sql
from databricks.sdk import WorkspaceClient

import pandas as pd
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

from .gpt_operator import *
from config import *


class KeywordExtractor():
    DEV_PRD_PROXY = Config.DEV_PRD_PROXY
    DEV_PRD_NO_PROXY = Config.DEV_PRD_NO_PROXY

    def __init__(self, machine, task, table=None, on_progress=None):
        print("|- Init KeyWordExtractor")
        self.machine = machine
        self.task = task
        self.on_progress = on_progress

        print(f"|-- Using {self.machine} for Keyword Extraction Task")

        self._db_host   = DatabricksConfig.HOST
        self._db_token  = DatabricksConfig.token()
        self._db_http   = DatabricksConfig.HTTP_PATH
        self._db_table  = table if table is not None else DatabricksConfig.TABLE
        self._vol_utils = DatabricksConfig.VOLUME_UTILS

        # Load all document rows from Databricks table into memory
        print("|-- Loading document rows from Databricks table")
        self.db_rows = self._load_databricks_table()

        # data_dir is no longer used; set to None so any stale references fail loudly
        self.data_dir = None

        # Sync utils (models, interim data) from Databricks volume
        print(f"|-- Syncing utils from Databricks volume {self._vol_utils}")
        self._load_databricks_volume(remote_prefix=self._vol_utils, local_dir='./utils')

        self.embedding_model = self._load_embed_model(
            model_name=EmbedConfig.BASE_MODEL,
            model_folder=EmbedConfig.BASE_FOLDER
        )

    def run(self):
        """
        Orchestrates the full pipeline to extract keywords from assigned document file path.
        """
        print("====== Initialising keyword extraction pipeline. =====")
        if self.machine == 'airplane':
            self.key_sentence_extraction()
            self.clustering()
            self.key_word_extraction()
            self.final_process()
        else:
            with set_proxy(proxy=Config.DEV_PRD_PROXY, no_proxy=Config.DEV_PRD_NO_PROXY):
                self.key_sentence_extraction()
                self.clustering()
                self.key_word_extraction()
                self.final_process()

    def _emit(self, data: dict):
        """Emit a progress event to the registered callback. No-op if none registered."""
        if self.on_progress:
            self.on_progress(data)

    # -------------------- pipelines -------------------- #
    def key_sentence_extraction(self):
        """
        1. Key sentnece extraction.
        """
        print("|-- Task: Keysentence Extraction")
        self._emit({"event": "stage_start", "stage": "key_sentence_extraction",
                    "message": "Starting key sentence extraction"})
        sentence_dict = self._data_loader(task='keysentence')
        _series_total = len(sentence_dict)
        for _series_idx, (series, file_text_pair) in enumerate(sentence_dict.items()):
            self._emit({"event": "progress", "stage": "key_sentence_extraction",
                        "file_type": series, "file_type_index": _series_idx + 1,
                        "file_type_total": _series_total,
                        "message": f"Extracting key sentences for '{series}' ({_series_idx + 1}/{_series_total})"})
            # === Key Sentence Extraction ====
            title_list = []
            docs_list = []
            key_phrase_list = []

            for chunk_key, text in file_text_pair.items():
                # Extract Databricks title from chunk_key (source_path::title)
                title_val = chunk_key.rsplit('::', 1)[-1].strip()

                # === for UM series ===
                if series in ['profile', 'um', 'web', 'web_um']:
                    # --- if previous data stored
                    if os.path.exists(f'./utils/data/interim/key_sentence/um_series/{series}/key_sentence.csv'):
                        interim_df = pd.read_csv(f'./utils/data/interim/key_sentence/um_series/{series}/key_sentence.csv', dtype=str, keep_default_na=False)

                        # --- dedup check on Databricks title (exact match, no format issues)
                        processed = set(interim_df['title'].astype(str).str.strip()) if 'title' in interim_df.columns else set()
                        if title_val in processed:
                            print(f"|- {title_val} has been processed.")
                            continue

                        else:
                            print(f"|- {title_val} has not been processed.")

                            key_sentence = um_key_sentence_extraction(document=text)

                            new_row = pd.DataFrame({'title': [title_val], 'text': [text], 'key_sentence': [key_sentence]})

                            interim_df = interim_df.loc[:, ~interim_df.columns.str.contains('^Unnamed')]
                            new_row = new_row.loc[:, ~new_row.columns.str.contains('^Unnamed')]

                            df_process = pd.concat([interim_df, new_row], ignore_index=True)
                            df_process = df_process.drop_duplicates(subset='title', keep='last').reset_index(drop=True)

                            # === Save the result ===
                            df_process.to_csv(f"./utils/data/interim/key_sentence/um_series/{series}/key_sentence.csv", index=False)
                            # === Save the result ===

                    else:
                        print(f"|- No existing key_sentence data found for {series}, starting fresh.")
                        key_sentence = um_key_sentence_extraction(document=text)
                        title_list.append(title_val)
                        docs_list.append(text)
                        key_phrase_list.append(key_sentence)

                        df_process = pd.DataFrame({'title': title_list, 'text': docs_list, 'key_sentence': key_phrase_list})

                        # === Save the result ===
                        df_process.to_csv(f"./utils/data/interim/key_sentence/um_series/{series}/key_sentence.csv", index=False)
                        # === Save the result ===

                # === for QA series ===
                else:
                    # --- if previous data stored
                    if os.path.exists(f'./utils/data/interim/key_sentence/qa_series/{series}/key_sentence.csv'):
                        interim_df = pd.read_csv(f'./utils/data/interim/key_sentence/qa_series/{series}/key_sentence.csv', dtype=str, keep_default_na=False)

                        # --- dedup check on Databricks title (exact match, no format issues)
                        processed = set(interim_df['title'].astype(str).str.strip()) if 'title' in interim_df.columns else set()
                        if title_val in processed:
                            print(f"|- {title_val} has been processed.")
                            continue

                        else:
                            print(f"|- {title_val} has not been processed.")
                            key_sentence = qa_key_sentence_extraction(document=text)

                            new_row = pd.DataFrame({'title': [title_val], 'text': [text], 'key_sentence': [key_sentence]})

                            interim_df = interim_df.loc[:, ~interim_df.columns.str.contains('^Unnamed')]
                            new_row = new_row.loc[:, ~new_row.columns.str.contains('^Unnamed')]

                            df_process = pd.concat([interim_df, new_row], ignore_index=True)
                            df_process = df_process.drop_duplicates(subset='title', keep='last').reset_index(drop=True)

                            # === Save the result ===
                            df_process.to_csv(f"./utils/data/interim/key_sentence/qa_series/{series}/key_sentence.csv", index=False)
                            # === Save the result ===

                    else:
                        print(f"|- No existing key_sentence data found for {series}, starting fresh.")
                        key_sentence = qa_key_sentence_extraction(document=text)
                        title_list.append(title_val)
                        docs_list.append(text)
                        key_phrase_list.append(key_sentence)

                        df_process = pd.DataFrame({'title': title_list, 'text': docs_list, 'key_sentence': key_phrase_list})

                        # === Save the result ===
                        df_process.to_csv(f"./utils/data/interim/key_sentence/qa_series/{series}/key_sentence.csv", index=False)
                        # === Save the result ===

        print("Ready for updating latest key sentence files")
        self._upload_to_databricks_volume('./utils/data/interim/key_sentence', f'{self._vol_utils}/data/interim/key_sentence')
        self._emit({"event": "stage_end", "stage": "key_sentence_extraction",
                    "message": "Key sentence extraction complete"})

    def clustering(self):
        """
        2. Cluster key sentences with auto parameter selection
        """
        self._emit({"event": "stage_start", "stage": "clustering",
                    "message": "Starting clustering"})
        _ft_list = ['genie', 'pkm', 'qa', 'um', 'web', 'web_um']
        for _ft_idx, file_type in enumerate(_ft_list):
            self._emit({"event": "progress", "stage": "clustering",
                        "file_type": file_type, "file_type_index": _ft_idx + 1,
                        "file_type_total": len(_ft_list),
                        "step": 0, "total_steps": None,
                        "message": f"Embedding key sentences for '{file_type}' ({_ft_idx + 1}/{len(_ft_list)})"})
            if file_type in ['genie', 'pkm', 'qa']:
                df = pd.read_csv(f"./utils/data/interim/key_sentence/qa_series/{file_type}/key_sentence.csv")
            else:
                df = pd.read_csv(f"./utils/data/interim/key_sentence/um_series/{file_type}/key_sentence.csv")

            nested_sentence_list = [ast.literal_eval(x) for x in df['key_sentence']]
            text_list = list(itertools.chain.from_iterable(nested_sentence_list))
            print(f"|-- Total length of key sentence = {len(text_list)} for {file_type}")
            embeddings = np.array(self.embedding_model.encode(
                text_list,
                show_progress_bar=True,
                normalize_embeddings=True,
                batch_size=64
            ))
            print(f"|== Finish embedding {file_type} documents")

            if self.task == 'series':
                if file_type in ['genie', 'pkm', 'qa']:
                    param_sets = self._hyperparameter_set_aggregate(param_dict=UMAPParams.QA_PARAM_DICT)
                    print(f"\n{param_sets}")
                else:
                    param_sets = self._hyperparameter_set_aggregate(param_dict=UMAPParams.UM_PARAM_DICT)
                    print(f"\n{param_sets}")

                results_list = []
                umap_cache = {}
                _param_total = len(param_sets)
                for _param_idx, params in enumerate(param_sets.values()):
                    self._emit({"event": "progress", "stage": "clustering",
                                "file_type": file_type, "file_type_index": _ft_idx + 1,
                                "file_type_total": len(_ft_list),
                                "step": _param_idx + 1, "total_steps": _param_total,
                                "message": f"Grid search for '{file_type}': param set {_param_idx + 1}/{_param_total}"})
                    n_neighbors = int(params['n_neighbour'])
                    n_components = int(params['n_components'])
                    min_cluster_size = int(params['min_cluster_size'])
                    min_samples = int(params.get('min_samples', min_cluster_size))

                    umap_key = (n_neighbors, n_components)
                    if umap_key not in umap_cache:
                        umap_cache[umap_key] = umap.UMAP(
                            n_neighbors=n_neighbors,
                            n_components=n_components,
                            min_dist=0,
                            random_state=42
                        ).fit_transform(embeddings)
                    emb_umap = umap_cache[umap_key]

                    hdb = hdbscan.HDBSCAN(
                        min_cluster_size=min_cluster_size,
                        min_samples=min_samples,
                        metric='euclidean',
                        cluster_selection_epsilon=0.1,
                        gen_min_span_tree=True
                    )
                    cluster_labels = hdb.fit_predict(emb_umap)

                    results_list.append({
                        'n_neighbour': n_neighbors,
                        'n_components': n_components,
                        'min_cluster_size': min_cluster_size,
                        'min_samples': min_samples,
                        'cluster_number': len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0),
                        'noise_point': list(cluster_labels).count(-1),
                        'relative_validity': hdb.relative_validity_
                    })
                    print(f"|-- {params} tunning finished for {file_type} docs\n")

                result_df = pd.DataFrame(results_list)
                result_df.to_csv(f"./utils/data/processed/{file_type}_param_set.csv", index=False)

                # === Human selects best params ===
                param_df = pd.read_csv(f"./utils/data/processed/{file_type}_param_set.csv")

                print(f"|-- Auto-selecting optimal params for {file_type} with {len(text_list)} key sentences")
                optimal_params = self._auto_select_params(param_df, total_sentences=len(text_list))
                # === Auto-select best params ===

                emb_umap = umap.UMAP(
                    n_neighbors=int(optimal_params['n_neighbour']),
                    n_components=int(optimal_params['n_components']),
                    min_dist=0,
                    random_state=42
                )
                emb_umap_result = emb_umap.fit_transform(embeddings)

                cluster_labels = hdbscan.HDBSCAN(
                    min_cluster_size=int(optimal_params['min_cluster_size']),
                    min_samples=int(optimal_params['min_samples']),
                    metric='euclidean',
                    cluster_selection_epsilon=0.1
                )
                cluster_labels_result = cluster_labels.fit_predict(emb_umap_result)

                # --- save UMAP and HDBSCAN models for small scale documents updates
                joblib.dump(emb_umap, f"./utils/models/{file_type}/{file_type}_umap_model.pkl")
                joblib.dump(cluster_labels, f"./utils/models/{file_type}/{file_type}_hdbscan_model.pkl")

            else:
                emb_umap = joblib.load(f"./utils/models/{file_type}/{file_type}_umap_model.pkl")
                cluster_labels = joblib.load(f"./utils/models/{file_type}/{file_type}_hdbscan_model.pkl")
                emb_umap_result = emb_umap.fit_transform(embeddings)
                cluster_labels_result = cluster_labels.fit_predict(emb_umap_result)

            results = [
                {'key_sentence': text, 'cluster': int(label)}
                for i, (text, label) in enumerate(zip(text_list, cluster_labels_result))
            ]

            result_df = pd.DataFrame(results)

            if file_type in ['genie', 'pkm', 'qa']:
                print(f"|== {file_type} documents clustering finished")
                result_df.to_csv(f"./utils/data/interim/cluster/qa_series/{file_type}/{file_type}_cluster_result.csv", index=False)
            else:
                print(f"|== {file_type} documents clustering finished")
                result_df.to_csv(f"./utils/data/interim/cluster/um_series/{file_type}/{file_type}_cluster_result.csv", index=False)


        print("Ready for updating latest clustering result files")
        self._upload_to_databricks_volume('./utils/data/interim/cluster', f'{self._vol_utils}/data/interim/cluster')
        self._upload_to_databricks_volume('./utils/data/processed', f'{self._vol_utils}/data/processed')
        self._upload_to_databricks_volume('./utils/models', f'{self._vol_utils}/models')
        self._emit({"event": "stage_end", "stage": "clustering",
                    "message": "Clustering complete"})

    def key_word_extraction(self):
        """
        3. keyword extraction
        Essential elements::
            cluster_result_df = cluster_result from step clustering()
                |----------------------|
                |key_sentence | cluster|
                | "sentence"  |    3   |
                |          ...         |
                |----------------------| .csv

            keysentence_keyword_dict = sentence ↔ key word list from previous keyword extraction task
                {"sentence": ["kw_1", "kw_2", ...],
                "sentence": ["kw_1", "kw_2", ...],
                            ...
                "sentence": ["kw_1", "kw_2", ...]} .json
        """
        self._emit({"event": "stage_start", "stage": "key_word_extraction",
                    "message": "Starting keyword extraction"})
        file_type_dict = self._data_loader(task='keyword')
        _all_ft = [ft for fts in file_type_dict.values() for ft in fts]
        _kw_ft_idx = 0

        for series, file_type_lst in file_type_dict.items():
            for file_type in file_type_lst:
                _kw_ft_idx += 1

                # --- key_sentence csv ---
                cluster_result_df = pd.read_csv(f"./utils/data/interim/cluster/{series}/{file_type}/{file_type}_cluster_result.csv")
                _cluster_total = cluster_result_df['cluster'].nunique()
                self._emit({"event": "progress", "stage": "key_word_extraction",
                            "file_type": file_type, "file_type_index": _kw_ft_idx,
                            "file_type_total": len(_all_ft),
                            "step": 0, "total_steps": _cluster_total,
                            "message": f"Extracting keywords for '{file_type}' (0/{_cluster_total} clusters)"})

                # --- keysentence ↔ keyword json ---
                if os.path.exists(f'./utils/data/interim/key_word/{series}/{file_type}/keyword_{file_type}_sentence_word.json'):
                    print("\n sentence-word file existed  \n")

                    keysentence_keyword_dict = self._load_json(path = f'./utils/data/interim/key_word/{series}/{file_type}/keyword_{file_type}_sentence_word.json')

                    # === Keyword List Extraction for every doc type's clustering of key sentence
                    cluster_list = cluster_result_df['cluster'].unique().tolist()

                    sentence_word_dict = {}
                    keyword_dict = {}

                    for _cl_idx, i in enumerate(cluster_list):
                        current_cluster = i
                        clustered_df = cluster_result_df[cluster_result_df['cluster'] == current_cluster]
                        self._emit({"event": "progress", "stage": "key_word_extraction",
                                    "file_type": file_type, "file_type_index": _kw_ft_idx,
                                    "file_type_total": len(_all_ft),
                                    "step": _cl_idx + 1, "total_steps": len(cluster_list),
                                    "message": f"Extracting keywords for '{file_type}': cluster {_cl_idx + 1}/{len(cluster_list)}"})
                        print("-"*60)
                        print(f"|--- Processing cluster {i}'s key sentences")
                        print(f"|--- Cluster {i} contain {len(clustered_df['cluster'])} of keysentence under file type {file_type}")


                        group_keyword_list = []

                        for _, row in clustered_df.iterrows():
                            key_sentence = row["key_sentence"]

                            if key_sentence in keysentence_keyword_dict:
                                print(f"|-- Key Sentence:: {key_sentence} has been processed ~")
                                group_keyword_list.append(keysentence_keyword_dict[f'{key_sentence}'])
                                continue

                            else:
                                keywords = keyword_extraction(
                                    sentence=key_sentence
                                )
                                group_keyword_list.append(keywords)
                                keysentence_keyword_dict[f'{key_sentence}'] = keywords

                                # ====== Store key sentence ↔ keyword for indivdual doc ======
                                with open(f'./utils/data/interim/key_word/{series}/{file_type}/keyword_{file_type}_sentence_word.json', 'w', encoding='utf-8') as f:
                                    json.dump(keysentence_keyword_dict, f, indent=4, ensure_ascii=False)
                                # ====== Store key sentence ↔ keyword for indivdual doc ======

                                print("-"*50)
                                print(f"|-- Key Sentence:: {key_sentence} is new in {file_type} keyword list")
                                print(f"|-- Keywords:: {keywords}")


                        keyword_dict[f"cluster_{current_cluster}_keywords"] = list(set(list(itertools.chain(*group_keyword_list))))

                    print(keyword_dict)

                    with open(f'./utils/data/interim/key_word/{series}/{file_type}/keyword_{file_type}.json', 'w', encoding='utf-8') as f:
                        json.dump(keyword_dict, f, indent=4, ensure_ascii=False)

                else:
                    # === Keyword List Extraction for every doc type's clustering of key sentence
                    cluster_list = cluster_result_df['cluster'].unique().tolist()

                    sentence_word_dict = {}
                    keyword_dict = {}

                    for _cl_idx, i in enumerate(cluster_list):
                        current_cluster = i
                        clustered_df = cluster_result_df[cluster_result_df['cluster'] == current_cluster]
                        self._emit({"event": "progress", "stage": "key_word_extraction",
                                    "file_type": file_type, "file_type_index": _kw_ft_idx,
                                    "file_type_total": len(_all_ft),
                                    "step": _cl_idx + 1, "total_steps": len(cluster_list),
                                    "message": f"Extracting keywords for '{file_type}': cluster {_cl_idx + 1}/{len(cluster_list)}"})
                        print("-"*60)
                        print(f"|--- Processing cluster {i}'s key sentences")
                        print(f"|--- Cluster {i} contain {len(clustered_df['cluster'])} of keysentence \n")

                        group_keyword_list = []

                        for _, row in clustered_df.iterrows():
                            # --- check sentence ↔ keyword for generated

                            key_sentence = row["key_sentence"]
                            keywords = keyword_extraction(
                                sentence=key_sentence
                            )
                            group_keyword_list.append(keywords)
                            sentence_word_dict[f'{key_sentence}'] = keywords

                            # ====== Store key sentence ↔ keyword for indivdual doc ======
                            with open(f'./utils/data/interim/key_word/{series}/{file_type}/keyword_{file_type}_sentence_word.json', 'w', encoding='utf-8') as f:
                                json.dump(sentence_word_dict, f, indent=4, ensure_ascii=False)
                            # ====== Store key sentence ↔ keyword for indivdual doc ======

                            print("-"*50)
                            print(f"|-- Key Sentence:: {key_sentence}")
                            print(f"|-- Keywords:: {keywords} \n")

                        keyword_dict[f"cluster_{current_cluster}_keywords"] = list(set(list(itertools.chain(*group_keyword_list))))

                    print(keyword_dict)

                    with open(f'./utils/data/interim/key_word/{series}/{file_type}/keyword_{file_type}.json', 'w', encoding='utf-8') as f:
                        json.dump(keyword_dict, f, indent=4, ensure_ascii=False)


        self._upload_to_databricks_volume('./utils/data/interim/key_word', f'{self._vol_utils}/data/interim/key_word')
        self._emit({"event": "stage_end", "stage": "key_word_extraction",
                    "message": "Keyword extraction complete"})

    def final_process(self):
        """
        4. Final keyword mapping
            Output: modify meta data's keyword,
                1. ./utils/data/processed/{file_type}_result.csv
                2. modification on meta data(chatbot_documents)
        """
        self._emit({"event": "stage_start", "stage": "final_process",
                    "message": "Starting final keyword mapping"})
        file_type_dict = self._data_loader(task='final_process')

        # Load synonym cache (shared across all file types; persisted to disk incrementally)
        synonym_cache_path = './utils/data/interim/key_word/synonym_cache.json'
        synonym_cache = {}
        if os.path.exists(synonym_cache_path):
            with open(synonym_cache_path, encoding='utf-8') as _sc:
                synonym_cache = json.load(_sc)

        # ====== concat the keyworad back to each individual document ======
        for series, file_type_lst in file_type_dict.items():
            for file_type in file_type_lst:


                # === Load the data
                keysentence_df = pd.read_csv(f"./utils/data/interim/key_sentence/{series}/{file_type}/key_sentence.csv")

                keysentence_cluster_df = pd.read_csv(f"./utils/data/interim/cluster/{series}/{file_type}/{file_type}_cluster_result.csv")

                keysentence_df['cluster'] = np.nan

                # === Tag keyword
                cluster_map = dict(zip(keysentence_cluster_df['key_sentence'], keysentence_cluster_df['cluster']))

                for i in range(len(keysentence_df)):
                    lst = ast.literal_eval(keysentence_df.loc[i, 'key_sentence'])
                    text_list = list(itertools.chain(*[lst]))
                    cluster_list = [cluster_map.get(text, None) for text in text_list]

                    keysentence_df.loc[i, 'cluster'] = json.dumps(cluster_list)

                # Load sentence → keyword mapping so each document gets only its own keywords
                sentence_keyword_dict = self._load_json(
                    f'./utils/data/interim/key_word/{series}/{file_type}/keyword_{file_type}_sentence_word.json'
                )

                # === tag keyword back to keysentence_df from each document's own key sentences only
                for idx, row in keysentence_df.iterrows():
                    key_sentences = ast.literal_eval(row['key_sentence'])
                    own_keywords = []
                    for sentence in key_sentences:
                        own_keywords.extend(sentence_keyword_dict.get(sentence, []))
                    keyword_list_pool = list(set(own_keywords))
                    keysentence_df.loc[idx, 'key_word'] = json.dumps(keyword_list_pool)

                keysentence_df.to_csv(f"./utils/data/processed/{file_type}_result.csv", index=False)


        print("|== Finished keyword extraction for every document")

        # === Write expanded keywords back to Databricks table
        updates = {}
        final_file_type = ['genie', 'pkm', 'qa', 'um', 'web', 'web_um']

        # Build combined-text → (source_path, title) lookup — mirrors _data_loader logic
        text_to_meta = {}
        for row in self.db_rows:
            _title   = (row['title']   or '').strip()
            _content = (row['content'] or '').strip()
            if _title and not _content.lower().startswith('[title]:'):
                _combined = f"[title]: {_title}\n{_content}"
            else:
                _combined = _content
            text_to_meta[_combined] = (
                (row['source_path'] or '').strip(),
                _title,
            )

        for _fp_idx, i in enumerate(final_file_type):
            self._emit({"event": "progress", "stage": "final_process",
                        "file_type": i, "file_type_index": _fp_idx + 1,
                        "file_type_total": len(final_file_type),
                        "message": f"Mapping keywords to metadata for '{i}' ({_fp_idx + 1}/{len(final_file_type)})"})
            final_keysentence_df = pd.read_csv(f"./utils/data/processed/{i}_result.csv")

            for _, row in final_keysentence_df.iterrows():
                text_content = str(row["text"]).strip() if not pd.isna(row["text"]) else ''
                meta = text_to_meta.get(text_content)
                if not meta:
                    continue
                source_path, title = meta

                # With neither source_path nor title there is no key to MERGE on.
                if not source_path and not title:
                    continue

                final_keyword_lst = ast.literal_eval(row["key_word"])

                # Synonym expansion: expand unknown keywords, merge into flat list
                new_keywords = [kw for kw in final_keyword_lst if kw not in synonym_cache]
                if new_keywords:
                    new_synonyms = keyword_synonym_expansion(new_keywords)
                    synonym_cache.update(new_synonyms)
                    with open(synonym_cache_path, 'w', encoding='utf-8') as _sc:
                        json.dump(synonym_cache, _sc, indent=2, ensure_ascii=False)

                expanded = list(final_keyword_lst)
                for kw in final_keyword_lst:
                    expanded.extend(synonym_cache.get(kw, []))

                # Key on data_type too: empty-source rows (qa/web/...) match on
                # title alone, so without data_type a shared title would overwrite
                # rows across types. `i` is the data_type for this result file.
                updates[(source_path, title, i)] = list(set(expanded))

        print("|== Finished keyword mapping for every document")
        self._update_databricks_keywords(updates)
        self._upload_to_databricks_volume('./utils/data/processed', f'{self._vol_utils}/data/processed')
        self._upload_to_databricks_volume('./utils/data/interim/key_word', f'{self._vol_utils}/data/interim/key_word')
        self._emit({"event": "stage_end", "stage": "final_process",
                    "message": "Final keyword mapping complete"})

    # -------------------- helper functions -------------------- #
    def _load_embed_model(self, model_name, model_folder):
        if not os.path.exists('./utils/Qwen'):
            self._load_databricks_volume(remote_prefix=self._vol_utils, local_dir='./utils')
        print(f'|-- Loading embedding model "{model_name}" from "{model_folder}" on GPU')
        model = SentenceTransformer(
            model_folder,
            device="cuda",
            tokenizer_kwargs={
                "fix_mistral_regex": True,
                "padding_side": "left",
            },
            local_files_only=True,
        )
        print("|== Embedding model has been loaded")
        return model

    def _load_databricks_table(self) -> list:
        conn = databricks_sql.connect(
            server_hostname=self._db_host.replace("https://", ""),
            http_path=self._db_http,
            access_token=self._db_token,
        )
        try:
            cursor = conn.cursor()
            cursor.execute(
                f"SELECT title, content, data_type, source_path "
                f"FROM {self._db_table} WHERE availability = 'true'"
            )
            rows = cursor.fetchall()
            cursor.close()
        finally:
            conn.close()
        print(f"|== Loaded {len(rows)} rows from {self._db_table}")
        return rows

    def _load_databricks_volume(self, remote_prefix: str, local_dir: str):
        w = WorkspaceClient(host=self._db_host, token=self._db_token)
        local_root = Path(local_dir)
        local_root.mkdir(parents=True, exist_ok=True)
        _CHUNK = 8 * 1024 * 1024  # 8 MB
        _MODEL_EXTS = {'.safetensors', '.bin', '.pt', '.pkl'}

        # Collect all files to download first, then parallel-fetch
        pending: list[tuple[str, Path]] = []  # (remote_path, local_dest)

        def _collect(remote_path, local_path):
            for entry in w.files.list_directory_contents(remote_path):
                name = entry.path.rstrip("/").split("/")[-1]
                dest = local_path / name
                if entry.is_directory:
                    dest.mkdir(parents=True, exist_ok=True)
                    _collect(entry.path, dest)
                else:
                    rel = str(dest.relative_to(local_root))
                    is_model_weight = Path(name).suffix in _MODEL_EXTS
                    # Skip model weights that already exist — they never change between runs
                    if is_model_weight and dest.exists():
                        print(f"↷ [skip] {entry.path}  (already exists)")
                        continue
                    if rel.startswith("data") or not dest.exists():
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        pending.append((entry.path, dest))

        _collect(remote_prefix, local_root)

        def _download_one(remote_path: str, dest: Path, max_retries: int = 3):
            tmp = dest.with_suffix(dest.suffix + ".tmp")
            for attempt in range(1, max_retries + 1):
                try:
                    # 60 s socket timeout — raises if no bytes arrive within this window
                    socket.setdefaulttimeout(60)
                    response = w.files.download(remote_path)
                    written = 0
                    with open(tmp, 'wb') as fh:
                        for chunk in iter(lambda: response.contents.read(_CHUNK), b''):
                            fh.write(chunk)
                            written += len(chunk)
                    tmp.rename(dest)
                    return remote_path, written
                except Exception as exc:
                    if tmp.exists():
                        tmp.unlink()
                    if attempt < max_retries:
                        wait = 5 * attempt
                        print(f"⚠ [retry {attempt}/{max_retries}] {remote_path} — {exc} — retrying in {wait}s")
                        time.sleep(wait)
                    else:
                        raise RuntimeError(f"Failed to download {remote_path} after {max_retries} attempts") from exc
                finally:
                    socket.setdefaulttimeout(None)

        print(f"|-- Downloading {len(pending)} file(s) with 8 threads")
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = {pool.submit(_download_one, rp, dp): rp for rp, dp in pending}
            for fut in as_completed(futures):
                rp, written = fut.result()
                print(f"↓ [file] {rp}  ({written / (1024*1024):.1f} MB)")

        print(f"|== Utils synced from {remote_prefix} to {local_dir}\n")

    def _upload_to_databricks_volume(self, local_dir: str, remote_prefix: str):
        w = WorkspaceClient(host=self._db_host, token=self._db_token)
        local_path = Path(local_dir)
        for file_path in local_path.rglob("*"):
            if file_path.is_file():
                relative = file_path.relative_to(local_path)
                remote_path = f"{remote_prefix}/{relative}"
                with open(str(file_path), 'rb') as f:
                    w.files.upload(remote_path, f, overwrite=True)
                print(f"↑ [file] {remote_path}")
        print(f"|== {local_path} uploaded to {remote_prefix}\n")

    @staticmethod
    def _sql_escape(s: str) -> str:
        # Escape backslash first (Databricks string literals process \ escapes),
        # then single quotes. Order matters: '' doubling contains no backslash.
        return s.replace("\\", "\\\\").replace("'", "''")

    def _update_databricks_keywords(self, updates: dict):
        # updates keys are (source_path, title, data_type) tuples for per-chunk precision
        filtered = {k: v for k, v in updates.items() if v}
        skipped = len(updates) - len(filtered)
        if not filtered:
            print(f"|== No keywords to write (skipped {skipped} empty).")
            return

        conn = databricks_sql.connect(
            server_hostname=self._db_host.replace("https://", ""),
            http_path=self._db_http,
            access_token=self._db_token,
        )
        cursor = conn.cursor()
        BATCH_SIZE = 500
        items = list(filtered.items())
        total_written = 0
        try:
            for batch_start in range(0, len(items), BATCH_SIZE):
                batch = items[batch_start : batch_start + BATCH_SIZE]
                rows = []
                for (source_path, title, data_type), keywords in batch:
                    safe_sp    = self._sql_escape(source_path)
                    safe_title = self._sql_escape(title)
                    safe_dt    = self._sql_escape(data_type)
                    safe_kws   = self._sql_escape(json.dumps(keywords))
                    rows.append(f"('{safe_sp}', '{safe_title}', '{safe_dt}', '{safe_kws}')")
                values_clause = ",\n        ".join(rows)
                merge_sql = (
                    f"MERGE INTO {self._db_table} AS target\n"
                    f"USING (\n"
                    f"    SELECT source_path, title, data_type, from_json(keywords_json, 'array<string>') AS keywords\n"
                    f"    FROM VALUES\n"
                    f"        {values_clause}\n"
                    f"    AS t(source_path, title, data_type, keywords_json)\n"
                    f") AS source\n"
                    f"ON COALESCE(target.source_path, '') = source.source_path "
                    f"AND COALESCE(target.title, '') = source.title "
                    f"AND COALESCE(target.data_type, '') = source.data_type\n"
                    f"WHEN MATCHED THEN UPDATE SET target.keywords = source.keywords"
                )
                cursor.execute(merge_sql)
                total_written += len(batch)
                print(f"|-- Merged batch: {len(batch)} rows (total {total_written}/{len(filtered)})")
            print(f"|== Databricks update complete — written: {total_written}, skipped (empty): {skipped}")
        finally:
            cursor.close()
            conn.close()

    @staticmethod
    def _load_json(path):
        with open(path, "r", encoding="utf-8-sig") as f:
            res = json.loads(f.read())
        return res

    def _data_loader(self, task):
        """
        Customised data loader for different tasks.
        Tasks:
            keysentence::
                {
                  'qa': {
                      'file_name1': 'content1',
                      'file_name2': 'content2',
                      ...
                  },
                  'um': {
                      'file_name1': 'content1',
                      ...
                  }
                }
        """
        if task == 'keysentence':
            sentence_dict = {}
            for file_type in ['genie', 'pkm', 'qa', 'profile', 'um', 'web', 'web_um']:
                file_sentence_dict = {}
                for row in self.db_rows:
                    if row['data_type'] != file_type:
                        continue
                    source_path = (row['source_path'] or '').strip()
                    title = (row['title'] or '').strip()
                    # Row-level generation: never skip on empty source_path/source_url.
                    # qa rows have no source_path; um rows do. A row with neither
                    # source_path nor title can still be generated, but cannot be
                    # matched back during write-back (no key) — that is acceptable
                    # and handled by the guard in final_process / _update_databricks_keywords.
                    # Compound key preserves per-chunk granularity:
                    # multiple chunks of the same PDF share source_path but have distinct titles
                    chunk_key = f"{source_path}::{title}"
                    if chunk_key in file_sentence_dict:
                        print(f"|-- WARNING: duplicate chunk key '{chunk_key}', skipping duplicate")
                        continue
                    content = (row['content'] or '').strip()
                    if title and not content.lower().startswith('[title]:'):
                        combined = f"[title]: {title}\n{content}"
                    else:
                        combined = content
                    file_sentence_dict[chunk_key] = combined
                print(f"\n === Length of {file_type} files:: {len(file_sentence_dict)}")
                sentence_dict[file_type] = file_sentence_dict
            return sentence_dict

        if task == 'keyword':
            file_type_dict = {
            'qa_series': ['genie', 'pkm', 'qa'],
            'um_series': ['um', 'web', 'web_um']
            }
            return file_type_dict

        if task == 'final_process':
            file_type_dict = {
            'um_series': ['um', 'web', 'web_um'],
            'qa_series': ['genie', 'pkm', 'qa']
            }
            return file_type_dict

    @staticmethod
    def _hyperparameter_set_aggregate(param_dict):
        keys = list(param_dict.keys())
        total_set_dict = {}

        def backtrack(idx, current, set_idx):
            # idx: which key we are filling now
            # current: current partial combination (dict)
            # set_idx: current index of combination
            if idx == len(keys):
                # full combination ready, save it
                total_set_dict[f"set_{set_idx[0]}"] = current.copy()
                set_idx[0] += 1
                return

            key = keys[idx]
            for v in param_dict[key]:
                current[key] = v
                backtrack(idx + 1, current, set_idx)

            # optional cleanup
            del current[key]

        backtrack(0, {}, [0])
        return total_set_dict

    @staticmethod
    def _auto_select_params(df: pd.DataFrame, total_sentences: int) -> dict:
        """
        Automatically select the best UMAP+HDBSCAN parameter row using a composite score.

        Scoring: ALPHA * relative_validity + BETA * (1 - noise_ratio) - GAMMA * cluster_count_penalty
        Hard guards: cluster_number > 0, noise_ratio <= 0.50, cluster_number <= 0.50 * total_sentences
        Falls back to min-noise row if all rows fail the guards.
        """
        NOISE_RATIO_CEILING = 0.50
        MAX_CLUSTER_FRACTION = 0.50
        ALPHA, BETA, GAMMA = 0.70, 0.20, 0.10

        df = df.copy()
        df['noise_ratio'] = df['noise_point'] / total_sentences
        df['cluster_count_penalty'] = df['cluster_number'].apply(
            lambda c: abs(np.log(c / np.sqrt(total_sentences))) if c > 0 else 10.0
        )
        df['score'] = (
            ALPHA * df['relative_validity']
            + BETA * (1.0 - df['noise_ratio'])
            - GAMMA * df['cluster_count_penalty']
        )

        valid = df[
            (df['cluster_number'] > 0)
            & (df['noise_ratio'] <= NOISE_RATIO_CEILING)
            & (df['cluster_number'] <= MAX_CLUSTER_FRACTION * total_sentences)
        ]

        if valid.empty:
            fallback = df[df['cluster_number'] > 0]
            if fallback.empty:
                raise ValueError(
                    "All parameter combinations produced zero clusters. "
                    "Check embedding quality or expand the parameter grid in UMAPParams."
                )
            selected_idx = fallback['noise_point'].idxmin()
            print("|-- [auto_select] WARNING: all rows failed quality gates; falling back to min-noise row")
        else:
            selected_idx = valid['score'].idxmax()

        selected = df.loc[selected_idx].to_dict()
        print(
            f"|-- [auto_select] Selected params: n_neighbour={int(selected['n_neighbour'])}, "
            f"n_components={int(selected['n_components'])}, "
            f"min_cluster_size={int(selected['min_cluster_size'])}"
        )
        print(
            f"|-- [auto_select] score={selected.get('score', 0.0):.4f}, "
            f"noise_ratio={selected.get('noise_ratio', 0.0):.2%}, "
            f"clusters={int(selected['cluster_number'])}"
        )
        return selected
