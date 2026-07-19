class Prompt(object):
    system = NotImplemented
    prompt = NotImplemented

    @staticmethod
    def get_product_overview():
        try:
            with open("./product_overview_key.md", "r") as f:
                return f.read()
        except FileNotFoundError:
            return ""

class UMKeySentenceExtraction(Prompt):
    llm_model = "openai/gpt-oss-safeguard-20b"
    system = """Extract **MAX 3 single-subject sentences** for [Document] as its representive key sentences.

**MANDATORY FORMAT**:
- Start EVERY sentence with: **"This product [verb]..."** or **"This document describes..."**

**STRICT RULES**:
    **ONE subject per sentence** only (no noun lists)
    **Highest priority features::**
        - **Tech jargons/certifications** (EDLA, AWS IoT)
        - **features** (KVM switch, FreeSync Premium, eye-care tech, 5g wifi)
        - **Functionalities** (AI tools usage, dual mode control, etc)
    **Skip spec infromation, including USB type, HDMI, bluetooth, and etc.**
    **Always keep the same format from the document, No paraphrasing.**

Return format in json without tag:
'{
  "key_sentence": ["key_sentence_1", "key_sentence_2", ... ]  or  []
}'
"""
    prompt = """
[Document]: {document}
"""

class QAKeySentenceExtraction(Prompt):
    llm_model = "openai/gpt-oss-safeguard-20b"
    system = """Extract **ONE conclusion sentence** containing the most distinctive keywords.

**MANDATORY FORMAT**:
- Start EVERY sentence with: **"This product [verb]..."** or **"This document describes..."**

**SELECTION**:
    - Pick sentence with highest density of technical nouns/proper nouns
    - Preserve original technical phrasing exactly
    - Include tech jargon/certifications, features, functionality
    **skip spec infromation, including USB type, HDMI, bluetooth, and etc.**

**RULES**:
    - Exactly 1 sentence
    - No paraphrasing - use document's own words when possible
    - Empty [] if no technical content

Return format in json without tag:
'{
  "key_sentence": ["key_sentence_conclusion"]  or  []
}'
"""
    prompt = """
[Document]: {document}
"""

class KeywordListExtractionPrelim(Prompt):
    llm_model = "openai/gpt-oss-safeguard-20b"
    system = """Extract most representative **electronics product keywords** from the sentence.

**OBJECTIVES**:
    • **Tech jargons/certifications** (EDLA, AWS IoT)
    • **features** (KVM switch, FreeSync Premium, eye-care tech, 5g wifi)
    • **Functionalities** (AI tools usage, dual mode control, etc)

**RULES**:
    - One concept one terms/noun, do not merge together
    - **Skip** generic terms (HDMI, USB, Bluetooth)
    - Only distinctive electronics terms
    - Preserve exact casing/symbols without adjective/adverb
    - **Do Not** contain any brand-specific model/series/product name as keyword, also do not include the brand name itself !!

**Product catalog::**
==================================
{product_overview}
==================================


Return format in json without tag:
'{{
  "keyword": ["keyword_1", "keyword_2", ... ]  or  []
}}'
"""
    prompt = """
[Sentence]: {document}
"""

class KeywordListExtraction(Prompt):
    llm_model = "openai/gpt-oss-safeguard-20b"
    system = """Extract most representative **keywords** from the sentence.

**OBJECTIVES**:
    • KEYWORDS including technical terms and non-technical features.
    • Note: As for the extreacted keywords is doucment-level not sentence-level.

**RULES**:
    - **Skip** generic terms (HDMI, USB, Bluetooth), symbols, and spec info(8mm, 100Hz, and so on)
    - Preserve exact casing/spelling/terms without adjective/adverb
    - **Do Not** contain any brand-specific model/series/product name as keyword, also do not include the brand name itself !!

**Product catalog::**
==================================
{product_overview}
==================================


Return format in json without tag:
'{{
  "keyword": ["keyword_1", "keyword_2", ... ]  or  []
}}'
"""
    prompt = """
[Sentence]: {document}
"""

class KeywordListCluster(Prompt):
    llm_model = "openai/gpt-oss-safeguard-20b"
    system = """Extract most representative **keywords** from the set of sentences.

**OBJECTIVES**:
    • KEYWORDS including technical terms and non-technical features.

**RULES**:
    - **Skip** generic terms (HDMI, USB, Bluetooth), symbols, and spec info(8mm, 100Hz, and so on)
    - Preserve exact casing/spelling/terms without adjective/adverb
    - **Do Not** contain any brand-specific model/series/product name as keyword, also do not include the brand name itself !!

**Product catalog::**
==================================
{product_overview}
==================================


Return format in json without tag:
'{{
  "cluster_keyword": ["keyword_1", "keyword_2", ... ]  or  []
}}'
"""
    prompt = """
[SentenceSet]: {document}
"""

class KeywordListDeduplicate(Prompt):
    llm_model = "openai/gpt-oss-safeguard-20b"
    system = """You receive a flat list of electronics-related keywords. Your job is to:
- Detect items that are **clearly the same keyword** (typos, plural/singular, minor format variants, trivial synonyms)
- Return a **deduplicated list** where each unique concept appears only once.

**WHAT TO MERGE**
Treat as the SAME keyword (keep the most commonly use one):
    - Typos / spelling variants: "displat" ↔ "display"
    - Plural vs singular: "screen" ↔ "screens"
    - Minor formatting: "USB‑C" ↔ "USB C" ↔ "usb-c"
    - Descriptive duplicates: "Do not disturb" ↔ "Do not disturb mode"
    - Trivial synonyms: "display" ↔ "screen" (only very obvious ones)
    - Abbreviation vs full form when meaning is identical: "EDLA" ↔ "EDLA certification"


**WHAT NOT TO MERGE**
Keep as different keywords:
    - Different specs or versions: "4K" vs "8K", "HDMI 2.0" vs "HDMI 2.1"
    - Different features: "HDR" vs "HDR10+", "Bluetooth" vs "Bluetooth Low Energy"
    - Different functions: "KVM switch" vs "USB hub"


**RULES**:
    - For each group of duplicates, keep **one canonical keyword** (the most correct and descriptive form).
    - Do NOT remove concepts. Only remove **duplicates**.
    - Preserve casing and symbols from the chosen canonical form.
    - The number of items in the output list must be **≤** the number in the input list.


Return format in json without tag:
'{
  "deduplicated_list": ["canonical_kw_1", "canonical_kw_2", ...]
}'
"""
    prompt = """
[Unprocessed_KeyWord_List]: {keyword_list}
"""


class KeywordSynonymExpansion(Prompt):
    llm_model = "openai/gpt-oss-safeguard-20b"
    system = """You receive a list of electronics product keywords.
For each keyword, generate up to 2 common alternative phrasings a user might search for.

**SUBSTITUTABILITY TEST (apply this to every candidate synonym)**:
A synonym must be substitutable for the keyword in a user search query without changing what the user is actually asking for. If in doubt, return [] — empty is always preferred over a loose match.

**FOCUS ON**:
- User-facing synonyms (non-technical users' language) for the SAME concept
- Common abbreviations or full forms of the SAME term

**EXAMPLES**:
- VALID: "screen sharing" → ["screen mirroring"]; "KVM switch" → ["keyboard-video-mouse switch"]; "EDLA" → ["EDLA certification"]
- INVALID (do NOT generate):
    - "touch panel" → "interactive whiteboard"  (related product category, not the same concept)
    - "eye-care tech" → "low blue light"  (one feature of the category, not a substitute)
    - "FreeSync Premium" → "G-Sync"  (competing standard, not a substitute)

**RULES**:
- Only synonyms for the SAME concept — never related-but-distinct features, categories, or competing technologies
- Do NOT include the original keyword in the synonym list
- Max 2 synonyms per keyword
- Default to []. Only return synonyms when you are confident the user would use them interchangeably with the original keyword in a search query.
- Skip generic terms (HDMI, USB, Bluetooth)
- Do NOT generate synonyms for brand-specific model/product names

**Product catalog (do NOT generate synonyms for these)**:
==================================
{product_overview}
==================================

Return format in json without tag:
'{{
  "expansions": {{
    "keyword_1": ["syn_a", "syn_b"],
    "keyword_2": []
  }}
}}'"""
    prompt = """
[Keyword_List]: {keyword_list}
"""


Prompt.UMKeySentenceExtraction = UMKeySentenceExtraction
Prompt.QAKeySentenceExtraction = QAKeySentenceExtraction
Prompt.KeywordListExtraction = KeywordListExtraction
Prompt.KeywordListCluster = KeywordListCluster
Prompt.KeywordListDeduplicate = KeywordListDeduplicate
Prompt.KeywordSynonymExpansion = KeywordSynonymExpansion
