from pipeline.keyword_extraction import *
from dotenv import load_dotenv
from config import *

if __name__ == '__main__':
    # ====== AWS key area ======
    load_dotenv()
    os.environ['AWS_ACCESS_KEY_ID'] = os.getenv("AWS_ACCESS_ID")
    os.environ['AWS_SECRET_ACCESS_KEY'] = os.getenv("AWS_SECRET_KEY")
    os.environ['AWS_DEFAULT_REGION'] = os.getenv("AWS_REGION")
    os.environ['ERROR_CODE'] = os.getenv("ERROR_CODE")
    sagemaker = boto3.client("sagemaker-runtime", region_name=os.getenv("AWS_REGION", "us-east-2"))
    ERROR_TYPE = os.getenv("ERROR_CODE", "")
    # ====== AWS key area ======

    # `./product_overview_key.md` provides the catalog context used to filter
    # brand/product names out of extracted keywords (see pipeline/prompt.py).
    # In production this file is generated from a live product catalog; here
    # it's just a static markdown file you maintain yourself (sample included).

    ### | if task='series' -> mapping all documents, else process single batch of new added documents |
    keyword = KeywordExtractor(machine='airplane', task='single_batch')

    # keyword.key_sentence_extraction()
    # keyword.clustering()
    # keyword.key_word_extraction()
    # keyword.final_process()
    keyword.run()
