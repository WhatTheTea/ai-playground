from unstructured.partition.html import partition_html
from unstructured.chunking.title import chunk_by_title
from unstructured.documents.elements import Element
from rank_bm25 import BM25Okapi
from nltk.tokenize import word_tokenize
from openai import OpenAI

HANDBOOK_URL = "https://www.reactiveui.net/docs/handbook/"

HANDBOOK_PAGES = [
    "collections",
    "commands/index",
    "commands/binding-commands",
    "commands/canceling"
]

def get_chunked_handbook() -> list[Element]:
    elements = []

    for page in HANDBOOK_PAGES:
        full_url = HANDBOOK_URL + page + ".html"
        elements.extend(partition_html(url=full_url, skip_headers_and_footers=True))

    return chunk_by_title(elements, max_characters=1500, combine_text_under_n_chars=400, multipage_sections=False)

if __name__ == "__main__":
    chunked_elements = get_chunked_handbook()
    tokenized_corpus = [word_tokenize(element.text) for element in chunked_elements]
    bm25 = BM25Okapi(tokenized_corpus)
    ai = OpenAI(base_url="http://localhost:8080/v1",
    api_key = "sk-no-key-required")
    
    should_continue = True
    while should_continue:
        query = input("Enter your question (or type 'exit' to quit): ")
        if query.lower() == 'exit':
            should_continue = False
            continue
        
        tokenized_query = word_tokenize(query)
        top_context =  [str(x) for x in bm25.get_top_n(tokenized_query, chunked_elements, n=3)]
        
        prompt = "Context: \n".join(top_context) + f"\n\nQuestion: {query}\nAnswer:"

        completion = ai.completions.create(
            model="Llama-3.2-3B-Instruct",
            prompt=prompt,
        )

        print("AI: "+completion.choices[0].text)
        
    
