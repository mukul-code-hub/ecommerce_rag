# pip install openai
# pip install chromadb

from openai import OpenAI
from typing import List, Dict
import chromadb

# 1. Creating an open ai client
openai_client = OpenAI(OPENAI_API_KEY)

# 2. Defining embedding and llm model
EMBEDDIND_MODEL = "text-embedding-3-small"
LLM_MODEL = "gpt-5.4"

# 3. Create sample documents.
POLICY_DOCUMENTS = [
    {
        "id": "return_policy_1",
        "text": (
            "Customers can return eligible products within 30 days of delivery. "
            "Products must be unused, undamaged, and in original packaging. "
            "Digital products, opened personal care items, and perishable goods "
            "are not eligible for return."
        ),
        "metadata": {
            "category": "returns",
            "source": "return_policy"
        }
    },
    {
        "id": "refund_policy_1",
        "text": (
            "Refunds are processed after the returned product passes quality check. "
            "Refunds to cards, UPI, and net banking usually take 5 to 7 business days. "
            "COD refunds require bank details and may take 7 to 10 business days."
        ),
        "metadata": {
            "category": "refunds",
            "source": "refund_policy"
        }
    },
    {
        "id": "shipping_policy_1",
        "text": (
            "Standard shipping takes 3 to 5 business days. "
            "Express shipping takes 1 to 2 business days and may include additional charges. "
            "Orders above ₹999 are eligible for free standard shipping. "
            "Remote pin codes may take 5 to 8 business days."
        ),
        "metadata": {
            "category": "shipping",
            "source": "shipping_policy"
        }
    },
    {
        "id": "warranty_policy_1",
        "text": (
            "Electronics come with a 1-year manufacturer warranty. "
            "Warranty covers manufacturing defects only. "
            "Accidental damage, liquid damage, and physical breakage are not covered. "
            "Dead-on-arrival products must be reported within 7 days of delivery."
        ),
        "metadata": {
            "category": "warranty",
            "source": "warranty_policy"
        }
    },
    {
        "id": "cancellation_policy_1",
        "text": (
            "Customers can cancel an order before it is shipped. "
            "Once the order has been shipped, cancellation is not allowed. "
            "Customers may refuse delivery or request a return after delivery "
            "if the product is eligible under the return policy."
        ),
        "metadata": {
            "category": "cancellation",
            "source": "cancellation_policy"
        }
    }
]

# 4. Create Embedding.
def create_embedding(text: List[str]) -> List[List[float]]:
    responses = openai_client.embeddings.create(
        model=EMBEDDIND_MODEL,
        input=text)
    
    embedding = [item.embedding for item in responses.data]

    return embedding

# 5. To setup vector database
def setup_vector_db():
    chromadb_client = chromadb.PersistentClient(path="./chroma_policy_db")
    collection  = chromadb_client.get_or_create_collection(
        name="ecommerce_collection", 
        embedding_function=None
    )

    return collection

#6. store documetns inside vector db
def store_documents_in_vectorDB(collection):
    ids = [document["ids"] for document in POLICY_DOCUMENTS]
    texts = [document["text"] for document in POLICY_DOCUMENTS]
    metadatas = [document["metadata"] for document in POLICY_DOCUMENTS]

    embeddings = create_embedding(texts)

    collection.upsert(
        ids = ids,
        metadatas = metadatas,
        documents = texts,
        embeddings = embeddings
    )
    

#7. Retriever component
def retrieval_policy(query:str, collection, top_k:int=3):
    query_embedding = create_embedding([query])[0]

    #Perform similarty search
    result = collection.query(
        query_embedding = query_embedding, 
        n_results=top_k
        )

    #document = result["document"][0]
    #metdadata = result["metdadata"][0]
    #distance = result["distance"][0]
    return result["documents"][0]

# 8. Build prompt for the LLM
def build_prompt(query:str, retrieved_documents):

    context=""
    no_of_retrieveddocument = len(retrieved_documents)

    for index in range(0,no_of_retrieveddocument):
        document = retrieved_documents[index]
        context += f"Policy Document {index} | {document}\n" 
    prompt = f"""
    You are a helpful customer support assistant for an e-commerce company.

    Answer the customer's question using ONLY the policy context provided below.

    Rules:
    1. Do not make up policy details.
    2. If the answer is not present in the context, say:
   "I do not have enough information in the provided policy documents."
    3. Keep the answer simple, clear, and customer-friendly.
    4. Mention important conditions or exceptions if they are present in the context.

    Policy Context:
    {context}

    Customer Question:
    {query}

    Final Answer:
    """
# 9. Generate the final aswer using the context
def generate_answer(query:str, retrieved_documents):

    prompt = build_prompt(query, retrieved_documents)
    responses = openai_client.responses.create(
        model=LLM_MODEL,
        input=prompt
    )

    responses.output_text

    
# 10. Resolve the user query with RAG.
def answer_with_rag(query:str, collection, top_k:int = 3):
    retrieve_document = retrieval_policy(query, collection, top_k)

    answer = generate_answer(query, retrieve_document)

    return answer

def answer_without_rag(query):
    response = openai_client.responses.create(
        model=LLM_MODEL,
        input=query
    )

    return response.output_text

def main():
    collections = setup_vector_db()
    store_documents_in_vectorDB(collections)
    
    user_query = "When will inget my refund ? "

    answer_withoutrag = answer_without_rag(user_query)
    print(answer_withoutrag)

    answer = answer_with_rag(user_query, collections)

    print("Answer with RAG: ", answer)





    



