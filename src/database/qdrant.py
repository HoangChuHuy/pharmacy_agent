import os
import uuid
from typing import List, Dict, Optional
from qdrant_client import QdrantClient
from qdrant_client.http import models
from qdrant_client.http.models import Distance, VectorParams
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.documents import Document
from dotenv import load_dotenv
from typing import List, Union, Literal
from sentence_transformers import SentenceTransformer
from loguru import logger
import requests
from urllib.parse import urlparse
from src.config.configs import *
from src.craw_data.http_retry import RETRY_STATUS, request_with_retry
from tqdm import tqdm
load_dotenv()

# TEI trả 429 khi hàng đợi đầy (đang bận), nên thử lại thay vì dừng cả quá trình embedding
EMBEDDING_RETRY_STATUS = RETRY_STATUS | {429}


class QdrantVectorStore:
    def __init__(
        self,
        collection_name: str,
        embedding_model:str= EMBEDDING_MODEL,
        embedding_api:str = EMBEDDING_API,
        embedding_type: Literal['api', 'local'] = EMBEDDING_TYPE
    ):
        """
        Initialize Qdrant vector store manager.

        Args:
            collection_name (str): Name of the collection
            embedding_type (str): 'api' embeds through embedding_api, 'local' loads embedding_model.
                Indexing and search always use the same one, so vectors stay comparable.
        """
        self.collection_name = collection_name
        self.vector_size = int(os.getenv("vector_size", 768))
        # Initialize Qdrant client
        self.client = QdrantClient(url=QDRANT_URL)
        self.embedding_model = embedding_model
        self.embedding_api = embedding_api
        self.embedding_type = embedding_type

        if self.embedding_type == "api":
            if not self.embedding_api:
                raise ValueError("EMBEDDING_TYPE=api nhưng chưa đặt EMBEDDING_API")
            # Dùng chung một kết nối cho mọi request thay vì mở kết nối mới mỗi batch
            self.session = requests.Session()
            # Kích thước collection lấy từ chính vector API trả về
            try:
                self.vector_size = len(self.get_embedding(["kiểm tra"])[0])
            except Exception as err:
                raise RuntimeError(f"Không gọi được EMBEDDING_API {self.embedding_api}: {err}") from err
        elif self.embedding_model:
            path = os.path.join("models", self.embedding_model)
            if os.path.exists(path=path):
                self.model = SentenceTransformer(path, trust_remote_code=True)
            else:
                self.model = SentenceTransformer(self.embedding_model, trust_remote_code=True)
                self.model.save(path)
                self.model = SentenceTransformer(path, trust_remote_code=True)
            # Kích thước collection phải khớp với model, không dùng giá trị mặc định
            self.vector_size = self.model.get_sentence_embedding_dimension()

    def get_embedding(self, sentences:Union[List[str], str]="", emb_type: Optional[Literal['api', 'local']] = None):
        emb_type = emb_type or self.embedding_type
        if emb_type == "local":
            embeddings = self.model.encode(sentences, batch_size=32)
            return embeddings.tolist()
        else:
            data = [sentences] if isinstance(sentences, str) else list(sentences)
            # Server giới hạn số câu mỗi request, nên chia nhỏ theo EMBEDDING_API_BATCH_SIZE
            embeddings = []
            for i in range(0, len(data), EMBEDDING_API_BATCH_SIZE):
                embeddings.extend(self._embed_batch_api(data[i:i + EMBEDDING_API_BATCH_SIZE]))
            return embeddings

    def _embed_batch_api(self, batch: List[str]) -> List[List[float]]:
        """Gọi EMBEDDING_API cho một batch. Lỗi được ném ra để nơi gọi dừng, thay vì nhận None rồi hỏng ở bước sau.

        Hỗ trợ hai định dạng, nhận biết qua đường dẫn của URL:
        - TEI `/embed`: gửi {"inputs": [...]}, trả về list vector.
        - OpenAI-compatible `.../embeddings` (TEI, vLLM, Ollama, LiteLLM): gửi {"input": [...], "model": ...},
          trả về {"data": [{"index": i, "embedding": [...]}, ...]}.
        """
        if urlparse(self.embedding_api).path.rstrip("/").endswith("/embeddings"):
            payload = {"input": batch}
            if self.embedding_model:
                payload["model"] = self.embedding_model
        else:
            payload = {"inputs": batch, "truncate": True}

        response = request_with_retry(self.session, "POST", self.embedding_api, json=payload,
                                      headers={"accept": "application/json"}, timeout=120,
                                      retry_status=EMBEDDING_RETRY_STATUS)
        if not response.ok:
            # Body của TEI/vLLM ghi rõ nguyên nhân (vd. batch quá lớn), raise_for_status() thì không
            raise RuntimeError(f"EMBEDDING_API trả về {response.status_code}: {response.text[:500]}")

        body = response.json()
        if isinstance(body, dict):
            items = sorted(body["data"], key=lambda item: item.get("index", 0))
            embeddings = [item["embedding"] for item in items]
        else:
            embeddings = body
        if len(embeddings) != len(batch):
            raise ValueError(f"API trả về {len(embeddings)} vector cho {len(batch)} câu")
        return embeddings

    def create_collection(self) -> bool:
        """
        Create a new collection if it doesn't exist.
        
        Returns:
            bool: True if collection was created or already exists
        """
        try:
            collections = self.client.get_collections().collections
            collection_names = [collection.name for collection in collections]
            
            if self.collection_name not in collection_names:
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=self.vector_size,
                        distance=Distance.COSINE
                    )
                )
                logger.info(f"Created collection: {self.collection_name}")
            return True
        except Exception as e:
            logger.error(f"Error creating collection: {str(e)}")
            return False
    
    def delete_collection(self) -> bool:
        """
        Delete the collection if it exists.
        
        Returns:
            bool: True if collection was deleted or didn't exist
        """
        try:
            collections = self.client.get_collections().collections
            collection_names = [collection.name for collection in collections]
            
            if self.collection_name in collection_names:
                self.client.delete_collection(collection_name=self.collection_name)
                logger.info(f"Deleted collection: {self.collection_name}")
            else:
                logger.info(f"Collection {self.collection_name} does not exist")
            
            return True
        except Exception as e:
            logger.error(f"Error deleting collection: {str(e)}")
            return False
    
    def add_documents(self, documents: List[Document], ids: Optional[List[int]] = None) -> bool:
        """
        Add documents to the collection.

        Args:
            documents (List[Dict]): List of documents with text and metadata
            ids (List[int], optional): Point ids; the same id overwrites the old point instead of adding a duplicate

        Returns:
            bool: True if documents were added successfully
        """
        try:
            # Create collection if it doesn't exist
            if not self.create_collection():
                pass
            # Prepare documents for insertion
            points = []
            embeddings = self.get_embedding([doc.page_content for doc in documents])
            for i, (doc, emb) in enumerate(zip(documents, embeddings)):
                # Generate embedding for the document text
                # Create point with embedding and metadata
                point = models.PointStruct(
                    id=ids[i] if ids else str(uuid.uuid4()),
                    vector=emb,
                    payload={
                        "text": doc.page_content,
                        "metadata": doc.metadata
                    }
                )
                points.append(point)
            
            # Upload points to collection
            self.client.upsert(
                collection_name=self.collection_name,
                points=points
            )
            return True
            
        except Exception as e:
            logger.error(f"Error adding documents: {str(e)}")
            return False
        
    def search(self, query: str, k: int = 5):
        query_embedding = self.get_embedding([query])[0]

        # Search for similar vectors
        results = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_embedding,
            limit=k
        )
        return results
    
    def get_relevant_documents(self, query: str, k: int = 5) -> List[Dict]:
        """
        Search for similar documents using vector similarity.
        
        Args:
            query (str): Search query
            k (int): Number of results to return
            
        Returns:
            List[Dict]: List of similar documents with scores
        """
        try:
            # Search for similar vectors
            results = self.search(query, k)
            processed_results = []
            for scored_point in results:
                processed_results.append({
                    "text": scored_point.payload["text"],
                    "metadata": scored_point.payload.get("metadata", {}),
                    "score": scored_point.score
                })
            
            return processed_results
            
        except Exception as e:
            logger.error(f"Error searching documents: {str(e)}")
            return []
    
    def get_collection_info(self) -> Dict:
        """
        Get information about the collection.
        
        Returns:
            Dict: Collection information
        """
        try:
            collection_info = self.client.get_collection(self.collection_name)
            return {
                "name": collection_info.name,
                "vectors_count": collection_info.vectors_count,
                "points_count": collection_info.points_count,
                "status": collection_info.status
            }
        except Exception as e:
            logger.error(f"Error getting collection info: {str(e)}")
            return {}

    def insert_points(self, text:str, metadata:dict ,emb:list):
        point = models.PointStruct(
                id=str(uuid.uuid4()),
                vector=emb,
                payload={
                    "text": text,
                    "metadata": metadata
                }
                )
        self.client.upsert(
            collection_name=self.collection_name,
            points=[point]
        )

def main():
    # Example usage
    embeddings = GoogleGenerativeAIEmbeddings(
            model=os.getenv("embedding_model", "models/embedding-001"),
            google_api_key=os.getenv("GOOGLE_API_KEY"),
            task_type = "RETRIEVAL_QUERY"
        )
    vector_store = QdrantVectorStore(collection_name="thue", embeddings=embeddings)    

    # Search for similar documents
    query = "Thông tin các khoản chịu thuế"
    results = vector_store.get_relevant_documents(query, k=10)
    
    logger.info("\nSearch Results:")
    for i, result in enumerate(results, 1):
        logger.info(f"\n{i}. Score: {result['score']:.4f}")
        logger.info(f"Text: {result['text']}")
        logger.info(f"Metadata: {result['metadata']}")

if __name__ == "__main__":
    main()