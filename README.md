# Medicine RAG Chatbot

This project is a chatbot that uses a Retrieval-Augmented Generation (RAG) system to answer questions about medicines. It uses a combination of a Neo4j graph database and a Qdrant vector database to retrieve information.

## Features

- **Chatbot Interface**: A user-friendly interface built with Gradio to interact with the chatbot.
- **RAG Agent**: An intelligent agent that can understand user queries, plan execution steps, and generate responses based on retrieved information.
- **Multi-source Retrieval**: Retrieves information from both a Neo4j graph database for structured data and a Qdrant vector database for unstructured data.
- **Tools**: The agent is equipped with the following tools:
    - `search_by_name`: Search for medicine information by its name.
    - `search_by_query`: Search for medicine information using a natural language query.
    - `recommend_alternatives`: Recommend alternative medicines.
    - `recommend_by_indications`: Recommend medicines based on symptoms or indications.

## Project Structure

```
medicine/
├── docker/
│   └── docker-compose.yml
├── main.py
├── requirements.txt
└── src/
    ├── agent/
    │   ├── agent.py
    │   └── tools.py
    ├── config/
    │   └── configs.py
    ├── database/
    │   ├── mysql_connector.py
    │   ├── neo4j_graph_db.py
    │   └── qdrant.py
    ├── models/
    │   └── medicine_detail.py
    └── utils/
        └── embedding_medicine.py
```

## How to Run

### 1. Prerequisites

- Python 3.8+
- Docker and Docker Compose

### 2. Setup Environment

Create a `.env` file in the root directory and add the following environment variables. You can get the `GOOGLE_API_KEY` from [Google AI Studio](https://aistudio.google.com/):

```
GOOGLE_API_KEY="YOUR_GOOGLE_API_KEY"
EMBEDDING_MODEL="Sentence Transformer Model"
QDRANT_COLLECTION="Qdrant collection"
# "api" embeds through EMBEDDING_API (a Text Embeddings Inference server), "local" loads EMBEDDING_MODEL.
# Indexing and search must use the same setting, otherwise the vectors are not comparable.
EMBEDDING_TYPE="local"
EMBEDDING_API="http://<tei-host>:<port>/embed"
# Also accepts an OpenAI-compatible endpoint (TEI, vLLM, Ollama...): "http://<host>:<port>/v1/embeddings",
# in which case EMBEDDING_MODEL is sent as the "model" field.
# Max sentences per request; TEI accepts 32 by default (--max-client-batch-size).
EMBEDDING_API_BATCH_SIZE=32

```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
pip install --upgrade mysql-connector-python
```

### 4. Start Services

This project uses Neo4j, MySQL, and Qdrant as services. You can start them using Docker Compose:

```bash
docker-compose -f docker/docker-compose.yml up -d
```

The services run under the Compose project `medicine`. MySQL is published on host port `3307` and Qdrant on `6335`, so set `MYSQL_PORT=3307` in `.env`.

Data is stored on disk in `neo4j/`, `mysql/` and `qdrant/` at the project root (ignored by git), so it survives removing or recreating the containers. Deleting these directories deletes the data.

### 5. Run process data

Import data to sql from this file: [medicine.csv](https://drive.google.com/file/d/1t3XVyYivkgpZzSFs8kKh9PDmjDojqf6Z/view?usp=sharing)

```bash

usage: embedding_medicine.py [-h] [--is_spliting_chunks] [--is_embedding] [--limit LIMIT] [--csv_file CSV_FILE]
                             [--embedding_index EMBEDDING_INDEX] [--is_insert_neo4j]

Script xử lý dữ liệu với tuỳ chọn.

options:
  -h, --help            show this help message and exit
  --is_spliting_chunks  Chia dữ liệu thành chunks hay không (bool). Bảng chunks được dựng lại từ đầu.
  --is_embedding        Embedding bảng chunks vào Qdrant hay không (bool).
  --limit LIMIT         Chỉ chunk N thuốc đầu tiên, dùng để chạy thử (0 = tất cả).
  --csv_file CSV_FILE   Đường dẫn đến file dữ liệu để insert vào trong mysql
  --embedding_index EMBEDDING_INDEX
                        Bỏ qua các chunk có id <= giá trị này, dùng để chạy tiếp embedding (int).
  --is_insert_neo4j     Có insert vào Neo4j hay không (bool).


```

### 6. Run the Application

```bash
python main.py
```


This will start the Gradio interface at `http://localhost:8080`.

## How it Works

The application uses a RAG agent to answer questions about medicines. The agent is built using `langgraph`:

```
START → Router ─┬─ chitchat / out_of_scope / emergency → Responder → END
                └─ medicine → Planner → Executor (loop over steps) → Grader
                                 ↑                                     │
                                 └──────── not enough info ────────────┤
                                                                       ↓
                                                         Summarizer → END
```

1.  **Router**: Classifies the question as `medicine`, `chitchat`, `out_of_scope` or `emergency`.
2.  **Responder**: Answers greetings and out-of-scope questions directly, and returns a fixed safety message for emergencies.
3.  **Planner**: Creates a structured plan (Pydantic `Plan`) of at most `MAX_STEPS_PER_PLAN` tool calls. On re-plan it sees previous attempts and the Grader's feedback, and repeated steps are filtered out.
4.  **Executor**: Runs each step of the plan. A failing tool is treated as an empty result.
5.  **Grader**: Checks whether the retrieved information is enough to answer. If not, it sends feedback back to the Planner, up to `MAX_PLAN_ITERATIONS` planning rounds.
6.  **Summarizer**: Generates the final answer from the retrieved information.

The agent uses a combination of a Neo4j graph database and a Qdrant vector database to retrieve information. The Neo4j database stores structured information about medicines, such as their names, types, and indications. The Qdrant database stores unstructured information, such as descriptions and usage instructions. 