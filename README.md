# Capstone 02 – Custom Knowledge Chatbot (Excel + Text Based)

## Objective
Build a custom chatbot that answers user questions using data from Excel sheets and text files instead of the open internet.

## Data Sources
- Excel files: `.xlsx`, `.xls`, `.csv`
- Text files: `.txt`, `.md`

## Example Use Cases
- Company internal chatbot
- Customer support bot
- Training or policy assistant
- Product FAQ chatbot
- Employee knowledge assistant

## Core Functionality
- Upload Excel and text files
- Convert file content into text chunks
- Convert text into embeddings
- Store embeddings in a vector database
- Retrieve relevant context for user questions
- Answer questions using only the uploaded knowledge base

## Included Deliverables
- `custom_knowledge_chatbot_notebook.ipynb`
- `app.py` Streamlit website
- `requirements.txt`
- `google_stitch_ui_prompts.md`
- `sample_product_data.xlsx`
- `sample_policy.txt`
- `README.md`

## How the System Works
1. User uploads Excel/text files.
2. The system extracts text from the files.
3. The text is split into smaller chunks.
4. TF-IDF embeddings are created.
5. The embeddings are stored as a local vector database.
6. When the user asks a question, the system finds the most relevant chunks.
7. The chatbot answers using those chunks only.

## Why TF-IDF?
This beginner-friendly version uses TF-IDF because:
- It is free.
- It does not require an API key.
- It works offline.
- It is easy to explain in a capstone project.

For advanced versions, you can replace TF-IDF with:
- OpenAI embeddings
- Sentence Transformers
- FAISS
- ChromaDB
- Pinecone

## How to Run Streamlit App

Install requirements:

```bash
pip install -r requirements.txt
```

Run the website:

```bash
streamlit run app.py
```

## Streamlit Screens
- Chat interface
- File upload screen
- Chat history panel
- Knowledge base preview

## Google Stitch Screens
Use `google_stitch_ui_prompts.md` to design:
- Chat interface
- File upload screen
- Chat history panel
- Knowledge base management screen
- Admin dashboard
