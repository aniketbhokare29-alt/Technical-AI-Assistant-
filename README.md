# Technical AI Assistant

A beginner-friendly technical tutor built with Python, Streamlit, LangChain, and the Google Gemini API. It explains programming and computer science concepts, streams answers, remembers the active conversation, and can answer questions from uploaded PDF and TXT documents.

## Features

- Technical explanations, practical examples, and code formatted as Markdown.
- Progressive Gemini responses with follow-up questions supported by conversation history.
- Separate chats with independent context, chat switching, and a clear-current-chat control.
- PDF and UTF-8 TXT uploads for retrieval-augmented generation (RAG).
- PDF page citations and document source references in answers.
- Upload validation, API error handling, and a dark responsive Streamlit interface.

## Technology stack

| Area | Technology |
| --- | --- |
| Language | Python 3.11 or newer |
| Interface | Streamlit 1.67.0 |
| LLM framework | LangChain 1.5.0 |
| Chat and embeddings | `langchain-google-genai` 4.5.3 |
| Chat model | Gemini 3.8 Flash by default |
| Embedding model | `gemini-embedding-2-preview` by default |
| Vector search | FAISS CPU |
| PDF parsing | pypdf |
| Configuration | python-dotenv |

Dependency versions are declared in `requirements.txt`.

## Project layout

```text
Technical-AI-Assistant/
├── app.py
├── chatbot.py
├── config.py
├── prompts.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── .streamlit/
│   └── config.toml
├── services/
│   ├── llm_service.py
│   ├── memory_service.py
│   └── rag_service.py
├── utils/
│   ├── document_loader.py
│   └── text_splitter.py
└── data/
    └── .gitkeep
```

`app.py` contains the Streamlit interface. `chatbot.py` connects it to the model service. `services/` handles Gemini requests, session chat history, document embeddings, FAISS indexing, and retrieval. `utils/` validates and loads uploads and splits them into passages. `config.py` reads environment settings, while `prompts.py` defines the technical tutor instructions.

## Windows installation

Install Python 3.11 or newer and open PowerShell in the project directory. Create a virtual environment and install the dependencies:

```powershell
py -3.11 -m venv .venv
\.venv\Scripts\python.exe -m pip install --upgrade pip
\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If `py -3.11` is unavailable, install Python 3.11 or newer from [python.org](https://www.python.org/downloads/windows/) and use the matching `python` executable to create `.venv`.

## Configure the Gemini API key

Copy the example environment file and edit the new `.env` file:

```powershell
Copy-Item .env.example .env
notepad .env
```

Set `GOOGLE_API_KEY` to a key from [Google AI Studio](https://aistudio.google.com/app/apikey). Do not commit `.env`; the repository ignores it. Optional model overrides are also available:

```dotenv
GEMINI_MODEL=gemini-3.8-flash
GEMINI_EMBEDDING_MODEL=gemini-embedding-2-preview
```

The app reads these values at startup. Restart Streamlit after changing `.env`.

## Run the application

```powershell
\.venv\Scripts\python.exe -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501). If the API key is missing, the app explains how to configure it and disables chat and document indexing.

## Ask questions about your documents

1. In the sidebar, choose one or more PDF or TXT files.
2. Select **Add selected documents** and wait for extraction and embedding to finish.
3. Ask a question in the chat. Relevant passages are retrieved from the session's FAISS index and included in the Gemini request.
4. Open **Sources from your documents** below an answer to see the referenced file and PDF page numbers.
5. Use the **×** control beside a file to remove it from the current session and rebuild the index.

The app accepts PDF and UTF-8 TXT files up to 20 MB each, with at most 10 documents per session. PDFs are limited to 300 pages and 1,500 text chunks per file. Scanned PDFs that contain no extractable text are not OCR-processed.

## Example questions

- Explain Python decorators with an example.
- What is the difference between a stack and a queue?
- How does an SQL JOIN work?
- Explain this algorithm's time complexity.
- According to the uploaded document, what are the main design constraints?

## Data and privacy notes

- Chat history, uploaded document text, embeddings, and the FAISS index are kept in Streamlit session memory; they are not saved as durable local files. They are lost when the session ends or the server restarts.
- Uploaded text is sent to Google to create embeddings. Retrieved passages and your question are sent to Gemini to generate an answer.
- API keys are read from environment variables and are not written by this app to logs or shown as values in the interface; raw provider exceptions are kept out of the UI.
- Uploaded files are checked for type, size, UTF-8 encoding (TXT), PDF signature, encryption, page count, and extractable text.

## Screenshots

Add screenshots here when available, for example:

```text
![Technical AI Assistant chat interface](docs/screenshots/technical-ai-assistant.png)
```

## Troubleshooting

- **API key missing:** Check that `.env` is beside `app.py`, that it contains `GOOGLE_API_KEY=...`, and restart Streamlit.
- **Gemini request failed:** Check the API key, model access, network connection, and Google AI Studio quota.
- **Document indexing failed:** Confirm the file is a readable PDF or UTF-8 TXT, under the size/page/chunk limits, and that the key can access the embedding model.
- **No relevant passage found:** The answer will say it is using general model knowledge. Rephrase the question or check that the document contains extractable text.

## Future improvements

- OCR support for scanned PDFs.
- Durable chat and document storage with user authentication.
- Additional document formats, source previews, and answer feedback.
- Automated tests and deployment configuration.
