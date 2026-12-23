# YouTube RAG Pipeline with Timestamp Citations

Ask questions about a YouTube video, or summarize it, and get answers that point to the moments they came from. The models run on your own computer, so no API key or payment is needed.

## Features

- **Timestamp citations:** answers cite time ranges in seconds, with links to the retrieved moments.
- **Custom chunking:** transcript segments are grouped into chunks that end at a sentence where possible, keeping their start and end times.
- **Local and free:** embeddings and answer generation both run locally.

## Tech stack

| Part | Tool |
| --- | --- |
| Transcript | `youtube-transcript-api` |
| Framework | LangChain (LCEL) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector store | FAISS |
| Language model | `llama3.2` through Ollama |

## How it works

1. Fetch the transcript (text, start time, duration).
2. Group the segments into chunks of up to about 150 words.
3. Embed the chunks and index them in FAISS.
4. Retrieve the 4 chunks closest to the question.
5. Ask the model to answer from those chunks and cite their time ranges.

Summaries use the whole transcript, processed in parts.

## Setup

You need Python 3.10 or newer and [Ollama](https://ollama.com/download).

```bash
git clone https://github.com/advay23/youtube-rag-summarizer.git
cd youtube-rag-summarizer
python3 -m venv venv
source venv/bin/activate    # Windows: venv\Scripts\activate
pip install -r requirements.txt
ollama pull llama3.2
```

## Usage

```bash
jupyter notebook main.ipynb
```

1. Set `vid_id` to the video's ID (the part after `v=` in its link).
2. Run all cells.
3. Ask your own question:

```python
ask("What is the main point of the video?")
```

## Limitations

- The video needs captions. The notebook looks for English ones.
- A small local model can make mistakes or cite the wrong time, so check the linked moments.
- Without a graphics card, answers and summaries can be slow.
- `langchain-community`, which provides the FAISS integration, is being sunset and shows a warning.
