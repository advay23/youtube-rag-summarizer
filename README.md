# YouTube RAG Pipeline with Timestamp Citations

Ask questions about a YouTube video, or summarize it, with answers cited by time range in seconds.

## Setup (Python 3.10+)

    python3 -m venv venv
    source venv/bin/activate      # Windows: venv\Scripts\activate
    pip install -r requirements.txt
    curl -fsSL https://ollama.com/install.sh | sh   # Linux
    ollama pull llama3.2

## Use

    jupyter notebook main.ipynb

Set `vid_id` in the second cell and run all cells.

## How it works

1. Fetches the transcript (text, start, duration).
2. Groups segments into chunks that end at a sentence where possible, keeping start and end times.
3. Embeds them locally with all-MiniLM-L6-v2 and indexes them in FAISS.
4. Retrieves the 4 closest chunks and asks the model to cite their time ranges.

## Limits

Citations reduce made-up answers but cannot eliminate them, so check the linked moments.
A small local model can be slow and can cite wrong times. `summarize()` takes longer for long videos.
