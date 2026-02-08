# Embedding Math

A command-line utility for generating/analyzing embedding vectors and performing math on them.

## Installation

1.  **Install Python 3** (if not already installed).
2.  **Create a virtual environment**:
    ```bash
    python3 -m venv .venv [--prompt ...]
    ```
3.  **Activate the virtual environment**:
    ```bash
    source .venv/bin/activate
    ```
4.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

Run the program:
```bash
python3 embedding_tool.py
```

### Options

- `--model`: Specify the Gensim model to load.
  ```bash
  python3 embedding_tool.py --model word2vec-google-news-300
  ```

### Syntax

The tool supports a REPL with the following syntax:

- **Expressions**: `"word1" + "word2"`, `"vector" * 2.5`
- **Assignments**: `var = "word"`
- **Parentheses**: `("a" + "b") * c`

Examples:
```
> "king" - "man" + "woman"
> "paris" - "france" + "germany"
> ("king" - "man") * 2
```
