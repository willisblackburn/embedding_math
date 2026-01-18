#!/usr/bin/env python3
import os
import sys
import numpy as np
import readline
import atexit
import argparse

# Ensure data is stored locally within the project
project_root = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(project_root, '.data')
os.makedirs(data_dir, exist_ok=True)
os.environ['GENSIM_DATA_DIR'] = data_dir

import gensim.downloader as api

class EmbeddingInterpreter:
    def __init__(self, model_name="glove-wiki-gigaword-50"):
        print(f"Loading embedding model ({model_name})... this may take a moment.")
        try:
            self.model = api.load(model_name)
            print("Model loaded successfully.")
        except Exception as e:
            print(f"Error loading model: {e}")
            sys.exit(1)
        
        self.variables = {}

    def get_embedding(self, value):
        """Converts a word to a vector, or retrieves a variable."""
        # Check if it's a string literal (quoted)
        if value.startswith('"') and value.endswith('"'):
            word = value[1:-1]
            try:
                return self.model[word]
            except KeyError:
                raise ValueError(f"Word '{word}' not found in vocabulary.")
        
        # Otherwise, treat as variable
        if value in self.variables:
            return self.variables[value]
        
        raise ValueError(f"Variable '{value}' not defined.")

    def vector_to_word(self, vector):
        """Finds the closest word to the given vector."""
        # most_similar returns list of (word, similarity)
        # We perform a check to see if the result is exactly one of the inputs??
        # The prompt says "convert the result back into a new word"
        # We'll just take the top match.
        similar = self.model.similar_by_vector(vector, topn=3)
        if similar:
            # Return a formatted string of the top 3
            return ", ".join([f"{word} ({score:.2f})" for word, score in similar])
        return "<unknown>"

    def tokenize(self, expression_str):
        tokens = []
        i = 0
        while i < len(expression_str):
            char = expression_str[i]
            if char.isspace():
                i += 1
                continue
            
            if char == '"':
                i += 1
                start = i
                while i < len(expression_str) and expression_str[i] != '"':
                    i += 1
                if i >= len(expression_str):
                    raise ValueError("Unterminated string literal")
                tokens.append(('STRING', expression_str[start:i]))
                i += 1
            elif char.isalpha():
                start = i
                while i < len(expression_str) and expression_str[i].isalnum():
                    i += 1
                tokens.append(('VAR', expression_str[start:i]))
            elif char.isdigit() or char == '.':
                start = i
                while i < len(expression_str) and (expression_str[i].isdigit() or expression_str[i] == '.'):
                    i += 1
                tokens.append(('NUMBER', float(expression_str[start:i])))
            elif char in "+-*=()":
                tokens.append(('OP', char))
                i += 1
            else:
                raise ValueError(f"Unexpected character: {char}")
        return tokens

    def parse_expression(self, tokens):
        # Grammar:
        # expr   -> term { (+|-) term }
        # term   -> factor { * factor }
        # factor -> NUMBER | STRING | VAR | ( expr )
        
        self.tokens = tokens
        self.pos = 0
        
        def peek():
            if self.pos < len(self.tokens):
                return self.tokens[self.pos]
            return None

        def consume(expected_type=None, expected_val=None):
            token = peek()
            if not token:
                raise ValueError("Unexpected end of expression")
            if expected_type and token[0] != expected_type:
                raise ValueError(f"Expected {expected_type}, got {token[0]}")
            if expected_val and token[1] != expected_val:
                raise ValueError(f"Expected {expected_val}, got {token[1]}")
            self.pos += 1
            return token

        def parse_factor():
            token = peek()
            if not token:
                raise ValueError("Unexpected end of expression")
            
            if token[0] == 'NUMBER':
                consume('NUMBER')
                return token[1] # Float
            elif token[0] == 'STRING':
                consume('STRING')
                return self.get_vector(token[1])
            elif token[0] == 'VAR':
                consume('VAR')
                val = self.variables.get(token[1])
                if val is None:
                    raise ValueError(f"Variable '{token[1]}' not defined")
                return val
            elif token[0] == 'OP' and token[1] == '(':
                consume('OP', '(')
                val = parse_expr()
                consume('OP', ')')
                return val
            else:
                raise ValueError(f"Unexpected token in factor: {token}")

        def parse_term():
            left = parse_factor()
            while True:
                token = peek()
                if token and token[0] == 'OP' and token[1] == '*':
                    consume('OP', '*')
                    right = parse_factor()
                    # Determine type of multiplication
                    # Vector * Vector -> Dot product (Scalar)
                    # Vector * Scalar -> Scaled Vector
                    # Scalar * Scalar -> Scalar
                    if isinstance(left, np.ndarray) and isinstance(right, np.ndarray):
                        left = np.dot(left, right)
                    else:
                        left = left * right
                else:
                    break
            return left

        def parse_expr():
            left = parse_term()
            while True:
                token = peek()
                if token and token[0] == 'OP' and token[1] in ('+', '-'):
                    op = consume()[1]
                    right = parse_term()
                    if op == '+':
                        left = left + right
                    else:
                        left = left - right
                else:
                    break
            return left

        result = parse_expr()
        if self.pos < len(self.tokens):
            raise ValueError(f"Unexpected token at end: {peek()}")
        return result

    def get_vector(self, word):
        try:
            return self.model[word]
        except KeyError:
             # Try case insensitive fallback
             if word.lower() in self.model:
                 return self.model[word.lower()]
             raise ValueError(f"Word '{word}' not found in vocabulary.")

    def execute(self, line):
        if not line.strip():
            return
        
        try:
            tokens = self.tokenize(line)
        except ValueError as e:
            print(f"Tokenizer Error: {e}")
            return

        # Check for assignment: VAR = ... 
        # But wait, logic might use '=' in expression? No, grammar assumes assignment is top level statement.
        target_var = None
        if len(tokens) > 2 and tokens[0][0] == 'VAR' and tokens[1][0] == 'OP' and tokens[1][1] == '=':
            target_var = tokens[0][1]
            tokens = tokens[2:] # invalidates self.tokens inside parse if we reused execution object directly, but we pass tokens.
        
        try:
            # Re-init parser state for this expression
            result = self.parse_expression(tokens)
        except Exception as e:
            print(f"Evaluation Error: {e}")
            return

        if target_var:
            self.variables[target_var] = result
        else:
            if isinstance(result, np.ndarray):
                print(self.vector_to_word(result))
            elif isinstance(result, (float, int, np.floating, np.integer)):
                 # Check if it looks like a dot product (could be large) or simple scalar
                 print(f"{result:.4f}")
            else:
                print(result)

def main():
    parser = argparse.ArgumentParser(description="Embedding Math CLI")
    parser.add_argument("--model", "-m", default="glove-wiki-gigaword-50", help="Name of the Gensim model to load (default: glove-wiki-gigaword-50)")
    args = parser.parse_args()

    interpreter = EmbeddingInterpreter(model_name=args.model)
    print("Embedding Math REPL. Type 'exit' to quit.")
    print("Syntax: \"word\" + \"other\" - \"third\" OR var = ...")
    
    # Setup readline history
    history_file = os.path.join(data_dir, 'history')
    try:
        readline.read_history_file(history_file)
    except (FileNotFoundError, OSError) as e:
        # Ignore history errors (missing file or permission issues)
        # We can print a warning if it's a permission error, but usually silent is better for UX
        pass
    
    def save_history():
        try:
            readline.write_history_file(history_file)
        except OSError:
            pass

    atexit.register(save_history)

    
    while True:
        try:
            line = input("> ")
            if line.strip().lower() in ('exit', 'quit'):
                break
            interpreter.execute(line)
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        except Exception as e:
            print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
