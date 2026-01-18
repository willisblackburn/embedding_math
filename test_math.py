import subprocess
import time

def run_test():
    # Start the process
    process = subprocess.Popen(
        ['python3', 'embedding_tool.py'],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=0  # Unbuffered
    )

    inputs = [
        'a = "king"\n',
        'b = "man"\n',
        'c = "woman"\n',
        'res = a - b + c\n',
        'res\n',  # Should output queen
        '"paris" - "france" + "germany"\n', # Should output berlin
        '2 * 3\n', # Should output 6.0
        'dp = "king" * "queen"\n', # Should equal dot product (large scalar)
        'dp\n',
        'p = ("king" - "man") * 2\n', # Test Precedence/Parentheses
        'p\n',
        'exit\n'
    ]

    print("Running tests...")
    start_time = time.time()
    
    # Write inputs
    stdout_data, stderr_data = process.communicate(input="".join(inputs))
    
    print("STDOUT:", stdout_data)
    if stderr_data:
        print("STDERR:", stderr_data)

    # Check for expected outputs
    checks = {
        "king - man + woman": "queen" in stdout_data.lower(),
        "paris - france + germany": "berlin" in stdout_data.lower(),
        "2 * 3": "6.0" in stdout_data,
        "dot product": "error" not in stdout_data.lower(), # Basic check that it didn't error
        "parentheses": "error" not in stdout_data.lower() and "king" in stdout_data.lower() # very rough check, scaled vector still similar to king
    }
    
    for name, passed in checks.items():
        if passed:
            print(f"PASS: {name}")
        else:
            print(f"FAIL: {name}")

if __name__ == "__main__":
    run_test()
