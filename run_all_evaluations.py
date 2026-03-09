#!/usr/bin/env python3
"""
Run evaluate_robustness.py on all TOML files in test_cases/task directory
and log the results.
"""

import subprocess
import sys
import os
import re
from pathlib import Path
from datetime import datetime

def extract_hyperparameters():
    """Extract hyperparameters from project_code/main.py"""
    main_py_path = Path("project_code/main.py")
    if not main_py_path.exists():
        return None

    with open(main_py_path, 'r') as f:
        content = f.read()

    # Extract hyperparameters using regex
    hyperparams = {}
    patterns = {
        "pgd_steps": r'pgd_steps\s*=\s*(\d+)',
        "warmup_epochs": r'warmup\s*=\s*(\d+)',
        "adv_weight": r'adv_w\s*=\s*([\d.]+)',
        "learning_rate": r'learning_rate\s*=\s*([\d.e-]+)',
        "batch_size": r'batch_size\s*=\s*(\d+)',
    }

    for key, pattern in patterns.items():
        match = re.search(pattern, content)
        if match:
            value = match.group(1)
            # Convert to appropriate type
            if '.' in value or 'e' in value:
                hyperparams[key] = float(value)
            else:
                hyperparams[key] = int(value)

    # Calculate total epochs
    if "warmup_epochs" in hyperparams:
        # Look for n_epochs pattern (warmup+50)
        n_epochs_match = re.search(r'n_epochs\s*=\s*warmup\s*\+\s*(\d+)', content)
        if n_epochs_match:
            hyperparams["total_epochs"] = hyperparams["warmup_epochs"] + int(n_epochs_match.group(1))

    return hyperparams

def main():
    # Extract hyperparameters from main.py
    hyperparameters = extract_hyperparameters()

    # Create timestamp for log file
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = f"evaluation_results_{timestamp}.log"

    # Find all .toml files in test_cases/task
    test_cases_dir = Path("test_cases/task4")
    if not test_cases_dir.exists():
        print(f"Error: Directory {test_cases_dir} does not exist")
        sys.exit(1)

    toml_files = sorted(test_cases_dir.glob("*.toml"))

    if not toml_files:
        print(f"No .toml files found in {test_cases_dir}")
        sys.exit(1)

    print(f"Starting evaluation of all test cases...")
    print(f"Log file: {log_file}")
    print("=" * 60)
    if hyperparameters:
        print("\nHyperparameters (from project_code/main.py):")
        for key, value in hyperparameters.items():
            print(f"  {key}: {value}")
    print("=" * 60)
    print()

    # Track results
    total = 0
    passed = 0
    failed = 0
    results = []

    # Open log file
    with open(log_file, 'w') as log:
        log.write(f"Evaluation Results - {timestamp}\n")
        log.write("=" * 60 + "\n\n")
        if hyperparameters:
            log.write("Hyperparameters (from project_code/main.py):\n")
            for key, value in hyperparameters.items():
                log.write(f"  {key}: {value}\n")
            log.write("\n")
        log.write("=" * 60 + "\n\n")

        for spec_file in toml_files:
            total += 1
            print("=" * 60)
            print(f"Running: {spec_file.name}")
            print("=" * 60)

            log.write("=" * 60 + "\n")
            log.write(f"Running: {spec_file}\n")
            log.write("=" * 60 + "\n")

            # Run the evaluation
            try:
                # Set up environment to suppress warnings
                env = os.environ.copy()
                env['PYTHONWARNINGS'] = 'ignore'

                result = subprocess.run(
                    [sys.executable, "evaluate_robustness.py", "--spec", str(spec_file)],
                    capture_output=True,
                    text=True,
                    timeout=600,  # 10 minute timeout per test
                    env=env
                )

                # Write output to log
                output = result.stdout + result.stderr
                log.write(output)
                log.write("\n")

                # Print to console
                print(output)

                # Check if passed
                if "OVERALL: FULL POINTS" in output:
                    passed += 1
                    status = "✓ PASSED"
                    results.append((spec_file.name, "PASSED"))
                else:
                    failed += 1
                    status = "✗ FAILED"
                    results.append((spec_file.name, "FAILED"))

                print(status)
                log.write(status + "\n")

            except subprocess.TimeoutExpired:
                failed += 1
                status = "✗ TIMEOUT"
                results.append((spec_file.name, "TIMEOUT"))
                print(status)
                log.write(status + "\n")

            except Exception as e:
                failed += 1
                status = f"✗ ERROR: {str(e)}"
                results.append((spec_file.name, f"ERROR: {str(e)}"))
                print(status)
                log.write(status + "\n")

            print()
            log.write("\n")

        # Write summary
        summary = f"""
{"=" * 60}
SUMMARY
{"=" * 60}
Total tests: {total}
Passed: {passed}
Failed: {failed}
{"=" * 60}

Detailed Results:
"""
        for name, status in results:
            summary += f"  {name}: {status}\n"

        summary += f"\nComplete results saved to: {log_file}\n"

        print(summary)
        log.write(summary)

    print(f"\nResults saved to: {log_file}")

    # Exit with error code if any tests failed
    sys.exit(0 if failed == 0 else 1)

if __name__ == "__main__":
    main()
