from project_code.main import task1, task2, task3, task4
from project_code.utils.task_parsing import parse_testcase
from pathlib import Path

import pytest
import tomli

# Get the directory of the current test file
TEST_DIR = Path(__file__).parent

# Path to the test_cases directory
TEST_CASES_DIR = TEST_DIR / "test_cases"

# Find all .toml files in the test_cases directory
# We handle the case where the directory might not exist or is empty
if TEST_CASES_DIR.is_dir():
    TEST_CASE_FILES = list(TEST_CASES_DIR.rglob("*.toml"))
else:
    TEST_CASE_FILES = []

print(f"Discovered {len(TEST_CASE_FILES)} test case(s) in {TEST_CASES_DIR}/")

def _build_test_id(path: Path) -> str:
    try:
        with open(path, "rb") as f:
            data = tomli.load(f)
        task_type = data.get("general_info", {}).get("task_type")
    except Exception:
        task_type = None

    if task_type:
        return f"{task_type}:{path.name}"
    return path.name


@pytest.mark.parametrize(
    "test_case_path",
    TEST_CASE_FILES,
    ids=[_build_test_id(p) for p in TEST_CASE_FILES],
)
def test_runner(test_case_path):
    """
    This test function is parametrized over all .toml files in the
    test_cases directory. It parses each test case, runs the
    corresponding task, and compares the result with the expected 'verified'
    status from the TOML file.
    """
    # Load the TOML file to get the expected result
    with open(test_case_path, "rb") as f:
        data = tomli.load(f)
    expected_result = data.get("general_info", {}).get("verified", None)

    # Parse the test case spec using the provided utility
    spec = parse_testcase(str(test_case_path))

    # Check that the 'verified' key exists
    if spec.general_info.task_type in ["type1", "type2", "type3"]:
        assert expected_result is not None, f"'verified' key not found in {test_case_path.name}"

    # Select the appropriate task function based on the task type
    if spec.general_info.task_type == "type1":
        result = task1(spec)
    elif spec.general_info.task_type == "type2":
        result = task2(spec)
    elif spec.general_info.task_type == "type3":
        result = task3(spec)
    elif spec.general_info.task_type == "type4":
        # For task 4 you may want to implement additional checks on the trained model
        return 
        result = task4(spec)
    else:
        pytest.fail(f"Unknown task type: {spec.task_type!r} in {test_case_path.name}")

    # Assert that the result from the task function matches the expected result
    assert result == expected_result, f"Test case {test_case_path.name} failed. Expected {expected_result}, got {result}."

