#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
TEST_CASES_DIR="${PROJECT_ROOT}/test_cases"
MAIN_MODULE="project_code.main"

if [[ ! -d "${TEST_CASES_DIR}" ]]; then
	echo "No test cases directory found at ${TEST_CASES_DIR}"
	exit 0
fi

SPECS_FOUND=0
HAD_ERROR=0

while IFS= read -r spec_path; do
	SPECS_FOUND=1
	display_path="${spec_path#${PROJECT_ROOT}/}"
	echo "Evaluating spec ${display_path}..."
	if ! python -m "${MAIN_MODULE}" --spec "${spec_path}"; then
		echo "Error while evaluating ${display_path}" >&2
		HAD_ERROR=1
	fi
done < <(find "${TEST_CASES_DIR}" -type f -name '*.toml' | sort)

if [[ "${SPECS_FOUND}" -eq 0 ]]; then
	echo "No .toml test cases found under ${TEST_CASES_DIR}"
	exit 0
fi

exit "${HAD_ERROR}"
