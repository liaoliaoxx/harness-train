from copy import deepcopy


ONTOLOGY_VERSION = "semantic-actions-v1"

BENCHMARK_ONTOLOGIES = {
    "spreadsheetbench": {
        "metric": "semantic_ned",
        "reference": "successful_teacher_trace",
        "actions": [
            "LOAD_WORKBOOK",
            "INSPECT_WORKBOOK",
            "WRITE_CELLS",
            "SET_FORMULA",
            "FORMAT_CELLS",
            "SAVE_WORKBOOK",
            "VERIFY_WORKBOOK",
            "ANSWER",
        ],
    },
    "docvqa": {
        "metric": "semantic_ned",
        "reference": "successful_vision_or_ocr_trace",
        "actions": [
            "INSPECT_DOCUMENT",
            "PREPROCESS_DOCUMENT",
            "OCR_DOCUMENT",
            "LOCATE_REGION",
            "READ_REGION",
            "VERIFY_ANSWER",
            "ANSWER",
        ],
    },
    "alfworld": {
        "metric": "semantic_ned",
        "reference": "plan.high_pddl",
        "actions": [
            "NAVIGATE",
            "PICKUP",
            "PUT",
            "OPEN",
            "CLOSE",
            "TOGGLE",
            "HEAT",
            "COOL",
            "CLEAN",
            "SLICE",
            "FINISH",
        ],
    },
}

EVOAGENT_DOMAIN_ONTOLOGIES = {
    "code_implementation": {
        "metric": "semantic_ned",
        "actions": [
            "INSPECT_PROBLEM",
            "IMPLEMENT_SOLUTION",
            "RUN_SOLUTION",
            "RUN_TESTS",
            "SUBMIT_CODE",
        ],
    },
}

BENCHMARK_ALIASES = {
    "spreadsheet": "spreadsheetbench",
    "evoagent": "evoagentbench",
}

DOMAIN_ALIASES = {
    "code implementation": "code_implementation",
    "code": "code_implementation",
}


def _normalize_name(value):
    return str(value or "").strip().lower().replace("-", "_")


def benchmark_ontology(benchmark, domain=None):
    benchmark_name = _normalize_name(benchmark)
    benchmark_name = BENCHMARK_ALIASES.get(benchmark_name, benchmark_name)
    if benchmark_name == "evoagentbench":
        domain_name = _normalize_name(domain).replace("_&_", "_")
        domain_name = DOMAIN_ALIASES.get(domain_name, domain_name)
        policy = EVOAGENT_DOMAIN_ONTOLOGIES.get(domain_name)
        if policy is None:
            return {
                "version": ONTOLOGY_VERSION,
                "benchmark": benchmark_name,
                "domain": domain_name or None,
                "metric": "not_applicable",
                "actions": [],
                "reason": "This release supports only EvoAgentBench Code Implementation.",
            }
        result = deepcopy(policy)
        result.update(
            {
                "version": ONTOLOGY_VERSION,
                "benchmark": benchmark_name,
                "domain": domain_name,
                "reference": result.get("reference", "successful_domain_trace"),
            }
        )
        return result
    policy = BENCHMARK_ONTOLOGIES.get(benchmark_name)
    if policy is None:
        return {
            "version": ONTOLOGY_VERSION,
            "benchmark": benchmark_name,
            "domain": None,
            "metric": "not_applicable",
            "actions": [],
            "reason": "No frozen semantic-action ontology exists for this benchmark.",
        }
    result = deepcopy(policy)
    result.update({"version": ONTOLOGY_VERSION, "benchmark": benchmark_name, "domain": None})
    return result


def semantic_ned_applicable(benchmark, domain=None):
    return benchmark_ontology(benchmark, domain).get("metric") != "not_applicable"
