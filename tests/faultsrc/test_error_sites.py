"""Source-anchor proof classification contracts."""

from __future__ import annotations

import pytest

from data_designer.pipelines.faultsrc import error_sites


@pytest.mark.parametrize(
    ("file", "proof"),
    (
        (
            "src/hccl.cc",
            {"expected_text": "if (ret != HCCL_SUCCESS) {"},
        ),
        (
            "src/hccl.cc",
            {"expected_text": "REPORT_PREDEFINED_ERR_MSG(\"EL0018\");"},
        ),
        (
            "src/hccl.cc",
            {"expected_text": "ret = DRV_ERROR_RESOURCE_OCCUPIED;"},
        ),
        (
            "pkg/rank.go",
            {"expected_text": "return constant.SubHealthFault"},
        ),
        (
            "module/recovery.py",
            {"expected_text": "raise RuntimeError(\"recovery failed\")"},
        ),
        (
            "module/recovery.py",
            {"expected_guard": "if retry_count >= max_retries:"},
        ),
        (
            "mapping/errors.json",
            {"expected_text": "\"EI0018\": \"device resource exhausted\""},
        ),
    ),
)
def test_executable_source_statements_are_mechanism_proofs(file, proof):
    anchor = error_sites.AnchorRef(
        kind="source_anchor",
        repo="cann/hccl",
        file=file,
        line=42,
        **proof,
    )

    assert error_sites.classify_anchor_proof(anchor) == "mechanism"


@pytest.mark.parametrize(
    ("file", "text"),
    (
        ("src/hccl.cc", "if (ret != HCCL_SUCCESS) {"),
        ("src/hccl.cc", "ret = HCCL_E_TIMEOUT;"),
        ("src/hccl.cc", 'HCCL_ERROR("device link down");'),
        ("mapping/errors.json", '"EI0015": "device link down"'),
    ),
)
def test_real_executable_forms_are_mechanism_proofs(file, text):
    anchor = error_sites.AnchorRef(
        kind="source_anchor",
        repo="cann/hccl",
        file=file,
        line=42,
        expected_text=text,
    )

    assert error_sites.classify_anchor_proof(anchor) == "mechanism"


@pytest.mark.parametrize(
    ("file", "text"),
    (
        ("src/hccl.cc", 'true, "EI0015", "device link down"'),
        ("src/hccl.cc", '"device link down"'),
        ("src/hccl.cc", '"device link down; EI0015"'),
        ("src/hccl.cc", '"query=EI0015"'),
        (
            "src/hccl.cc",
            "HcclResult HcclLinkDown(const char* reason, int status)",
        ),
        (
            "src/hccl.cc",
            "std::string HcclLinkDown(const char* reason, int status)",
        ),
    ),
)
def test_argument_echo_strings_and_signatures_are_not_mechanism_proofs(
    file,
    text,
):
    anchor = error_sites.AnchorRef(
        kind="source_anchor",
        repo="cann/hccl",
        file=file,
        line=42,
        expected_text=text,
    )

    assert error_sites.classify_anchor_proof(anchor) == "coordinate-only"


@pytest.mark.parametrize(
    ("file", "text"),
    (
        (
            "pkg/server/plugin.go",
            "func (ps *PluginServer) responseToKubelet() *v1beta1.ListAndWatchResponse {",
        ),
        (
            "pkg/ranktable/common.go",
            "func (r *BaseGenerator) GetTimeStamp() uint64 {",
        ),
        (
            "hdc_core.c",
            "STATIC void hdc_mem_info_show(unsigned int log_level)",
        ),
        (
            "hccl_network.cc",
            "HcclResult HcclNetDevGetTlsStatus(HcclNetDevCtx netDevCtx, TlsStatus* tlsStatus)",
        ),
        (
            "topoinfo_exchange_agent.cc",
            "HcclResult TopoInfoExchangeAgent::VerifyServerDevicePhysicID("
            "const std::vector<RankInfo_t>& serverInfo) const",
        ),
        ("source.py", "def recover_manager():"),
        ("source.c", "int recover_manager(void);"),
    ),
)
def test_declarations_and_signatures_are_not_mechanism_proofs(file, text):
    anchor = error_sites.AnchorRef(
        kind="source_anchor",
        repo="cann/hccl",
        file=file,
        line=42,
        expected_text=text,
    )

    assert error_sites.classify_anchor_proof(anchor) == "coordinate-only"


def test_expected_guard_cannot_rescue_a_declaration():
    anchor = error_sites.AnchorRef(
        kind="source_anchor",
        repo="cann/hcomm",
        file="module/recovery.py",
        line=42,
        expected_text="def recover_manager():",
        expected_guard="if retry_count >= max_retries:",
    )

    assert error_sites.classify_anchor_proof(anchor) == "coordinate-only"


def test_bare_guard_expression_is_not_mechanism_proof():
    anchor = error_sites.AnchorRef(
        kind="source_anchor",
        repo="cann/hccl",
        file="src/hccl.cc",
        line=42,
        expected_guard="ret != HCCL_SUCCESS",
    )

    assert error_sites.classify_anchor_proof(anchor) == "coordinate-only"


@pytest.mark.parametrize(
    ("guard", "expected"),
    (
        ("ret != HCCL_SUCCESS", "coordinate-only"),
        ("if:", "coordinate-only"),
        ("if ret != HCCL_SUCCESS:", "mechanism"),
        ("elif ret == HCCL_E_TIMEOUT:", "mechanism"),
    ),
)
def test_python_expected_guard_requires_a_complete_if_or_elif_header(
    guard, expected
):
    anchor = error_sites.AnchorRef(
        kind="source_anchor",
        repo="cann/hccl",
        file="src/recovery.py",
        line=42,
        expected_guard=guard,
    )

    assert error_sites.classify_anchor_proof(anchor) == expected


@pytest.mark.parametrize(
    "text",
    (
        "ret != HCCL_SUCCESS",
        "if:",
        "if retry_count >= max_retries:",
    ),
)
def test_bare_python_guard_fragments_are_not_mechanism_proofs(text):
    assert not error_sites.is_mechanism_proof(text, "src/recovery.py")


def test_complete_multiline_python_if_block_is_a_mechanism_proof():
    text = "if not import_flag:\n        return"

    assert error_sites.is_mechanism_proof(text, "src/recovery.py")


def test_json_array_header_without_a_member_value_is_not_mechanism_proof():
    assert not error_sites.is_mechanism_proof(
        '"NotHandleFaultCodes":[',
        "component/ascend-device-plugin/build/faultCode.json",
    )


def test_json_source_proof_rejects_duplicate_keys():
    with pytest.raises(ValueError, match="duplicate"):
        error_sites.validate_json_anchor_proof(
            '{"Codes": [1], "Codes": [2]}',
            '"Codes": [1]',
            1,
        )


def test_json_source_proof_rejects_text_that_is_only_a_json_string():
    source = '{"Other": ["\\\"Codes\\\": [2]"]}'

    with pytest.raises(ValueError, match="member"):
        error_sites.validate_json_anchor_proof(
            source,
            '"Codes": [2]',
            1,
        )


def test_json_source_proof_accepts_the_anchored_member_in_the_full_document():
    source = (
        "{\n"
        '  "FaultCustomization": [\n'
        '    {"EventId": ["80E18005"], "FaultHandling": "ManuallySeparateNPU"}\n'
        "  ]\n"
        "}\n"
    )

    error_sites.validate_json_anchor_proof(
        source,
        '"EventId": ["80E18005"],',
        3,
    )


def test_json_source_proof_accepts_a_multiline_member_starting_on_the_anchor_line():
    source = (
        "{\n"
        '  "NotHandleFaultCodes":[\n'
        '    "80E21007",\n'
        '    "80E01805"\n'
        "  ],\n"
        '  "RestartRequestCodes":[]\n'
        "}\n"
    )

    error_sites.validate_json_anchor_proof(
        source,
        '"NotHandleFaultCodes":["80E21007","80E01805"]',
        2,
    )


def test_equals_inside_a_quoted_string_is_not_an_assignment():
    text = '"query=EI0015"'

    assert error_sites._ASSIGNMENT.search(error_sites._code_plane(text)) is None
    assert not error_sites.is_mechanism_proof(text, "src/hccl.cc")


def test_source_anchor_without_proof_is_coordinate_only():
    anchor = error_sites.AnchorRef(
        kind="source_anchor",
        repo="cann/hccl",
        file="src/hccl.cc",
        line=42,
    )

    assert error_sites.classify_anchor_proof(anchor) == "coordinate-only"


def test_non_source_anchor_is_external_evidence():
    anchor = error_sites.AnchorRef(
        kind="doc_anchor",
        repo="cann/hccl",
        ref="docs/troubleshooting.md",
    )

    assert error_sites.classify_anchor_proof(anchor) == "external"


def test_statement_span_accepts_a_multiline_c_control_header():
    source = (
        "void WaitLink(int status) {\n"
        "    if (status != 0 &&\n"
        "        status != HCCL_E_AGAIN) {\n"
        "        return HCCL_E_TIMEOUT;\n"
        "    }\n"
        "}\n"
    )

    span = error_sites.statement_span_for_line(source, 3)

    assert span.start_line == 2
    assert span.end_line == 3
    assert span.text == (
        "if (status != 0 &&\n"
        "        status != HCCL_E_AGAIN) {"
    )


def test_statement_span_rejects_an_unclosed_non_control_statement():
    source = (
        "void WaitLink(int status) {\n"
        "    HCCL_ERROR(\n"
        '        "wait socket establish timeout",\n'
        "        status;\n"
    )

    with pytest.raises(ValueError, match="unclosed"):
        error_sites.statement_span_for_line(source, 3)


def test_statement_span_ignores_unmatched_delimiters_before_the_anchor():
    source = (
        "#define LEGACY_MACRO(x) )\n"
        "void WaitLink(int status) {\n"
        "    return HCCL_E_TIMEOUT;\n"
        "}\n"
    )

    span = error_sites.statement_span_for_line(source, 3)

    assert span.start_line == 3
    assert span.end_line == 3
    assert span.text == "return HCCL_E_TIMEOUT;"


def test_statement_span_keeps_a_multiline_c_initializer():
    source = (
        "void BuildMap() {\n"
        "    errors_[RT_ERROR_DEVICE_NEW] = {\n"
        '        ACL_ERROR_RT_MEMORY_ALLOCATION, "device allocation failed"};\n'
        "}\n"
    )

    span = error_sites.statement_span_for_line(source, 2)

    assert span.start_line == 2
    assert span.end_line == 3
    assert span.text == (
        "errors_[RT_ERROR_DEVICE_NEW] = {\n"
        '        ACL_ERROR_RT_MEMORY_ALLOCATION, "device allocation failed"};'
    )


def test_statement_span_keeps_a_multiline_python_raise():
    source = (
        "def validate():\n"
        "    if condition:\n"
        "        raise ValueError(\n"
        '            f"invalid value {value}")\n'
    )

    span = error_sites.statement_span_for_line(source, 4)

    assert span.start_line == 3
    assert span.end_line == 4
    assert span.text == (
        "raise ValueError(\n"
        '            f"invalid value {value}")'
    )
    assert error_sites.is_mechanism_proof(span.text, "source.py")


def test_statement_span_accepts_a_go_else_if_header():
    source = (
        "func Classify(value string) string {\n"
        "    if first(value) {\n"
        '        return "first"\n'
        "    } else if second(value) {\n"
        '        return "second"\n'
        "    }\n"
        "}\n"
    )

    span = error_sites.statement_span_for_line(source, 4)

    assert span.start_line == 4
    assert span.end_line == 4
    assert span.text == "} else if second(value) {"
    assert error_sites.is_mechanism_proof(span.text, "source.go")


def test_statement_span_ignores_delimiters_in_a_python_docstring():
    source = (
        "def build_groups():\n"
        "    '''Examples: [g0, g1], [g2, g3].'''\n"
        "    if condition:\n"
        "        raise ValueError(\n"
        '            f"invalid value {value}")\n'
    )

    span = error_sites.statement_span_for_line(source, 5)

    assert span.start_line == 4
    assert span.end_line == 5
    assert error_sites.is_mechanism_proof(span.text, "source.py")


def test_statement_span_ends_a_string_assignment_on_the_same_line():
    source = (
        "const (\n"
        '    SwitchLinkDownFaultCode = "[0x08520003,na,L2,na]"\n'
        '    HostCqeFaultCode = "4C1F8608"\n'
        ")\n"
    )

    span = error_sites.statement_span_for_line(source, 2)

    assert span.start_line == 2
    assert span.end_line == 2
    assert error_sites.is_mechanism_proof(span.text, "source.go")


def test_statement_span_ignores_delimiters_in_a_cpp_raw_string():
    source = (
        "static const char* errors = R\"JSON(\n"
        '  [{"ErrCode": "EI0019", "suggestion": {"cause": "N/A"}}]\n'
        ")JSON\";\n"
        "\n"
        "REG_FORMAT_ERROR_MSG(hcomm_g_msg.c_str(), hcomm_g_msg.size());\n"
    )

    span = error_sites.statement_span_for_line(source, 5)

    assert span.start_line == 5
    assert span.end_line == 5
    assert span.text == (
        "REG_FORMAT_ERROR_MSG(hcomm_g_msg.c_str(), hcomm_g_msg.size());"
    )


def test_statement_span_keeps_a_json_table_entry_in_a_cpp_raw_string():
    source = (
        "const std::string errors = R\"JSON(\n"
        "{\n"
        '  "ErrCode": "EI0016",\n'
        '  "ErrMessage": "invalid configuration"\n'
        "}\n"
        ")JSON\";\n"
    )

    span = error_sites.statement_span_for_line(source, 3)

    assert span.start_line == 3
    assert span.end_line == 3
    assert span.text == '"ErrCode": "EI0016",'
    assert error_sites.is_mechanism_proof(span.text, "source.cc")


def test_statement_span_keeps_a_multiline_go_composite_literal():
    source = (
        "func validate(job *Job) error {\n"
        "    if invalid(job) {\n"
        "        return &validateError{\n"
        '            reason: "SpecsError",\n'
        '            message: "job spec is not valid",\n'
        "        }\n"
        "    }\n"
        "    return nil\n"
        "}\n"
    )

    span = error_sites.statement_span_for_line(source, 3)

    assert span.start_line == 3
    assert span.end_line == 6
    assert error_sites.is_mechanism_proof(span.text, "source.go")


def test_statement_span_accepts_a_multiline_cpp_macro_call():
    source = (
        "void PreSync() {\n"
        "    } else {\n"
        "        // wait for the main stream\n"
        "        CHK_RET(\n"
        "            static_cast<HcclResult>(NotifyWait(currThread, CUSTOM_TIMEOUT)));\n"
        "    }\n"
        "}\n"
    )

    span = error_sites.statement_span_for_line(source, 5)

    assert span.start_line == 4
    assert span.end_line == 5
    assert error_sites.is_mechanism_proof(span.text, "source.cc")


def test_anchor_reference_identity_excludes_proof_text():
    catalog = error_sites.AnchorRef(
        kind="source_anchor",
        repo="cann/hccl",
        file="src/hccl.cc",
        line=42,
        function="Run",
    )
    scenario = error_sites.AnchorRef(
        kind="source_anchor",
        repo="cann/hccl",
        file="src/hccl.cc",
        line=42,
        function="Run",
        expected_text="return ret;",
        expected_guard="ret != 0",
    )

    assert scenario.same_reference(catalog)


@pytest.mark.parametrize(
    "replacement",
    (
        {"line": 43},
        {"function": "Other"},
        {"ref": "different-reference"},
    ),
)
def test_anchor_reference_identity_rejects_different_location(replacement):
    catalog = error_sites.AnchorRef(
        kind="source_anchor",
        repo="cann/hccl",
        file="src/hccl.cc",
        line=42,
        function="Run",
    )
    fields = {
        "kind": "source_anchor",
        "repo": "cann/hccl",
        "file": "src/hccl.cc",
        "line": 42,
        "function": "Run",
    }
    fields.update(replacement)
    scenario = error_sites.AnchorRef(**fields)

    assert not scenario.same_reference(catalog)
