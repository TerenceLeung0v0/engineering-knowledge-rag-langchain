"""
Refused or unresolved questions must never reach the LLM.

Runs the real build_rag_chain() with every real gate; only the embeddings,
the FAISS index and the LLM are replaced by local fakes.
"""
import pytest
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

import src.rag.chain as chain_module
from src.rag.policy import REFUSAL_TEXT
from src.schemas import RetrievalOption, SourceRef

LLM_ANSWER = "Fake LLM answer."
MQTT_QUERY = "mqtt qos 1 delivery"
AMBIGUOUS_QUERY = "how does publish work"


def _doc(filename: str, page: int, text: str, domain: str) -> Document:
    return Document(
        page_content=text,
        metadata={
            "source": f"/x/{filename}",
            "page": page,
            "domain": domain,
            "doc_type": "guide",
            "product": domain,
            "tag_signature": f"{domain}|guide|{domain}",
            "entities": [domain],
        },
    )


MQTT_1 = _doc("mqtt.md", 1, "MQTT QoS 1 is at least once.", "mqtt")
MQTT_2 = _doc("mqtt.md", 9, "MQTT QoS 2 is exactly once.", "mqtt")
AWS_1 = _doc("aws.md", 1, "AWS IoT Core topics.", "aws_iot")
AWS_2 = _doc("aws.md", 9, "AWS IoT Core publish.", "aws_iot")

ADMITTED = [(MQTT_1, 0.10), (MQTT_2, 0.40)]
AMBIGUOUS = [(MQTT_1, 0.500), (AWS_1, 0.501), (MQTT_2, 0.502), (AWS_2, 0.503)]


class _FakeEmbeddings:
    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]


class _FakeVectorstore:
    def __init__(self, pairs):
        self._pairs = pairs

    def similarity_search_with_score(self, query, k):
        return self._pairs[:k]


@pytest.fixture
def run(monkeypatch):
    """Return run(payload, pairs) -> (result, prompts the LLM received)."""
    def _run(payload, pairs):
        prompts = []

        def _llm(prompt):
            prompts.append(prompt.to_string())
            return LLM_ANSWER

        monkeypatch.setattr(chain_module, "build_embeddings", lambda cfg: _FakeEmbeddings())
        monkeypatch.setattr(chain_module.FAISS, "load_local", lambda *a, **k: _FakeVectorstore(pairs))
        monkeypatch.setattr(chain_module, "build_llm", lambda cfg: RunnableLambda(_llm))

        return chain_module.build_rag_chain().invoke(payload), prompts

    return _run


@pytest.mark.parametrize(
    "query, pairs, reason",
    [
        pytest.param("what is the capital of france", ADMITTED, "Out of domain", id="ood"),
        pytest.param(MQTT_QUERY, [(MQTT_1, 1.5)], "No relevant documents found", id="dense-too-far"),
        pytest.param(MQTT_QUERY, [], "No relevant documents found", id="dense-no-hits"),
        pytest.param("compare mqtt vs kafka", ADMITTED, "Missing document coverage for: kafka", id="coverage"),
        pytest.param(
            "what does the mqtt specification itself say about qos",
            ADMITTED,
            "Missing required source-identity coverage: equivalence_group:mqtt_v3_1_1_spec",
            id="r7-identity",
        ),
    ],
)
def test_refusal_never_invokes_llm(run, query, pairs, reason):
    result, prompts = run({"input": query}, pairs)

    assert prompts == []
    assert result["status"] == "refuse"
    assert result["refusal_reason"] == reason
    assert result["source_documents"] == []
    assert result["answer"]


def test_dense_refusal_ignores_stale_caller_answer(run):
    # A consumer may feed a previous result dict back into the chain.
    result, prompts = run({"input": MQTT_QUERY, "answer": "stale"}, [])

    assert prompts == []
    assert result["answer"] == REFUSAL_TEXT


def test_invalid_option_selection_never_invokes_llm(run):
    option = RetrievalOption(1, [MQTT_1], [SourceRef("mqtt.md", 1)], 0.5)
    result, prompts = run(
        {"input": MQTT_QUERY, "selected_option": 99, "options": [option]}, AMBIGUOUS
    )

    assert prompts == []
    assert result["status"] == "refuse"
    assert result["refusal_reason"] == "Invalid selection: 99"
    assert result["answer"] == REFUSAL_TEXT


def test_selected_option_without_evidence_never_invokes_llm(run):
    option = RetrievalOption(1, [], [], 0.5)
    result, prompts = run(
        {"input": MQTT_QUERY, "selected_option": 1, "options": [option]}, AMBIGUOUS
    )

    assert prompts == []
    assert result["refusal_reason"] == "No relevant documents found"


def test_ambiguity_reaches_llm_only_after_selection(run):
    result, prompts = run({"input": AMBIGUOUS_QUERY}, AMBIGUOUS)

    assert prompts == []
    assert result["status"] == "ambiguous"
    assert len(result["options"]) == 2

    chosen = result["options"][0]
    result, prompts = run(
        {
            "input": AMBIGUOUS_QUERY,
            "selected_option": chosen.option_id,
            "options": result["options"],
        },
        AMBIGUOUS,
    )

    assert len(prompts) == 1
    assert result["status"] == "ok"
    assert result["source_documents"] == chosen.docs


def test_admitted_evidence_invokes_llm_once_with_context(run):
    result, prompts = run({"input": MQTT_QUERY}, ADMITTED)

    assert len(prompts) == 1
    assert MQTT_1.page_content in prompts[0]
    assert MQTT_QUERY in prompts[0]
    assert result["status"] == "ok"
    assert result["answer"] == LLM_ANSWER
    assert result["source_documents"] == [MQTT_1, MQTT_2]
