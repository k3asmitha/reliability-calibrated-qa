import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from person_a_finqa.retrieval import (tokenize, get_documents, select_evidence, retrieval_features,
                                      score_documents, rank)


def test_tokenizer_modes():
    assert tokenize("From 2006 to 2007?", "whitespace") == ["from", "2006", "to", "2007?"]
    assert tokenize("From 2006 to 2007?", "regex") == ["from", "2006", "to", "2007"]
    assert tokenize("$ 1,234.5 million ( 13 % )", "regex") == ["1,234.5", "million", "13"]


def test_documents_sentence_rows_and_index_advance():
    ex = {"pre_text": ["a", "", "c"], "post_text": ["d"],
          "table": [["", "2007"], ["debt", "57.6%"]]}
    docs = {d["id"]: d["text"] for d in get_documents(ex)}
    assert list(docs) == ["text_0", "text_2", "text_3", "table_0", "table_1"]
    assert docs["table_1"] == "the debt of 2007 is 57.6% ;"


def test_select_evidence_is_top_k_in_document_order_with_ranks():
    docs = [{"id": f"d{i}", "text": "t", "source": "x"} for i in range(5)]
    scores = [0.1, 9.0, 0.5, 7.0, 0.2]
    ev = select_evidence(docs, scores, 2)
    assert [e["id"] for e in ev] == ["d1", "d3"]            # document order, not rank order
    assert [e["rank"] for e in ev] == [1, 2]
    assert rank(scores)[:3] == [1, 3, 2]


def test_retrieval_features_top1_and_margin():
    assert retrieval_features([1.0, 5.0, 3.0]) == (5.0, 2.0)
    assert retrieval_features([4.0]) == (4.0, 4.0)
    assert retrieval_features([]) == (0.0, 0.0)


def test_score_documents_uses_injected_scorer_and_handles_empty():
    seen = {}

    def fake(td, tq):
        seen["td"], seen["tq"] = td, tq
        return [float(len(d)) for d in td]
    docs = [{"id": "a", "text": "x y", "source": "s"}, {"id": "b", "text": "---", "source": "s"}]
    out = score_documents("what 2007?", docs, "regex", scorer=fake)
    assert out == [2.0, 1.0]
    assert seen["td"][1] == ["<empty>"] and seen["tq"] == ["what", "2007"]
    assert score_documents("q", [], scorer=fake) == []
