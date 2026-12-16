from repo_explainer.evidence import EvidenceSet, add_chunk, verify_citations
from repo_explainer.search import BM25, rrf, tokenize


def test_tokenize_splits_identifiers():
    toks = tokenize("parseRepoURL build_index HTTPServer")
    assert {"parserepourl", "parse", "repo", "url", "build_index", "build", "index", "httpserver", "server"} <= set(toks)


def test_bm25_prefers_exact_identifier():
    docs = [tokenize("def price_for(item): return PRICES"), tokenize("def something_else(): pass"),
            tokenize("prices are computed somewhere")]
    s = BM25(docs).scores(tokenize("price_for"))
    assert s.argmax() == 0


def test_rrf_combines_rankings():
    fused = rrf([[1, 2, 3], [3, 1]])
    assert max(fused, key=fused.get) == 1


def test_hybrid_search_finds_symbol_and_path(index):
    top = [index.chunks[h.chunk_id].path for h in index.search("where is price_for defined", k=3)]
    assert top[0] == "shop/pricing.py"
    hits = index.search("orders", k=5, path_prefix="web/")
    assert all(index.chunks[h.chunk_id].path.startswith("web/") for h in hits)


def test_dense_path_is_used(index):
    assert index.matrix is not None and index.matrix.shape[0] == len(index.chunks)
    hits = index.search("sqlite connection", k=3)
    assert any(h.dense_rank is not None for h in hits)


def _ev(index):
    ev = EvidenceSet()
    add_chunk(ev, index, "shop/orders.py", 5, 9, reason="t")
    return ev


def test_verify_accepts_shown_lines_and_canonicalises(index):
    r = verify_citations("Pricing happens in [S1:7-7] and `shop/orders.py:5-6`.", _ev(index), index)
    refs = {c["ref"] for c in r["citations"]}
    assert refs == {"shop/orders.py:7", "shop/orders.py:5-6"}
    assert r["grounding"] == 1.0 and not r["unverified"]
    assert "`shop/orders.py:7`" in r["answer"]
    assert all(c["url"].startswith("https://github.com/acme/shop/blob/" + "a" * 40) for c in r["citations"])


def test_verify_rejects_out_of_range_and_fabricated(index):
    r = verify_citations("See [S1:40-50], [S7:1-2] and `ghost/file.py:3-4`.", _ev(index), index)
    assert r["citations"] == []
    assert len(r["unverified"]) == 3 and r["grounding"] == 0.0
    assert r["answer"].count("(unverified)") == 3


def test_verify_real_location_not_shown_is_flagged(index):
    r = verify_citations("Connection in `shop/db.py:4-5`.", _ev(index), index)
    assert r["citations"] == [] and "not in retrieved evidence" in r["answer"]


def test_verify_ignores_host_port(index):
    r = verify_citations("Runs on localhost:8000 and example.com:443.", _ev(index), index)
    assert r["unverified"] == [] and r["grounding"] is None


def test_pack_trims_on_line_boundaries_keeping_numbers():
    ev = EvidenceSet()
    ev.add("a.py", 1, 10, "\n".join(f"a = {i}" for i in range(10)))
    ev.add("big.py", 31, 150, "\n".join(f"value_{i} = compute({i})  # padding padding" for i in range(31, 151)))
    budget = len(ev.items[0].render()) + 2 + 1500
    packed = ev.pack(budget)
    second = ev.items[1]
    assert second.start == 31 and 31 < second.end < 150  # trimmed, not dropped
    assert len(packed) <= budget
    assert f"{second.end}| value_{second.end} = compute({second.end})" in packed  # real line numbers kept
    assert f"{second.end + 1}| " not in packed


def test_evidence_merges_overlaps(index):
    ev = EvidenceSet()
    a = add_chunk(ev, index, "shop/orders.py", 1, 6)
    b = add_chunk(ev, index, "shop/orders.py", 5, 9)
    assert a is b and len(ev.items) == 1
    assert (a.start, a.end) == (1, 9) and a.text.split("\n")[-1].strip().startswith("return")


def _two_sources():
    ev = EvidenceSet()
    ev.add("server.py", 40, 60, "x\n" * 21)
    ev.add("README.md", 1, 40, "y\n" * 40)
    return ev


def test_partial_overlap_is_not_verified():
    r = verify_citations("See server.py:30-55 and server.py:45-50.", _two_sources())
    assert [c["ref"] for c in r["citations"]] == ["server.py:45-50"]
    assert r["unverified"] == ["server.py:30-55"] and r["grounding"] == 0.5


def test_parenthesised_bare_and_multi_range_citations_are_each_checked():
    text = "Purged (S1:46-49), 429 at S1:51. See [S2:1-4,7-20] and [S1:41-45, S2:5-9]. Bad [S1:10-20], [S9:1]."
    r = verify_citations(text, _two_sources())
    assert {c["ref"] for c in r["citations"]} == {"server.py:46-49", "server.py:51", "README.md:1-4",
                                                  "README.md:7-20", "server.py:41-45", "README.md:5-9"}
    assert sorted(r["unverified"]) == ["S1:10-20", "S9:1"]
    assert r["grounding"] == 0.75
    assert "(S1:" not in r["answer"] and "S1:51" not in r["answer"]


def test_plain_words_are_not_citations():
    r = verify_citations("S3 is a size; the host is localhost:8080.", _two_sources())
    assert r["grounding"] is None and r["answer"].startswith("S3 is a size")


def test_evidence_ids_are_never_reused():
    ev = EvidenceSet()
    for i in range(3):
        ev.add(f"f{i}.py", 1, 3, "a\nb\nc")
    ev.items.pop(1)  # what pack() does when a source does not fit
    ev.add("g.py", 1, 2, "a\nb")
    ids = [e.sid for e in ev.items]
    assert ids == ["S1", "S3", "S4"] and len(set(ids)) == len(ids)


def test_path_filter_applies_before_the_top_k_cut():
    from repo_explainer.search import hybrid_search
    docs = [tokenize("render template page") for _ in range(80)] + [tokenize("render once")]
    bm = BM25(docs)
    paths = [f"lib/{i}.py" for i in range(80)] + ["web/view.py"]
    hits = hybrid_search("render template", bm, None, None, paths, [[] for _ in paths], k=5, pool=50,
                         allowed={80})
    assert [h.chunk_id for h in hits] == [80]


def test_unembedded_chunks_get_no_semantic_rank():
    import numpy as np

    from repo_explainer.search import hybrid_search
    docs = [tokenize("alpha"), tokenize("beta"), tokenize("gamma")]
    m = np.array([[-0.2, 0.0], [0.0, 0.0], [0.9, 0.1]], dtype=np.float32)  # chunk 1 was never embedded
    q = np.array([1.0, 0.0], dtype=np.float32)
    hits = hybrid_search("zzz", BM25(docs), m, q, ["a.py", "b.py", "c.py"], [[], [], []], k=3)
    ranked = {h.chunk_id: h.dense_rank for h in hits}
    assert 1 not in ranked and ranked[2] == 0 and ranked[0] == 1
