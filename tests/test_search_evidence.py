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
