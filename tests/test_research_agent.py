import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from swarm_reason.research import (
    ClaimQuery,
    ConfidentialityGuard,
    EvidenceRecord,
    EvidenceSnapshot,
    GeminiResearchLLM,
    LocalJudgeResearchLLM,
    PublicWebFetcher,
    ResearchAgent,
    SearchHit,
    SolverResearchLLM,
    _extract_relevant_passage,
    audit_citations,
    canonicalize_url,
    expand_research_snapshots,
    ground_quote_in_text,
    is_paraphrase_duplicate,
    redact_confidential_draft,
    rewrite_arxiv_url,
    strip_html_for_llm,
    triage_serp_hits,
    validate_public_url,
    verification_token_budget,
)
from swarm_reason.solver import Options, Solver
from swarm_reason.studio import read_run_options
from swarm_reason.writing import WritingBrief


def _gemini_json_response(obj, tokens=40):
    return {
        "candidates": [
            {
                "content": {"parts": [{"text": json.dumps(obj)}]},
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {"candidatesTokenCount": tokens},
    }


class ResearchAgentArchitectureTests(unittest.TestCase):
    def test_ssrf_guard_blocks_private_loopback_metadata_and_non_http(self):
        for bad in (
            "http://127.0.0.1:8767/api/status",
            "http://localhost/admin",
            "http://[::1]:8000/",
            "http://10.0.0.5/internal",
            "http://192.168.0.10:8080/search",
            "http://169.254.169.254/latest/meta-data/",
            "file:///etc/passwd",
            "ftp://example.com/file",
        ):
            with self.assertRaises(ValueError, msg=bad):
                validate_public_url(bad)

        # Allowlisted SearXNG host is permitted ONLY when explicitly passed in allow_hosts.
        validate_public_url("http://192.168.0.10:8080/search?q=test", allow_hosts=("192.168.0.10",))

    def test_url_canonicalization_arxiv_rewrite_and_gate1_serp_triage(self):
        self.assertEqual(
            canonicalize_url("https://www.Example.org/Report/?utm_source=x&id=42&fbclid=abc#section"),
            "https://example.org/Report?id=42",
        )
        self.assertEqual(
            rewrite_arxiv_url("https://arxiv.org/pdf/2505.12345.pdf"),
            ("https://arxiv.org/html/2505.12345", "https://arxiv.org/abs/2505.12345"),
        )

        hits = [
            SearchHit("https://www.reddit.com/r/ml/comments/1/ai", title="Reddit thread on AI", snippet="Random comment on AI."),
            SearchHit("https://blog.example/tag/ai-agents/", title="AI agents tag", snippet="Posts tagged AI agents."),
            SearchHit("https://offtopic.example/cooking", title="Pasta Recipes", snippet="Boil salted water for ten minutes and serve hot with basil."),
            SearchHit("https://blog.example/post-1", title="Coding agents overview", snippet="Coding agents improve benchmark pass rates.", engines=("bing",)),
            SearchHit("https://arxiv.org/pdf/2505.12345.pdf", title="SWE-bench Coding Agents Evaluation", snippet="Empirical study of coding agents on SWE-bench.", date="2026-06-01", engines=("brave", "bing", "google")),
            SearchHit("https://cooldown.example/paper", title="Coding agents study", snippet="Coding agents benchmark.", engines=("brave",)),
        ]
        decisions = triage_serp_hits(
            hits,
            "Coding agents improve SWE-bench pass rates",
            "coding agents SWE-bench",
            cooldown_hosts={"cooldown.example"},
            fetch_limit=2,
        )
        by_url = {h.url: d for h, d in decisions}
        self.assertEqual(by_url["https://www.reddit.com/r/ml/comments/1/ai"].reason_code, "drop_junk_host")
        self.assertEqual(by_url["https://blog.example/tag/ai-agents/"].reason_code, "drop_junk_path")
        self.assertEqual(by_url["https://offtopic.example/cooking"].reason_code, "drop_serp_mismatch")
        self.assertEqual(by_url["https://cooldown.example/paper"].reason_code, "drop_host_cooldown")
        # arXiv primary hit with 3 engines ranks ahead of generic blog hit
        fetched_order = [h.url for h, d in decisions if d.action == "fetch"]
        self.assertEqual(fetched_order[0], "https://arxiv.org/pdf/2505.12345.pdf")

    def test_gate2_html_strip_tables_short_tokens_and_hard_relevance_floor(self):
        # 1. Strip nav/cookie/sidebar chrome, keep <article> body + compact HTML table.
        html = """
        <html><head><title>SR 11-7 AI Guidance</title><meta property="article:published_time" content="2026-03-10"></head>
        <body>
          <div class="cookie-banner">Accept all cookies to browse our website properly.</div>
          <aside class="sidebar">Related posts and upcoming webinars for Q4.</aside>
          <article>
            <p>Federal Reserve SR 11-7 governs EU and US banking AI model validation rules.</p>
            <table>
              <tr><th>Model Tier</th><th>Audit Frequency</th><th>Finding Rate</th></tr>
              <tr><td>Tier 1 AI</td><td>Annual</td><td>19%</td></tr>
              <tr><td>Tier 2 ML</td><td>Biennial</td><td>7%</td></tr>
            </table>
          </article>
        </body></html>
        """
        title, pub_date, stripped, tables, is_paywall = strip_html_for_llm(html, "https://federalreserve.gov/sr11-7")
        self.assertEqual(title, "SR 11-7 AI Guidance")
        self.assertEqual(pub_date, "2026-03-10")
        self.assertFalse(is_paywall)
        self.assertNotIn("Accept all cookies", stripped)
        self.assertNotIn("upcoming webinars", stripped)
        self.assertIn("SR 11-7", stripped)
        self.assertTrue(tables)
        self.assertIn("19%", tables[0])

        # Table extraction works even when prose doesn't contain the table numbers.
        table_passage = _extract_relevant_passage("", "SR 11-7 AI audit frequency finding rate", query="Tier 1 AI 19%", tables=tables)
        self.assertIn("Tier 1 AI", table_passage)
        self.assertIn("19%", table_passage)

        # 2. Hard relevance floor rejects multi-sentence off-topic pages (fixing the score==0 leak!).
        offtopic_page = "\n".join([
            "The regional botanical garden opens its summer tulip exhibition every April.",
            "Visitors may purchase timed entry passes online or at the south conservatory desk.",
            "Weekend workshops cover soil drainage, heirloom bulb storage, and perennial pruning.",
            "Seasonal cafe menus feature local pastries and herbal teas sourced from nearby farms.",
            "Parking near the east gate fills early during holiday weekends and sunny afternoons.",
        ])
        extracted = _extract_relevant_passage(
            offtopic_page,
            "Autonomous coding agents reduce kernel latency on GPU clusters",
            query="GPU kernel latency coding agents",
        )
        self.assertEqual(extracted, "")

        # 3. Paraphrase clustering deduplicates Tier-3 blogs citing identical study metrics + entity.
        existing = [
            EvidenceRecord(
                "E1",
                "Claim",
                "https://metr.org/study",
                "metr.org",
                "The METR controlled study found experienced developers were 19% slower across 246 tasks.",
                authority_tier=1,
            )
        ]
        self.assertTrue(
            is_paraphrase_duplicate(
                "According to METR, developers were 19% slower while completing 246 real engineering tasks.",
                authority_tier=3,
                existing_records=existing,
            )
        )

    def test_privacy_firewall_catches_2digit_metrics_codenames_and_redacts_drafts(self):
        secret = "Project falcon_v2 handles 14% margin leakage ($8M annual) via ops@acme.internal."
        public = "Evaluate bank workflow automation."
        guard = ConfidentialityGuard(secret, public)
        self.assertTrue(guard.has_leak("falcon_v2 automation vendor"))
        self.assertTrue(guard.has_leak("bank 14% margin benchmark"))
        self.assertTrue(guard.has_leak("annual $8M cost savings"))
        self.assertTrue(guard.has_leak("contact ops@acme.internal"))
        self.assertFalse(guard.has_leak("bank workflow automation benchmark"))

        draft = "Our internal Project Falcon_v2 targets $8M and 14% margin improvement while adopting SR 11-7 controls."
        redacted = redact_confidential_draft(draft, secret, public)
        self.assertNotIn("falcon_v2", redacted.lower())
        self.assertNotIn("$8M", redacted)
        self.assertNotIn("14%", redacted)
        self.assertIn("SR 11-7", redacted)

    def test_gemini_link_check_and_per_page_extract_with_verbatim_grounding(self):
        # Verify verbatim grounding accepts exact quotes, snaps close paraphrases, and drops hallucinations.
        body = (
            "AlphaEvolve uses an evolutionary ensemble of Gemini models paired with automated evaluators.\n"
            "In testing, AlphaEvolve discovered a 48-multiplication algorithm for 4x4 complex matrices."
        )
        self.assertIn("48-multiplication", ground_quote_in_text("In testing, AlphaEvolve discovered a 48-multiplication algorithm for 4x4 complex matrices.", body))
        self.assertIn("48-multiplication", ground_quote_in_text("AlphaEvolve discovered a 48-multiplication algorithm for 4x4 complex matrices in testing.", body))
        self.assertEqual(ground_quote_in_text("AlphaEvolve reduced data center water consumption by 73 percent worldwide.", body), "")

        # End-to-end ResearchAgent in Gemini mode: SearXNG JSON -> Gemini link check -> local strip -> per-page Gemini extract.
        with tempfile.TemporaryDirectory() as tmp:
            fetcher = PublicWebFetcher(
                searxng_url="http://127.0.0.1:9999",
                cache_path=Path(tmp) / "research_cache.sqlite",
                search_pause_s=0.0,
            )
            searx_support = json.dumps({
                "results": [
                    {
                        "url": "https://seo-fluff.example/ai-buzz",
                        "title": "Top 10 AI Buzzwords",
                        "content": "Generic AI buzzwords for executives on AlphaEvolve.",
                        "engines": ["bing"],
                    },
                    {
                        "url": "https://deepmind.google/blog/alphaevolve",
                        "title": "AlphaEvolve coding agent for scientific discovery",
                        "content": "AlphaEvolve discovered faster matrix multiplication algorithms using automated evaluators.",
                        "publishedDate": "2026-05-14",
                        "engines": ["brave", "google"],
                    },
                ],
                "unresponsive_engines": [],
            })
            searx_counter = json.dumps({
                "results": [
                    {
                        "url": "https://metr.org/eval/self-improvement",
                        "title": "Empirical limits of autonomous AI improvement",
                        "content": "Evaluations find autonomous improvement stalls without deterministic verifiers.",
                        "publishedDate": "2026-08-01",
                        "engines": ["brave", "bing"],
                    },
                ],
                "unresponsive_engines": [],
            })
            pages = {
                "https://deepmind.google/blog/alphaevolve": (
                    "<html><head><title>AlphaEvolve</title></head><body>"
                    "<nav>Products Research Company</nav>"
                    "<article><p>AlphaEvolve discovered a 48-multiplication algorithm for 4x4 complex matrices using automated evaluators. "
                    "Results require a fast, exact programmatic verifier for every candidate solution.</p></article></body></html>"
                ),
                "https://metr.org/eval/self-improvement": (
                    "<html><head><title>METR Eval</title></head><body>"
                    "<article><p>Controlled benchmarks show autonomous self-improvement stalls on open-ended tasks lacking automated verifiers. "
                    "The evaluation tested 18 benchmark suites across three frontier models.</p></article></body></html>"
                ),
            }

            def fake_get(u: str) -> str:
                if "alphaevolve+benchmarks" in u:
                    return searx_support
                if "autonomous+improvement+limits" in u:
                    return searx_counter
                return pages.get(u, "")

            fetcher._get = fake_get

            gemini_calls = []

            def fake_gemini_transport(req, timeout):
                body_json = json.loads(req.data.decode("utf-8"))
                prompt_text = body_json["contents"][0]["parts"][0]["text"]
                gemini_calls.append(prompt_text)
                if "Select the highest-signal public web links" in prompt_text:
                    # Pick DeepMind (index 0 after Tier-1 ranking) and METR (index 0)
                    return _gemini_json_response({
                        "selected": [
                            {"slot": "Q0_support", "indices": [0]},
                            {"slot": "Q0_counter", "indices": [0]},
                        ]
                    })
                if "deepmind.google" in prompt_text:
                    return _gemini_json_response({
                        "keep": True,
                        "stance": "supports",
                        "quote": "AlphaEvolve discovered a 48-multiplication algorithm for 4x4 complex matrices using automated evaluators.",
                        "limitations": "Requires a fast, exact programmatic verifier.",
                        "date": "2026-05-14",
                    })
                if "metr.org" in prompt_text:
                    return _gemini_json_response({
                        "keep": True,
                        "stance": "contradicts",
                        "quote": "Controlled benchmarks show autonomous self-improvement stalls on open-ended tasks lacking automated verifiers.",
                        "limitations": "Tested on 18 benchmark suites across three models.",
                        "date": "2026-08-01",
                    })
                return _gemini_json_response({"keep": False, "stance": "drop", "quote": "", "limitations": "", "date": ""})

            llm = GeminiResearchLLM(api_key="test-key", model="gemini-4-neon", transport=fake_gemini_transport)
            agent = ResearchAgent(llm, fetcher)
            cq = ClaimQuery(
                claim="Evolutionary LLM loops discover faster algorithms.",
                falsification="Gains stall without exact verifiers.",
                support_query="alphaevolve benchmarks",
                counter_query="autonomous improvement limits",
            )
            snaps, tokens, next_eid, telemetry = agent.run_and_verify_queries(
                [cq],
                assignment=None,
                public_brief="Blog post on recursive AI",
                snapshot_id="v1",
                phase="upfront",
                total_budget=4,
                per_question_base=2,
            )
            self.assertEqual(len(snaps), 1)
            self.assertEqual(len(snaps[0].records), 2)
            self.assertEqual({r.stance for r in snaps[0].records}, {"supports", "contradicts"})
            self.assertTrue(all(r.limitations for r in snaps[0].records))
            self.assertGreater(tokens, 0)
            self.assertEqual(next_eid, 3)
            self.assertEqual(telemetry["research_llm"], "gemini")
            # SEO fluff page was NOT fetched because Gemini link-check picked only the primary URL!
            self.assertTrue(any("Select the highest-signal public web links" in p for p in gemini_calls))
            # SQLite cache file created cleanly on disk
            self.assertTrue((Path(tmp) / "research_cache.sqlite").is_file())
            fetcher.close()

    def test_local_mode_fail_closed_verification_repair_onesided_refill_and_citation_audit(self):
        # 1. Dynamic verification budget scales with record count
        self.assertGreaterEqual(verification_token_budget(6, 1024), 790)

        # 2. Fail-closed verification on real backend with repair retry
        mock_solver = SimpleNamespace(backend=object())
        # First call truncates; repair retry still returns invalid JSON -> fail closed (0 unverified passages leaked!)
        mock_solver.answer = Mock(side_effect=[("{broken", 10, 40, True), ("still broken", 10, 40, True)])
        local_llm = SolverResearchLLM(mock_solver, Options(research=True, research_llm="local"), allow_repair_retry=True)
        agent = ResearchAgent(local_llm, PublicWebFetcher(searxng_url=""))
        raw_snap = EvidenceSnapshot(
            "v1",
            "Claim X",
            "Falsify X",
            records=[EvidenceRecord("E1", "Claim X", "https://ex.org/1", "ex.org", "Unverified text.", stance="unresolved")],
        )
        verified_snap, assess, used = agent._verify_snapshot_batched(raw_snap)
        self.assertIsNone(assess)
        self.assertEqual(verified_snap.records, [])
        self.assertTrue(any("withheld unverified passages" in g for g in verified_snap.gaps))
        self.assertEqual(used, 80)

        # 3. ONE_SIDED Wave-2 expansion pulls specifically from the missing 'counter' overflow bucket
        fetcher = PublicWebFetcher(searxng_url="http://127.0.0.1:9999", search_pause_s=0.0)
        fetcher._get = Mock(
            return_value="<html><head><title>Counter Study</title></head>"
            "<body><p>Independent audit shows bespoke cores routinely overrun budgets and miss timelines.</p></body></html>"
        )
        one_sided = EvidenceSnapshot(
            "v1",
            "Bespoke cores outperform vendor cores.",
            "Bespoke cores overrun budgets.",
            queries=["bespoke cores", "bespoke core overruns"],
            records=[
                EvidenceRecord("E1", "c", "https://a.example/1", "a.example", "Support one.", stance="supports"),
                EvidenceRecord("E2", "c", "https://a.example/2", "a.example", "Support two.", stance="supports"),
            ],
        )
        overflow = {
            0: [
                ("support", "bespoke cores", "https://a.example/3"),
                ("counter", "bespoke core overruns", "https://b.example/counter1"),
            ]
        }
        additions = expand_research_snapshots(
            [one_sided], overflow, fetcher, remaining_budget=2, per_question_max=4, start_index=3
        )
        self.assertIn(0, additions)
        self.assertEqual(additions[0][0].url, "https://b.example/counter1")

        # 4. Citation audit flags unconditional affirmative claim backed only by a 'contradicts' record
        con_rec = [EvidenceRecord("E1", "c", "https://b.example/c", "b.example", "Developers were 19% slower.", stance="contradicts")]
        audit = audit_citations("This study proves clear 40% speedups across all teams [E1].", con_rec)
        self.assertEqual(audit.errors, [])
        self.assertTrue(audit.warnings)
        self.assertTrue(audit.semantic_issues)

    def test_studio_and_options_support_switching_between_gemini_local_and_judge(self):
        brief = WritingBrief("AI coding agents", 800, "Engineers", "Direct", "blog post")
        with patch.dict(os.environ, {}, clear=True):
            opts_local = read_run_options({"research": True, "research_llm": "local"}, brief)
            self.assertEqual(opts_local["research_llm"], "local")
            with self.assertRaises(ValueError):
                read_run_options({"research": True, "research_llm": "gemini"}, brief)
            with self.assertRaises(ValueError):
                read_run_options({"research": True, "research_llm": "judge"}, brief)

        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake-key"}, clear=True):
            # Auto defaults to gemini when research=True and key is set, while explicit local overrides it.
            opts_auto = read_run_options({"research": True}, brief)
            self.assertEqual(opts_auto["research_llm"], "gemini")
            opts_override = read_run_options({"research": True, "research_llm": "local"}, brief)
            self.assertEqual(opts_override["research_llm"], "local")

        # LocalJudgeResearchLLM works with OpenAI-compatible response format
        def fake_judge_transport(req, timeout):
            return {
                "choices": [{"message": {"content": '{"query": "alphaevolve matrix benchmark"}'}, "finish_reason": "stop"}],
                "usage": {"completion_tokens": 12},
            }

        jllm = LocalJudgeResearchLLM(base_url="http://127.0.0.1:8768", model="gemma-4-31b-qat", transport=fake_judge_transport)
        raw, toks, cut = jllm.generate_text("Return json")
        self.assertIn("alphaevolve", raw)
        self.assertEqual(toks, 12)
        self.assertFalse(cut)

    def test_audit_bugfix_regressions_void_tags_searxng_html_prefix_balance_schema_and_privacy(self):
        from swarm_reason.research import contains_confidential_leak
        from swarm_reason.research.searxng import _SearxngResultParser

        # 1. HTML5 void tags (<img>, <input>, <br>) inside cookie/sidebar divs must NOT swallow <article> or role="main"
        html_with_voids = """
        <html><head><title>Real Study</title></head><body>
          <div class="cookie-banner"><img src="x.png" class="promo"><input type="checkbox"><br>Accept cookies</div>
          <div class="sidebar"><img src="ad.png"><br>Related webinars</div>
          <div role="main">
            <p>Autonomous coding agents cut test-suite regression time by 32% in controlled evaluations.</p>
          </div>
          <footer>Footer text that should not override main.</footer>
        </body></html>
        """
        title, _date, stripped, _tables, is_paywall = strip_html_for_llm(html_with_voids, "https://example.org/study")
        self.assertEqual(title, "Real Study")
        self.assertFalse(is_paywall)
        self.assertIn("32% in controlled evaluations", stripped)
        self.assertNotIn("Accept cookies", stripped)
        self.assertNotIn("Related webinars", stripped)

        # 2. SearXNG HTML parser extracts <h3> title over url_header breadcrumb and ignores <br> in snippet
        searx_html = (
            '<article class="result">'
            '<a href="https://example.org/paper" class="url_header">https://example.org › paper</a>'
            '<h3><a href="https://example.org/paper">Actual Paper Title</a></h3>'
            '<p class="content">First snippet sentence.<br>Second snippet sentence.</p>'
            '<a href="https://web.archive.org/x" class="cache_link">cached copy</a>'
            '</article>'
        )
        sp = _SearxngResultParser()
        sp.feed(searx_html)
        self.assertEqual(len(sp.hits), 1)
        self.assertEqual(sp.hits[0].title, "Actual Paper Title")
        self.assertIn("Second snippet sentence", sp.hits[0].snippet)
        self.assertNotIn("cached copy", sp.hits[0].snippet)

        # 3. Gemini prompts never receive local Qwen chat-template prefix, AND balanced assembly keeps 1 support + 1 counter at cap=2
        captured_gemini_prompts = []

        def fake_gemini_balanced(req, timeout):
            body_json = json.loads(req.data.decode("utf-8"))
            prompt_text = body_json["contents"][0]["parts"][0]["text"]
            captured_gemini_prompts.append(prompt_text)
            if "Inspect ONLY the public writing brief" in prompt_text:
                return _gemini_json_response({
                    "need": "targeted",
                    "questions": [{
                        "claim": "Coding agents speed up reviews.",
                        "falsification": "Review overhead increases.",
                        "support_query": "coding agents speed",
                        "counter_query": "coding agents overhead",
                    }],
                })
            if "Select the highest-signal public web links" in prompt_text:
                return _gemini_json_response({
                    "selected": [
                        {"slot": "Q0_support", "indices": [0, 1]},
                        {"slot": "Q0_counter", "indices": [0]},
                    ]
                })
            if "s1" in prompt_text:
                return _gemini_json_response({"keep": True, "stance": "supports", "quote": "Support study one shows faster code reviews.", "limitations": "", "date": ""})
            if "s2" in prompt_text:
                return _gemini_json_response({"keep": True, "stance": "supports", "quote": "Support study two shows shorter PR turnaround.", "limitations": "", "date": ""})
            if "c1" in prompt_text:
                return _gemini_json_response({"keep": True, "stance": "contradicts", "quote": "Counter study one shows senior review overhead rose 19%.", "limitations": "", "date": ""})
            return _gemini_json_response({"keep": False, "stance": "drop", "quote": "", "limitations": "", "date": ""})

        fetcher = PublicWebFetcher(searxng_url="http://127.0.0.1:9999", search_pause_s=0.0)
        def fake_get_bal(u: str) -> str:
            if "coding+agents+speed" in u:
                return json.dumps({"results": [
                    {"url": "https://a.example/s1", "title": "Speed 1", "content": "Coding agents speed up reviews."},
                    {"url": "https://b.example/s2", "title": "Speed 2", "content": "Coding agents speed PR turnaround."},
                ]})
            if "coding+agents+overhead" in u:
                return json.dumps({"results": [
                    {"url": "https://c.example/c1", "title": "Overhead 1", "content": "Coding agents review overhead."},
                ]})
            if u.endswith("/s1"):
                return "<title>S1</title><article><p>Support study one shows faster code reviews.</p></article>"
            if u.endswith("/s2"):
                return "<title>S2</title><article><p>Support study two shows shorter PR turnaround.</p></article>"
            if u.endswith("/c1"):
                return "<title>C1</title><article><p>Counter study one shows senior review overhead rose 19%.</p></article>"
            return ""
        fetcher._get = fake_get_bal

        g_llm = GeminiResearchLLM(api_key="test-key", transport=fake_gemini_balanced)
        agent = ResearchAgent(g_llm, fetcher)
        cq = ClaimQuery("Coding agents speed up reviews.", "Review overhead increases.", "coding agents speed", "coding agents overhead")
        # Even with total_budget=2 (cap=2), interleaving must keep 1 support + 1 counter, NOT 2 supports!
        snaps, _toks, _eid, _tel = agent.run_and_verify_queries(
            [cq],
            assignment=None,
            public_brief="Blog post",
            prefix="<|im_start|>user\n",
            snapshot_id="v1",
            phase="upfront",
            total_budget=2,
            per_question_base=2,
            per_question_max=2,
            seen_urls=set(),
            seen_passages=[],
        )
        self.assertEqual({r.stance for r in snaps[0].records}, {"supports", "contradicts"})

        # Also check run_upfront does not leak local <|im_start|> prefix into Gemini
        captured_gemini_prompts.clear()
        agent.run_upfront(
            WritingBrief("Coding agents", 600, "Engineers", "Direct", "blog post"),
            "",
            prefix="<|im_start|>user\n",
            seen_urls=set(),
            seen_passages=[],
        )
        self.assertTrue(captured_gemini_prompts)
        self.assertTrue(all("<|im_start|>" not in p for p in captured_gemini_prompts))

        # 4. LocalJudgeResearchLLM converts Gemini uppercase schema to strict OpenAI json_schema
        captured_judge_payload = {}
        def capture_judge(req, timeout):
            captured_judge_payload.update(json.loads(req.data.decode("utf-8")))
            return {"choices": [{"message": {"content": '{"query": "ok"}'}, "finish_reason": "stop"}], "usage": {"completion_tokens": 5}}
        jllm = LocalJudgeResearchLLM(base_url="http://127.0.0.1:8768", max_concurrency=2, transport=capture_judge)
        jllm.generate_text("test", schema={"type": "OBJECT", "properties": {"query": {"type": "STRING"}}, "required": ["query"]})
        self.assertEqual(captured_judge_payload["response_format"]["type"], "json_schema")
        self.assertEqual(captured_judge_payload["response_format"]["json_schema"]["schema"]["type"], "object")
        self.assertEqual(jllm.max_concurrency, 2)

        # 5. contains_confidential_leak does not false-positive on common sentence-initial words
        self.assertFalse(
            contains_confidential_leak(
                "annual banking compliance survey",
                "Annual internal budget for Project Falcon is $9M.",
                "Evaluate banking compliance.",
            )
        )
        self.assertTrue(
            contains_confidential_leak(
                "Project Falcon compliance",
                "Annual internal budget for Project Falcon is $9M.",
                "Evaluate banking compliance.",
            )
        )

        # 6. GeminiResearchLLM reserves thinking headroom (>=2048) and escalates maxOutputTokens on MAX_TOKENS empty text
        seen_budgets = []
        def fake_gemini_escalate(req, timeout):
            cfg = json.loads(req.data.decode("utf-8"))["generationConfig"]
            seen_budgets.append(cfg["maxOutputTokens"])
            if len(seen_budgets) == 1:
                return {"candidates": [{"content": {"parts": [{"text": ""}], "role": "model"}, "finishReason": "MAX_TOKENS"}]}
            return _gemini_json_response({"need": "none", "questions": []}, tokens=25)

        g_esc = GeminiResearchLLM(api_key="test-key", transport=fake_gemini_escalate)
        txt, toks, cut = g_esc.generate_text("plan", max_tokens=420)
        self.assertGreaterEqual(seen_budgets[0], 2048)
        self.assertGreater(seen_budgets[1], seen_budgets[0])
        self.assertIn('"none"', txt)
        self.assertEqual(toks, 25)
        self.assertFalse(cut)


if __name__ == "__main__":
    unittest.main()
