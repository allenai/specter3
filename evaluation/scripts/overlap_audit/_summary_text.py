SUMMARY = r"""# Train/eval overlap audit: final SPECTER3 recipe (L7-r3t + MRL)

*2026-11-25. Applies to SPECTER3-small/base/large, which share one recipe:
`components/specter3_training/configs/recipe_ladder_newL7r3t_mrl.yaml`.
Scripts are in this directory: `list_roots.py` -> `fetch_evalstores.sh` -> `train_index.py` -> `eval_overlap.py` -> `make_report.py`.*

## What was compared

**Training side.** The 11 `*_train` entries, using exactly the rows in each `row_selection_path`. Every entry has one, so the
selection files define the training data. Each row is rebuilt as `specter3/data_train.py` builds it:

- **Anchor:** `query_text`, or else the text of the anchor document. BELB uses `repeated_span`.
- **Positive:** the FIRST `label>0` candidate.
- **Negatives:** the 10 `neg_doc_ids` listed in the selection.

Selected and built rows: 899,308 selected, 899,196 built. 112 rows were skipped because the positive matched the anchor after
normalization: 21 in statement and 91 in patent citations. The data came from the weka job-cache mirror. Before use, each
docstore was checked against S3 by ETag and each train parquet by size, and all of them matched.

**Eval side.** Four groups:

- The 51 test 500q sets on the results page. adhteb is the union of its 4 sub-benchmarks.
- The 28 dev sets: OWN + HO in `finalpage/build_data.py`.
- All 45 haystack datasets in v97, v98 and v101. Haystack counts all label-1 qrels as positives.

**Text match.** Texts are normalized and then compared by exact hash. Normalization applies NFKC, lowercases, collapses
whitespace and strips any leading instruction. "Seen" means the text appears anywhere in training, as an anchor, a positive or a
negative. The table also gives the anchor/positive share separately. "Same" means the eval set's own training entry; "cross"
means any other entry.

**Pair match.** The eval (query, positive) pair is an (anchor, positive) pair that was actually trained on. "rev" counts pairs
trained in the reverse direction.

**Paper match.** Paper identity comes from IDs where the stores carry them:

- S2 corpus id (paper, quote and statement stores, and the numeric ids of citations, search, mdcr, litsearch, mesh and scifact)
- arXiv id (qasper)
- internal `patent_N` id (patent citations)
- EP number (patentmatch)
- PMID (RELISH, BioASQ, BELB mention ids)

When no ID matches, the fallback is title plus the first 20 abstract words. "Full" means the paper's own title and abstract was a
training document, from citations, search, paper, patent citations or S2AND. "Incl. snippets" also counts papers whose quote or
statement snippet, or patentmatch paragraph, was trained on.

## Headline

1. **Pairs that were trained on (real leakage) are rare: 0.6% of eval pairs or fewer in every set.**
   - *Same-task leaks:*
     - patentmatch: 17 of 5,551 test pairs (0.31%) and 12 of 4,214 dev pairs. The same claim text and the same cited EP
       paragraphs appear under a different application, for example test EP3232643A1 and train EP3136686A1.
     - S2AND v2: 31 of 9,106 test pairs plus 8 reversed (0.43%), and 22 plus 12 reversed in dev. These are most likely paper pairs written
       by two co-authors whose name blocks fell into different splits, so the name-block split is clean but the paper pairs are not.
       This explanation was inferred from train row ids such as `kisti ... train:C.Huang_12` and was not checked pair by pair.
     - patent citations in: test 5 plus 4 reversed of 3,591 (0.25%), and dev 9 plus 3 of 3,777.
     - patent citations out: test 1, dev 2.
     - statement: test 3 of 7,827, dev 6 of 7,259.
     - search: dev_in 3 of 480 and dev_out 2 of 569 (generic repeated queries such as "Management information systems"); test 0.
   - *Cross-task leaks* all come from patent-citation training pairs:
     - PatRepEval: patent_cite 4 plus 1 reversed of 4,096; patent_paper_citation 4 of 6,178; same_initial_assignee 7 plus 4
       reversed of 6,876; patent_cocite 1 plus 2 of 16,496; ppp and same_inventor 1 reversed each.
   - *Cross-task leaks from citations training:* mdcr 1 of 927 and RELISH 1 of 7,061.
   - Every other set has zero pairs seen in training, in either direction. That includes all citation sets, paper, quote,
     abstractive, qasper, BELB and all of PatenTEB, together with the science sets other than RELISH, the held-out sets other
     than mdcr, and long-context quote.
2. **Shared documents are common in some sets.** These overlaps are by design or come from popular papers, and most of the shared
   texts were seen only as negatives.
   - **BELB:** about 99% of positives are knowledge-base entries also used in training. The KB is shared by design, and test
     mentions overlap training mentions 0%.
   - **MIR:** 33–34% of positives appear in other tasks' training. These are foundational NLP papers such as BERT and word2vec.
     For about 6%, the appearance was as an anchor or positive; the rest were negatives. Counting by paper, the figure is 40–46%.
   - **PatRepEval:** 11–25% of patent texts appear in patent-citation training, up to 12% of them as an anchor or positive.
   - **gsrm (dev):** 18% of positives.
   - **mdcr:** 16–17% of positives, about 3% as an anchor or positive.
   - **Patent citations:**
     - In-split, same task: 18% of test queries and 28% of dev queries, which fits a temporal "in" split.
     - Out-split: 4%.
   - **Citations:** 4% of in-split queries and about 10% of positives, over both in and out splits.
   - **Paper:** 13–16% of positives, split roughly two thirds same task and one third cross task.
   - **S2AND v2:** 13% of positives, all same task.
   - **RELISH:** 7% of queries and 12% of positives, cross-task from citations.
3. **Paper-level overlap where the text differs** matters mainly in four places:
   - LitSearch: 30.5% of positive papers have a title and abstract in training (41% counting snippets), yet only 1.8% match
     text. The abstracts differ in rendering.
   - PatenTEB retrieval in/out/mixed: 10–12% of positive patents match by title plus abstract start. The source is
     patent-citation training, as negatives. PatenTEB uses Lens ids, so this rests only on the title key.
   - lrbench pc/rc: 12–23% of queries.
   - quote and lq_quote: 11–15% of positives come from papers whose title and abstract were trained on.
4. **Zero overlap of any kind:** cure, healthver, BioASQ task-b answer and synergy snippet, adhteb, qasper (0–0.1%), long-context
   quote (0%), and PatenTEB effect2full, effect2substance, problem2full, problem2solution and title2full.

## Caveats

- **What text matching cannot see.** It is exact matching after normalization. Paraphrases, truncations and different abstract
  versions count only at the paper level, and only where IDs or titles can be joined.
- **Sets with no shared ID namespace.** PatRepEval (USPTO numbers and OpenAlex ids), PatenTEB (Lens ids), scidocs, gsrm and MIR
  (S2 SHAs), nfcorpus (MED-ids), TREC-COVID and TREC-BioGen have no ID shared with training, so their paper-level numbers rely
  only on the title-plus-abstract-start key.
  - Bare-title queries (scidocs, PatenTEB title2full) are matched only loosely on title; that figure is `title_loose` in
    `results.json`.
  - Snippet sets (cure, healthver, BioASQ snippets and answers, abstractive, adhteb) have no paper identity at all.
- **Possible false negatives.**
  - The SciFact ids were treated as S2 corpus ids, which is not verified.
  - S2AND's numeric `item_id` was not used as an S2 id, again because it is not verified. S2AND paper matching uses titles only.
  - PMIDs and S2 ids are kept in separate namespaces, so a paper known to one side only by PMID and to the other only by S2 id is
    missed. RELISH and BioASQ have this problem.
- **Possible false positives.** The title-plus-20-words key can join two different patents of one family that share title and
  abstract. Those cases are arguably the same document anyway.
- **Unit of counting.** Percentages are over unique eval queries, positives and pairs. Rows and instances are not the unit.
- **Dev only.** In-training evaluation entries (the `*_500q` dev entries) were not counted as training data, because they are
  evaluation only.
- **Statement edge case.** 21 statement rows were dropped as "positive = anchor" after normalization. Training compared the raw
  strings, so a few of those rows may in fact have been trained on. All 21 were trivial self-pairs.
"""
