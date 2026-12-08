# `specter3-datasets` reference

`specter3-datasets` downloads the SPECTER3 data release in one layout. Most parts are hosted in the
release's Hugging Face dataset repository and are downloaded and checked against the release's sha256
manifest. Parts whose text cannot be redistributed ship as identifiers, labels, candidate order and a
SHA-256 hash of every restricted text field; the tool downloads that text from the original provider
(or reads a copy you download yourself), checks every hash, and writes the same layout. The README's
"Datasets" section is the short version; this page is the full reference.

The code is in `src/specter3/datasets/`; tests (no network) are in `tests/datasets/`.

## Commands

```bash
specter3-datasets list   --release <release>
specter3-datasets pull   [part | part:split ...] --release <release> --out <out> [options]
specter3-datasets verify <out>/<part>/<split> | <out> --release <release> [--target part:split] [--json]
```

`<release>` is one of:

| Form | Meaning |
|---|---|
| `<owner>/<name>@<version>` | Hugging Face dataset repository at a tag, branch or commit, e.g. `allenai/specter-bench@v1.1` |
| `hf://datasets/<owner>/<name>[@<version>]` | the same; the version defaults to `main` |
| a local directory, `file://` or `http(s)://` prefix | a release copied elsewhere (also what the tests use) |
| `s3://` prefix | mirrored with the AWS CLI, for sharing inside an organization with bucket access |

A local directory that exists wins over the Hub form.

`pull` options:

| Option | Effect |
|---|---|
| `part` / `part:split` | what to pull; nothing means the whole release |
| `--split NAME` (alias `--variant`) | limit bare part targets to these splits (repeatable) |
| `--hosted-only` | only the hosted parts; no upstream downloads |
| `--source KEY=PATH` | a file you downloaded yourself, e.g. `umls_2017aa=/path/to/umls-2017AA-full.zip`; it must match its pinned checksum |
| `--allow-partial` | keep the rows whose text still matches when upstream records changed (see below); always on for Mesh |
| `--exact` | fail every part that cannot be rebuilt exactly, Mesh included |
| `--workers N` | parallel downloads (default 8) |
| `--cache DIR` | download cache (default `~/.cache/specter3-datasets`, or `SPECTER3_DATASETS_CACHE`) |

Exit codes: `0` everything selected was written (a whole-release pull may skip parts that need a
`--source` you did not pass, and says so); `1` some part failed and was not written (including a part
whose `--source` file is wrong); `2` a usage error, a part you named that cannot be built, or nothing
written because everything was skipped.

### Private repositories

While the release repository is private, the tool uses the Hugging Face token from `HF_TOKEN` or from
`hf auth login` (`huggingface-cli login` with older `huggingface_hub` versions). Without access, the
Hub reports the repository as not found, and the tool says to log in.

The same login is used for upstream files on the Hub. Some of them are gated: request access (accept
the dataset's terms) on each dataset's huggingface.co page with that account first, or `pull` fails for
that part with a message naming the page. `list` names every gated page and the parts that need it.
PatenTEB's eight parts each need their own dataset:

| Part | Request access at |
|---|---|
| `patenteb_effect2full` | <https://huggingface.co/datasets/datalyes/effect2full> |
| `patenteb_effect2substance` | <https://huggingface.co/datasets/datalyes/effect2substance> |
| `patenteb_problem2full` | <https://huggingface.co/datasets/datalyes/problem2full> |
| `patenteb_problem2solution` | <https://huggingface.co/datasets/datalyes/problem2solution> |
| `patenteb_retrieval_in` | <https://huggingface.co/datasets/datalyes/retrieval_IN> |
| `patenteb_retrieval_mixed` | <https://huggingface.co/datasets/datalyes/retrieval_MIXED> |
| `patenteb_retrieval_out` | <https://huggingface.co/datasets/datalyes/retrieval_OUT> |
| `patenteb_title2full` | <https://huggingface.co/datasets/datalyes/title2full> |

### Caching and resuming

Every file is fetched into the cache once and checked against the release manifest; a verified cached
copy is reused without contacting the Hub. Hub downloads go to
`<cache>/hub/<owner>--<name>/<version>/`, upstream files to `<cache>/upstream/<adapter>/`, and
other releases to `<cache>/releases/`. Interrupted downloads resume, so rerunning a command is safe.
Hosted files are hard-linked from the cache into the output when both are on one disk (copied
otherwise), and a hosted split that already matches the release is left as is.

## Output

Every split goes to `<out>/<part>/<split>/`. Hosted splits hold exactly the files the release lists
under that split. Rebuilt splits are formatted task datasets:

```text
manifest.json
stats.json
document_store.arrow
query_records/dataset_setting=<setting>/split=<split>/part-00000.parquet
```

A rebuilt `test_haystack` has the haystack layout of the hosted ones:

```text
manifest.json
stats.json
document_store.arrow
queries/split=<split>/part-00000.parquet
qrels/split=<split>/part-00000.parquet
corpus/split=<split>/part-00000.parquet
doc_aliases/split=<split>/part-00000.parquet
```

Columns that the release marks `drop` (for example document metadata holding restricted text) are
absent from rebuilt output.

## Parity and upstream drift

By default a rebuilt split is written only with exact parity: the same rows, splits, candidate ids
and order, labels, and text hashes as the original artifact. Arrow and Parquet bytes are not compared.

When an upstream record is missing or has changed, that split fails and the tool writes
`<out>/<part>/<split>.discrepancies.json`. To keep everything that still matches, pass
`--allow-partial`. That drops changed documents and every row that references them, and records
`"parity": "partial"` with the dropped counts in `manifest.json` and `stats.json`. A partial output
never claims exact parity. `verify` reports it as `OK, PARTIAL` when every row and document it holds
matches the release, nothing is extra, and the kept rows reference only kept documents; anything else
is a mismatch.

Mesh is partial by default. Its text comes from live PubMed records, which NCBI revises daily, and no
durable public snapshot exists to pin instead: a clean pull of v1.0 one day after it was built found
9 revised records across its dev and test splits. `pull` therefore writes Mesh splits as if
`--allow-partial` were passed and says so; `--exact` makes them fail like every other part.

Text hashes are SHA-256 over UTF-8 after `nfc_lf_v1` normalization: Unicode NFC and LF line endings.
No other characters change.

User-supplied files (UMLS for BELB, the MultiVerS archive for HealthVer) are checked before any
download starts. In a whole-release pull, a part whose file was not passed is skipped with instructions
for getting it, a part whose `--source` path does not exist or holds a different file fails, and the
other parts are written either way. When you name the part, either problem stops `pull` before
anything is downloaded.

## Release format

A release root holds `release_manifest.json` (schema `specter3_release_manifest/v1`, defined in
`src/specter3/datasets/release.py`):

```json
{
  "schema_version": "specter3_release_manifest/v1",
  "version": "2026.12",
  "collection_version": "v124",
  "publishable": true,
  "parts": [
    {
      "name": "search",
      "route": "data",
      "splits": {
        "train": {
          "root": "data/search/train",
          "files": {"document_store.arrow": {"sha256": "<64 hex>", "size": 123}}
        }
      }
    },
    {
      "name": "belb_entity_linking",
      "route": "ids_only",
      "adapter": "belb",
      "splits": {
        "test": {
          "root": "ids_only/belb_entity_linking/test",
          "files": {
            "artifact.json": {"sha256": "<64 hex>", "size": 1},
            "query_records.parquet": {"sha256": "<64 hex>", "size": 1},
            "documents.parquet": {"sha256": "<64 hex>", "size": 1}
          }
        }
      }
    }
  ]
}
```

- A **part** is one released dataset; its **splits** (`train`, `dev`, `test`, `test_haystack`, or
  variant names) are what the tool downloads and writes to `<out>/<part>/<split>/`. Names may use
  letters, digits, `_`, `.` and `-`.
- `route: data`: the files under `root` are the split itself; each is written to the output at its
  path relative to `root`.
- `route: ids_only`: the files under `root` are a reconstruction artifact, and `adapter` names the
  adapter that rebuilds it. A train split may also list `training_rows.parquet` (the negatives each
  training row was trained on, ids only). `pull` copies it into the rebuilt split (a partial rebuild
  keeps the training rows of the rows it wrote), and `verify` checks it against the release.
- `files` maps each path (relative to `root`, no `..`) to its `sha256` and `size`. Every file the tool
  reads must be listed. `specter3.datasets.export.split_files(directory)` computes this mapping.
- `collection_version`, `publishable` (default `true`; `false` makes `list` print DRAFT), `notes` and
  the optional part fields `description`, `license` and `upstream` are informational.

The tool also reads a reconstruction-only release (`release.json`, schema
`specterv3_reconstruction_release/v1`, as written by the internal publishing tool): each dataset
becomes an `ids_only` part and each variant a split.

### Reconstruction artifacts

```text
artifact.json
query_records.parquet
documents.parquet
```

The two Parquet files mirror the formatted task dataset's `query_records/` and `document_store.arrow`.
`artifact.json` (schema `specterv3_reconstruction_manifest/v1`, defined in
`src/specter3/datasets/manifest.py`) gives each column a policy, the expected per-table digests and
per-split counts, and the upstream pins:

| Policy | Meaning |
|---|---|
| `copy` | Shipped verbatim |
| `sha256` | Restricted text; only `<column>__sha256` ships, and the adapter recreates the text |
| `drop` | Not shipped and absent from the output |
| `reference` | Manifest-only upstream identifiers that adapters read, such as PMIDs |

`specter3.datasets.export.export_artifact` writes an artifact from a formatted task dataset. Every
source column needs an explicit policy, so a new column fails closed.

A test haystack ships as an artifact with `"layout": "haystack"`
(`specter3.datasets.export.export_haystack_artifact`):

```text
artifact.json
queries.parquet       the queries, keyed by query_id (query_text hashed)
documents.parquet     the document store (text hashed)
anchors.parquet       only where queries are documents (LR-Bench, Mesh): the anchor documents
qrels.parquet         identifier tables, shipped as they are
corpus.parquet
doc_aliases.parquet
```

A query whose text the adapter does not rebuild from its id takes its anchor document's text, and the
query's hash checks it. `verify` compares the queries, the store and each identifier table with the
digests in `artifact.json`, and checks that every qrels, corpus and alias document is in the store.

## Adapters

Each ids-only dataset has an adapter in `specter3.datasets.adapters`. An adapter pins its upstream files
(URL, revision and SHA-256) and recreates the restricted text columns from them. A release can list a
part whose adapter is not in your installed version yet; `list` shows it, and `pull` skips it (or stops,
if you named it) with an upgrade hint.

| Adapter | Datasets | Upstream | Parity | License (as recorded) |
|---|---|---|---|---|
| `belb` | `belb_entity_linking` | MedMentions ST21PV at `14578232` (GitHub raw files) plus **your licensed UMLS 2017AA** `umls-2017AA-full.zip` (`--source umls_2017aa=...`) | exact | MedMentions CC0; UMLS under the UMLS license |
| `healthver` | `healthver_snippet_relevance` | **your copy** of the MultiVerS/LongChecker `data.tar.gz` (HealthVer repack of January 2022; `--source longchecker_data=...`; get it as [MultiVerS](https://github.com/dwadden/multivers) describes), SHA-256 pinned | exact | Not stated in the archive; HealthVer itself is CC BY 4.0 upstream |
| `scidocs` | `scidocs_title_abstract_relatedness` | BEIR `scidocs.zip`, SHA-256 pinned | exact | CC BY-SA |
| `nfcorpus` | `filtering_queue_nfcorpus_v1` | BEIR `nfcorpus.zip`, SHA-256 pinned | exact | Academic use, no redistribution license |
| `trec_biogen` | `trec_biogen_paper_relevance` | NIST `biogen_collection_v3.json` (SHA-256 pinned) plus live PubMed (NCBI EFetch) | exact at publication; PubMed revisions show as drift | NIST research use; PubMed terms |
| `gsrm` | `filtering_queue_gsrm_v1` | [goldstandard-reviewer-paper-match](https://github.com/niharshah/goldstandard-reviewer-paper-match) at `00296730`; only the paper JSON files named by the manifest are downloaded | exact | Ratings CC BY 4.0; papers under Semantic Scholar terms |
| `lrbench` | `filtering_queue_lrbench_pc_v1`, `filtering_queue_lrbench_rc_v1` | [Gnociew/LR-bench](https://huggingface.co/datasets/Gnociew/LR-bench) at `6b950b4a`, SHA-256 pinned | exact | None declared upstream |
| `trec_covid` | `trec_covid` | BEIR `trec-covid.zip` (CORD-19 documents), SHA-256 pinned | exact | NIST terms; CORD-19 documents under their sources' terms |
| `patenteb` | `patenteb_effect2full`, `patenteb_effect2substance`, `patenteb_problem2full`, `patenteb_problem2solution`, `patenteb_retrieval_in`, `patenteb_retrieval_mixed`, `patenteb_retrieval_out`, `patenteb_title2full` | each task's `test/data.parquet` in the **gated** Hugging Face dataset `datalyes/<task>` ([PatenTEB collection](https://huggingface.co/collections/datalyes/patenteb-evaluation-benchmark-tasks)), pinned revision and SHA-256; only the pulled task's file is downloaded | exact | CC BY-NC-SA 4.0 |
| `mesh` | `filtering_queue_mesh_v8b_v2`, `filtering_queue_mesh_v8j_v2` | Live PubMed MEDLINE records (NCBI EFetch) | **derived**: same splits, labels and candidates, but document text comes from PubMed rather than the internal Semantic Scholar text, and ids carry MeSH descriptor ids without heading names (`mesh_pos[D007333]`) | PubMed terms |

When the original host of a checksum-pinned file fails or serves different bytes, the tool falls back
to third-party archived copies (Internet Archive, Software Heritage), accepted only on a checksum match.
Failed requests are retried with backoff.

### PubMed-backed datasets

TREC BioGen and MeSH fetch PubMed records through NCBI EFetch, 1,000 PMIDs per request. PubMed has no
snapshots, so a record revised after the release shows up as drift. A TREC BioGen split then fails
with a discrepancy report, and `--allow-partial` keeps everything else; a Mesh split is written without
the revised documents by default (see Parity and upstream drift). Without an API key, NCBI allows 3 requests per
second, so the pull runs at most 2 requests at a time. Set `NCBI_API_KEY` (free from NCBI) to go about
three times faster.

A full MeSH base variant covers about 1.5 million PMIDs. Measured in October 2026 without an API key:
about 1 hour of fetching, 4.6 GB of cached MEDLINE text and 6 minutes of reconstruction (peak about
16 GB of RAM) per variant. The 500-query variants need about 10 requests.

Where ids alone do not identify the upstream record, a document's `upstream_ref` reference column
names it: the paper ids of a paper or reviewer profile (GSRM), the record index and role (LR-Bench),
or the PMID (MeSH). Each module docstring in `src/specter3/datasets/adapters/` documents its text
recipe.
