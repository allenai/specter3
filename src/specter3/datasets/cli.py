"""Download the SPECTER3 data release.

Hosted parts are downloaded from the release and checked against its sha256
manifest. Ids-only parts are rebuilt from their upstream providers, and every
rebuilt text is checked against its published hash. Both are written to
<out>/<part>/<split>/.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

from specter3.datasets.adapters import (
    fetch_upstream,
    get_adapter,
    load_builtin_adapters,
    registered,
)
from specter3.datasets.download import DownloadError
from specter3.datasets.download import verify as verify_file
from specter3.datasets.formatted import MANIFEST, write_json
from specter3.datasets.hosted import install_hosted, verify_hosted
from specter3.datasets.manifest import ARTIFACT_MANIFEST
from specter3.datasets.reconstruct import (
    PARITY_EXACT,
    PARITY_FAILED,
    TRAINING_ROWS,
    install_training_rows,
    load_artifact,
    load_side,
    reconstruct,
    verify,
    verify_training_rows,
)
from specter3.datasets.release import (
    Release,
    ReleaseError,
    Selected,
    SelectionError,
    Split,
    select_splits,
)
from specter3.datasets.sources import Source, fetch_split, open_release, open_source

DEFAULT_CACHE = Path(
    os.environ.get("SPECTER3_DATASETS_CACHE", Path.home() / ".cache" / "specter3-datasets")
)
INSTALL_HINT = 'pip install -U "specter3[datasets] @ git+https://github.com/allenai/specter3"'


def _parse_sources(values: list[str]) -> dict[str, Path]:
    sources = {}
    for value in values:
        key, sep, path = value.partition("=")
        if not sep or not key or not path:
            raise SelectionError(f"--source expects KEY=PATH, got {value!r}")
        sources[key] = Path(path).expanduser()
    return sources


def _human_size(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1000:
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1000
    return f"{value:.1f} TB"


def _open(args: argparse.Namespace) -> tuple[Source, Release]:
    source = open_source(args.release, args.cache)
    return source, open_release(source)


GATED_NOTE = "a Hugging Face login with access to its gated dataset (see below)"


def _access_pages(adapter_name: str | None, part: str) -> tuple[str, ...]:
    adapter = get_adapter(adapter_name or "")
    return adapter.access_pages(part) if adapter is not None else ()


def _requirements(adapter_name: str | None, part: str) -> str:
    adapter = get_adapter(adapter_name or "")
    if adapter is None:
        return f"adapter {adapter_name!r} is not in this version; upgrade: {INSTALL_HINT}"
    needs = [
        f"--source {upstream.key}=/path/to/{upstream.filename}"
        for upstream in adapter.upstream_files
        if upstream.user_supplied
    ]
    if adapter.access_pages(part):
        needs.append(GATED_NOTE)
    return "; ".join(needs) or "upstream downloads only"


def _cmd_list(args: argparse.Namespace) -> int:
    source, release = _open(args)
    header = f"release {source.location}: version {release.version or '?'}"
    if release.collection_version:
        header += f" (collection {release.collection_version})"
    print(header)
    if not release.publishable:
        print("DRAFT: this release is not approved for publication")
    rows = []
    for part in release.parts:
        splits = ", ".join(split.name for split in part.splits)
        if part.hosted:
            size = sum(split.size for split in part.splits)
            rows.append((part.name, "hosted", splits, f"download, {_human_size(size)}"))
        else:
            rows.append((part.name, "rebuilt", splits, _requirements(part.adapter, part.name)))
    widths = [
        max(len(row[index]) for row in rows + [("part", "route", "splits", "")])
        for index in range(3)
    ]
    print(f"  {'part':{widths[0]}}  {'route':{widths[1]}}  {'splits':{widths[2]}}  needs")
    for row in rows:
        print(f"  {row[0]:{widths[0]}}  {row[1]:{widths[1]}}  {row[2]:{widths[2]}}  {row[3]}")
    print(
        "hosted: downloaded from the release; rebuilt: text recreated from the upstream provider "
        "(ids-only in the release)"
    )
    gated = {}
    for part in release.parts:
        if not part.hosted:
            for page in _access_pages(part.adapter, part.name):
                gated.setdefault(page, []).append(part.name)
    if gated:
        print(
            "\ngated: these parts rebuild from gated Hugging Face datasets. Before pulling them, "
            "open each page below,\nrequest access (accept the dataset's terms), and log in with "
            "that account (`hf auth login`, or set HF_TOKEN):"
        )
        width = max(len(page) for page in gated)
        for page, parts in gated.items():
            print(f"  {page:{width}}  {', '.join(parts)}")
    return 0


@dataclass
class Preflight:
    errors: list[str] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)
    failed: dict[str, str] = field(default_factory=dict)


def _user_file_problem(upstream, path: Path | None) -> tuple[str, bool]:
    """Return (problem, user_error); an empty problem means the file is fine.

    A file that was not passed is not a user error (the part is skipped); a path
    that does not exist or holds the wrong file is.
    """
    if path is None:
        problem = (
            f"needs {upstream.description or upstream.filename}; "
            f"pass --source {upstream.key}=/path/to/{upstream.filename}"
        )
        user_error = False
    elif not path.is_file():
        problem, user_error = f"--source {upstream.key}={path} does not exist", True
    else:
        try:
            verify_file(path, upstream.spec())
            return "", False
        except DownloadError as error:
            problem = (
                f"--source {upstream.key}={path} is not the expected {upstream.filename}: {error}"
            )
            user_error = True
    if upstream.instructions:
        problem += "\n" + "\n".join(f"      {line}" for line in upstream.instructions.splitlines())
    return problem, user_error


def _preflight(selected: list[Selected], sources: dict[str, Path]) -> Preflight:
    """Check adapters and user-supplied files before anything is downloaded.

    When the whole release is pulled, a part that is missing a user-supplied
    file or an adapter is skipped, and a part whose ``--source`` path is wrong
    fails; the other parts go ahead. When the user named the part, either is an
    error and nothing is downloaded.
    """
    result = Preflight()
    checked: dict[str, tuple[str, bool]] = {}
    for item in selected:
        split = item.split
        if split.hosted:
            continue
        adapter = get_adapter(split.adapter or "")
        problems: list[tuple[str, bool]] = []
        if adapter is None:
            problems.append((_requirements(split.adapter, split.part), False))
        else:
            for upstream in adapter.upstream_files:
                if upstream.user_supplied:
                    if upstream.key not in checked:
                        checked[upstream.key] = _user_file_problem(
                            upstream, sources.get(upstream.key)
                        )
                    if checked[upstream.key][0]:
                        problems.append(checked[upstream.key])
        for problem, user_error in problems:
            if item.explicit:
                result.errors.append(f"{split.target}: {problem}")
            elif user_error:
                result.failed.setdefault(split.target, problem)
            else:
                result.skipped.setdefault(split.target, problem)
    result.errors = sorted(set(result.errors))
    return result


def _check_source_keys(sources: dict[str, Path]) -> None:
    known = {
        upstream.key
        for adapter in registered().values()
        for upstream in adapter.upstream_files
        if upstream.user_supplied
    }
    unknown = sorted(set(sources) - known)
    if unknown:
        raise SelectionError(
            f"unknown --source key(s) {', '.join(unknown)}; known: {', '.join(sorted(known)) or 'none'}"
        )


def _pull_hosted(source: Source, split: Split, output: Path, workers: int) -> bool:
    try:
        written = install_hosted(source, split, output, workers=workers)
    except DownloadError as error:
        print(f"{split.target}: FAILED: {error}", file=sys.stderr)
        return False
    state = "downloaded" if written else "already up to date"
    print(f"{split.target}: hosted, {state} -> {output}")
    return True


def _pull_rebuilt(
    args: argparse.Namespace, source: Source, release: Release, split: Split, output: Path
) -> bool:
    adapter = get_adapter(split.adapter or "")
    try:
        files = fetch_split(source, split)
        manifest, query_rows, document_rows = load_artifact(files[ARTIFACT_MANIFEST].parent)
        side = load_side(files[ARTIFACT_MANIFEST].parent, manifest)
        if manifest.adapter != adapter.name:
            raise DownloadError(
                f"artifact names adapter {manifest.adapter!r}, release names {adapter.name!r}"
            )
        upstreams = list(adapter.upstream_files) + adapter.extra_files(
            manifest, query_rows, document_rows + side.get("anchors", [])
        )
        upstream_dir = args.cache / "upstream" / adapter.name
        upstream_files = fetch_upstream(upstreams, upstream_dir, args.sources, workers=args.workers)
    except (DownloadError, ValueError) as error:
        print(f"{split.target}: FAILED: {error}", file=sys.stderr)
        return False
    resolver = adapter.open(upstream_files, manifest)
    allow_partial = args.allow_partial or (adapter.partial_by_default and not args.exact)
    result = reconstruct(
        manifest,
        query_rows,
        document_rows,
        resolver,
        output,
        allow_partial=allow_partial,
        side=side,
        provenance={
            "release": source.location,
            "release_version": release.version,
            "part": split.part,
            "split": split.name,
            "adapter": adapter.name,
        },
    )
    report_path = output.parent / f"{output.name}.discrepancies.json"
    if result.discrepancies.total:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        write_json(report_path, result.discrepancies.to_json())
    else:
        report_path.unlink(missing_ok=True)
    if result.parity == PARITY_FAILED:
        hint = "without --exact" if adapter.partial_by_default else "with --allow-partial"
        print(
            f"{split.target}: FAILED, {result.discrepancies.total} upstream discrepancies "
            f"(report: {report_path}); rerun {hint} to keep matching rows",
            file=sys.stderr,
        )
        return False
    if not result.contract["passed"]:
        print(f"{split.target}: contract validation failed: {result.contract}", file=sys.stderr)
        return False
    if TRAINING_ROWS in files:
        install_training_rows(files[TRAINING_ROWS], output)
    if result.parity == PARITY_EXACT:
        check = verify(output, manifest)
        if not check["parity"]:
            print(f"{split.target}: digest mismatch: {check['matches']}", file=sys.stderr)
            return False
        print(f"{split.target}: rebuilt, exact parity -> {output}")
    else:
        default = (
            f" ({adapter.name} rebuilds from live upstream records and is written partially "
            "by default; --exact fails instead)"
            if adapter.partial_by_default and not args.allow_partial
            else ""
        )
        print(
            f"{split.target}: rebuilt, PARTIAL (not exact parity): dropped {result.dropped_rows} "
            f"rows and {result.dropped_documents} documents; report: {report_path} -> {output}"
            f"{default}"
        )
    return True


def _cmd_pull(args: argparse.Namespace) -> int:
    args.sources = _parse_sources(args.source)
    source, release = _open(args)
    selected = select_splits(release, args.targets, args.split, hosted_only=args.hosted_only)
    _check_source_keys(args.sources)
    preflight = _preflight(selected, args.sources)
    if preflight.errors:
        print("missing prerequisites:", file=sys.stderr)
        for problem in preflight.errors:
            print(f"  - {problem}", file=sys.stderr)
        return 2
    for target, problem in preflight.skipped.items():
        print(f"{target}: SKIPPED, {problem}", file=sys.stderr)
    for target, problem in preflight.failed.items():
        print(f"{target}: FAILED, {problem}", file=sys.stderr)

    # Hosted splits first: they need nothing but the release, so they finish early.
    blocked = preflight.skipped.keys() | preflight.failed.keys()
    todo = [item.split for item in selected if item.split.target not in blocked]
    todo.sort(key=lambda split: not split.hosted)
    written, failed = [], list(preflight.failed)
    for split in todo:
        output = args.out / split.part / split.name
        if split.hosted:
            ok = _pull_hosted(source, split, output, args.workers)
        else:
            ok = _pull_rebuilt(args, source, release, split, output)
        (written if ok else failed).append(split.target)

    print(
        f"{len(written)} written, {len(preflight.skipped)} skipped, {len(failed)} failed -> {args.out}"
    )
    if preflight.skipped:
        print("skipped (pass the missing --source to include them):", file=sys.stderr)
        for target in preflight.skipped:
            print(f"  - {target}", file=sys.stderr)
    if failed:
        print(
            f"{len(failed)} of {len(todo) + len(preflight.failed)} targets failed and were not "
            "written:",
            file=sys.stderr,
        )
        for target in failed:
            print(f"  - {target}", file=sys.stderr)
        return 1
    return 2 if preflight.skipped and not written else 0


def _verify_targets(release: Release, root: Path, target: str | None) -> list[tuple[Split, Path]]:
    """Which splits ``root`` holds: one ``<out>/<part>/<split>`` or a whole ``<out>``."""
    if target:
        selected = select_splits(release, [target])
        if len(selected) != 1:
            raise SelectionError("--target must name one part:split")
        return [(selected[0].split, root)]
    part = release.part(root.parent.name)
    if part is not None:
        split = next((split for split in part.splits if split.name == root.name), None)
        if split is not None:
            return [(split, root)]
    found = [
        (split, root / split.part / split.name)
        for split in release.splits()
        if (root / split.part / split.name).is_dir()
    ]
    if not found:
        raise SelectionError(
            f"{root} is neither <out>/<part>/<split> nor an output directory of this release; "
            "pass --target part:split"
        )
    return found


def _verify_rebuilt(source: Source, split: Split, root: Path) -> dict:
    files = fetch_split(source, split)
    artifact = files[ARTIFACT_MANIFEST].parent
    manifest, query_rows, document_rows = load_artifact(artifact)
    side = load_side(artifact, manifest) if manifest.haystack else None
    result = verify(root, manifest, query_rows, document_rows, side)
    result["target"] = split.target
    result["route"] = split.route
    result["ok"] = result["parity"]
    output_manifest = root / MANIFEST
    if output_manifest.is_file():
        result["output_parity"] = json.loads(output_manifest.read_text()).get("parity")
    # A partial rebuild is a correct copy of what it kept: accept it when every
    # row it holds matches the release and nothing else changed.
    result["partial"] = (
        not result["parity"] and result.get("output_parity") == "partial" and result["subset"]
    )
    if result["partial"]:
        result["ok"] = True
    if TRAINING_ROWS in split.files:
        problem = verify_training_rows(
            root, split.files[TRAINING_ROWS]["sha256"], result.get("output_parity") == "partial"
        )
        result["training_rows"] = problem or "ok"
        if problem:
            result["ok"] = result["partial"] = False
    return result


def _missing_note(result: dict) -> str:
    counts = [
        f"{result[name]['missing']} {label}"
        for name, label in (("query_records_diff", "rows"), ("documents_diff", "documents"))
        if name in result
    ]
    return ", ".join(counts) or "nothing"


def _cmd_verify(args: argparse.Namespace) -> int:
    source, release = _open(args)
    root = args.root.expanduser()
    if not root.is_dir():
        print(f"error: {root} is not a directory", file=sys.stderr)
        return 2
    results = []
    for split, path in _verify_targets(release, root, args.target):
        try:
            if split.hosted:
                result = verify_hosted(path, split)
            else:
                result = _verify_rebuilt(source, split, path)
        except (DownloadError, OSError) as error:
            result = {
                "target": split.target,
                "route": split.route,
                "ok": False,
                "error": str(error),
            }
        results.append(result)
        if args.json:
            continue
        if result.get("partial"):
            print(
                f"{split.target}: OK, PARTIAL (written without {_missing_note(result)} whose "
                f"upstream changed) -> {path}"
            )
        elif result["ok"]:
            print(f"{split.target}: OK -> {path}")
        elif "error" in result:
            print(f"{split.target}: cannot check: {result['error']}")
        elif split.hosted:
            print(
                f"{split.target}: MISMATCH -> {path}: missing {result['missing'] or 'none'}, "
                f"changed {result['mismatched'] or 'none'}"
            )
        else:
            note = (
                " (written with --allow-partial)"
                if result.get("output_parity") == "partial"
                else ""
            )
            rows = result.get("training_rows")
            training = f"; {rows}" if rows not in (None, "ok") else ""
            print(
                f"{split.target}: MISMATCH{note} -> {path}: digests {result['matches']}{training}"
            )
    if args.json:
        print(json.dumps(results, indent=2, default=str))
    return 0 if all(result["ok"] for result in results) else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="specter3-datasets",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    cache_help = "download cache (default: %(default)s; or set SPECTER3_DATASETS_CACHE)"
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE, help=cache_help)
    release_help = (
        "<hf_repo>@<version> (e.g. allenai/specter-bench@v1.1), a local release directory, or a URL or "
        "s3:// prefix"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(command: argparse.ArgumentParser) -> None:
        command.add_argument("--release", required=True, help=release_help)
        command.add_argument(
            "--cache",
            type=Path,
            default=argparse.SUPPRESS,
            help="download cache (default: %s)" % DEFAULT_CACHE,
        )

    list_parser = sub.add_parser(
        "list", help="list the parts of a release and whether each is hosted or rebuilt"
    )
    add_common(list_parser)
    list_parser.set_defaults(func=_cmd_list)

    pull = sub.add_parser("pull", help="download hosted parts and rebuild ids-only parts")
    pull.add_argument("targets", nargs="*", help="part or part:split (default: the whole release)")
    add_common(pull)
    pull.add_argument(
        "--out",
        type=Path,
        required=True,
        help="output root; each split goes to <out>/<part>/<split>/",
    )
    pull.add_argument(
        "--split",
        "--variant",
        dest="split",
        action="append",
        help="limit bare part targets to this split or variant (repeatable)",
    )
    pull.add_argument(
        "--source",
        action="append",
        default=[],
        metavar="KEY=PATH",
        help="a file you downloaded yourself, e.g. umls_2017aa=/path/to/umls-2017AA-full.zip",
    )
    pull.add_argument(
        "--hosted-only", action="store_true", help="only the hosted parts; no upstream downloads"
    )
    pull.add_argument(
        "--workers", type=int, default=8, help="parallel downloads (default: %(default)s)"
    )
    strictness = pull.add_mutually_exclusive_group()
    strictness.add_argument(
        "--allow-partial",
        action="store_true",
        help="keep rows whose text still matches when upstream records are missing or changed "
        "(always on for Mesh, which rebuilds from live PubMed records)",
    )
    strictness.add_argument(
        "--exact",
        action="store_true",
        help="fail every part that cannot be rebuilt exactly, Mesh included",
    )
    pull.set_defaults(func=_cmd_pull)

    check = sub.add_parser(
        "verify",
        help="check an existing copy against the release without downloading the data again",
    )
    check.add_argument("root", type=Path, help="<out>/<part>/<split>, or the whole <out> directory")
    add_common(check)
    check.add_argument(
        "--target", help="part:split, when ROOT is not laid out as <out>/<part>/<split>"
    )
    check.add_argument("--json", action="store_true", help="print the full check results as JSON")
    check.set_defaults(func=_cmd_verify)
    return parser


def main(argv: list[str] | None = None) -> int:
    load_builtin_adapters()
    args = build_parser().parse_args(argv)
    args.cache = args.cache.expanduser()
    try:
        return args.func(args)
    except (ReleaseError, SelectionError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
