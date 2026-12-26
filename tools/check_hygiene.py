#!/usr/bin/env python3
"""Public-Repository Privacy & Character Hygiene Gate (`tools/check_hygiene.py`, Issue #511).

Note on directory placement (`Gate 0`):
`ci/` and `.github/` belong to the Immutable Trust Core (`ci/check_immutable_core.py`).
To enforce public-repo hygiene on every PR without touching Immutable Trust Core files,
this checker lives at `tools/check_hygiene.py` and is invoked automatically during CI
by `crates/leansonic-core/tests/hygiene_gate.rs` (`cargo test --workspace`) as well as
`./tools/check_all_gates.sh`.

Enforced invariants across tracked files:
1. Forbidden tracked artifacts (`.cubin`, `.nsys-rep`, `.sqlite`, `.safetensors`, macOS `._*`).
2. RFC-1918 private LAN IPv4 addresses (`10.x.x.x`, `172.16-31.x.x`, `192.168.x.x`).
3. Local workstation / developer home paths (`/Users/<user>/`, `/home/<user>/`, `C:\\Users\\`).
4. Raw hardware `GPU-<UUID>` serials and internal SSH hostnames.
5. Character corruption, Trojan-Source bidi/zero-width controls, NUL bytes, `U+FFFD`,
   and unintended foreign-script token glitches outside multilingual BPE/vocab fixtures.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import subprocess
import sys
import tempfile

FORBIDDEN_EXTENSIONS = {".cubin", ".nsys-rep", ".sqlite", ".safetensors"}
BINARY_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".pdf",
    ".bin",
    ".ico",
    ".woff",
    ".woff2",
    ".gz",
    ".kld",
}
MULTILINGUAL_FIXTURE_PATHS = {
    "crates/leansonic-core/data/qwen38_draft_vocab_prompts.txt",
    "crates/leansonic-core/src/tiktoken/pieces.rs",
}
LOSSY_UTF8_FALLBACK_PATHS = {
    "crates/leansonic-cli/src/main.rs",
}

RE_RFC1918_IP = re.compile(
    r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
    r"|192\.168\.\d{1,3}\.\d{1,3}"
    r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
)
RE_LOCAL_HOME = re.compile(
    r"(?:/(?:Users|home)/(?!(?:runner|ubuntu|user)\b)[A-Za-z0-9_.-]+/"
    r"|[A-Za-z]:\\Users\\[A-Za-z0-9_.-]+\\)"
)
RE_GPU_UUID = re.compile(
    r"\bGPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
# Assembled from segments so this source file contains zero literal internal hostnames.
RE_INTERNAL_HOST = re.compile(
    r"\b(?:cuda" + r"0[12]|cuda" + r"server)\b",
    re.IGNORECASE,
)
RE_BIDI_ZERO_WIDTH = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069]")
RE_UNINTENDED_SCRIPT = re.compile(
    r"[\u0400-\u04FF\u0600-\u06FF\u0900-\u097F\u0E00-\u0E7F\uAC00-\uD7AF]"
)

# Cryptographic `SHA256(f"{rel_path}:{file_sha256}")` pins for frozen pre-v1.0 (`v0.5–v0.11`)
# historical benchmark archive files (plus `cuda_ffi.rs` header comment) so inference code and
# historical links remain untouched while any 1-byte edit revokes grandfather status immediately.
FROZEN_HISTORICAL_PINS: frozenset[str] = frozenset(
    {
        "05adabed9f480351575ae14fcdb27777f6996a9d34d76a3b3b2416245da70097",
        "0cfb6c347985adb1521f8fa2e602b95932b548d44df5ed8952acade2208fb076",
        "1d203a30f60dd26015f427d9820e0a70b0868ff7cce0e9cac481b383d49b6286",
        "25c25a97002669b68c999d33e74c2e73ea59ac7c25576688989b59b588ed1287",
        "28ae8e73585f2c2ec165d48fc464584346f9077fa47dc7de0008ff7917d50cf9",
        "2d655d36e567e7d39a5f7511a554a5c7ad4eb83af8b0f19e2e2233d86edbc732",
        "36e38c5cc1fb8bbe22dad69ed897391c3018910f53cb6270949c2bade51a790f",
        "37c70ec5914d48c1f60e434415a68e4483475b27daa19742d99df38745d500d3",
        "3d9430176181a615dac0bf87497a952461c0dafd09fc5b80b86ab3669a043a12",
        "40164bafa1989c3d0a8bd736aadbe0a79b6765ee08a72b35a4f2eb9700a75e4e",
        "57eb8c06ebb2a5e097ecbb0a835b798868d9c2027edebd7c52dd2ac35fad1662",
        "58e75cec616b8456492313727c55ccc09b3181f167b761db9a41574b1fffddc6",
        "5a70bf2957d8ef38b18310beaed4aee126509081515c73d5f2852647ad6d9424",
        "5fd4b65dd7d7976aaa9112a51478dab3cfcf730f0f71f73676d285d36f98bff7",
        "6143a7f809424d51bbd97dede2eed8faae5ab3c1a1a3dd310765e54b16cab5a2",
        "69614e6f49755cd660f8e164d473c0d1b320525dd2cf018a5cfbc0f3385c4737",
        "70f9353dcace0abba87e61b8bfab93026418826125c9855e86bacc110d39dad3",
        "71fcb139f26b3772451ad6eb39324ca4adee4bb487e08efb2d4a5bedd8b298f8",
        "73f92c9ea13a8d4e51b037f2cc6bac1355cfc82e696e39252360fee00057576e",
        "747a78a1becf41186332079a0092df5451d7de099843ebe72cda81d1c24b8d58",
        "7e0168e07fb002444b270ffc7be355a9f88f933e2d9dc9e64ee331866b4039c8",
        "88a591fa6fdc0dc5209c8d1ac3f6d14a961ffacb9a0c3dedebc94bf43c7c1530",
        "a14ad60e1a9488c9e0e546b06344f1e0a12b92a17f3e740af32c5e6d4a724fc3",
        "a20e578eb68826e61b788fb1cbf163135a2581408e2723e4a7b28d118f0d3423",
        "a6780ac85a7b33a46a64b76ab088e3dd273000049df58b50196801a83748e80a",
        "a716e0b5b15cae052ede8b86360c89e4f6dc3d8a4c0acd934654a39b24366fd7",
        "c1c0509396b27820af69aa05488d385e26f95626725b74d48dc8d85eff04e935",
        "c6c77267969d244b4097ea85e511d1ed42268e6c6f6d1eff1a1f1e235efdfb15",
        "d41d8241b6f73f683abe4f247855c3f20af65f1557de05b9b7c46d771fafdb62",
        "d4f4547ef48d366195a7f6b0ff60880926f5f7b0d152b73955f00ac4bfc4e52a",
        "d7ce099059a5e878b478743950ccf9d0968746000858877d24ffe72079a5b551",
        "d7d602556b3b14375e33a8eff34f828164a561e0fe5aa61060b801c9cd78208d",
        "dec4ad31738c2f6f70b4ad12c89cad79aa27c62ecbdb509dcc31f4109625d894",
        "e649425383df5c3c9e15d0b4407e5fcabfde28b75a03246f5cf722bf911b467e",
        "ec5f313ee2283f76bb87c14f773159cf7c457f580b2a70a48b8220c00a410045",
        "ed80b6b9c5e0b98d4887d3ddecfa60e55aef272400774ea6d2f68438be386d43",
        "f1487571882772de0ceac49eae5a5d508b6c5240b504ee0e390c2f0c94af388d",
        "f526df0ed165cc197cd8127781b3265673197eb51afe30242a7231ef183f81ce",
    }
)


MAX_TRACKED_BINARY_BYTES = 512_000  # 500 KiB ceiling for new binaries / docs assets (#515)

# Cryptographic `SHA256(f"{rel_path}:{file_sha256}")` pins for the 27 pre-v2.9.1 historical
# `> 500 KiB` files in `docs/` so git history stays intact without `git filter-repo`, while any
# newly added or modified `> 500 KiB` binary/asset fails closed immediately (attach large PNGs
# or `.kld` fixtures to GitHub Release Assets instead of committing to git).
FROZEN_LEGACY_OVERSIZED_PINS: frozenset[str] = frozenset(
    {
        "0a7cac47499f7a76bec9122ba804db5438c09f9f29da7b574e8e663789a20185",
        "0ac20aeeded135c27d95c94f25ad97968bfe740ff90f279862b6d99cd38ec91b",
        "3b4a622aa3e54d8bd6c9c298c626256b47f3e26c81594bde9ccc62dea3f1bcc2",
        "449040257b25abe89a25136618c1419d5222765edc1e75e16d846397cf52406a",
        "5701910b9485bc2500ac0dc25a76bee0c77fe132a10290f18d200475e6be38b3",
        "5d98a8a7ca3cee74e28c3ba7f15dea9c5bf03f4543d1f2d583331d29e9093546",
        "6873f8fae0cec19318d99988da6c5610ba3765f752db07a3aa2a3c0d8b2c8ff9",
        "7c60ee2ed351a22489012ccc98af414e026fb8c718627e8e5acc9c38e8bb62a4",
        "7cdc8e1e9dbae367598b005145582e6cda5ff6d6cfbbfa33eba4b9d1ca87ad83",
        "7cf0b23147fddb9c57b2f4b4fd80d508793d87e0fa9b45b85f5ff30ab4455934",
        "7eff18e106e22a78c35a2d51055deb35d193ffaf5b70b985943271fb7aa6b2d6",
        "7fd0aa60d50296f6786177edd0a61e2dde4492fd534c27f412545978a664b2db",
        "88f94ba657f3ced4e12bacd14421cbba58baec1a0a145c0dfe9651fc923ef775",
        "8e5d1dba62d365cc71f035d49ebbea31c368e7b1aa7357435e279cc125df38bb",
        "9a7e72b60fc1f7e618c0bceca8096a2de4c68ec03b322713d8cbcd97072fc9e5",
        "aaafc8fe759713b432b1151ab03769ef9205d616b3d9f9b8e834f6b8616a0020",
        "b0153b67725ae80f904c77805875c98b0505bc1181944d7b98cb02039fd3947a",
        "bc6d13495c690da916d788d46a7135a667eff6123f2ae5c054eb79789f8505d4",
        "bea55ca356cf5ab8010d5daca6bd708732f6e3f94afaf4f4c283f3bec9e86225",
        "c04cdbf6459c8e903896610a03f7ce552eb43fca64857b85379e6ed28fadeb51",
        "c653f7fd39bc77df933c03835cf19fde83e3705a10904fa04dd427c11a1e1439",
        "cb939baa8c2de1d9b529cbae0f93fd1684121e8ba2e526aca6b376c342808ad2",
        "d0e647e2cb1e26cc8118dee53dcd32dca2106b41753704e766557f0ac236424f",
        "d42ef4def1041ad3698aa714a0101f9a0f131884de7eaa4f0e13290e44243f5b",
        "ebc9fb88135fda200542ac1cd94cf12b53802af727663d0eec9c73827232d491",
        "f217306e3a5a828349e1671b5e517b6d26c0e746e49d2f1a36f628b2332675cd",
        "fe923f10c9edec73ae738c6586ebad2ddfdffa7a26ec55056dc5c6aebe170216",
    }
)


def pin_for_blob(rel_path: str, raw_bytes: bytes) -> str:
    digest = hashlib.sha256(raw_bytes).hexdigest()
    return hashlib.sha256(f"{rel_path}:{digest}".encode("utf-8")).hexdigest()


def is_frozen_historical(rel_path: str, raw_bytes: bytes) -> bool:
    return pin_for_blob(rel_path, raw_bytes) in FROZEN_HISTORICAL_PINS


def is_frozen_oversized(rel_path: str, raw_bytes: bytes) -> bool:
    return pin_for_blob(rel_path, raw_bytes) in FROZEN_LEGACY_OVERSIZED_PINS


def inspect_blob(
    rel_path: str,
    raw_bytes: bytes,
    allow_frozen_historical: bool = True,
) -> list[str]:
    errors: list[str] = []
    norm = rel_path.strip().removeprefix("./").replace("\\", "/")
    p = pathlib.PurePosixPath(norm)

    if p.name.startswith("._"):
        errors.append(f"{norm}: forbidden macOS AppleDouble file `{p.name}`")
        return errors
    if p.suffix.lower() in FORBIDDEN_EXTENSIONS:
        errors.append(f"{norm}: forbidden tracked artifact extension `{p.suffix}`")
        return errors

    is_binary_or_docs = p.suffix.lower() in BINARY_EXTENSIONS or norm.startswith("docs/")
    if is_binary_or_docs and len(raw_bytes) > MAX_TRACKED_BINARY_BYTES:
        if not (allow_frozen_historical and is_frozen_oversized(norm, raw_bytes)):
            errors.append(
                f"{norm}: file size {len(raw_bytes)} B exceeds {MAX_TRACKED_BINARY_BYTES} B "
                "(500 KiB) repo bloat ceiling (#515); commit lightweight SVG/JSON and attach "
                "large PNG/JPG/KLD files to GitHub Release Assets instead"
            )
            return errors

    is_pinned = allow_frozen_historical and is_frozen_historical(norm, raw_bytes)
    if not is_pinned and RE_INTERNAL_HOST.search(norm):
        errors.append(f"{norm}: internal hostname leaked in file path")

    if p.suffix.lower() in BINARY_EXTENSIONS:
        return errors

    if b"\x00" in raw_bytes:
        errors.append(f"{norm}: NUL byte (`\\x00`) in text file")
        return errors
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        errors.append(f"{norm}: invalid UTF-8 ({exc})")
        return errors

    for line_no, line in enumerate(text.splitlines(), 1):
        if norm not in LOSSY_UTF8_FALLBACK_PATHS and "\ufffd" in line:
            errors.append(f"{norm}:{line_no}: U+FFFD replacement character detected")
        if RE_BIDI_ZERO_WIDTH.search(line):
            errors.append(f"{norm}:{line_no}: Trojan-Source bidi / zero-width control char")
        if norm not in MULTILINGUAL_FIXTURE_PATHS:
            m_sc = RE_UNINTENDED_SCRIPT.search(line)
            if m_sc:
                cp = ord(m_sc.group(0))
                errors.append(f"{norm}:{line_no}: unintended script char U+{cp:04X}")
        if not is_pinned:
            m_ip = RE_RFC1918_IP.search(line)
            if m_ip:
                errors.append(f"{norm}:{line_no}: private RFC-1918 IP `{m_ip.group(0)}`")
            m_hm = RE_LOCAL_HOME.search(line)
            if m_hm:
                errors.append(f"{norm}:{line_no}: local workstation path `{m_hm.group(0)}`")
            m_gu = RE_GPU_UUID.search(line)
            if m_gu:
                errors.append(f"{norm}:{line_no}: raw hardware GPU UUID `{m_gu.group(0)}`")
            m_hs = RE_INTERNAL_HOST.search(line)
            if m_hs:
                errors.append(f"{norm}:{line_no}: internal SSH hostname `{m_hs.group(0)}`")

    return errors


RE_RELEASE_TAG_LINK = re.compile(r"releases/tag/(v\d+\.\d+\.\d+)")
RE_LATEST_RELEASES_TOP = re.compile(
    r"##\s*(?:Latest Releases|最新リリース)[^\n]*\n(?:[^\n]*\n){0,8}?\|\s*\*\*`(v\d+\.\d+\.\d+)`\*\*"
)
RE_ARCHIVE_RANGE_TAG = re.compile(r"`v0\.1\.0`\s*(?:–|〜|-)\s*`(v\d+\.\d+\.\d+)`")
RE_MD_REL_LINK = re.compile(r"\]\((\.\.?/[^)#\s]+)")
RE_CARGO_VERSION = re.compile(r'^\s*version\s*=\s*"(\d+\.\d+\.\d+)"', re.MULTILINE)
RE_README_THEOREM_COUNT = re.compile(
    r"(?:`(\d{1,3}(?:,\d{3})+)`(?:\s*(?:Lean 4 theorems|本の Lean 4 定理|定理))|•\s*(?:36 モジュール計\s*)?(\d{1,3}(?:,\d{3})+)\s*(?:theorems|定理))"
)
RE_README_MODULARITY_WARNINGS = re.compile(
    r"`([0-9][0-9,]*)`\s*modularity\s+warnings"
    r"|モジュラリティ警告\s*`([0-9][0-9,]*)`"
)
RE_README_MUTATION_KILLED = re.compile(
    r"`([0-9][0-9,]*)/([0-9][0-9,]*)`\s*faithfulness\s+mutations\s+killed"
    r"|忠実度変異\s*`([0-9][0-9,]*)/([0-9][0-9,]*)`\s*撃墜"
)


def _compute_live_faithfulness_metrics(root: pathlib.Path) -> tuple[int | None, int | None]:
    """Compute live (modularity_warnings, total_faithfulness_mutants) directly from spec/ (#1448)."""
    spec_dir = root / "spec"
    locks_path = spec_dir / "theorem_locks.json"
    linter_path = root / "ci" / "check_lean_spec_faithfulness.py"
    if not (spec_dir.is_dir() and linter_path.is_file()):
        return (None, None)
    import importlib.util

    spec = importlib.util.spec_from_file_location("_leansonic_faithfulness_1448", linter_path)
    if spec is None or spec.loader is None:
        return (None, None)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    lint_res = mod.lint_lean_dir(spec_dir)
    mod_warnings = int(lint_res.get("modularity", {}).get("warnings", 0))
    total_mutants: int | None = None
    if locks_path.is_file():
        targets = mod.mutation_scope(spec_dir, locks_path)
        mut_count = 0
        for fp in sorted(spec_dir.rglob("*.lean")):
            if ".lake" in fp.parts or fp.name == "lakefile.lean":
                continue
            mut_count += len(mod.generate_premise_mutants(fp.read_text(encoding="utf-8"), targets))
        total_mutants = mut_count
    return (mod_warnings, total_mutants)


def check_release_docs_sync(
    root: pathlib.Path,
    expected_lean_theorems: int | None = None,
    expected_modularity_warnings: int | None = None,
    expected_faithfulness_mutants: int | None = None,
) -> list[str]:
    """Deterministic guard (#569, #621): README latest tag == Cargo.toml == docs/releases reports
    & INDEX, zero broken relative links, Lean 4 theorem counts synced across README.md/README.ja.md
    (and exact match to Gate 1 when provided), and headline Qwen4 numbers synced to JSON receipt."""
    errors: list[str] = []

    cargo_toml = root / "Cargo.toml"
    cargo_tag: str | None = None
    if cargo_toml.is_file():
        m = RE_CARGO_VERSION.search(cargo_toml.read_text(encoding="utf-8"))
        if m:
            cargo_tag = f"v{m.group(1)}"

    readme_tags: dict[str, str] = {}
    for fname in ("README.md", "README.ja.md"):
        fpath = root / fname
        if not fpath.is_file():
            errors.append(f"{fname}: missing required README")
            continue
        text = fpath.read_text(encoding="utf-8")
        m = RE_RELEASE_TAG_LINK.search(text)
        if not m:
            errors.append(f"{fname}: missing latest release tag link (`releases/tag/vX.Y.Z`)")
        else:
            readme_tags[fname] = m.group(1)

    if len(readme_tags) == 2 and readme_tags["README.md"] != readme_tags["README.ja.md"]:
        errors.append(
            f"README release tag mismatch: README.md={readme_tags['README.md']} "
            f"!= README.ja.md={readme_tags['README.ja.md']}"
        )

    latest_tag = readme_tags.get("README.md") or cargo_tag
    if cargo_tag and latest_tag and latest_tag != cargo_tag:
        errors.append(
            f"README latest release tag `{latest_tag}` != Cargo.toml workspace version `{cargo_tag}`"
        )

    if latest_tag:
        for fname in ("README.md", "README.ja.md"):
            fpath = root / fname
            if not fpath.is_file():
                continue
            rtext = fpath.read_text(encoding="utf-8")
            m_top = RE_LATEST_RELEASES_TOP.search(rtext)
            if m_top and m_top.group(1) != latest_tag:
                errors.append(
                    f"{fname}: Latest Releases table top row `{m_top.group(1)}` != latest tag `{latest_tag}` (#997)"
                )
            for m_rng in RE_ARCHIVE_RANGE_TAG.finditer(rtext):
                if m_rng.group(1) != latest_tag:
                    errors.append(
                        f"{fname}: Release Archive range end `{m_rng.group(1)}` != latest tag `{latest_tag}` (#997)"
                    )
        rel_dir = root / "docs" / "releases"
        latest_report_theorems: int | None = None
        en_report = rel_dir / f"{latest_tag}_report.md"
        if en_report.is_file():
            rep_counts = [
                int((m.group(1) or m.group(2)).replace(",", ""))
                for m in RE_README_THEOREM_COUNT.finditer(en_report.read_text(encoding="utf-8"))
            ]
            if rep_counts:
                latest_report_theorems = max(rep_counts)
        for suffix in ("_report.md", "_report.ja.md"):
            report_path = rel_dir / f"{latest_tag}{suffix}"
            if not report_path.is_file():
                errors.append(
                    f"docs/releases/{latest_tag}{suffix}: missing release report for latest tag `{latest_tag}` (#569)"
                )
        for idx_name in ("INDEX.md", "INDEX.ja.md"):
            idx_path = rel_dir / idx_name
            if not idx_path.is_file():
                errors.append(f"docs/releases/{idx_name}: missing release index")
            elif latest_tag not in idx_path.read_text(encoding="utf-8"):
                errors.append(
                    f"docs/releases/{idx_name}: missing entry for latest tag `{latest_tag}` (#569)"
                )

    # Check zero broken relative links in READMEs, benchmark index, release INDEXes, and all v2+ release reports
    md_files: list[pathlib.Path] = []
    for fname in ("README.md", "README.ja.md", "docs/benchmarks/README.md"):
        p = root / fname
        if p.is_file():
            md_files.append(p)
    rel_dir = root / "docs" / "releases"
    if rel_dir.is_dir():
        for p in sorted(rel_dir.glob("*.md")):
            if p.name in ("INDEX.md", "INDEX.ja.md") or not p.name.startswith(("v0.", "v1.")):
                md_files.append(p)

    for md_path in md_files:
        text = md_path.read_text(encoding="utf-8")
        rel_src = md_path.relative_to(root).as_posix()
        for m in RE_MD_REL_LINK.finditer(text):
            target = m.group(1)
            resolved = (md_path.parent / target).resolve()
            if not resolved.exists():
                errors.append(f"{rel_src}: broken relative link `{target}`")

    # Issue #1476: Every benchmark receipt from v3.5.0+ (`YYYYMMDD >= 20261217`) under
    # `docs/benchmarks/*.md` must be indexed in `docs/benchmarks/README.md` so new receipts never drift.
    bench_dir = root / "docs" / "benchmarks"
    bench_idx = bench_dir / "README.md"
    if bench_dir.is_dir() and bench_idx.is_file():
        idx_text = bench_idx.read_text(encoding="utf-8")
        re_date_receipt = re.compile(r"_(\d{8})(?:[_a-zA-Z0-9-]*)?\.md$")
        for md_file in sorted(bench_dir.glob("*.md")):
            if md_file.name == "README.md":
                continue
            dm = re_date_receipt.search(md_file.name)
            if dm and int(dm.group(1)) >= 20261217 and md_file.name not in idx_text:
                errors.append(
                    f"docs/benchmarks/README.md: missing index entry for benchmark receipt "
                    f"`{md_file.name}` (#1476)"
                )

    # Audit JSON receipt 1-to-1 parity (#570, #621): ensure surprise_audit_566 & statetier_570 JSONs
    # retain all required arms, and README.md / README.ja.md headline numbers & Lean 4 theorem
    # counts stay synchronized with the latest rival benchmark JSON receipt & Gate 1 audit.
    audit_566 = root / "docs" / "benchmarks" / "surprise_audit_566_20261207.json"
    if audit_566.is_file():
        data = json.loads(audit_566.read_text(encoding="utf-8"))
        pb = data.get("pillar_b_memcheck_65536", {})
        for key in ("combo1b_statetier_16k_fp16kv", "combo1b_statetier_16k_nvfp4kv"):
            if key not in pb or "delta_kld" not in pb[key]:
                errors.append(
                    f"docs/benchmarks/surprise_audit_566_20261207.json: missing `{key}.delta_kld` (#570)"
                )
    audit_570 = root / "docs" / "benchmarks" / "statetier_nvfp4_kv_audit_570_20261207.json"
    if audit_570.is_file():
        data = json.loads(audit_570.read_text(encoding="utf-8"))
        arms = data.get("arms", {})
        for key in (
            "arm1_fp16kv_statetier_on",
            "arm2_nvfp4kv_statetier_off_exact_fp32",
            "arm3_nvfp4kv_statetier_on_opt_in",
        ):
            if key not in arms:
                errors.append(
                    f"docs/benchmarks/statetier_nvfp4_kv_audit_570_20261207.json: missing `{key}` (#570)"
                )

    rival_v360_json = root / "docs" / "benchmarks" / "rival_basalt_080_qwen4_20261218.json"
    rival_v350_json = root / "docs" / "benchmarks" / "rival_basalt_080_qwen4_20261217_v350.json"
    rival_v340_json = root / "docs" / "benchmarks" / "rival_basalt_080_qwen4_20261217.json"
    rival_v330_json = root / "docs" / "benchmarks" / "rival_basalt_080_qwen4_20261216.json"
    rival_v226_json = root / "docs" / "benchmarks" / "rival_basalt_073_qwen4_20261214.json"
    rival_v225_json = root / "docs" / "benchmarks" / "rival_basalt_073_qwen4_20261213.json"
    rival_json = root / "docs" / "benchmarks" / "rival_basalt_qwen4_20261209.json"
    rival_source_name = "docs/benchmarks/rival_basalt_qwen4_20261209.json"
    receipt_theorems: int | None = None
    required_headline_tokens: list[tuple[str, str]] = []
    if rival_v360_json.is_file():
        rival_source_name = "docs/benchmarks/rival_basalt_080_qwen4_20261218.json"
        rdata = json.loads(rival_v360_json.read_text(encoding="utf-8"))
        if isinstance(rdata.get("lean4_theorems"), int):
            receipt_theorems = rdata["lean4_theorems"]
        p5 = rdata.get("pro5000_72gb", {})
        nv = p5.get("nvfp4", {})
        i8 = p5.get("int8", {})
        p45 = rdata.get("pro4500_32gb_int8", {})
        for val, fmt, label in (
            (nv.get("pf16k_auto", {}).get("ls"), "{:,.0f}", "PRO 5000 16K NVFP4 Prefill auto"),
            (nv.get("solo_prose", {}).get("ls"), "{:,.1f}", "PRO 5000 C=1 Solo NVFP4 prose"),
            (nv.get("df2_struct", {}).get("ls"), "{:,.1f}", "PRO 5000 C=1 DFlash2 struct NVFP4"),
            (i8.get("df2_prose", {}).get("ls"), "{:,.1f}", "PRO 5000 C=1 DFlash2 prose INT8"),
            (i8.get("c32", {}).get("pc6_dec"), "{:,.0f}", "PRO 5000 C=32 DFlash2 INT8 pc=6"),
            (p45.get("df2_struct", {}).get("ls"), "{:,.1f}", "PRO 4500 C=1 DFlash2 struct INT8"),
            (p45.get("df2_prose", {}).get("ls"), "{:,.1f}", "PRO 4500 C=1 DFlash2 prose INT8"),
        ):
            if val is not None:
                required_headline_tokens.append((fmt.format(val), label))
    elif rival_v350_json.is_file():
        rival_source_name = "docs/benchmarks/rival_basalt_080_qwen4_20261217_v350.json"
        rdata = json.loads(rival_v350_json.read_text(encoding="utf-8"))
        ls_meta = rdata.get("leansonic", {})
        if isinstance(ls_meta.get("lean4_theorems"), int):
            receipt_theorems = ls_meta["lean4_theorems"]
        p5 = rdata.get("pro5000_n5_median_tok_s", {})
        pf16 = p5.get("prefill_16k_nvfp4", {})
        if "ls_auto" in pf16:
            required_headline_tokens.append(
                (f"{pf16['ls_auto']:,.0f}", "PRO 5000 16K NVFP4 Prefill auto")
            )
        solo_p = p5.get("c1_solo_nvfp4", {}).get("prose", {})
        if "ls" in solo_p:
            required_headline_tokens.append(
                (f"{solo_p['ls']:,.1f}", "PRO 5000 C=1 Solo NVFP4 prose")
            )
        df2s = p5.get("c1_dflash2_int8", {}).get("struct", {})
        if "ls_auto" in df2s:
            required_headline_tokens.append(
                (f"{df2s['ls_auto']:,.1f}", "PRO 5000 C=1 DFlash2 struct INT8 auto")
            )
        c32 = p5.get("batched_dflash2_struct_gen256", {}).get("c32_int8", {})
        if "ls_pc6_decode" in c32:
            required_headline_tokens.append(
                (f"{c32['ls_pc6_decode']:,.0f}", "PRO 5000 C=32 DFlash2 INT8 pc=6")
            )
        p45 = rdata.get("pro4500_int8_n5_median_tok_s", {}).get("c1_dflash2_int8", {}).get("struct", {})
        if "ls_adaptive_q6" in p45:
            required_headline_tokens.append(
                (f"{p45['ls_adaptive_q6']:,.1f}", "PRO 4500 C=1 DFlash2 struct INT8 adaptive Q6")
            )
        g16 = rdata.get("rtx5070ti_16gb_head_to_head_tok_s", {})
        off16 = g16.get("leansonic_official_nvfp4", {})
        if "solo_prose" in off16:
            required_headline_tokens.append(
                (f"{off16['solo_prose']:,.1f}", "RTX 5070 Ti 16GB Official NVFP4 Solo")
            )
        fl16 = g16.get("leansonic_flist_3bpw_zero_spill", {})
        if "dflash2_struct" in fl16:
            required_headline_tokens.append(
                (f"{fl16['dflash2_struct']:,.1f}", "RTX 5070 Ti 16GB FLIST 3.0 bpw DFlash2")
            )
    elif rival_v340_json.is_file():
        rival_source_name = "docs/benchmarks/rival_basalt_080_qwen4_20261217.json"
        rdata = json.loads(rival_v340_json.read_text(encoding="utf-8"))
        ls_meta = rdata.get("leansonic", {})
        if isinstance(ls_meta.get("lean4_theorems"), int):
            receipt_theorems = ls_meta["lean4_theorems"]
        p5 = rdata.get("pro5000_n5_median_tok_s", {})
        pf16 = p5.get("prefill_16k_nvfp4", {})
        if "ls_auto" in pf16:
            required_headline_tokens.append(
                (f"{pf16['ls_auto']:,.0f}", "PRO 5000 16K NVFP4 Prefill auto")
            )
        solo_p = p5.get("c1_solo_nvfp4", {}).get("prose", {})
        if "ls" in solo_p:
            required_headline_tokens.append(
                (f"{solo_p['ls']:,.1f}", "PRO 5000 C=1 Solo NVFP4 prose")
            )
        df2s = p5.get("c1_dflash2_int8", {}).get("struct", {})
        if "ls_auto" in df2s:
            required_headline_tokens.append(
                (f"{df2s['ls_auto']:,.1f}", "PRO 5000 C=1 DFlash2 struct INT8 auto")
            )
        c32 = p5.get("batched_dflash2_struct_gen256", {}).get("c32_nvfp4", {})
        if "ls_pc6_decode" in c32:
            required_headline_tokens.append(
                (f"{c32['ls_pc6_decode']:,.0f}", "PRO 5000 C=32 DFlash2 NVFP4 pc=6")
            )
        g16 = rdata.get("rtx5070ti_16gb_head_to_head_tok_s", {})
        off16 = g16.get("leansonic_official_nvfp4", {})
        if "solo_prose" in off16:
            required_headline_tokens.append(
                (f"{off16['solo_prose']:,.1f}", "RTX 5070 Ti 16GB Official NVFP4 Solo")
            )
        fl16 = g16.get("leansonic_flist_3bpw_zero_spill", {})
        if "dflash2_struct" in fl16:
            required_headline_tokens.append(
                (f"{fl16['dflash2_struct']:,.1f}", "RTX 5070 Ti 16GB FLIST 3.0 bpw DFlash2")
            )
    elif rival_v330_json.is_file():
        rival_source_name = "docs/benchmarks/rival_basalt_080_qwen4_20261216.json"
        rdata = json.loads(rival_v330_json.read_text(encoding="utf-8"))
        ls_meta = rdata.get("leansonic", {})
        if isinstance(ls_meta.get("lean4_theorems"), int):
            receipt_theorems = ls_meta["lean4_theorems"]
        p5 = rdata.get("pro5000_n5_median_tok_s", {})
        pf16 = p5.get("prefill_16k_nvfp4", {})
        if "ls_auto" in pf16:
            required_headline_tokens.append(
                (f"{pf16['ls_auto']:,.0f}", "PRO 5000 16K NVFP4 Prefill auto")
            )
        solo_p = p5.get("c1_solo_nvfp4", {}).get("prose", {})
        if "ls" in solo_p:
            required_headline_tokens.append(
                (f"{solo_p['ls']:,.1f}", "PRO 5000 C=1 Solo NVFP4 prose")
            )
        df2s = p5.get("c1_dflash2_int8", {}).get("struct", {})
        if "ls_k7" in df2s:
            required_headline_tokens.append(
                (f"{df2s['ls_k7']:,.1f}", "PRO 5000 C=1 DFlash2 struct INT8 k=7")
            )
        c32 = p5.get("batched_dflash2_struct_gen256", {}).get("c32_int8", {})
        if "ls_pc6_decode" in c32:
            required_headline_tokens.append(
                (f"{c32['ls_pc6_decode']:,.0f}", "PRO 5000 C=32 DFlash2 INT8 pc=6")
            )
        g16 = rdata.get("rtx5070ti_16gb_head_to_head_tok_s", {})
        off16 = g16.get("leansonic_official_nvfp4", {})
        if "solo_prose" in off16:
            required_headline_tokens.append(
                (f"{off16['solo_prose']:,.1f}", "RTX 5070 Ti 16GB Official NVFP4 Solo")
            )
        fl16 = g16.get("leansonic_flist_3bpw_zero_spill", {})
        if "dflash2_struct" in fl16:
            required_headline_tokens.append(
                (f"{fl16['dflash2_struct']:,.1f}", "RTX 5070 Ti 16GB FLIST 3.0 bpw DFlash2")
            )
    elif rival_v226_json.is_file():
        rival_source_name = "docs/benchmarks/rival_basalt_073_qwen4_20261214.json"
        rdata = json.loads(rival_v226_json.read_text(encoding="utf-8"))
        ls_meta = rdata.get("leansonic", {})
        if isinstance(ls_meta.get("lean4_theorems"), int):
            receipt_theorems = ls_meta["lean4_theorems"]
        p5 = rdata.get("pro5000_n5_median_tok_s", {})
        pf16 = p5.get("prefill_16k_nvfp4", {})
        if "ls_auto" in pf16:
            required_headline_tokens.append(
                (f"{pf16['ls_auto']:,.0f}", "PRO 5000 16K NVFP4 Prefill auto")
            )
        solo_p = p5.get("c1_solo_nvfp4", {}).get("prose", {})
        if "ls" in solo_p:
            required_headline_tokens.append(
                (f"{solo_p['ls']:,.1f}", "PRO 5000 C=1 Solo NVFP4 prose")
            )
        df2s = p5.get("c1_dflash2_int8", {}).get("struct", {})
        if "ls" in df2s:
            required_headline_tokens.append(
                (f"{df2s['ls']:,.1f}", "PRO 5000 C=1 DFlash2 struct INT8")
            )
        c32 = p5.get("batched_dflash2_struct_gen256", {}).get("c32_int8", {})
        if "ls_pc6_decode" in c32:
            required_headline_tokens.append(
                (f"{c32['ls_pc6_decode']:,.0f}", "PRO 5000 C=32 DFlash2 INT8 pc=6")
            )
        g16 = rdata.get("rtx5070ti_16gb_head_to_head_tok_s", {})
        off16 = g16.get("leansonic_official_nvfp4", {})
        if "solo_prose" in off16:
            required_headline_tokens.append(
                (f"{off16['solo_prose']:,.1f}", "RTX 5070 Ti 16GB Official NVFP4 Solo")
            )
        fl16 = g16.get("leansonic_flist_3bpw_zero_spill", {})
        if "dflash2_struct" in fl16:
            required_headline_tokens.append(
                (f"{fl16['dflash2_struct']:,.1f}", "RTX 5070 Ti 16GB FLIST 3.0 bpw DFlash2")
            )
    elif rival_v225_json.is_file():
        rival_source_name = "docs/benchmarks/rival_basalt_073_qwen4_20261213.json"
        rdata = json.loads(rival_v225_json.read_text(encoding="utf-8"))
        ls_meta = rdata.get("leansonic", {})
        if isinstance(ls_meta.get("lean4_theorems"), int):
            receipt_theorems = ls_meta["lean4_theorems"]
        p5 = rdata.get("pro5000_n5_median_tok_s", {})
        pf16 = p5.get("prefill_16k_nvfp4", {})
        if "ls_auto" in pf16:
            required_headline_tokens.append(
                (f"{pf16['ls_auto']:,.0f}", "PRO 5000 16K NVFP4 Prefill auto")
            )
        solo_p = p5.get("c1_solo_int8", {}).get("prose", {})
        if "ls" in solo_p:
            required_headline_tokens.append(
                (f"{solo_p['ls']:,.1f}", "PRO 5000 C=1 Solo INT8 prose")
            )
        df2s = p5.get("c1_dflash2_nvfp4", {}).get("struct", {})
        if "ls" in df2s:
            required_headline_tokens.append(
                (f"{df2s['ls']:,.1f}", "PRO 5000 C=1 DFlash2 struct NVFP4")
            )
        c32 = p5.get("batched_dflash2_struct_gen256", {}).get("c32_nvfp4", {})
        if "ls_pc0" in c32:
            required_headline_tokens.append(
                (f"{c32['ls_pc0']:,.0f}", "PRO 5000 C=32 DFlash2 NVFP4")
            )
        g16 = rdata.get("rtx5070ti_16gb_head_to_head_tok_s", {})
        off16 = g16.get("leansonic_official_nvfp4", {})
        if "solo_prose" in off16:
            required_headline_tokens.append(
                (f"{off16['solo_prose']:,.1f}", "RTX 5070 Ti 16GB Official NVFP4 Solo")
            )
        fl16 = g16.get("leansonic_flist_3bpw_zero_spill", {})
        if "dflash2_struct" in fl16:
            required_headline_tokens.append(
                (f"{fl16['dflash2_struct']:,.1f}", "RTX 5070 Ti 16GB FLIST 3.0 bpw DFlash2")
            )
    elif rival_json.is_file():
        rdata = json.loads(rival_json.read_text(encoding="utf-8"))
        ls_meta = rdata.get("leansonic", {})
        if isinstance(ls_meta.get("lean4_theorems"), int):
            receipt_theorems = ls_meta["lean4_theorems"]
        pf16 = rdata.get("prefill_tok_s", {}).get("16k_int8", {})
        if "ls_nvfp4_optin" in pf16:
            required_headline_tokens.append(
                (f"{pf16['ls_nvfp4_optin']:,.1f}", "16K INT8 Prefill opt-in")
            )
        df2s = rdata.get("decode_c1_int8_gen256_tok_s", {}).get("dflash2_struct", {})
        if "ls" in df2s:
            required_headline_tokens.append(
                (f"{df2s['ls']:,.1f}", "C=1 DFlash2 struct")
            )
        c32 = rdata.get("concurrency_struct_gen256_int8_tok_s", {}).get("c32", {})
        if "ls" in c32:
            required_headline_tokens.append(
                (f"{c32['ls']:,.1f}", "C=32 DFlash2 struct")
            )
        ram = rdata.get("footprint_8k_int8_gib", {}).get("leansonic", {})
        if "host_ram_iq4_nl_gib" in ram:
            required_headline_tokens.append(
                (f"{ram['host_ram_iq4_nl_gib']:.2f} GiB", "Host RAM iq4_nl")
            )

    # Cross-check formal verification receipt (`docs/benchmarks/receipt.v1.json`, Issue #635)
    v1_receipt_path = root / "docs" / "benchmarks" / "receipt.v1.json"
    v1_receipt_theorems: int | None = None
    if v1_receipt_path.is_file():
        v1_data = json.loads(v1_receipt_path.read_text(encoding="utf-8"))
        if isinstance(v1_data.get("theorem_count"), int):
            v1_receipt_theorems = int(v1_data["theorem_count"])

    live_mod_warnings, live_total_mutants = _compute_live_faithfulness_metrics(root)
    if expected_modularity_warnings is None:
        expected_modularity_warnings = live_mod_warnings
    if expected_faithfulness_mutants is None:
        expected_faithfulness_mutants = live_total_mutants

    readme_theorem_sets: dict[str, set[int]] = {}
    readme_mod_warning_sets: dict[str, set[int]] = {}
    readme_mutation_sets: dict[str, set[tuple[int, int]]] = {}
    for fname in ("README.md", "README.ja.md"):
        fpath = root / fname
        if not fpath.is_file():
            continue
        text = fpath.read_text(encoding="utf-8")
        mod_matches = {
            int((m.group(1) or m.group(2)).replace(",", ""))
            for m in RE_README_MODULARITY_WARNINGS.finditer(text)
        }
        if mod_matches:
            readme_mod_warning_sets[fname] = mod_matches
            if len(mod_matches) > 1:
                errors.append(
                    f"{fname}: inconsistent modularity warning counts inside file: {sorted(mod_matches)} (#1448)"
                )
            elif expected_modularity_warnings is not None:
                only_w = next(iter(mod_matches))
                if only_w != expected_modularity_warnings:
                    errors.append(
                        f"{fname}: modularity warning count {only_w} != live Gate 2 faithfulness count "
                        f"{expected_modularity_warnings} (#1448)"
                    )
        mut_matches = {
            (
                int((m.group(1) or m.group(3)).replace(",", "")),
                int((m.group(2) or m.group(4)).replace(",", "")),
            )
            for m in RE_README_MUTATION_KILLED.finditer(text)
        }
        if mut_matches:
            readme_mutation_sets[fname] = mut_matches
            if len(mut_matches) > 1:
                errors.append(
                    f"{fname}: inconsistent faithfulness mutation counts inside file: {sorted(mut_matches)} (#1448)"
                )
            else:
                killed_n, total_n = next(iter(mut_matches))
                if killed_n > total_n:
                    errors.append(
                        f"{fname}: impossible faithfulness mutation ratio {killed_n}/{total_n} (#1448)"
                    )
                if expected_faithfulness_mutants is not None and (
                    killed_n != expected_faithfulness_mutants
                    or total_n != expected_faithfulness_mutants
                ):
                    errors.append(
                        f"{fname}: faithfulness mutations `{killed_n}/{total_n}` != live locked mutant count "
                        f"`{expected_faithfulness_mutants}/{expected_faithfulness_mutants}` (#1448)"
                    )
        if "+44.9%" in text:
            errors.append(
                f"{fname}: stale/unsourced `+44.9%` Basalt comparison claim must not reappear (#621)"
            )
        for token, label in required_headline_tokens:
            if token not in text:
                errors.append(
                    f"{fname}: missing latest receipt headline `{token}` ({label}) from "
                    f"{rival_source_name} (#621)"
                )
        counts = {
            int((m.group(1) or m.group(2)).replace(",", ""))
            for m in RE_README_THEOREM_COUNT.finditer(text)
        }
        if counts:
            readme_theorem_sets[fname] = counts
            if len(counts) > 1:
                errors.append(
                    f"{fname}: inconsistent Lean 4 theorem counts inside file: {sorted(counts)} (#621)"
                )
            only = next(iter(counts))
            if receipt_theorems is not None and only < receipt_theorems:
                errors.append(
                    f"{fname}: Lean 4 theorem count {only} < latest receipt {receipt_theorems} (#621)"
                )
            if v1_receipt_theorems is not None and only != v1_receipt_theorems:
                errors.append(
                    f"{fname}: Lean 4 theorem count {only} != docs/benchmarks/receipt.v1.json "
                    f"{v1_receipt_theorems} (#635)"
                )
            if latest_tag and latest_report_theorems is not None and only < latest_report_theorems:
                errors.append(
                    f"{fname}: Lean 4 theorem count {only} < latest release report "
                    f"docs/releases/{latest_tag}_report.md ({latest_report_theorems}) (#997)"
                )
            if expected_lean_theorems is not None and only != expected_lean_theorems:
                errors.append(
                    f"{fname}: Lean 4 theorem count {only} != Gate 1 audited {expected_lean_theorems} (#621)"
                )
        elif expected_lean_theorems is not None or v1_receipt_theorems is not None:
            want = expected_lean_theorems or v1_receipt_theorems
            errors.append(
                f"{fname}: missing Lean 4 theorem count (expected {want}) (#621/#635)"
            )

    if len(readme_theorem_sets) == 2:
        if readme_theorem_sets["README.md"] != readme_theorem_sets["README.ja.md"]:
            errors.append(
                f"README Lean 4 theorem count mismatch: README.md={sorted(readme_theorem_sets['README.md'])} "
                f"!= README.ja.md={sorted(readme_theorem_sets['README.ja.md'])} (#621)"
            )
    if len(readme_mod_warning_sets) == 2:
        if readme_mod_warning_sets["README.md"] != readme_mod_warning_sets["README.ja.md"]:
            errors.append(
                f"README modularity warning count mismatch: README.md={sorted(readme_mod_warning_sets['README.md'])} "
                f"!= README.ja.md={sorted(readme_mod_warning_sets['README.ja.md'])} (#1448)"
            )
    if len(readme_mutation_sets) == 2:
        if readme_mutation_sets["README.md"] != readme_mutation_sets["README.ja.md"]:
            errors.append(
                f"README faithfulness mutation count mismatch: README.md={sorted(readme_mutation_sets['README.md'])} "
                f"!= README.ja.md={sorted(readme_mutation_sets['README.ja.md'])} (#1448)"
            )

    return errors


RE_CUDA_LEGACY_MEMSET_CALL = re.compile(r"\.\s*cuMemsetD8_v2\s*\)\s*\(")
RE_CUDA_LEGACY_SYNC_CALL = re.compile(
    r"\.\s*cuStreamSynchronize\s*\)\s*\(\s*(?:core::ptr::null_mut|std::ptr::null_mut)\s*\(\s*\)\s*\)"
)


def check_cuda_legacy_memset_sync_1521(root: pathlib.Path) -> list[str]:
    """Gate 2 static ratchet (#1521): forbid unsynchronized legacy Stream-0 `cuMemsetD8_v2` calls
    across `crates/**/*.rs`. Because `compute_stream` and `h2d_stream` are `CU_STREAM_NON_BLOCKING`,
    any `cuMemsetD8_v2` call MUST either be replaced by `cuMemsetD8Async(..., stream)` OR be
    followed within the same function block (<= 15 lines, before `Ok(())` or function return `}`)
    by an explicit `cuStreamSynchronize(core::ptr::null_mut())`."""
    errors: list[str] = []
    crates_dir = root / "crates"
    if not crates_dir.is_dir():
        return errors
    for rs_path in sorted(crates_dir.rglob("*.rs")):
        rel = rs_path.relative_to(root).as_posix()
        lines = rs_path.read_text(encoding="utf-8").splitlines()
        for idx, raw_line in enumerate(lines):
            stripped = raw_line.strip()
            if stripped.startswith("//"):
                continue
            if not RE_CUDA_LEGACY_MEMSET_CALL.search(raw_line):
                continue
            # Require an explicit legacy-stream sync in the immediate continuation window
            # (within 15 lines, not crossing a return `Ok(())` or top-level function boundary).
            window_lines: list[str] = []
            for j in range(idx + 1, min(len(lines), idx + 18)):
                wline = lines[j]
                ws = wline.strip()
                if ws.startswith("pub fn ") or ws.startswith("fn ") or ws.startswith("pub(super) fn ") or ws.startswith("pub(crate) fn "):
                    break
                window_lines.append(wline)
                if ws == "Ok(())":
                    break
            window_text = "\n".join(window_lines)
            if not RE_CUDA_LEGACY_SYNC_CALL.search(window_text):
                errors.append(
                    f"{rel}:{idx + 1}: unsynchronized legacy-stream `cuMemsetD8_v2` call "
                    "(use `cuMemsetD8Async(..., ctx.compute_stream)` or immediate "
                    "`cuStreamSynchronize(core::ptr::null_mut())`, #1521)"
                )
    return errors


def run_self_test() -> int:
    # Positive case: clean markdown / code must pass with 0 errors.
    clean_md = (
        "# Clean Doc\n"
        "Loopback `127.0.0.1:8080`, placeholder `/Users/<name>/work`, "
        "masked `192.168.x.x` & `GPU-<UUID>`.\n"
        "日本語テキストも正常通過。\n"
    ).encode("utf-8")
    assert inspect_blob("docs/example.md", clean_md) == []

    # Negative cases: every single violation class MUST fail closed (non-empty errors).
    negatives = [
        ("docs/leak_ip.md", ("host " + "192.168" + ".1.42\n").encode("utf-8"), "RFC-1918 IP"),
        ("docs/leak_home.md", ("/" + "Users/alice/secret\n").encode("utf-8"), "local home"),
        (
            "docs/leak_gpu.json",
            ("GPU-" + "11112222-3333-4444-5555-666677778888\n").encode("utf-8"),
            "GPU UUID",
        ),
        ("docs/leak_host.md", ("ssh " + "cuda" + "01\n").encode("utf-8"), "internal host"),
        ("kernels/._qwen4.cu", b"appledouble", "AppleDouble"),
        ("target_dump.cubin", b"\x7fELF", "forbidden .cubin"),
        ("docs/trojan.rs", "let x = \u202e1;\n".encode("utf-8"), "Trojan bidi"),
        ("docs/glitch.md", "token \u0414 glitch\n".encode("utf-8"), "unintended script"),
        ("docs/corrupt.md", "bad \ufffd char\n".encode("utf-8"), "U+FFFD"),
        ("docs/benchmarks/new_bloat.png", b"\x89PNG" + b"\x00" * 512_000, ">500 KiB binary bloat"),
    ]
    for path, payload, label in negatives:
        errs = inspect_blob(path, payload, allow_frozen_historical=False)
        if not errs:
            print(f"[FAIL] Hygiene self-test missed planted violation: {label}", file=sys.stderr)
            return 1

    # Release-sync & relative-link self-tests (#569)
    with tempfile.TemporaryDirectory() as tmp:
        troot = pathlib.Path(tmp)
        (troot / "docs" / "releases").mkdir(parents=True)
        (troot / "Cargo.toml").write_text('[workspace.package]\nversion = "9.9.9"\n', encoding="utf-8")
        (troot / "README.md").write_text(
            "[Latest](https://github.com/tjm8874/LeanSonic/releases/tag/v9.9.9) [Index](./docs/releases/INDEX.md)\n",
            encoding="utf-8",
        )
        (troot / "README.ja.md").write_text(
            "[最新](https://github.com/tjm8874/LeanSonic/releases/tag/v9.9.9) [索引](./docs/releases/INDEX.ja.md)\n",
            encoding="utf-8",
        )
        (troot / "docs" / "releases" / "v9.9.9_report.md").write_text("# v9.9.9\n", encoding="utf-8")
        (troot / "docs" / "releases" / "v9.9.9_report.ja.md").write_text("# v9.9.9\n", encoding="utf-8")
        (troot / "docs" / "releases" / "INDEX.md").write_text(
            "| `v9.9.9` | [EN](./v9.9.9_report.md) |\n", encoding="utf-8"
        )
        (troot / "docs" / "releases" / "INDEX.ja.md").write_text(
            "| `v9.9.9` | [JA](./v9.9.9_report.ja.md) |\n", encoding="utf-8"
        )
        assert check_release_docs_sync(troot) == [], "clean release-sync fixture should pass"

        # Plant 1: missing Japanese report
        (troot / "docs" / "releases" / "v9.9.9_report.ja.md").unlink()
        errs = check_release_docs_sync(troot)
        assert any("v9.9.9_report.ja.md" in e for e in errs), "must detect missing JA report"

        # Plant 2: missing tag in INDEX.md
        (troot / "docs" / "releases" / "v9.9.9_report.ja.md").write_text("# v9.9.9\n", encoding="utf-8")
        (troot / "docs" / "releases" / "INDEX.md").write_text("# empty\n", encoding="utf-8")
        errs = check_release_docs_sync(troot)
        assert any("INDEX.md" in e and "v9.9.9" in e for e in errs), "must detect missing INDEX entry"

        # Plant 3: broken relative link in docs/releases/
        (troot / "docs" / "releases" / "INDEX.md").write_text(
            "| `v9.9.9` | [Broken](./nonexistent_report.md) |\n", encoding="utf-8"
        )
        errs = check_release_docs_sync(troot)
        assert any("broken relative link" in e for e in errs), "must detect broken relative link"

        # Plant 3b (#1216): broken relative link in docs/benchmarks/README.md
        (troot / "docs" / "releases" / "INDEX.md").write_text(
            "| `v9.9.9` | [EN](./v9.9.9_report.md) |\n", encoding="utf-8"
        )
        bdir = troot / "docs" / "benchmarks"
        bdir.mkdir(parents=True)
        (bdir / "README.md").write_text("[Broken](./missing_1216.json)\n", encoding="utf-8")
        errs = check_release_docs_sync(troot)
        assert any("docs/benchmarks/README.md" in e and "missing_1216.json" in e for e in errs), (
            "must detect broken relative link in docs/benchmarks/README.md (#1216)"
        )
        (bdir / "README.md").unlink()

        # Plant 4 & 5 (#621): Lean 4 theorem count drift & stale `+44.9%` claim
        (troot / "docs" / "releases" / "INDEX.md").write_text(
            "| `v9.9.9` | [EN](./v9.9.9_report.md) |\n", encoding="utf-8"
        )
        (troot / "README.md").write_text(
            "[Latest](https://github.com/tjm8874/LeanSonic/releases/tag/v9.9.9) "
            "`2,158` Lean 4 theorems (+44.9% vs Basalt)\n",
            encoding="utf-8",
        )
        (troot / "README.ja.md").write_text(
            "[最新](https://github.com/tjm8874/LeanSonic/releases/tag/v9.9.9) "
            "`2,289` 本の Lean 4 定理\n",
            encoding="utf-8",
        )
        errs = check_release_docs_sync(troot, expected_lean_theorems=2289)
        assert any("+44.9%" in e for e in errs), "must detect stale +44.9% claim"
        assert any("Gate 1 audited 2289" in e for e in errs), "must detect Lean 4 theorem drift"
        assert any("theorem count mismatch" in e for e in errs), "must detect EN/JA theorem mismatch"

        # Plant 6 (#997): stale Latest Releases top row and archive range in README
        (troot / "README.md").write_text(
            "[Latest](https://github.com/tjm8874/LeanSonic/releases/tag/v9.9.9)\n"
            "## Latest Releases (Top 5)\n\n"
            "Full archive (`v0.1.0` – `v9.9.8`)\n\n"
            "| Release | Date | Highlights |\n| :--- | :---: | :--- |\n"
            "| **`v9.9.8`** | `2026-12-15` | stale |\n",
            encoding="utf-8",
        )
        (troot / "README.ja.md").write_text(
            "[最新](https://github.com/tjm8874/LeanSonic/releases/tag/v9.9.9)\n",
            encoding="utf-8",
        )
        errs = check_release_docs_sync(troot)
        assert any("Latest Releases table top row" in e for e in errs), "must detect stale Latest Releases row (#997)"
        assert any("Release Archive range end" in e for e in errs), "must detect stale archive range (#997)"

        # Plant 7 (#1448): README modularity warning & faithfulness mutation count drift
        (troot / "README.md").write_text(
            "[Latest](https://github.com/tjm8874/LeanSonic/releases/tag/v9.9.9) "
            "(`0` modularity warnings, `109/109` faithfulness mutations killed)\n",
            encoding="utf-8",
        )
        (troot / "README.ja.md").write_text(
            "[最新](https://github.com/tjm8874/LeanSonic/releases/tag/v9.9.9) "
            "（モジュラリティ警告 `11`・忠実度変異 `135/135` 撃墜）\n",
            encoding="utf-8",
        )
        errs_1448 = check_release_docs_sync(
            troot, expected_modularity_warnings=11, expected_faithfulness_mutants=135
        )
        assert any("modularity warning count 0 != live" in e for e in errs_1448), errs_1448
        assert any("faithfulness mutations `109/109`" in e for e in errs_1448), errs_1448
        assert any("modularity warning count mismatch" in e for e in errs_1448), errs_1448
        assert any("faithfulness mutation count mismatch" in e for e in errs_1448), errs_1448

        # Clean #1448 match passes
        (troot / "README.md").write_text(
            "[Latest](https://github.com/tjm8874/LeanSonic/releases/tag/v9.9.9) "
            "(`11` modularity warnings, `135/135` faithfulness mutations killed)\n",
            encoding="utf-8",
        )
        assert (
            check_release_docs_sync(
                troot, expected_modularity_warnings=11, expected_faithfulness_mutants=135
            )
            == []
        ), "clean #1448 modularity/mutation sync must pass"

        # Plant 8 (#1476): unindexed benchmark receipt (`>= 20261217`) must fail closed
        (troot / "docs" / "benchmarks").mkdir(parents=True, exist_ok=True)
        (troot / "docs" / "benchmarks" / "README.md").write_text("# Index\n", encoding="utf-8")
        (troot / "docs" / "benchmarks" / "sample_1476_20261224.md").write_text(
            "# Sample\n", encoding="utf-8"
        )
        errs_1476 = check_release_docs_sync(
            troot, expected_modularity_warnings=11, expected_faithfulness_mutants=135
        )
        assert any(
            "missing index entry for benchmark receipt `sample_1476_20261224.md`" in e
            for e in errs_1476
        ), errs_1476
        # Indexing it restores clean pass
        (troot / "docs" / "benchmarks" / "README.md").write_text(
            "# Index\n[`sample_1476_20261224.md`](./sample_1476_20261224.md)\n",
            encoding="utf-8",
        )
        assert (
            check_release_docs_sync(
                troot, expected_modularity_warnings=11, expected_faithfulness_mutants=135
            )
            == []
        ), "indexed #1476 receipt must pass"

        # Plant 9 (#1521): unsynchronized legacy-stream `cuMemsetD8_v2` must fail closed
        cdir = troot / "crates" / "demo" / "src"
        cdir.mkdir(parents=True, exist_ok=True)
        bad_rs = cdir / "bad_memset.rs"
        bad_rs.write_text(
            "fn zero(ctx: &Ctx) -> Result<(), String> {\n"
            "    unsafe { check_cu((ctx.api.cuMemsetD8_v2)(ptr, 0, 24), \"z\")?; }\n"
            "    Ok(())\n"
            "}\n",
            encoding="utf-8",
        )
        errs_1521 = check_cuda_legacy_memset_sync_1521(troot)
        assert any("unsynchronized legacy-stream `cuMemsetD8_v2`" in e for e in errs_1521), errs_1521
        # Migrating to `cuMemsetD8Async` or explicit `cuStreamSynchronize(core::ptr::null_mut())` passes
        bad_rs.write_text(
            "fn zero_async(ctx: &Ctx) -> Result<(), String> {\n"
            "    unsafe { check_cu((ctx.api.cuMemsetD8Async)(ptr, 0, 24, ctx.compute_stream), \"z\")?; }\n"
            "    Ok(())\n"
            "}\n"
            "fn alloc_zeroed(ctx: &Ctx) -> Result<(), String> {\n"
            "    unsafe {\n"
            "        check_cu((ctx.api.cuMemsetD8_v2)(ptr, 0, 24), \"z\")?;\n"
            "        check_cu((ctx.api.cuStreamSynchronize)(core::ptr::null_mut()), \"sync\")?;\n"
            "    }\n"
            "    Ok(())\n"
            "}\n",
            encoding="utf-8",
        )
        assert check_cuda_legacy_memset_sync_1521(troot) == [], "clean #1521 memset must pass"

    print(
        f"[PASS] Hygiene self-test: 1 clean + {len(negatives)} planted-violation + "
        "10 release/headline/faithfulness/receipt-index/cuda-stream-memset sync cases verified."
    )
    return 0


def repo_root() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parent.parent


def tracked_files(root: pathlib.Path, base: str | None, head: str) -> list[str]:
    if base:
        out = subprocess.check_output(
            ["git", "diff", "--name-only", "--diff-filter=ACMR", f"{base}...{head}"],
            cwd=root,
            text=True,
        )
    else:
        out = subprocess.check_output(["git", "ls-files"], cwd=root, text=True)
    return [line.strip() for line in out.splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description="LeanSonic Public Hygiene & Character Gate")
    parser.add_argument("--all", action="store_true", help="Scan all git-tracked files (default)")
    parser.add_argument("--base", help="Scan only files changed since <base> git ref")
    parser.add_argument("--head", default="HEAD", help="Head git ref when --base is set")
    parser.add_argument("--self-test", action="store_true", help="Run positive + negative tests")
    parser.add_argument(
        "--expected-lean-theorems",
        type=int,
        default=None,
        help="Exact Gate 1 audited Lean 4 theorem count that README.md/README.ja.md must match (#621)",
    )
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    root = repo_root()
    rel_paths = tracked_files(root, args.base, args.head)
    allow_frozen = args.base is None
    all_errors: list[str] = []

    for rel in rel_paths:
        fpath = root / rel
        if not fpath.is_file():
            continue
        all_errors.extend(inspect_blob(rel, fpath.read_bytes(), allow_frozen_historical=allow_frozen))

    if args.base is None:
        all_errors.extend(
            check_release_docs_sync(root, expected_lean_theorems=args.expected_lean_theorems)
        )
    all_errors.extend(check_cuda_legacy_memset_sync_1521(root))

    if all_errors:
        print(f"[FAIL] Hygiene gate found {len(all_errors)} violation(s):", file=sys.stderr)
        for err in all_errors[:50]:
            print(f"  - {err}", file=sys.stderr)
        return 1

    scope = f"diff {args.base}...{args.head}" if args.base else f"all {len(rel_paths)} tracked files"
    print(f"[PASS] Hygiene gate clean ({scope}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
