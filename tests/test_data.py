import json
import random

import pandas as pd
import pytest

from evidencetrust.data.dedup import code_hash, deduplicate, normalise
from evidencetrust.data.load_megavul import load_records, summarise, to_frame
from evidencetrust.data.split import assign_splits, make_groups, summary


def _fake_megavul(n_cves=200, seed=0):
    rnd = random.Random(seed); recs = []
    for c in range(n_cves):
        url = f"https://github.com/org{c % 40}/repo{c % 40}/commit/{c:040x}"
        for f in range(rnd.randint(5, 30)):
            vul = f == 0 or (f == 1 and rnd.random() < 0.3)
            body = f"public int m{c}_{f}(int x) {{ return x + {f}; }}"
            recs.append({"cve_id": f"CVE-2020-{c:05d}", "cwe_ids": ["CWE-79"], "git_url": url, "is_vul": vul,
                         "func_before": body, "func": body.replace("+", "-") if vul else body,
                         "file_path": f"src/A{c}.java", "func_name": f"m{c}_{f}",
                         "func_graph_path_before": f"g/{c}_{f}.json"})
    return recs


@pytest.fixture
def df(tmp_path):
    p = tmp_path / "megavul.json"; p.write_text(json.dumps(_fake_megavul()))
    return to_frame(load_records(p))


def test_loader_fields_and_labels(df):
    assert {"uid", "code", "label", "cve_id", "repo", "graph_path"} <= set(df.columns)
    assert df["uid"].is_unique
    assert df.loc[df.label == 1, "code_after"].notna().all()
    assert df.loc[df.label == 0, "code_after"].isna().all()
    assert summarise(df, {"total": len(df)})["check"]["total"] == "OK"


def test_normalise_strips_comments_not_strings():
    a = 'int f(){ // hi\n String u = "http://x"; /* block */ return 1; }'
    assert "hi" not in normalise(a) and "block" not in normalise(a)
    assert '"http://x"' in normalise(a)


def test_normalise_preserves_whitespace_inside_string_and_char_literals():
    # Regression test for Bug #1: distinct whitespace inside literals must NOT collapse to identical code
    a = 'String f() { return "a  b"; }'
    b = 'String f() { return "a b"; }'
    assert normalise(a) != normalise(b)
    assert code_hash(a) != code_hash(b)

    # Java text blocks, escaped strings, char literals, and comment boundaries (D04 / XD03 / XD04)
    tb1 = 'String f() { return """hello   world"""; }'
    tb2 = 'String f() { return """hello world"""; }'
    assert code_hash(tb1) != code_hash(tb2)
    assert normalise('String f() { return "__STR0__"; }') == 'String f() { return "__STR0__"; }'
    esc1 = r'String f() { return "a\"  /* not comment */  b"; } // trailing'
    esc2 = r'String f() { return "a\" /* not comment */ b"; }'
    assert code_hash(esc1) != code_hash(esc2)
    assert "trailing" not in normalise(esc1)
    assert "not comment" in normalise(esc1)
    ch1 = r"char f() { return '\''; }"
    ch2 = r"char f() { return '\"'; }"
    assert code_hash(ch1) != code_hash(ch2)


def test_normalise_comment_containing_unmatched_quote_preserves_code():
    # Regression test for Dec 15 review Priority #1: unmatched quote/apostrophe in comment must NOT swallow code
    adv = 'void f() {\n    // "\n    foo("x");\n}'
    assert normalise(adv) == 'void f() { foo("x"); }'

    adv_block = 'void f() {\n    /* " */\n    bar("y");\n}'
    assert normalise(adv_block) == 'void f() { bar("y"); }'

    adv_apos = "void f() {\n    // don't break\n    baz('z');\n}"
    assert normalise(adv_apos) == "void f() { baz('z'); }"


def test_groups_unify_shared_commit_across_distinct_cves():
    # Regression test for Dec 15 review Priority #3: distinct CVEs sharing one commit must unify into one group
    d = pd.DataFrame({
        "cve_id": ["CVE-2021-0001", "CVE-2021-0002", "CVE-2021-0003"],
        "commit": ["shared_commit_abc", "shared_commit_abc", "other_commit_xyz"],
        "repo": ["org/r1", "org/r1", "org/r2"],
        "uid": ["u1", "u2", "u3"],
    })
    g = make_groups(d, group_by="cve_id")
    assert g.iloc[0] == g.iloc[1]
    assert g.iloc[0] != g.iloc[2]


def test_dedup_conflicts_dropped():
    d = pd.DataFrame({"code": ["int a(){}", "int  a(){}", "int b(){}", "int b(){} // x", "int c(){}"],
                      "label": [0, 0, 1, 0, 1]})
    out, rep = deduplicate(d)
    assert rep["removed_exact_duplicates"] == 1
    assert rep["removed_label_conflicts"] == 2
    assert sorted(out["code"]) == ["int a(){}", "int c(){}"]


def test_split_no_leakage_and_deterministic(df):
    split = assign_splits(df, seed=42); info = summary(df, split)
    assert sum(info["group_overlap"].values()) == 0
    assert {"cve_overlap", "commit_overlap", "repo_overlap"} <= set(info.keys())
    assert 0.6 < info["train"]["share"] < 0.8
    assert all(info[s]["vul"] > 0 for s in ("train", "val", "test"))
    assert (assign_splits(df, seed=42) == split).all()


def test_groups_fallback_when_cve_and_commit_missing():
    # Regression test for Bug #2: missing CVE + missing commit must fall back to distinct repos/uids, NEVER 'fb_None'
    d = pd.DataFrame({
        "cve_id": [None, None, None],
        "commit": [None, None, None],
        "repo": ["org/repoA", "org/repoB", None],
        "uid": ["u1", "u2", "u3"],
    })
    g = make_groups(d, group_by="cve_id")
    assert g.nunique() == 3
    assert "fb_None" not in set(g)
    assert g.iloc[0] == "fb_repo_org/repoa"
    assert g.iloc[1] == "fb_repo_org/repob"
    assert g.iloc[2] == "fb_uid_u3"
