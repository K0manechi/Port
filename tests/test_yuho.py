import io
import zipfile

from moat.demo import _csv_zip, _xbrl_zip, demo_sections
from moat.yuho import norm, sections_from_csv_zip, sections_from_xbrl_zip


def test_csv_zip_gives_the_four_sections():
    sec = demo_sections("moat")
    got = sections_from_csv_zip(_csv_zip(sec))
    assert set(got) == {"business", "policy", "risks", "mdna"}
    assert got["risks"] == sec["risks"]


def _tsv_zip(rows):
    header = ["要素ID", "項目名", "コンテキストID", "値"]
    text = "\n".join("\t".join(r) for r in [header] + rows)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("XBRL_TO_CSV/jpaud-aar-cn-001.csv", "\t".join(header).encode("utf-16"))
        z.writestr("XBRL_TO_CSV/jpcrp030000-asr-001.csv", text.encode("utf-16"))
    return buf.getvalue()


def test_csv_label_fallback_and_prior_years_skipped():
    data = _tsv_zip([
        ["jpcrp030000-asr_E99999-000:OurOwnRiskBlock", "事業等のリスク [テキストブロック]",
         "FilingDateInstant", "独自要素で書かれたリスク"],
        ["jpcrp_cor:DescriptionOfBusinessTextBlock", "事業の内容 [テキストブロック]",
         "Prior1YearDuration", "前期の文章で、使ってはいけない長い長い長い文章です"],
        ["jpcrp_cor:DescriptionOfBusinessTextBlock", "事業の内容 [テキストブロック]",
         "FilingDateInstant", "当期の事業の内容"],
    ])
    got = sections_from_csv_zip(data)
    assert got == {"risks": "独自要素で書かれたリスク", "business": "当期の事業の内容"}


def test_inline_xbrl_with_nesting_and_breaks():
    html = ('<html><body><ix:nonNumeric name="jpcrp_cor:BusinessRisksTextBlock">'
            '<p>一行目<br/>二行目</p><ix:nonNumeric name="jpcrp_cor:Other">中の要素</ix:nonNumeric>'
            "</ix:nonNumeric></body></html>")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("XBRL/PublicDoc/0101010_honbun_ixbrl.htm", html)
        z.writestr("XBRL/AuditDoc/audit_ixbrl.htm", html.replace("BusinessRisks", "DescriptionOfBusiness"))
    got = sections_from_xbrl_zip(buf.getvalue())
    assert set(got) == {"risks"}                 # AuditDoc ignored
    assert got["risks"] == "一行目\n二行目\n中の要素"  # </p> ends a line


def test_xbrl_zip_roundtrip_matches_csv():
    sec = demo_sections("squeezed")
    a = sections_from_xbrl_zip(_xbrl_zip(sec))
    for k, v in sec.items():
        assert v in a[k]


def test_norm_ignores_width_and_whitespace():
    assert norm("海外売上高比率は４５％ となりました") == norm("海外売上高比率は45%となりました")
    assert norm("販売価格の改定、により", strip_punct=True) == norm("販売価格の改定により", strip_punct=True)
