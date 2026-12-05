from moat.config import Config
from moat.evidence import Source, combine, verify
from moat.reader import MOAT_TYPES

TEXT = {"business": "当社は国内で唯一、特定部品の製造承認を取得しております。",
        "policy": "原材料価格の上昇は販売価格の改定により転嫁いたしました。"}


def _read(barriers_quote, pricing_quote, pricing=2, moats=None, flags=None):
    s = lambda sc, q: {"score": sc, "reason": "", "quote": q}  # noqa: E731
    return {"scores": {"barriers_to_entry": s(2, barriers_quote), "pricing_power": s(pricing, pricing_quote),
                       "runway": s(1, "販売価格の改定により転嫁いたしました"), "disruption_safety": s(0, "")},
            "moats": moats or [], "red_flags": flags or [],
            "overseas_sales": {"stated": False, "share_pct": 0, "quote": ""}, "thesis": "t"}


def test_made_up_quotes_score_zero():
    cfg = Config()
    v = verify(_read("国内で唯一、特定部品の製造承認を取得", "毎年10%値上げしております"), Source(TEXT), cfg)
    assert v["scores"]["barriers_to_entry"]["score"] == 2
    assert v["scores"]["pricing_power"]["score"] == 0
    assert v["scores"]["pricing_power"]["claimed"] == 2
    assert v["unverified"] == 1


def test_width_spacing_and_punctuation_differences_still_match():
    v = verify(_read("国内で唯一 特定部品の製造承認を取得", "販売価格の改定により　転嫁いたしました"),
               Source(TEXT), Config())
    assert v["unverified"] == 0
    v = verify(_read("国内で唯一特定部品の製造承認を取得", "販売価格の改定により転嫁いたしました"),
               Source(TEXT), Config())
    assert v["unverified"] == 0  # comma dropped by the model


def test_short_quotes_prove_nothing():
    v = verify(_read("当社は", "販売価格の改定により転嫁"), Source(TEXT), Config())
    assert v["scores"]["barriers_to_entry"]["score"] == 0


def test_moats_and_flags_without_real_quotes_are_dropped():
    moats = [{"type": "network_effect", "claim": "x", "quote": "利用者が増えるほど価値が高まる", "section": "business"},
             {"type": "regulation_or_license", "claim": "y", "quote": "特定部品の製造承認を取得", "section": "business"}]
    flags = [{"flag": "made up", "quote": "主要顧客が撤退する可能性"}]
    v = verify(_read("特定部品の製造承認を取得", "販売価格の改定により転嫁", moats=moats, flags=flags),
               Source(TEXT), Config())
    assert [m["type"] for m in v["moats"]] == ["regulation_or_license"]
    assert v["red_flags"] == []
    assert v["unverified"] == 2


def _verified(**kw):
    return verify(_read("特定部品の製造承認を取得", "販売価格の改定により転嫁", **kw), Source(TEXT), Config())


def test_combine_verdicts_and_disagreement():
    cfg = Config()
    strong = combine([_verified(), _verified()], cfg)
    assert strong["total"] == 5.0 and strong["verdict"] == "possible"  # runway 1 + disruption 0
    cfg2 = Config(strong_total=5.0)
    assert combine([_verified(), _verified()], cfg2)["verdict"] == "strong"
    split = combine([_verified(), _verified(pricing=0)], cfg)
    assert split["pricing_power"] == 1.0 and split["verdict"] == "check_by_hand"
    assert split["disagree"] == "pricing_power"


def test_moat_type_needs_a_majority_of_runs():
    m = [{"type": "brand", "claim": "", "quote": "特定部品の製造承認を取得", "section": "business"}]
    row = combine([_verified(moats=m), _verified(), _verified()], Config())
    assert row["moat_types"] == ""
    row = combine([_verified(moats=m), _verified(moats=m), _verified()], Config())
    assert row["moat_types"] == "brand"


def _tied(types):
    m = [{"type": t, "claim": "", "quote": "特定部品の製造承認を取得", "section": "business"} for t in types]
    return combine([_verified(moats=m), _verified(moats=m)], Config())["moat_types"]


def test_tied_moat_types_keep_the_listed_order():
    # phase 3 takes the first type as the bucket, so a tie must not fall back to set (hash) order
    assert _tied(["regulation_or_license", "installed_base"]) == "regulation_or_license, installed_base"
    assert _tied(["installed_base", "regulation_or_license", "installed_base"]) == \
        "installed_base, regulation_or_license"
    # two strings can collide in a set and keep insertion order by luck; nine both ways round cannot
    assert _tied(MOAT_TYPES) == ", ".join(MOAT_TYPES)
    assert _tied(MOAT_TYPES[::-1]) == ", ".join(MOAT_TYPES[::-1])
