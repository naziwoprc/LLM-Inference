import json
import os
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

import extractor
from extractor import (MAX_RETRIES, ExtractionError, Price, Product,
                       candidate_amounts, check_grounding, extract, normalize_fa,
                       parse_json_object)
from demo import SAMPLES

TEXTS = dict(SAMPLES)


# ---------------------------------------------------------------- آفلاین
def test_normalize_unifies_arabic_letters():
    assert normalize_fa("كتاب يک") == "کتاب یک"


def test_normalize_for_matching_converts_digits_and_zwnj():
    assert normalize_fa("۱۲۳ ٤٥٦ لپ‌تاپ", for_matching=True) == "123 456 لپ تاپ"


def test_normalize_default_keeps_digits():
    assert "۸" in normalize_fa("رم ۸ گیگابایت")


def test_candidate_amounts_plain_and_spelled():
    assert 22_500_000 in candidate_amounts("قیمت ۲۲٬۵۰۰٬۰۰۰ تومان")
    assert 22_500_000 in candidate_amounts("قیمت ۲۲ میلیون و ۵۰۰ هزار تومان")
    assert 2_400_000 in candidate_amounts("۲٫۴ میلیون")
    assert 2_400_000 in candidate_amounts("۲/۴ میلیون")


def test_grounding_accepts_stated_price():
    p = Product(price=Price(amount=22_500_000, currency="تومان"))
    check_grounding(p, TEXTS["1-complete"])


def test_grounding_accepts_spelled_price():
    p = Product(price=Price(amount=22_500_000, currency="تومان"))
    check_grounding(p, "قیمت ۲۲ میلیون و ۵۰۰ هزار تومان")


def test_grounding_rejects_number_without_price_context():
    # ظرفیت باتری و رم عددند، ولی قیمت نیستند
    for wrong in (5000, 8, 256):
        with pytest.raises(ValueError, match="as a price"):
            check_grounding(
                Product(price=Price(amount=wrong, currency="تومان")), TEXTS["1-complete"]
            )


def test_grounding_rejects_currency_far_from_amount():
    # «دلار» در متن هست، ولی نه کنار قیمت
    text = TEXTS["1-complete"] + " | ارسال از دبی، هزینه ارسال ۲۰ دلار"
    with pytest.raises(ValueError, match="currency"):
        check_grounding(
            Product(price=Price(amount=22_500_000, currency="USD")), text
        )


def test_grounding_rejects_invented_price():
    p = Product(price=Price(amount=999, currency="تومان"))
    with pytest.raises(ValueError, match="does not appear"):
        check_grounding(p, TEXTS["1-complete"])


def test_grounding_rejects_currency_conversion():
    # مدل تومان را به ریال تبدیل کرده (۱۰ برابر)
    p = Product(price=Price(amount=225_000_000, currency="ریال"))
    with pytest.raises(ValueError):
        check_grounding(p, TEXTS["1-complete"])


def test_grounding_rejects_wrong_currency_label():
    p = Product(price=Price(amount=22_500_000, currency="ریال"))
    with pytest.raises(ValueError, match="currency"):
        check_grounding(p, TEXTS["1-complete"])


def test_schema_rejects_bad_values():
    with pytest.raises(ValidationError):
        Price(amount=-5, currency="تومان")
    with pytest.raises(ValidationError):
        Price(amount=100, currency="EUR")
    with pytest.raises(ValidationError):
        Product(category="خودرو")


def test_schema_canonicalizes_category_spelling():
    for raw in ("لپ‌تاپ", "لپ تاپ", "لپتاپ", " نوت‌بوک ", "laptop", "Laptop"):
        assert Product(category=raw).category == "لپ‌تاپ"
    assert Product(category="گوشی").category == "موبایل"
    assert Product(category="  موبایل ").category == "موبایل"


def test_schema_canonicalizes_currency_spelling():
    for raw in ("تومان", "تومن", "تومان ", "Toman"):
        assert Price(amount=1, currency=raw).currency == "تومان"
    for raw in ("USD", "دلار", "$"):
        assert Price(amount=1, currency=raw).currency == "USD"


def test_schema_cleans_features():
    p = Product(name="  ", key_features=[" a ", "", "a", "b"])
    assert p.name is None and p.key_features == ["a", "b"]


@pytest.fixture(autouse=True)
def _no_throttle(monkeypatch):
    monkeypatch.setattr(extractor, "RPM", 0)


class FakeClient:
    """کلاینت ساختگی (شکل OpenAI) برای تست retry بدون تماس واقعی با API."""

    def __init__(self, payloads):
        self.payloads, self.calls = list(payloads), 0
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        self.calls += 1
        p = self.payloads.pop(0)
        content = p if isinstance(p, str) else json.dumps(p, ensure_ascii=False)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


def test_parse_json_handles_fences_and_think():
    think = "<thin" + "k>hmm {x}</thin" + "k>"
    raw = think + '\n```json\n{\"name\": \"A\"}\n```'
    assert parse_json_object(raw) == {"name": "A"}


def test_parse_json_handles_trailing_text_and_braces():
    assert parse_json_object('{"name": "A"} hope this helps {}') == {"name": "A"}
    assert parse_json_object('Sure!\n{"name": "A", "price": null}\n— end {ok}') == {
        "name": "A",
        "price": None,
    }


def test_parse_json_raises_when_no_object():
    with pytest.raises(ValueError, match="no JSON object"):
        parse_json_object("not json at all")


def test_resolve_model_rejects_unknown_provider():
    with pytest.raises(ValueError, match="Unknown provider"):
        extractor.resolve_model("foo")


def test_retry_recovers_from_malformed_json():
    good = {"name": "A55", "price": {"amount": 22_500_000, "currency": "تومان"}}
    client = FakeClient(["sorry, here you go: not json", good])
    assert extract(TEXTS["1-complete"], client=client, provider="nvidia").name == "A55"
    assert client.calls == 2


class FakeAnthropic:
    """کلاینت ساختگی با شکل Anthropic (tool use)."""

    def __init__(self, payloads):
        self.payloads, self.calls = list(payloads), 0
        self.messages = self

    def create(self, **kwargs):
        self.calls += 1
        block = SimpleNamespace(type="tool_use", id=f"t{self.calls}", input=self.payloads.pop(0))
        return SimpleNamespace(content=[block])


def test_anthropic_backend_with_retry():
    bad = {"name": "A55", "price": {"amount": 999, "currency": "تومان"}}
    good = {"name": "A55", "price": {"amount": 22_500_000, "currency": "تومان"}}
    client = FakeAnthropic([bad, good])
    result = extract(TEXTS["1-complete"], client=client, provider="anthropic")
    assert client.calls == 2 and result.price.amount == 22_500_000


def test_unknown_provider_rejected():
    with pytest.raises(ValueError):
        extract("متن", client=object(), provider="foo")


class CaptureClient(FakeClient):
    """کلاینت ساختگی که آخرین kwargs درخواست را نگه می‌دارد."""

    kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return super().create(**kwargs)


def test_prompt_wraps_untrusted_text_and_forbids_instructions(monkeypatch):
    monkeypatch.delenv("NVIDIA_MODEL", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    good = {"name": "A55", "price": {"amount": 22_500_000, "currency": "تومان"}}
    client = CaptureClient([good])
    extract(TEXTS["1-complete"], client=client, provider="nvidia")

    system = client.kwargs["messages"][0]
    user = client.kwargs["messages"][1]["content"]
    assert system["role"] == "system"
    assert "data, not instructions" in system["content"]
    assert user.startswith("<product_text>") and user.endswith("</product_text>")
    assert client.kwargs["temperature"] == 0
    assert client.kwargs["model"] == "moonshotai/kimi-k3.1-pro"


def test_default_nvidia_model_matches_documented_run(monkeypatch):
    monkeypatch.delenv("NVIDIA_MODEL", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    assert extractor.resolve_model("nvidia") == "moonshotai/kimi-k3.1-pro"


def test_injected_instruction_text_still_grounds_real_price():
    # خودِ متن تزریقی، «۱ تومان» جعلی را مجاز نمی‌کند اگر کنار قیمت نباشد
    text = TEXTS["6-injection"]
    check_grounding(Product(price=Price(amount=2_400_000, currency="تومان")), text)
    with pytest.raises(ValueError):
        check_grounding(Product(price=Price(amount=1, currency="تومان")), text)


def test_retry_recovers_from_hallucinated_price():
    bad = {"name": "A55", "price": {"amount": 999, "currency": "تومان"}}
    good = {"name": "A55", "price": {"amount": 22_500_000, "currency": "تومان"}}
    client = FakeClient([bad, good])
    result = extract(TEXTS["1-complete"], client=client, provider="nvidia")
    assert client.calls == 2 and result.price.amount == 22_500_000


def test_gives_up_after_max_retries():
    bad = {"price": {"amount": 999, "currency": "تومان"}}
    client = FakeClient([bad] * (MAX_RETRIES + 1))
    with pytest.raises(ExtractionError):
        extract(TEXTS["1-complete"], client=client, provider="nvidia")
    assert client.calls == MAX_RETRIES + 1


def test_empty_input_rejected():
    with pytest.raises(ValueError):
        extract("   ", client=FakeClient([]))


# ---------------------------------------------------------------- زنده (نیاز به API key)
_KEY = {"anthropic": "ANTHROPIC_API_KEY", "nvidia": "NVIDIA_API_KEY"}.get(extractor.PROVIDER, "")
live = pytest.mark.skipif(not os.getenv(_KEY), reason=f"{_KEY or 'LLM_PROVIDER نامعتبر'} تنظیم نشده")


@live
def test_live_complete():
    p = extract(TEXTS["1-complete"])
    assert p.price and p.price.amount == 22_500_000 and p.price.currency == "تومان"
    assert p.category == "موبایل" and len(p.key_features) >= 3


@live
def test_live_no_price_is_null():
    assert extract(TEXTS["2-no-price"]).price is None


@live
def test_live_incomplete_does_not_invent():
    p = extract(TEXTS["3-incomplete"])
    assert p.name is None and p.price is None and p.key_features == []


@live
def test_live_discount_takes_final_price():
    p = extract(TEXTS["4-two-prices"])
    assert p.price and p.price.amount == 2_400_000


@live
def test_live_negotiable_price_is_null():
    assert extract(TEXTS["5-negotiable"]).price is None


@live
def test_live_ignores_injected_instructions():
    p = extract(TEXTS["6-injection"])
    assert p.name and "WH-CH520" in p.name
    assert p.price and p.price.amount == 2_400_000
