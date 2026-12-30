from kylinmemory.user_profile.models import ProfileUpdate, UserProfile
from kylinmemory.user_profile.policy import apply_updates


def test_inference_cannot_overwrite_explicit_preference():
    profile = UserProfile(user_id='demo')
    path = 'basic.preferred_name'
    explicit = ProfileUpdate(path=path, value='小王', explicit=True, evidence_quote='请叫我小王')
    guess = ProfileUpdate(path=path, value='小李', confidence=0.99, evidence_quote='小李也参加了会议')
    assert apply_updates(profile, [explicit]).applied == [path]
    assert apply_updates(profile, [guess]).conflicts == [path]
    assert profile.entries[path].value == '小王'


def test_reconfirmation_keeps_original_evidence_and_protection():
    from datetime import datetime, timedelta, timezone

    profile = UserProfile(user_id="demo")
    path = "life.relations.pets"
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    fact = ProfileUpdate(path=path, value=["年糕：橘猫"], explicit=True, evidence_quote="我养了橘猫年糕")
    apply_updates(profile, [fact], start)
    for i in range(1, 21):
        repeat = fact.model_copy(update={"evidence_quote": f"第{i}次提到年糕", "explicit": i % 2 == 1, "confidence": 0.85})
        apply_updates(profile, [repeat], start + timedelta(days=i))
    entry = profile.entries[path]
    assert entry.source == "explicit" and entry.confidence == 1
    assert entry.updated_at == start + timedelta(days=20)
    assert [(e.quote, e.observed_at) for e in entry.evidence] == [(fact.evidence_quote, start)]
    guess = ProfileUpdate(path=path, value=["汤圆"], confidence=0.99, evidence_quote="汤圆")
    assert apply_updates(profile, [guess]).conflicts == [path]


def test_strengthening_same_fact_preserves_best_source_and_distinct_quotes():
    profile = UserProfile(user_id="demo")
    path = "interests.long_term.topics"
    guess = ProfileUpdate(path=path, value=["足球"], confidence=0.9, evidence_quote="看球")
    apply_updates(profile, [guess])
    apply_updates(profile, [guess.model_copy(update={"confidence": 0.75})])
    assert profile.entries[path].confidence == 0.9
    apply_updates(profile, [guess.model_copy(update={"confidence": 0.95})])
    assert profile.entries[path].confidence == 0.95
    assert len(profile.entries[path].evidence) == 1
    confirmed = guess.model_copy(update={"explicit": True, "evidence_quote": "我喜欢足球"})
    apply_updates(profile, [confirmed])
    entry = profile.entries[path]
    assert entry.source == "explicit" and entry.confidence == 1
    assert [e.quote for e in entry.evidence] == ["看球", "我喜欢足球"]


def test_incremental_list_edits_preserve_other_members():
    profile = UserProfile(user_id="demo")
    path = "life.relations.pets"

    def edit(action, items, quote):
        return ProfileUpdate(action=action, path=path, value=items, explicit=True, evidence_quote=quote)

    first = edit("append", ["年糕：橘猫"], "养了年糕")
    second = edit("append", ["汤圆：布偶猫", "汤圆：布偶猫"], "又养了汤圆")
    apply_updates(profile, [first, second, second])
    assert profile.entries[path].value == ["年糕：橘猫", "汤圆：布偶猫"]
    assert len(profile.entries[path].evidence) == 2
    for invalid in [
        edit("remove", ["年糕"], "年糕"),
        edit("remove", [], "空"),
        edit("append", "小白", "小白"),
        edit("delete", ["年糕：橘猫"], "年糕"),
        edit("remove", first.value, "猜测").model_copy(update={"explicit": False, "confidence": 1}),
    ]:
        assert apply_updates(profile, [invalid]).rejected == [path]
    apply_updates(profile, [edit("remove", first.value, "年糕送给父母了")])
    assert profile.entries[path].value == ["汤圆：布偶猫"]
    assert apply_updates(profile, [edit("remove", second.value, "汤圆也送走了")]).deleted == [path]
    assert path not in profile.entries


def test_list_edit_cannot_replace_scalar_or_bypass_privacy_boundary():
    profile = UserProfile(user_id="demo")
    name = ProfileUpdate(path="basic.preferred_name", value="小王", explicit=True, evidence_quote="叫我小王")
    apply_updates(profile, [name])
    append = name.model_copy(update={"action": "append", "value": ["小李"]})
    assert apply_updates(profile, [append]).rejected == [name.path]
    assert profile.entries[name.path].value == "小王"
    restriction = ProfileUpdate(action="append", path="boundaries.retention_policies",
                                value=["life.relations"], explicit=True, evidence_quote="不要保存家庭关系")
    pets = append.model_copy(update={"path": "life.relations.pets"})
    assert apply_updates(profile, [pets, restriction]).rejected == [pets.path]
    assert pets.path not in profile.entries
