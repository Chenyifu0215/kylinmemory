"""Regression cases for fact identity, corrections and bounded candidate selection."""
from contextlib import closing
from dataclasses import replace

import pytest

from kylinmemory.atom.conflict_policy import _slot, _subject
from kylinmemory.atom.models import Atom
from kylinmemory.pipeline.manager import MemoryPipelineManager


def fact(text, mid, *, kind="fact", **kw):
    return Atom.from_mapping(dict(content=text, type=kind, priority=80, source_message_ids=[mid],
                                  scene_name="daily", **kw))


@pytest.fixture
def pipeline(tmp_path):
    with closing(MemoryPipelineManager(tmp_path)) as manager:
        yield manager


def apply(manager, new, targets, action, **decision):
    return manager._apply_decisions([(new, targets)], [
        dict(record_id=new.id, action=action, target_ids=[a.id for a in targets], **decision)
    ])


@pytest.mark.parametrize("action", ["skip", "merge", "update"])
@pytest.mark.parametrize("first,second", [
    ("Caroline ran a mental health charity race", "Melanie ran a mental health charity race"),
    ("Caroline: I signed up for a charity race", "Melanie: I signed up for a charity race"),
    ("小明昨天参加心理健康讲座", "小王昨天参加心理健康讲座"),
    ("Caroline hopes to work in mental health", "Melanie ran a charity race for mental health"),
    ("Melanie took the dog to the vet", "Melanie bought the dog a blanket"),
    ("Caroline visited the art museum", "Caroline visited the science museum"),
    ("用户带年糕去医院", "用户带年糕去散步"),
    ("Caroline completed the Boston marathon", "Caroline completed another Boston marathon"),
    ("用户的母亲住在杭州", "用户的父亲住在北京"),
    ("用户的姐姐住在杭州", "用户的哥哥住在深圳"),
    ("姐姐住杭州西湖区", "哥哥住杭州西湖区"),
    ("小王：姐姐住杭州西湖区", "小王：哥哥住杭州西湖区"),
    ("小王的姐姐住杭州", "小明的姐姐住杭州"),
    ("用户参加了心理健康慈善跑", "用户参加了心理健康慈善讲座"),
    ("Caroline attended a mental health charity race", "Caroline attended a mental health charity lecture"),
    ("My older sister lives in Denver", "My younger sister lives in Toronto"),
    ("Melanie: My brother lives in Seattle", "Melanie: My sister lives in Seattle"),
    ("Caroline's mother lives in Denver", "Caroline's father lives in Denver"),
    ("用户的猫叫年糕", "用户的狗叫年糕"),
    ("Project Apollo uses port 1234", "Project Gemini uses port 1234"),
    ("项目星桥需要在周五进行验收", "项目红枫需要在周五进行验收"),
])
def test_independent_facts_survive_bad_model_decisions(pipeline, action, first, second):
    old = pipeline.atoms.upsert(fact(first, 1))
    new = fact(second, 2)
    result, = apply(pipeline, new, [old], action, merged_content=first + " and " + second)
    assert result.content == second and pipeline.atoms.get(old.id) == old


def test_bare_relatives_and_short_residence_are_scoped_to_the_speaker():
    assert _subject("姐姐住杭州") == _subject("我的姐姐住在杭州") == "姐姐"
    assert _subject("哥哥住深圳") == "哥哥"
    assert _subject("小王：我姐姐住杭州") != _subject("小明：姐姐住杭州")
    assert not _slot("姐姐住院了") and not _slot("请记住杭州")
    assert not _subject("狗粮快用完了") and not _subject("猫砂到货")
    assert _subject("我的猫粮在柜子里") != _subject("我的猫叫年糕")


@pytest.mark.parametrize("action", ["skip", "merge", "update"])
@pytest.mark.parametrize("start,previous", [(None, "2025-05-10"), ("2025-05", None), ("2025-04", "2025-05")])
def test_distinct_and_uncertain_dates_do_not_collapse(pipeline, action, start, previous):
    text = "Caroline visited the local museum"
    old = pipeline.atoms.upsert(fact(text, 1, event_start=previous))
    new = fact(text, 2, event_start=start)
    result, = apply(pipeline, new, [old], action)
    assert result.event_start == start and pipeline.atoms.get(old.id) == old


@pytest.mark.parametrize("first,second", [
    ("用户住在杭州", "用户目前住在深圳"),
    ("用户现居杭州", "用户现在住在深圳"),
    ("用户希望被称呼为小王", "用户要求以后叫他小吴"),
    ("用户的猫叫年糕", "用户的猫改名为团子"),
    ("Caroline lives in Seattle", "Caroline now lives in Toronto"),
    ("Caroline lives in Seattle", "Caroline moved to Toronto"),
    ("User works at Microsoft", "User switched employers and now works at Google"),
    ("User prefers to be called John.", "User prefers to be called James."),
    ("Caroline has a pet named Mochi", "Caroline renamed her pet to Tiger"),
    ("当前服务端口是 1234", "当前服务端口改为 5678"),
])
def test_new_value_for_same_attribute_can_replace(pipeline, first, second):
    old = pipeline.atoms.upsert(fact(first, 1, kind="persona"))
    new = fact(second, 2, kind="persona")
    assert old in pipeline._conflict_candidates(new)
    result, = apply(pipeline, new, [old], "update", merged_content=second)
    assert pipeline.atoms.get(old.id).superseded_by == result.id


def test_explicit_date_correction(pipeline):
    old = pipeline.atoms.upsert(fact("Caroline visited the local museum", 1, event_start="2025-05-01"))
    new = fact("Caroline corrected the date she visited the local museum", 2, event_start="2025-05-02")
    result, = apply(pipeline, new, [old], "update")
    assert result.event_start == "2025-05-02" and pipeline.atoms.get(old.id).superseded_by == result.id


@pytest.mark.parametrize("before,after", [
    ("用户的默认包管理器是 npm", "用户的默认包管理器换成了 pnpm"),
    ("用户住在杭州", "用户现在住在深圳"),
    ("用户的姐姐住在杭州", "用户的姐姐搬到上海"),
    ("我姐姐住在杭州", "姐姐现在搬到了深圳"),
    ("小王：哥哥住在深圳", "小王：我哥哥现在住在杭州"),
    ("User lives in Seattle", "User now lives in Toronto"),
    ("User works at Microsoft", "User now works at Google"),
])
@pytest.mark.parametrize("prior_date", [None, "2024-05-12"])
def test_dated_state_transition_is_update_only(pipeline, before, after, prior_date):
    old = pipeline.atoms.upsert(replace(fact(before, 1, event_start=prior_date), type="persona"))
    new = replace(fact(after, 2, event_start="2025-06-01"), type="persona")
    assert old in pipeline._conflict_candidates(new)
    for action in ("merge", "skip"):
        separate, = apply(pipeline, replace(new, id=action), [old], action, merged_content=after)
        assert separate.source_message_ids == [2] and pipeline.atoms.get(old.id) == old
    updated, = apply(pipeline, new, [old], "update", merged_content=after)
    assert updated.source_message_ids == [2]
    assert updated.event_start == "2025-06-01"
    assert pipeline.atoms.get(old.id).superseded_by == updated.id


@pytest.mark.parametrize("before,after,old_date,new_date", [
    ("User lives in Seattle", "User now lives in Toronto", "2025-08", "2025-07-01"),
    ("User lives in Seattle", "User now lives in Toronto", "2025", "2025-06"),
    ("用户住在杭州", "用户现在住在深圳", "2025-08", None),
    ("用户住在杭州", "用户打算搬到深圳", None, "2025-06-01"),
    ("用户的默认包管理器是 npm", "用户计划改为 pnpm 作为默认包管理器", None, "2025-06-01"),
    ("用户的默认包管理器是 npm", "用户的默认包管理器改成 pnpm", "2025-08", "2025-06-01"),
    ("用户住在杭州", "用户的姐姐搬到深圳", None, "2025-06-01"),
])
def test_date_guard_still_blocks_ambiguous_states_and_events(pipeline, before, after, old_date, new_date):
    old = pipeline.atoms.upsert(fact(before, 1, kind="persona", event_start=old_date))
    new = fact(after, 2, kind="persona", event_start=new_date)
    assert not pipeline._conflict_candidates(new)
    saved, = apply(pipeline, new, [old], "update", merged_content=after)
    assert saved.content == after and pipeline.atoms.get(old.id) == old


def test_replacement_cannot_use_stale_or_unrelated_text(pipeline):
    old = pipeline.atoms.upsert(fact("Python runtime deployment requires Docker", 1, kind="task"))
    new = fact("Python runtime deployment requires Podman", 2, kind="task")
    result, = apply(pipeline, new, [old], "update", merged_content="Something unrelated")
    assert result.content == new.content and pipeline.atoms.get(old.id) == old
    pipeline.atoms.expire(old.id)
    other = replace(new, id="fresh")
    result, = apply(pipeline, other, [old], "merge", merged_content=old.content)
    assert result.content == new.content and not pipeline.atoms.get(old.id).superseded_by


def test_multiple_matches_never_replace_multiple_records(pipeline):
    priors = [pipeline.atoms.upsert(fact(f"shared python module version {i}", i, kind="task")) for i in (1, 2)]
    new = fact("shared python module version 3", 3, kind="task")
    for action in ("update", "merge", "skip"):
        stored, = apply(pipeline, replace(new, id=action), priors, action, merged_content="bad")
        assert stored.content == new.content
    assert all(pipeline.atoms.get(x.id) == x for x in priors)


def test_merge_cannot_discard_the_distinguishing_value(pipeline):
    old = pipeline.atoms.upsert(fact("Current residence Shenzhen", 1, kind="persona"))
    new = fact("Current residence Chengdu", 2, kind="persona")
    result, = apply(pipeline, new, [old], "merge", merged_content=new.content)
    assert result.content == new.content and pipeline.atoms.get(old.id) == old


def test_update_cannot_repeat_the_outdated_value(pipeline):
    old = pipeline.atoms.upsert(fact("Caroline lives in Seattle", 1, kind="persona"))
    new = fact("Caroline now lives in Toronto", 2, kind="persona")
    result, = apply(pipeline, new, [old], "update", merged_content=old.content)
    assert result.content == new.content and pipeline.atoms.get(old.id) == old


@pytest.mark.parametrize("action", ["merge", "update"])
def test_rewritten_text_cannot_change_the_speaker(pipeline, action):
    old = pipeline.atoms.upsert(fact("Caroline joined the local cycling club", 1, kind="persona"))
    new = fact("Caroline joined the local cycling club on Saturday", 2, kind="persona")
    result, = apply(pipeline, new, [old], action, merged_content=new.content.replace("Caroline", "Melanie"))
    assert result.content == new.content and pipeline.atoms.get(old.id) == old


def test_complementary_task_metadata_survives_merge(pipeline):
    before = fact("Complete the Python deployment", 1, kind="task", metadata={"deadline": "2027-02-28"})
    after = fact("Complete the Python deployment", 2, kind="task", metadata={"status": "doing"})
    old = pipeline.atoms.upsert(before)
    result, = apply(pipeline, after, [old], "merge", merged_content=after.content)
    assert result.metadata == {"deadline": "2027-02-28", "status": "doing"}


def test_concurrent_change_is_checked_inside_writer_lock(pipeline, monkeypatch):
    old = pipeline.atoms.upsert(fact("Caroline lives in Denver", 1, kind="persona"))
    new = fact("Caroline now lives in Boston", 2, kind="persona")
    upsert = pipeline.atoms.upsert
    raced = []

    def race(atom, **options):
        if options.get("expected"):
            raced.append(old.id)
            pipeline.atoms.expire(old.id)
        return upsert(atom, **options)

    monkeypatch.setattr(pipeline.atoms, "upsert", race)
    saved, = apply(pipeline, new, [old], "update", merged_content=new.content + " downtown")
    assert raced == [old.id]
    assert saved.content == new.content and pipeline.atoms.get(old.id).superseded_by is None


def test_sole_shared_person_and_incidental_scene_neighbors_are_not_candidates(pipeline):
    old = fact("Caroline is planning a museum visit", 1, entities=["Caroline"])
    pipeline.atoms.upsert(old)
    incoming = fact("Caroline adopted a cat", 2, entities=["Caroline"])
    assert not pipeline._conflict_candidates(incoming)
    related = fact("Caroline cancelled tutoring because of the museum visit", 3)
    assert old in pipeline._conflict_candidates(related)
    pipeline.atoms.upsert_many([fact(f"museum visit itinerary number {i}", i) for i in range(4, 13)])
    assert len(pipeline._conflict_candidates(related)) <= pipeline.conflict_recall_top_k


@pytest.mark.parametrize("action", ["merge", "update"])
def test_supplementing_a_date_is_not_an_explicit_correction(pipeline, action):
    old = pipeline.atoms.upsert(fact("用户参加了社区读书会", 1))
    new = fact("用户参加了社区读书会，补充日期为周三", 2, event_start="2025-05-07")
    saved, = apply(pipeline, new, [old], action, merged_content=new.content)
    assert pipeline.atoms.get(old.id) == old
    assert saved.source_message_ids == [2]
    assert saved.event_start == "2025-05-07"


def test_different_dates_skip_conflict_request_but_can_still_have_a_relation(pipeline):
    old = pipeline.atoms.upsert(fact("Caroline visited the city museum", 1, event_start="2024"))
    new = fact(old.content, 2, event_start="2025")
    assert pipeline._conflict_candidates(new) == []
    related = replace(new, content="Caroline returned because of her visit to the city museum")
    assert pipeline._conflict_candidates(related) == [old]


def test_ambiguous_local_duplicate_does_not_assign_confirmation_at_random(pipeline):
    text = "用户喜欢黑咖啡"
    prior = pipeline.atoms.upsert_many([fact(text, 1), fact(text, 2)])
    incoming = fact(text, 3)
    matches = [(incoming, prior)]
    decisions = pipeline._resolve_conflicts(matches)
    assert decisions == [dict(record_id=incoming.id, action="skip", target_ids=[])]
    assert not pipeline._apply_decisions(matches, decisions)
    assert all(pipeline.atoms.get(x.id) == x for x in prior)

@pytest.mark.parametrize("kind", ["persona", "instruction", "task", "fact", "method", "artifact"])
def test_dated_update_uses_type_without_knowledge_of_the_field(pipeline, kind):
    old = pipeline.atoms.upsert(fact("Use delta encoding version 1", 1, kind=kind, event_start="2024"))
    incoming = fact("Use delta encoding version 2", 2, kind=kind, event_start="2025")
    allowed = kind in {"persona", "instruction", "task"}
    assert (old in pipeline._conflict_candidates(incoming)) == allowed
    saved, = apply(pipeline, incoming, [old], "update", merged_content=incoming.content)
    assert pipeline.atoms.get(old.id).superseded_by == (saved.id if allowed else None)
    assert saved.source_message_ids == [2]


@pytest.mark.parametrize("date", [None, "2025-03-05"])
def test_fact_confirmation_is_distinct_from_an_event_replacement(pipeline, date):
    old = pipeline.atoms.upsert(fact("The server restarted after deployment", 1, event_start=date))
    incoming = fact(old.content, 2, event_start=date)
    assert not apply(pipeline, incoming, [old], "skip")
    confirmed = pipeline.atoms.get(old.id)
    assert confirmed.source_message_ids == [1, 2]
    for action in ("update", "merge"):
        extra = fact(old.content + " in another region", 3, event_start=date)
        saved, = apply(pipeline, extra, [confirmed], action, merged_content=extra.content)
        assert saved.source_message_ids == [3] and pipeline.atoms.get(old.id) == confirmed
