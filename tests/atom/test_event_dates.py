from datetime import date, timedelta
from unittest.mock import patch

import pytest

from kylinmemory.atom.extraction import AtomCandidate, OpenAICompatibleAtomExtractor


def candidate(**kw):
    return AtomCandidate(content='用户的一条记录', type=kw.pop('type', 'fact'), priority=75,
                         scene_name='事项', source_message_ids=kw.pop('ids', [1]), **kw)


def extract(source, *items, stamp='2026-04-15T12:00:00Z'):
    extractor = OpenAICompatibleAtomExtractor()
    with patch.object(extractor, '_request', return_value=list(items)):
        return extractor.extract([dict(id=1, role='user', content=source, timestamp=stamp),
                                  dict(id=2, role='user', content='另一条记录')]).memories


@pytest.mark.parametrize('source,expected', [
    ('上周三我在南京签了第一份租房合同。', '2026-04-08'),
    ('昨天下午我从杭州搬到了苏州。', '2026-04-14'),
    ('前天我通过了日语二级考试。', '2026-04-13'),
    ('上个月我在长沙买了一台相机。', '2026-03'),
    ('我去年换了一份工作。', '2025'),
    ('Yesterday I adopted a puppy.', '2026-04-14'),
    ('Last month I moved to Austin.', '2026-03'),
    ('Last year I graduated from college.', '2025'),
])
def test_local_event_time_on_single_completed_fact(source, expected):
    assert extract(source, candidate())[0].event_start == expected


@pytest.mark.parametrize('source', [
    '昨天我听说他上个月换了工作。', '昨天我计划下周去旅行。', '去年我每周都打球。',
    '上周三我预约了下周的体检。', '昨天我提到了搬家。', '昨天我得知考试通过了。',
    '昨天我的车没修好。', '前天我看到了去年的照片。', '昨天才知道父母结婚了。',
    '去年我一直用新买的电脑。', '昨天我搬家了，今天我入职了。', '昨天我忘记了上次体检时间。',
    'Yesterday I planned to move.', '昨天搬家了吗？', '上个月我没有参加比赛。',
])
def test_event_time_abstains_on_ambiguous_facts(source):
    assert extract(source, candidate())[0].event_start is None


def test_event_time_preserves_dates_and_checks_attribution():
    text = '昨天我搬家了。'
    assert extract(text, candidate(event_start='2025'))[0].event_start == '2025'
    for item in [candidate(ids=[1, 2]), candidate(type='persona'), candidate(type='task')]:
        assert extract(text, item)[0].event_start is None
    assert all(not x.event_start for x in extract(text, candidate(), candidate(type='persona')))
    for stamp in [None, '', '未知', 0]:
        assert extract(text, candidate(), stamp=stamp)[0].event_start is None
    assert extract(text, candidate(), stamp=1709251200000)[0].event_start == '2024-02-29'
    assert extract(text, candidate(), stamp='2024-03-02T00:30:00+08:00')[0].event_start == '2024-02-29'


@pytest.mark.parametrize('zone,stamp,expected', [
    ('Asia/Shanghai', '2026-12-27T16:30:00Z', '2026-12-27'),
    ('America/New_York', '2026-07-02T04:30:00Z', '2026-07-01'),
    ('America/New_York', '2026-01-02T04:30:00Z', '2025-12-31'),
])
def test_event_date_and_prompt_share_the_configured_calendar(zone, stamp, expected):
    from kylinmemory.atom.prompts import format_extraction_prompt

    extractor = OpenAICompatibleAtomExtractor(timezone_name=zone)
    with patch.object(extractor, '_request', return_value=[candidate()]) as request:
        result = extractor.extract([dict(id=1, role='user', content='昨天我搬家了。', timestamp=stamp)])
    assert result.memories[0].event_start == expected
    today = date.fromisoformat(expected) + timedelta(days=1)
    assert today.isoformat() in format_extraction_prompt(request.call_args.args[0])


@pytest.mark.parametrize("source,start,end", [
    ("Caroline: I went to a support group yesterday and it was powerful.", "2026-04-14", None),
    ("Melanie: Yeah, I painted that lake sunrise last year! It's special to me.", "2025", None),
    ("Hey! Yesterday, I signed up for that class, but the room was full.", "2026-04-14", None),
    ("I just adopted a puppy last month.", "2026-03", None),
    ("I attended the conference last week!", "2026-04-06", "2026-04-12"),
    ("Justin: I won the race last Friday.", "2026-04-10", None),
    ("I got my puppy last weekend.", "2026-04-11", "2026-04-12"),
    ("小王：顺带一提，我上周在杭州签了合同！", "2026-04-06", "2026-04-12"),
    ("前天，我通过了考试。真的很开心。", "2026-04-13", None),
    ("I bought my camera 3 days ago.", "2026-04-12", None),
    ("阿明：我三个月前参加了读书会。", "2026-01", None),
])
def test_completed_event_can_be_inside_a_turn(source, start, end):
    result, = extract(source, candidate())
    assert (result.event_start, result.event_end) == (start, end)


@pytest.mark.parametrize("source", [
    "Melanie: Did you say I visited Seattle yesterday?",
    "I heard, Caroline won the race yesterday.",
    "I was told that she moved yesterday.",
    "She said: “I adopted a puppy last week.”",
    "I didn't move yesterday, but I signed a contract.",
    "I might have visited New York last year.",
    "I went to the museum yesterday and visited another gallery today.",
    "Caroline: I went to the meeting. Yesterday was special.",
    "昨天我听说小王买了汽车。",
    "小王：我昨天没有参加比赛，但是我签了合同。",
    "昨天我搬家了，参加了比赛。",
])
def test_no_dates_for_questions_reports_negation_and_competing_events(source):
    result, = extract(source, candidate())
    assert result.event_start is None and result.event_end is None


def test_date_follows_only_the_matching_event():
    source = "I adopted a puppy yesterday. I also joined a running club."
    puppy, club = candidate(), candidate()
    puppy.content = "Caroline adopted a puppy"
    club.content = "Caroline joined a running club"
    assert extract(source, puppy)[0].event_start == "2026-04-14"
    assert extract(source, club)[0].event_start is None


def test_user_evidence_carries_local_speaking_date_only_when_known():
    from kylinmemory.common.timestamps import calendar_zone
    from kylinmemory.retrieval.channels import L0Hit
    from kylinmemory.retrieval.packer import pack_context

    hits = [L0Hit(1, "s", "user", "I moved yesterday", 1709226000000, 0.),
            L0Hit(2, "s", "user", "undated", 0, 0.)]
    packed = pack_context([], l0_hits=hits, calendar_zone=calendar_zone("Asia/Shanghai"))
    assert "[sent 2024-03-01] [user #1] I moved yesterday" in packed
    assert packed.count("[sent ") == 1 and "[user #2] undated" in packed
