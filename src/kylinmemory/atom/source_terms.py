"""Recover distinctive wording from the user's cited, preprocessed evidence."""
from collections import Counter, defaultdict
import re

from kylinmemory.atom.conflict_policy import _subject, speaker_is_subject
from kylinmemory.atom.event_dates import event_terms, is_self_report
from kylinmemory.atom.models import distinct_keywords, keyword_key
from kylinmemory.atom.preprocessing import split_speaker
from kylinmemory.retrieval.tokenizer import index_text, search_terms, span_terms


# Credential context can be separated from the value by punctuation.
_SENSITIVE = re.compile(
    r"[@*…]|://|\d{6}|\b(?:password|secret|token|pin|redacted)\b|"
    r"(?:api|private|secret)[_ -]?key\b|密码|密钥|验证码", re.I,
)
_FORGET = re.compile(
    r"\b(?:forget|delete|remove)\b|\b(?:do not|don['’]t) (?:remember|store|save)\b|"
    r"忘记|忘掉|删除|别记|不要(?:再)?(?:记住|记录|保存)", re.I,
)
_SKIP_SENTENCE = re.compile(
    r"\b(?:instead|wrong|correction|call me|my name)\b|更正|改成|改为|我叫|叫我|我的名字", re.I,
)
_NEGATIVE = re.compile(
    r"\b(?:not|never)\b|n['’]t\b|不(?:要|是|再|喝|吃|爱|用|碰|想|喜欢|太|能|去|看|买|选|接受|适合|推荐|考虑|了)|"
    r"受不了|太吵|讨厌|排斥|拒绝|没(?:有|用|吃|喝|去|买)|别用", re.I,
)
# A previous state can be superseded without invalidating the rest of the sentence.
_ZH_OLD_STATE = re.compile(r"以前我?(?:住|使用|用|在|是)|曾经我?(?:住|使用|用|是)")
_CLAUSE = re.compile(r"[,，]|\b(?:but|though|although|however)\b|但是|不过|但(?!是)|而是|却", re.I)
_SENTENCE = re.compile(r"[。！？!?;；\n]+|\.(?=\s|$)")
_NAMED_REPLY = re.compile(
    r"(?:^|[.!?。！？]\s*)(?:(?:It was|It is|It's) ([A-Z][a-z]+(?: [A-Z][a-z]+){1,3})"
    r"|(?:是|叫|名叫)[《「“]([^》」”\n]{2,32})[》」”])(?=[,.!，。！]|$)")
_ASK = re.compile(r"(?:^|[.!。！])([^.!?。！？]+)[?？]")
_QUESTION_ONLY = re.compile(
    r"(?:what|which|who|how)\b[^,.;!?]+[?？]|[^,，。；;!！?？]+(?:什么|哪|谁|多少|几|怎么)[^,，。；;!！?？]*[?？]", re.I)
_AMOUNT_QUERY = re.compile(r"\bhow (?:many|much|often|frequently|long)\b|多少|多久|多重|几[次个件盒天周年月]|频率", re.I)
_AMOUNT = re.compile(
    r"(?:once|twice|one|two|three|four|five|six|seven|eight|nine|ten|\d{1,5}(?:\.\d+)?)(?: [a-z]+){1,5}"
    r"|(?:每[天周月季年]度?)?(?:[一二两三四五六七八九十百千][一二两三四五六七八九十百千到]{0,5}|\d{1,5}(?:\.\d+)?)"
    r"\s*(?:次|个|件|盒|天|周|个月|年|千克|公斤|克|毫升|升|分钟|小时|kg|g|ml)", re.I)
_TERM = re.compile(r"[《「『“【]([\u3400-\u9fff]{2,12})[》」』”】]|[a-zA-Z0-9]+(?:[._-][a-zA-Z0-9]+)*")
_HAN = re.compile(r"[\u3400-\u9fff]+")
_ZH_PREDICATE = r"最喜欢|喜欢|最爱|偏爱|必点|[只爱][吃喝看用买]|[买喝吃去看]了"
_ZH_CONTEXT = re.compile(
    r"(?:我|在|平时|通常|最近|每天|周末|早上|中午|下午|晚上|通勤|公司楼下|公司附近|公司旁边|办公室|泡着喝)+"
)
# Require an independent verb, not the last character of a compound.
_ZH_VERB = r"(?<=..)(?:(?<![实专通应使常日家商公备信作租食药采])用(?!来)|(?<![首优精挑筛候严])选(?!择))(?=..)"
_ZH_STATE_CHANGE = re.compile(_ZH_VERB + r"|住在|换成|首选|使用")
# Split on conversational scaffolding, never into arbitrary fixed-width chunks.
_ZH_BREAK = re.compile(
    _ZH_PREDICATE + "|" + _ZH_VERB + r"|(?<!目)的(?![确士])|了(?![解不])|这种|那种|以及|还有|然后|搭配|"
    r"平时|通常|经常|最近|上次|每天|周末|早上|中午|下午|晚上|通勤|基本|自己|特别|一直|"
    r"从[\u3400-\u9fff]{1,16}?搬[到去至]|搬[到去至]|(?:上班|下班|回家)路上|工作日|早餐|午餐|晚餐|"
    r"前往|带上|配上|加上|加了|搭乘|送给|一起去|睡前|都会|(?:来|服用)?[一二两三四五六七八九十]+[粒片杯罐]|"
    r"打算|准备|想要|可以|需要|公司(?:楼下|附近|旁边)|附近|旁边|顺便|专门|用来|换成|"
    r"现在住在|现在住|现在用|曾经去过|首选(?=..)|去吃|泡着喝|"
    r"习惯|常用|使用|(?:我们|我|用户)(?:在|是)?"
)
_ZH_PREFIX = re.compile(
    r"^(?:正在|常吃|常去|想去|计划去|复习|一般|偶尔|有时|家里|那家|收藏|选择|[去在用吃喝看读煎买点选])(?=.{2})"
)
_ZH_FILLER = frozenset(
    "一般 偶尔 有时 家里 这次 那个 这个 感觉 确实 可能 其实 好像 大概 平常 "
    "今天 昨天 明天 现在 之前 以后 时间 时候 一下 觉得 可以 需要 比较 非常 真的 主要 还是 已经".split()
)


def _short_assertion(sentence):
    # A comma can separate a time/place qualifier from the only assertion.
    # Do not infer that two unrelated clauses belong to one paraphrased fact.
    if _HAN.search(sentence) and len(sentence) > 48:
        return False
    if re.search(r"\b(?:but|whereas|while|however|and (?:I|my|we))\b", sentence, re.I):
        return False
    facts = [part for part in _CLAUSE.split(sentence) if not _ZH_CONTEXT.fullmatch(part)]
    return len(facts) == 1


def _chinese_fragments(sentence):
    # Quoted names already have a higher priority and a separate length limit.
    for run in _HAN.findall(_TERM.sub(" ", sentence)):
        for part in _ZH_BREAK.split(run):
            word = _ZH_PREFIX.sub("", part.removesuffix("是"))
            if (prefix := _ZH_CONTEXT.match(word)) and len(word) - prefix.end() >= 2:
                word = word[prefix.end():]
            if 2 <= len(word) <= 8 and word not in _ZH_FILLER and not _ZH_CONTEXT.fullmatch(word):
                yield word


_FILLER = frozenset(
    "please really daily usually always already actually recently currently because something anything "
    "sometimes another favorite favourite prefer remember information general memory "
    "yesterday tomorrow frequently bought finally without although through together "
    "playing using doing going having getting making taking trying thinking looking "
    "include includes including started still often every there these those where which their would could should".split()
)


# Keep title case in names such as Great Britain.
_CASUAL = frozenset(
    "great awesome amazing things stuff other others around during after before while being myself yourself "
    "ourselves definitely probably certainly makes seems totally quite pretty literally think guess thought "
    "gotta kinda sorta gonna wanna".split()
)


# Between ordinary English words and names/numbers. Also marks the capped group.
_FRAGMENT_RANK = 2


def _priority(word):
    if word in _CASUAL:
        return 0
    if word.isdigit():
        return 3 if 2 <= len(word) <= 4 else 0
    if not word.isascii() or any(ch.isdigit() for ch in word):
        return 5
    if word.isupper() or any(ch.isupper() for ch in word[1:]):
        return 4
    if word.istitle() and len(word) >= 4:
        return 3
    return int(len(word) >= 5)


def _eligible_sentences(text, multiple):
    for sentence in _SENTENCE.split(text):
        if not sentence or len(sentence) > 512 or _SKIP_SENTENCE.search(sentence) or _FORGET.search(sentence):
            continue
        # Even a single cited atom need not cover a second subject's state.
        split = _NEGATIVE.search(sentence) or _ZH_OLD_STATE.search(sentence)
        if not split and _HAN.search(sentence):
            split = multiple or (
                ("," in sentence or "，" in sentence) and _ZH_STATE_CHANGE.search(sentence)
                and not _short_assertion(sentence)
            )
        if not split:
            yield sentence
            continue
        for clause in _CLAUSE.split(sentence):
            if clause and not _NEGATIVE.search(clause) and not _ZH_OLD_STATE.search(clause):
                yield clause


def _forgotten_terms(batch):
    # Scan before collecting aliases: a later request may retract an earlier mention.
    blocked = set()
    withdrawals = []
    withdrawn_pairs = set()
    for message in batch:
        if message['role'] != 'user':
            continue
        for sentence in _SENTENCE.split(message['content']):
            if _FORGET.search(sentence):
                withdrawals.append(keyword_key(sentence))
                # A withdrawn name may be embedded in a longer unquoted phrase.
                for run in _HAN.findall(withdrawals[-1]):
                    withdrawn_pairs.update(run[j:j+2] for j in range(len(run)-1))
                blocked.update(keyword_key(m[1] or m[0]) for m in _TERM.finditer(sentence))
    return blocked, withdrawals, withdrawn_pairs


def _answer_detail(ask, answer):
    names = _NAMED_REPLY.findall(answer)
    if len(names) == 1:
        return names[0][0] or names[0][1]
    # Require the whole short quantity, including its unit or frequency.
    # Never pick an isolated digit out of a story, date or identifier.
    value = answer.strip(" .!。！")
    if len(value) <= 48 and _AMOUNT_QUERY.search(ask) and _AMOUNT.fullmatch(value):
        return value
    return ''


def _detail_pattern(value):
    # Match the full quantity, not "2 kg" within "12 kg" or "3.2 kg".
    detail = re.escape(value)
    if value.isascii():
        detail = rf'(?<![\w.-]){detail}(?![\w-])'
    elif value[0].isdigit() or value[0] in '一二两三四五六七八九十百千':
        detail = rf'(?<![\d.一二两三四五六七八九十百千]){detail}'
    return re.compile(detail, re.I)


def _adjacent_answers(batch, adjacent):
    """Match labelled A/B/A transcripts or a user's answer to an assistant question."""
    for anchor, question, reply in zip(batch, batch[1:], batch[2:]):
        if anchor['role'] != 'user' or reply['role'] != 'user':
            continue
        left, middle, right = (m['message_id'] for m in (anchor, question, reply))
        if len({left, middle, right}) != 3 or (left, middle) not in adjacent or (middle, right) not in adjacent:
            continue
        if len(question['content']) > 512 or len(reply['content']) > 512:
            continue
        first, source = split_speaker(anchor['content'])
        asker, ask = split_speaker(question['content'])
        last, answer = split_speaker(reply['content'])
        if first != last or '?' in source or '？' in source or ask.count('?') + ask.count('？') != 1:
            continue
        if _subject(source) not in ('', 'user', first.casefold()):
            continue  # Reporting someone else's activity does not make it the speaker's.
        if first:
            if question['role'] != 'user' or not asker or first.casefold() == asker.casefold():
                continue
        elif question['role'] != 'assistant' or not is_self_report(source):
            continue
        match = _ASK.search(ask)
        if not match or not (value := _answer_detail(match[1], answer)):
            continue
        if any(p.search(text) for text in (source, ask, answer) for p in (_SENSITIVE, _NEGATIVE, _SKIP_SENTENCE)):
            continue
        topic = event_terms(source) & event_terms(match[1])
        if not topic or sum(value.casefold() in m['content'].casefold() for m in batch) != 1:
            continue
        # A cited statement must survive. Replace the question's own ID
        # only if the question contains no accompanying assertion.
        eligible = {left, right}
        if question['role'] == 'user' and _QUESTION_ONLY.fullmatch(ask):
            eligible.add(middle)
        yield first, topic, value, eligible, sorted((left, right))


def link_answer_sources(items, batch, adjacent):
    """Repair a citation when a short answer supplies a unique detail already in a fact."""
    if len(batch) < 3 or any(_FORGET.search(m['content']) for m in batch):
        return
    facts = [a for a in items if a.type == 'fact' and not a.profile_group]
    for first, topic, value, eligible, sources in _adjacent_answers(batch, adjacent):
        detail = _detail_pattern(value)
        supported = [a for a in facts
                     if speaker_is_subject(a.content, first)
                     and detail.search(a.content) and topic & span_terms(search_terms(a.content))]
        if len(supported) != 1:
            continue
        fact = supported[0]
        if len(fact.source_message_ids) != 1 or fact.source_message_ids[0] not in eligible:
            continue
        if not any(p.search(fact.content) for p in (_NEGATIVE, _SKIP_SENTENCE, _FORGET)):
            fact.source_message_ids = sources


def preserve_source_terms(items, batch):
    """Apply after checkpointing so replay sees the same six model keywords."""
    owners = defaultdict(list)
    anchors = {}
    for i, item in enumerate(items):
        anchors[i] = span_terms(search_terms(' '.join([item.content, *item.entities])))
        for mid in set(item.source_message_ids):
            owners[mid].append(i)

    user_ids = {m['message_id'] for m in batch if m['role'] == 'user'}
    blocked, withdrawals, withdrawn_pairs = _forgotten_terms(batch)
    additions = defaultdict(dict)
    for message in batch:
        refs = owners.get(message['message_id'])
        text = message['content']
        if not refs or message['role'] != 'user' or _SENSITIVE.search(text):
            continue
        # A pure question might be the model's only citation. Do not promote
        # an asker's suggestions to keywords when we replace that citation.
        if text.endswith(('?', '？')) and _QUESTION_ONLY.fullmatch(split_speaker(text)[1]):
            continue
        sentences = [s.strip() for s in _eligible_sentences(text, multiple=len(refs) > 1) if s.strip()]
        for sentence in sentences:
            words = set(search_terms(sentence))
            roots = span_terms(words)
            matches = [i for i in refs if anchors[i] & roots]
            # Trust a unique citation for a single paraphrased statement in
            # either language. Competing sources still need a lexical anchor.
            if not matches and len(refs) == len(sentences) == 1 and (
                _short_assertion(sentence)
                and not _NEGATIVE.search(items[refs[0]].content)
                and len(user_ids.intersection(items[refs[0]].source_message_ids)) == 1
            ):
                i = refs[0]
            elif len(matches) == 1:
                i = matches[0]
            else:
                continue
            if items[i].profile_group in ('basic', 'boundaries') or items[i].type == 'instruction':
                continue
            if not sentence.isascii():
                for word in _chinese_fragments(sentence):
                    key = keyword_key(word)
                    if any(key[j:j+2] in withdrawn_pairs for j in range(len(key)-1)):
                        continue
                    additions[i].setdefault(key, (_FRAGMENT_RANK, word))
            for match in _TERM.finditer(sentence):
                word = match[1] or match[0]
                if not 2 <= len(word) <= 32 or word.casefold() in _FILLER:
                    continue
                if word.isalpha() and word.isascii() and word.casefold() not in words:
                    continue
                if rank := _priority(word):
                    key = keyword_key(word)
                    # Chinese names can be quoted in one sentence but bare in another.
                    if key in blocked or (match[1] and any(key in text for text in withdrawals)):
                        continue
                    if key not in additions[i] or rank > additions[i][key][0]:
                        additions[i][key] = (rank, word)

    # Count owners, so repeated mentions within one atom do not dilute a name.
    frequency = Counter(key for candidates in additions.values() for key in candidates)
    for i, candidates in additions.items():
        item = items[i]
        known = ' '.join([item.content, *item.entities, *item.keywords])
        indexed = set(index_text(known).split())
        normalized = keyword_key(known)
        ordered = sorted(candidates, key=lambda k: (-candidates[k][0], frequency[k], -len(k)))
        extra = []
        fragments = 0
        for k in ordered:
            rank, word = candidates[k]
            if k in normalized or (rank == _FRAGMENT_RANK and fragments >= 6):
                continue
            tokens = set(index_text(k).split())
            if tokens <= indexed:
                continue
            extra.append(word)
            if rank == _FRAGMENT_RANK:
                fragments += 1
            if not word.isascii():
                indexed.update(tokens)
            if len(extra) == 8:
                break
        item.keywords.extend(distinct_keywords(extra, [*item.entities, *item.keywords], limit=8))
