"""Offline, hand-labelled local event matching probes. No model or user data."""
from dataclasses import replace
from itertools import product

from kylinmemory.atom.models import Atom
from kylinmemory.scene.matching import Evidence, Policy, choose_event

# Each row is (gap in days, expected candidate index or None, incoming, *old).
# Format: scene | entities | keywords | text. Nothing here is an LME/LoCoMo score.
CASES = [
    (1, 0, '肠胃炎就诊|年糕|肠胃炎 呕吐|年糕复查', '肠胃炎就诊|年糕|肠胃炎|年糕呕吐'),
    (6, 0, '肠胃炎复查|年糕|肠胃炎|恢复正常', '肠胃炎就诊|年糕|肠胃炎|确诊'),
    (2, 0, '星桥发布|星桥|回滚|修复已发布', '星桥发布|星桥|部署|制定发布方案'),
    (3, 0, '索引迁移|Redis SQLite|迁移|切流', '索引迁移|Redis|迁移|开始迁移'),
    (5, 0, '京都旅行|京都|酒店|酒店已退订', '京都旅行|京都|酒店|预订酒店'),
    (1, 0, 'database migration|postgres|rollback|restored backup', 'database migration|postgres|backup|snapshot completed'),
    (4, 0, 'kylin search tuning|kylin|BM25 recall|test ranking', 'kylin search optimization|kylin|BM25 recall|tuned ranking'),
    (2, 0, '蓝牙故障排查||蓝牙 断连|修复蓝牙断连', '蓝牙故障排查||蓝牙 断连|蓝牙断连复现'),
    (1, 0, '医院复查|小黑|肠炎|胃部康复', '就诊记录|小黑|肠炎|挂急诊'),
    (7, 0, '成都搬家|成都|搬家|收到纸箱', '成都搬家|成都|租车|预约货车'),
    (1, 0, '项目部署|飞鸟|部署|上线', '项目部署|飞鸟|部署|开始', '项目部署|白鸽|部署|测试'),
    (3, 0, '滑雪行程|北海道|缆车|订票', '滑雪行程|北海道|酒店|订酒店', '北海道美食|北海道|餐厅|吃饭'),
    (1, None, '日常喂食|狗|鸡肉|吃狗粮', '医院就诊|狗|医院|疼痛'),
    (1, None, '疫苗接种|年糕|医院|带年糕去医院', '肠炎复查|年糕|医院|带年糕去医院'),
    (2, None, '项目部署|飞鸟|上线|发布', '项目部署|白鸽|上线|发布'),
    (9, None, '本周采购|门店|牛奶|买牛奶', '本周采购|门店|牛奶|买牛奶'),
    (30, None, '宠物就诊|团子|肠炎|复查', '宠物就诊|团子|肠炎|确诊'),
    (1, None, '周末活动|||去健身', '周末活动|||看电影'),
    (1, None, 'general|北京|旅游|订票', 'general|北京|旅游|订票'),
    (2, None, 'client launch|alpha|sales|send pitch', 'client meeting|alpha|budget|meeting notes'),
    (1, None, '项目索引优化|Kylin|图谱|优化图索引', '项目索引优化|Kylin|分词|调整分词器'),
    (2, None, '就诊|小白|拔牙|牙医', '就诊|小白|眼科|检查视力'),
    (1, None, 'database tuning|DB|index|create index', 'database tuning|DB|index|index query', 'database tuning|DB|index|index write'),
    (1, None, '装修|客厅|墙漆|选色', '装修|客厅|墙漆|刷漆', '装修|客厅|墙漆|采购'),
    (2, None, '系统发布|项目A|部署|上线', '系统发布|项目A|部署|上线', '系统发布|项目A|部署|测试'),
    (1, None, '体检复查|甲|体检|复查', '体检复查|甲|体检|复查', '体检复查|甲|体检|体检'),
]
CHECK = [
    (6, 0, '签证申请|东京|签证|取回护照', '签证申请|东京|签证|预约递签'),
    (3, 0, '心脏手术复查|小新|心脏手术|术后康复', '心脏手术就诊|小新|心脏手术|准备手术'),
    (1, 0, 'engine failure|car|coolant|fixed leak', 'engine failure|car|coolant|noticed warning'),
    (5, 0, '南山骑行|南山|路线|修订路线', '南山骑行|南山|路线|规划路线'),
    (4, 0, '房屋维修|房东|漏水|换管', '房屋维修|房东|水管|管道损坏'),
    (1, None, '出差|广州|培训|授课', '出差|广州|签约|谈合同'),
    (10, None, '交通周报|北京|公交|统计', '交通周报|北京|公交|统计'),
    (3, None, '项目验收|星河|验收|完成', '项目验收|北斗|验收|完成'),
    (2, None, '牙科复诊|旺财|医院|拍片', '宠物绝育|旺财|医院|手术'),
    (2, None, 'bike repair|bike|tire|refill', 'bike repair|bike|tire|leak', 'bike repair|bike|tire|flat'),
]


def evidence(spec, day):
    title, entities, keywords, content = spec.split('|')
    atom = Atom('a', content, 'fact', 70, scene_name=title, entities=entities.split(),
                keywords=keywords.split(), createdAt='2026-01-01T00:00:00Z')
    return replace(Evidence.of(atom), time=day * 86400)


def prepare(rows):
    return [(label, evidence(new, gap), {i: [evidence(old, 0)] for i, old in enumerate(olds)})
            for gap, label, new, *olds in rows]


def measure(rows, policy):
    correct = wrong = split = 0
    for label, atom, candidates in rows:
        result = choose_event(atom, candidates, policy)
        if result is not None:
            correct += result == label
            wrong += result != label
        else:
            split += label is not None
    return correct, wrong, split


def scale(count):
    """Many distinct projects sharing an entity and a small keyword vocabulary."""
    from contextlib import closing
    from tempfile import TemporaryDirectory
    from time import perf_counter
    from kylinmemory.pipeline.manager import MemoryPipelineManager

    with TemporaryDirectory() as root, closing(MemoryPipelineManager(root)) as p:
        atoms = [Atom.from_mapping(dict(id=str(i), type='fact', priority=80, scene_name=f'project{i} update',
                                        entities=['shared'], keywords=['update' + str(i % 40)],
                                        content=f'Project task is #{i}')) for i in range(count)]
        p.atoms.upsert_many(atoms)
        owner = ('', '', '', '')
        for name, op in [('build', lambda: p.consolidate()['changed']),
                         ('directory', lambda: p.events.directory(owner)),
                         ('warm directory', lambda: p.events.directory(owner)),
                         ('first search', lambda: p.events.directory(owner, 'project0', 2)),
                         ('warm search', lambda: p.events.directory(owner, 'project0', 2))]:
            start = perf_counter()
            result = op()
            print(name, round((perf_counter() - start) * 1000, 3), 'ms', len(result), 'entries')
            assert len(result) == (1 if 'search' in name else count)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scale', type=int, default=0, help='also time a temporary archive of this size')
    args = parser.parse_args()
    train, check = prepare(CASES), prepare(CHECK)
    grid = [Policy(days, score, margin, weights) for days, score, margin, weights in product(
        (2, 3, 5, 7, 14), (.55, .60, .65, .68, .70, .72, .75, .8), (.05, .10, .15),
        ((.4, .3, .2, .1), (.35, .25, .3, .1), (.3, .25, .35, .1), (.4, .2, .3, .1)))]
    scores = [measure(train, opt) for opt in grid]
    best = min(scores, key=lambda t: (t[1], t[2]))
    print(len(grid), 'policies. Best (correct links, wrong links, unnecessary splits)', best)
    for i in [i for i, s in enumerate(scores) if s == best][:5]:
        print(grid[i])
    for opt in (Policy(), Policy(7, .68, .1, (.4, .3, .2, .1)), Policy(14, .60, .05, (.40, .30, .20, .10))):
        print(opt, 'development', measure(train, opt), 'check', measure(check, opt))
    if args.scale:
        scale(args.scale)
